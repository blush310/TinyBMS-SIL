/**
 * @file bms_aekf.c
 * @brief Innovation-based Adaptive Extended Kalman Filter (AEKF) with static ring buffer
 *        and outlier gating in pure ISO C99 (zero dynamic memory allocation).
 */

#include "bms_ekf.h"
#include "bms_ecm.h"
#include <math.h>
#include <string.h>

static bms_real_t clamp_real(bms_real_t v, bms_real_t lo, bms_real_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

BMS_API bms_status_t bms_aekf_init(
    bms_aekf_t *aekf,
    const bms_ecm_params_t *params,
    bms_real_t init_soc,
    const bms_real_t p0_diag[BMS_STATE_DIM],
    const bms_real_t q_diag[BMS_STATE_DIM],
    bms_real_t r_meas,
    const bms_aekf_config_t *cfg
) {
    bms_status_t st;

    if (aekf == NULL || cfg == NULL) {
        return BMS_ERR_NULL_PTR;
    }
    if (cfg->window_size < 4U || cfg->window_size > BMS_MAX_AEKF_WIN) {
        return BMS_ERR_INVALID_PARAM;
    }
    if (cfg->alpha_r < BMS_REAL(0.0) || cfg->alpha_r > BMS_REAL(1.0) ||
        cfg->alpha_q < BMS_REAL(0.0) || cfg->alpha_q > BMS_REAL(1.0) ||
        cfg->r_min <= BMS_REAL(0.0) || cfg->r_max < cfg->r_min ||
        cfg->q_soc_min <= BMS_REAL(0.0) || cfg->q_soc_max < cfg->q_soc_min) {
        return BMS_ERR_INVALID_PARAM;
    }

    memset(aekf, 0, sizeof(bms_aekf_t));
    st = bms_ekf_init(&aekf->base, params, init_soc, p0_diag, q_diag, r_meas);
    if (st != BMS_OK) {
        return st;
    }

    aekf->cfg = *cfg;
    aekf->buf_head = 0U;
    aekf->buf_count = 0U;
    aekf->innov_sq_sum = BMS_REAL(0.0);
    return BMS_OK;
}

BMS_API bms_status_t bms_aekf_step(
    bms_aekf_t *aekf,
    bms_real_t current_a,
    bms_real_t voltage_v,
    bms_real_t dt_s,
    bms_step_out_t *out
) {
    bms_ekf_t *ekf;
    bms_real_t x_pred[BMS_STATE_DIM];
    bms_real_t a_diag[BMS_STATE_DIM];
    bms_real_t P_pred[BMS_STATE_DIM][BMS_STATE_DIM];
    bms_real_t H[BMS_STATE_DIM];
    bms_real_t PHt[BMS_STATE_DIM];
    bms_real_t K[BMS_STATE_DIM];
    bms_real_t I_KH[BMS_STATE_DIM][BMS_STATE_DIM];
    bms_real_t tmp[BMS_STATE_DIM][BMS_STATE_DIM];
    bms_real_t P_post[BMS_STATE_DIM][BMS_STATE_DIM];
    bms_real_t ocv_pred, docv, v_pred, innov, innov_sq, hPh, S_nom, r_step, S, inv_S;
    bms_real_t cur_for_prop, norm_innov, c_innov, r_est, q_soc_est;
    bms_real_t innov_for_win;
    uint32_t i, j, k;

    if (aekf == NULL) {
        return BMS_ERR_NULL_PTR;
    }
    ekf = &aekf->base;
    cur_for_prop = ekf->initialized ? ekf->current_prev : current_a;

    /* 1. Time Update (Prediction) */
    bms_ecm_propagate(&ekf->params, ekf->x, cur_for_prop, dt_s, x_pred, a_diag);
    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        for (j = 0U; j < BMS_STATE_DIM; ++j) {
            P_pred[i][j] = a_diag[i] * ekf->P[i][j] * a_diag[j] + ekf->Q[i][j];
        }
    }

    /* 2. Prior Measurement & Innovation Evaluation */
    bms_ecm_ocv_lookup(&ekf->params, x_pred[0], &ocv_pred, &docv);
    v_pred = ocv_pred - x_pred[1] - x_pred[2] - ekf->params.r0 * current_a;
    innov = voltage_v - v_pred;
    innov_sq = innov * innov;

    H[0] = docv;
    H[1] = BMS_REAL(-1.0);
    H[2] = BMS_REAL(-1.0);

    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        PHt[i] = P_pred[i][0] * H[0] + P_pred[i][1] * H[1] + P_pred[i][2] * H[2];
    }
    hPh = H[0] * PHt[0] + H[1] * PHt[1] + H[2] * PHt[2];

    /* 3. Innovation Outlier Gating & Adaptive R Update (Static Ring Buffer) */
    S_nom = hPh + ekf->R;
    if (S_nom < BMS_REAL(1e-12)) {
        S_nom = BMS_REAL(1e-12);
    }
    norm_innov = BMS_FABS(innov) / BMS_SQRT(S_nom);

    /* Clip extreme single-sample spikes before inserting into window statistics */
    if (aekf->cfg.outlier_gate > BMS_REAL(0.0) && norm_innov > aekf->cfg.outlier_gate) {
        bms_real_t gate = aekf->cfg.outlier_gate;
        bms_real_t inflate = (norm_innov * norm_innov) / (gate * gate);
        r_step = clamp_real(ekf->R * inflate, aekf->cfg.r_min, aekf->cfg.r_max);
        /* Bounded contribution to sliding window so sustained noise increase is still tracked */
        innov_for_win = (gate * gate) * S_nom;
    } else {
        r_step = ekf->R;
        innov_for_win = innov_sq;
    }

    /* Update O(1) static ring buffer */
    if (aekf->buf_count < aekf->cfg.window_size) {
        aekf->innov_sq_buf[aekf->buf_head] = innov_for_win;
        aekf->innov_sq_sum += innov_for_win;
        aekf->buf_count += 1U;
    } else {
        aekf->innov_sq_sum -= aekf->innov_sq_buf[aekf->buf_head];
        aekf->innov_sq_buf[aekf->buf_head] = innov_for_win;
        aekf->innov_sq_sum += innov_for_win;
        if (aekf->innov_sq_sum < BMS_REAL(0.0)) {
            aekf->innov_sq_sum = BMS_REAL(0.0);
        }
    }
    aekf->buf_head = (aekf->buf_head + 1U) % aekf->cfg.window_size;

    c_innov = aekf->innov_sq_sum / (bms_real_t)aekf->buf_count;

    /* Adapt baseline R once ring buffer is warmed up */
    if (aekf->buf_count >= aekf->cfg.window_size && aekf->cfg.alpha_r > BMS_REAL(0.0)) {
        bms_real_t raw_r = c_innov - hPh;
        r_est = clamp_real(raw_r, aekf->cfg.r_min, aekf->cfg.r_max);
        ekf->R = (BMS_REAL(1.0) - aekf->cfg.alpha_r) * ekf->R + aekf->cfg.alpha_r * r_est;
        ekf->R = clamp_real(ekf->R, aekf->cfg.r_min, aekf->cfg.r_max);
        if (r_step < ekf->R) {
            r_step = ekf->R;
        }
    }

    /* 4. Kalman Gain & Posterior State Update */
    S = hPh + r_step;
    if (S < BMS_REAL(1e-12)) {
        S = BMS_REAL(1e-12);
    }
    inv_S = BMS_REAL(1.0) / S;

    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        K[i] = PHt[i] * inv_S;
        ekf->x[i] = x_pred[i] + K[i] * innov;
    }
    ekf->x[0] = clamp_real(ekf->x[0], BMS_REAL(0.0), BMS_REAL(1.0));

    /* 5. Joseph Stabilized Covariance Update */
    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        for (j = 0U; j < BMS_STATE_DIM; ++j) {
            I_KH[i][j] = ((i == j) ? BMS_REAL(1.0) : BMS_REAL(0.0)) - K[i] * H[j];
        }
    }

    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        for (j = 0U; j < BMS_STATE_DIM; ++j) {
            bms_real_t acc = BMS_REAL(0.0);
            for (k = 0U; k < BMS_STATE_DIM; ++k) {
                acc += I_KH[i][k] * P_pred[k][j];
            }
            tmp[i][j] = acc;
        }
    }

    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        for (j = 0U; j < BMS_STATE_DIM; ++j) {
            bms_real_t acc = BMS_REAL(0.0);
            for (k = 0U; k < BMS_STATE_DIM; ++k) {
                acc += tmp[i][k] * I_KH[j][k];
            }
            P_post[i][j] = acc + K[i] * r_step * K[j];
        }
    }

    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        for (j = i; j < BMS_STATE_DIM; ++j) {
            bms_real_t sym = BMS_REAL(0.5) * (P_post[i][j] + P_post[j][i]);
            if (i == j && sym < BMS_REAL(1e-12)) {
                sym = BMS_REAL(1e-12);
            }
            ekf->P[i][j] = sym;
            ekf->P[j][i] = sym;
        }
    }

    /* 6. Adaptive Q Update (Sage-Husa / Innovation-matched diagonal update for SOC) */
    if (aekf->buf_count >= aekf->cfg.window_size && aekf->cfg.alpha_q > BMS_REAL(0.0)) {
        q_soc_est = clamp_real(K[0] * K[0] * c_innov, aekf->cfg.q_soc_min, aekf->cfg.q_soc_max);
        ekf->Q[0][0] = (BMS_REAL(1.0) - aekf->cfg.alpha_q) * ekf->Q[0][0] +
                       aekf->cfg.alpha_q * q_soc_est;
        ekf->Q[0][0] = clamp_real(ekf->Q[0][0], aekf->cfg.q_soc_min, aekf->cfg.q_soc_max);
    }

    ekf->current_prev = current_a;
    ekf->initialized = 1U;

    if (out != NULL) {
        out->soc = ekf->x[0];
        out->v1 = ekf->x[1];
        out->v2 = ekf->x[2];
        out->v_pred = v_pred;
        out->innovation = innov;
        out->innov_var = S;
        out->r_eff = r_step;
        out->q_soc_eff = ekf->Q[0][0];
        out->soc_std = BMS_SQRT(ekf->P[0][0]);
    }
    return BMS_OK;
}

BMS_API bms_status_t bms_aekf_run_batch(
    bms_aekf_t *aekf,
    const bms_real_t *currents_a,
    const bms_real_t *voltages_v,
    const bms_real_t *dts_s,
    uint32_t n_steps,
    bms_real_t *soc_out,
    bms_real_t *v_pred_out,
    bms_real_t *innov_out,
    bms_real_t *r_eff_out,
    bms_real_t *q_soc_out,
    bms_real_t *soc_std_out
) {
    uint32_t i;
    bms_step_out_t step;
    bms_status_t st;

    if (aekf == NULL || currents_a == NULL || voltages_v == NULL || dts_s == NULL) {
        return BMS_ERR_NULL_PTR;
    }

    for (i = 0U; i < n_steps; ++i) {
        st = bms_aekf_step(aekf, currents_a[i], voltages_v[i], dts_s[i], &step);
        if (st != BMS_OK) {
            return st;
        }
        if (soc_out != NULL) soc_out[i] = step.soc;
        if (v_pred_out != NULL) v_pred_out[i] = step.v_pred;
        if (innov_out != NULL) innov_out[i] = step.innovation;
        if (r_eff_out != NULL) r_eff_out[i] = step.r_eff;
        if (q_soc_out != NULL) q_soc_out[i] = step.q_soc_eff;
        if (soc_std_out != NULL) soc_std_out[i] = step.soc_std;
    }
    return BMS_OK;
}
