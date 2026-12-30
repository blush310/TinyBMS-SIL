/**
 * @file bms_ekf.c
 * @brief Zero-malloc ISO C99 Extended Kalman Filter (Joseph stabilized form) for 2-RC BMS.
 */

#include "bms_ekf.h"
#include "bms_ecm.h"
#include <math.h>
#include <string.h>

static bms_real_t clamp_soc(bms_real_t s) {
    if (s < BMS_REAL(0.0)) return BMS_REAL(0.0);
    if (s > BMS_REAL(1.0)) return BMS_REAL(1.0);
    return s;
}

BMS_API bms_status_t bms_ekf_init(
    bms_ekf_t *ekf,
    const bms_ecm_params_t *params,
    bms_real_t init_soc,
    const bms_real_t p0_diag[BMS_STATE_DIM],
    const bms_real_t q_diag[BMS_STATE_DIM],
    bms_real_t r_meas
) {
    bms_status_t st;
    uint32_t i, j;

    if (ekf == NULL || params == NULL || p0_diag == NULL || q_diag == NULL) {
        return BMS_ERR_NULL_PTR;
    }
    st = bms_ecm_validate(params);
    if (st != BMS_OK) {
        return st;
    }
    if (r_meas <= BMS_REAL(0.0)) {
        return BMS_ERR_INVALID_PARAM;
    }

    memset(ekf, 0, sizeof(bms_ekf_t));
    ekf->params = *params;
    ekf->x[0] = clamp_soc(init_soc);
    ekf->x[1] = BMS_REAL(0.0);
    ekf->x[2] = BMS_REAL(0.0);

    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        if (p0_diag[i] < BMS_REAL(0.0) || q_diag[i] < BMS_REAL(0.0)) {
            return BMS_ERR_INVALID_PARAM;
        }
        for (j = 0U; j < BMS_STATE_DIM; ++j) {
            ekf->P[i][j] = (i == j) ? p0_diag[i] : BMS_REAL(0.0);
            ekf->Q[i][j] = (i == j) ? q_diag[i] : BMS_REAL(0.0);
        }
    }

    ekf->R = r_meas;
    ekf->current_prev = BMS_REAL(0.0);
    ekf->initialized = 0U;
    return BMS_OK;
}

BMS_API bms_status_t bms_ekf_step(
    bms_ekf_t *ekf,
    bms_real_t current_a,
    bms_real_t voltage_v,
    bms_real_t dt_s,
    bms_step_out_t *out
) {
    bms_real_t x_pred[BMS_STATE_DIM];
    bms_real_t a_diag[BMS_STATE_DIM];
    bms_real_t P_pred[BMS_STATE_DIM][BMS_STATE_DIM];
    bms_real_t H[BMS_STATE_DIM];
    bms_real_t PHt[BMS_STATE_DIM];
    bms_real_t K[BMS_STATE_DIM];
    bms_real_t I_KH[BMS_STATE_DIM][BMS_STATE_DIM];
    bms_real_t tmp[BMS_STATE_DIM][BMS_STATE_DIM];
    bms_real_t P_post[BMS_STATE_DIM][BMS_STATE_DIM];
    bms_real_t ocv_pred, docv, v_pred, innov, S, inv_S, cur_for_prop;
    uint32_t i, j, k;

    if (ekf == NULL) {
        return BMS_ERR_NULL_PTR;
    }

    cur_for_prop = ekf->initialized ? ekf->current_prev : current_a;

    /* 1. Time Update (Prediction) */
    bms_ecm_propagate(&ekf->params, ekf->x, cur_for_prop, dt_s, x_pred, a_diag);

    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        for (j = 0U; j < BMS_STATE_DIM; ++j) {
            P_pred[i][j] = a_diag[i] * ekf->P[i][j] * a_diag[j] + ekf->Q[i][j];
        }
    }

    /* 2. Measurement Update (Correction) */
    bms_ecm_ocv_lookup(&ekf->params, x_pred[0], &ocv_pred, &docv);
    v_pred = ocv_pred - x_pred[1] - x_pred[2] - ekf->params.r0 * current_a;
    innov = voltage_v - v_pred;

    H[0] = docv;
    H[1] = BMS_REAL(-1.0);
    H[2] = BMS_REAL(-1.0);

    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        PHt[i] = P_pred[i][0] * H[0] + P_pred[i][1] * H[1] + P_pred[i][2] * H[2];
    }

    S = H[0] * PHt[0] + H[1] * PHt[1] + H[2] * PHt[2] + ekf->R;
    if (S < BMS_REAL(1e-12)) {
        S = BMS_REAL(1e-12);
    }
    inv_S = BMS_REAL(1.0) / S;

    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        K[i] = PHt[i] * inv_S;
        ekf->x[i] = x_pred[i] + K[i] * innov;
    }
    ekf->x[0] = clamp_soc(ekf->x[0]);

    /* 3. Joseph Stabilized Covariance Update: P = (I - KH) P_pred (I - KH)^T + K R K^T */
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
            P_post[i][j] = acc + K[i] * ekf->R * K[j];
        }
    }

    /* Enforce symmetry and non-negative diagonal */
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

    ekf->current_prev = current_a;
    ekf->initialized = 1U;

    if (out != NULL) {
        out->soc = ekf->x[0];
        out->v1 = ekf->x[1];
        out->v2 = ekf->x[2];
        out->v_pred = v_pred;
        out->innovation = innov;
        out->innov_var = S;
        out->r_eff = ekf->R;
        out->q_soc_eff = ekf->Q[0][0];
        out->soc_std = BMS_SQRT(ekf->P[0][0]);
    }
    return BMS_OK;
}

BMS_API bms_status_t bms_ekf_run_batch(
    bms_ekf_t *ekf,
    const bms_real_t *currents_a,
    const bms_real_t *voltages_v,
    const bms_real_t *dts_s,
    uint32_t n_steps,
    bms_real_t *soc_out,
    bms_real_t *v_pred_out,
    bms_real_t *innov_out,
    bms_real_t *soc_std_out
) {
    uint32_t i;
    bms_step_out_t step;
    bms_status_t st;

    if (ekf == NULL || currents_a == NULL || voltages_v == NULL || dts_s == NULL) {
        return BMS_ERR_NULL_PTR;
    }

    for (i = 0U; i < n_steps; ++i) {
        st = bms_ekf_step(ekf, currents_a[i], voltages_v[i], dts_s[i], &step);
        if (st != BMS_OK) {
            return st;
        }
        if (soc_out != NULL) soc_out[i] = step.soc;
        if (v_pred_out != NULL) v_pred_out[i] = step.v_pred;
        if (innov_out != NULL) innov_out[i] = step.innovation;
        if (soc_std_out != NULL) soc_std_out[i] = step.soc_std;
    }
    return BMS_OK;
}

BMS_API uint32_t bms_sizeof_ekf(void) {
    return (uint32_t)sizeof(bms_ekf_t);
}

BMS_API uint32_t bms_sizeof_aekf(void) {
    return (uint32_t)sizeof(bms_aekf_t);
}

BMS_API uint32_t bms_sizeof_real(void) {
    return (uint32_t)sizeof(bms_real_t);
}
