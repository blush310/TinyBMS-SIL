/**
 * @file bms_ecm.c
 * @brief Second-order RC (2-RC) Equivalent Circuit Model implementation in ISO C99.
 */

#include "bms_ecm.h"
#include <math.h>

static bms_real_t clamp_real(bms_real_t v, bms_real_t lo, bms_real_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

BMS_API bms_status_t bms_ecm_validate(const bms_ecm_params_t *params) {
    uint32_t i;
    if (params == NULL) {
        return BMS_ERR_NULL_PTR;
    }
    if (params->q_nom_ah <= BMS_REAL(0.0) ||
        params->eta_coulomb <= BMS_REAL(0.0) ||
        params->r0 < BMS_REAL(0.0) ||
        params->r1 <= BMS_REAL(0.0) ||
        params->c1 <= BMS_REAL(0.0) ||
        params->r2 <= BMS_REAL(0.0) ||
        params->c2 <= BMS_REAL(0.0)) {
        return BMS_ERR_INVALID_PARAM;
    }
    if (params->ocv_len < 2U || params->ocv_len > BMS_MAX_OCV_POINTS) {
        return BMS_ERR_LUT_SIZE;
    }
    for (i = 1U; i < params->ocv_len; ++i) {
        if (params->ocv_soc[i] <= params->ocv_soc[i - 1U]) {
            return BMS_ERR_INVALID_PARAM;
        }
    }
    return BMS_OK;
}

BMS_API void bms_ecm_ocv_lookup(
    const bms_ecm_params_t *params,
    bms_real_t soc,
    bms_real_t *ocv_out,
    bms_real_t *docv_out
) {
    uint32_t lo = 0U;
    uint32_t hi = params->ocv_len - 1U;
    uint32_t mid;
    bms_real_t s = clamp_real(soc, params->ocv_soc[0], params->ocv_soc[hi]);
    bms_real_t ds, dv, slope, ocv;

    if (s <= params->ocv_soc[0]) {
        ds = params->ocv_soc[1] - params->ocv_soc[0];
        dv = params->ocv_v[1] - params->ocv_v[0];
        slope = dv / ds;
        ocv = params->ocv_v[0];
    } else if (s >= params->ocv_soc[hi]) {
        ds = params->ocv_soc[hi] - params->ocv_soc[hi - 1U];
        dv = params->ocv_v[hi] - params->ocv_v[hi - 1U];
        slope = dv / ds;
        ocv = params->ocv_v[hi];
    } else {
        while ((hi - lo) > 1U) {
            mid = lo + ((hi - lo) >> 1U);
            if (params->ocv_soc[mid] <= s) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        ds = params->ocv_soc[hi] - params->ocv_soc[lo];
        dv = params->ocv_v[hi] - params->ocv_v[lo];
        slope = dv / ds;
        ocv = params->ocv_v[lo] + slope * (s - params->ocv_soc[lo]);
    }

    if (ocv_out != NULL) {
        *ocv_out = ocv;
    }
    if (docv_out != NULL) {
        *docv_out = slope;
    }
}

BMS_API void bms_ecm_propagate(
    const bms_ecm_params_t *params,
    const bms_real_t x_in[BMS_STATE_DIM],
    bms_real_t current_a,
    bms_real_t dt_s,
    bms_real_t x_out[BMS_STATE_DIM],
    bms_real_t a_diag_out[BMS_STATE_DIM]
) {
    bms_real_t dt = (dt_s > BMS_REAL(0.0)) ? dt_s : BMS_REAL(0.0);
    bms_real_t tau1 = params->r1 * params->c1;
    bms_real_t tau2 = params->r2 * params->c2;
    bms_real_t a1 = BMS_EXP(-dt / tau1);
    bms_real_t a2 = BMS_EXP(-dt / tau2);
    bms_real_t q_coulombs = BMS_REAL(3600.0) * params->q_nom_ah;
    bms_real_t eta = (current_a < BMS_REAL(0.0)) ? params->eta_coulomb : BMS_REAL(1.0);

    bms_real_t soc_next = x_in[0] - (eta * dt / q_coulombs) * current_a;
    bms_real_t v1_next = a1 * x_in[1] + params->r1 * (BMS_REAL(1.0) - a1) * current_a;
    bms_real_t v2_next = a2 * x_in[2] + params->r2 * (BMS_REAL(1.0) - a2) * current_a;

    x_out[0] = clamp_real(soc_next, BMS_REAL(0.0), BMS_REAL(1.0));
    x_out[1] = v1_next;
    x_out[2] = v2_next;

    if (a_diag_out != NULL) {
        a_diag_out[0] = BMS_REAL(1.0);
        a_diag_out[1] = a1;
        a_diag_out[2] = a2;
    }
}

BMS_API bms_real_t bms_ecm_terminal_voltage(
    const bms_ecm_params_t *params,
    const bms_real_t x[BMS_STATE_DIM],
    bms_real_t current_a
) {
    bms_real_t ocv = BMS_REAL(0.0);
    bms_ecm_ocv_lookup(params, x[0], &ocv, NULL);
    return ocv - x[1] - x[2] - params->r0 * current_a;
}
