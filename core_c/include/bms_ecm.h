/**
 * @file bms_ecm.h
 * @brief Second-order RC (2-RC) Equivalent Circuit Model & OCV-SOC lookup table.
 */

#ifndef TINYBMS_ECM_H
#define TINYBMS_ECM_H

#include "bms_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Validate ECM parameters and OCV-SOC LUT monotonicity.
 */
BMS_API bms_status_t bms_ecm_validate(const bms_ecm_params_t *params);

/**
 * @brief Evaluate OCV(soc) and analytical derivative dOCV/dSOC via piecewise-linear LUT.
 *
 * @param params  ECM parameter struct containing LUT.
 * @param soc     State of charge (clamped internally to [0, 1]).
 * @param ocv_out Output OCV [V] (may be NULL).
 * @param docv_out Output dOCV/dSOC [V / unit SOC] (may be NULL).
 */
BMS_API void bms_ecm_ocv_lookup(
    const bms_ecm_params_t *params,
    bms_real_t soc,
    bms_real_t *ocv_out,
    bms_real_t *docv_out
);

/**
 * @brief Propagate 2-RC state one discrete step forward.
 * Sign convention: I > 0 means discharge, I < 0 means charge.
 *
 * @param params     ECM parameters.
 * @param x_in       State at step k-1: [SOC, V1, V2].
 * @param current_a  Current at step k-1 [A] (discharge positive).
 * @param dt_s       Sampling period [s].
 * @param x_out      Predicted state at step k: [SOC, V1, V2].
 * @param a_diag_out Diagonal of state transition Jacobian A_k: [1, alpha1, alpha2] (may be NULL).
 */
BMS_API void bms_ecm_propagate(
    const bms_ecm_params_t *params,
    const bms_real_t x_in[BMS_STATE_DIM],
    bms_real_t current_a,
    bms_real_t dt_s,
    bms_real_t x_out[BMS_STATE_DIM],
    bms_real_t a_diag_out[BMS_STATE_DIM]
);

/**
 * @brief Compute predicted terminal voltage V_t = OCV(SOC) - V1 - V2 - R0 * I.
 */
BMS_API bms_real_t bms_ecm_terminal_voltage(
    const bms_ecm_params_t *params,
    const bms_real_t x[BMS_STATE_DIM],
    bms_real_t current_a
);

#ifdef __cplusplus
}
#endif

#endif /* TINYBMS_ECM_H */
