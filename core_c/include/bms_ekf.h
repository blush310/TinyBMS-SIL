/**
 * @file bms_ekf.h
 * @brief Static-memory Extended Kalman Filter (EKF) and Innovation-based Adaptive EKF (AEKF)
 *        for lithium-ion battery SOC estimation.
 */

#ifndef TINYBMS_EKF_H
#define TINYBMS_EKF_H

#include "bms_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Standard EKF state & covariance structure (all static memory) */
typedef struct {
    bms_ecm_params_t params;
    bms_real_t x[BMS_STATE_DIM];                    /* [SOC, V1, V2] */
    bms_real_t P[BMS_STATE_DIM][BMS_STATE_DIM];     /* Error covariance */
    bms_real_t Q[BMS_STATE_DIM][BMS_STATE_DIM];     /* Process noise covariance */
    bms_real_t R;                                   /* Measurement noise variance [V^2] */
    bms_real_t current_prev;                        /* Previous step current [A] */
    uint8_t    initialized;
} bms_ekf_t;

/* Adaptive EKF configuration parameters */
typedef struct {
    uint32_t   window_size;     /* Innovation sliding window M (4..BMS_MAX_AEKF_WIN) */
    bms_real_t alpha_r;         /* Exponential smoothing factor for R in (0, 1] */
    bms_real_t alpha_q;         /* Exponential smoothing factor for Q in (0, 1] */
    bms_real_t r_min;           /* Lower bound of measurement noise variance R [V^2] */
    bms_real_t r_max;           /* Upper bound of measurement noise variance R [V^2] */
    bms_real_t q_soc_min;       /* Lower bound of Q[0][0] */
    bms_real_t q_soc_max;       /* Upper bound of Q[0][0] */
    bms_real_t outlier_gate;    /* Normalized innovation |e|/sqrt(S) threshold (0 = disabled) */
} bms_aekf_config_t;

/* Adaptive EKF state structure (extends EKF with static ring buffer) */
typedef struct {
    bms_ekf_t         base;
    bms_aekf_config_t cfg;
    bms_real_t        innov_sq_buf[BMS_MAX_AEKF_WIN];
    uint32_t          buf_head;
    uint32_t          buf_count;
    bms_real_t        innov_sq_sum;
} bms_aekf_t;

/* ---------- Standard EKF API ---------- */

BMS_API bms_status_t bms_ekf_init(
    bms_ekf_t *ekf,
    const bms_ecm_params_t *params,
    bms_real_t init_soc,
    const bms_real_t p0_diag[BMS_STATE_DIM],
    const bms_real_t q_diag[BMS_STATE_DIM],
    bms_real_t r_meas
);

BMS_API bms_status_t bms_ekf_step(
    bms_ekf_t *ekf,
    bms_real_t current_a,
    bms_real_t voltage_v,
    bms_real_t dt_s,
    bms_step_out_t *out
);

/* ---------- Innovation-Based Adaptive EKF API ---------- */

BMS_API bms_status_t bms_aekf_init(
    bms_aekf_t *aekf,
    const bms_ecm_params_t *params,
    bms_real_t init_soc,
    const bms_real_t p0_diag[BMS_STATE_DIM],
    const bms_real_t q_diag[BMS_STATE_DIM],
    bms_real_t r_meas,
    const bms_aekf_config_t *cfg
);

BMS_API bms_status_t bms_aekf_step(
    bms_aekf_t *aekf,
    bms_real_t current_a,
    bms_real_t voltage_v,
    bms_real_t dt_s,
    bms_step_out_t *out
);

/* ---------- Batch SIL Helpers & Memory Footprint Introspection ---------- */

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
);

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
);

BMS_API uint32_t bms_sizeof_ekf(void);
BMS_API uint32_t bms_sizeof_aekf(void);
BMS_API uint32_t bms_sizeof_real(void);

#ifdef __cplusplus
}
#endif

#endif /* TINYBMS_EKF_H */
