/**
 * @file stm32_bms_port.c
 * @brief Reference hardware abstraction adapter for deploying TinyBMS-SIL C99 core
 *        onto STM32 (Cortex-M4F / Cortex-M7) with an INA226 / ADC sensing front-end.
 *
 * Compile note on MCU target:
 *   Define BMS_USE_FLOAT32=1 to leverage Cortex-M4F single-precision FPU instructions.
 *   Static RAM footprint of g_bms_aekf is ~1.5 KB (zero heap / zero malloc).
 */

#define BMS_USE_FLOAT32 1
#include "bms_ekf.h"

/* Statically allocated estimator instance in BSS (zero dynamic allocation) */
static bms_aekf_t g_bms_aekf;
static bms_step_out_t g_last_telemetry;

/* ---- Hardware Hooks (Replace with STM32 HAL / INA226 I2C / ADC DMA reads) ---- */

static bms_real_t hal_read_cell_voltage_v(void) {
    /* Example: return ina226_get_bus_voltage_v(&hi2c1); */
    return BMS_REAL(3.70f);
}

static bms_real_t hal_read_cell_current_a(void) {
    /* Sign convention: Discharge > 0, Charge < 0 */
    /* Example: return ina226_get_shunt_current_a(&hi2c1); */
    return BMS_REAL(0.0f);
}

/* ---- Application Lifecycle Entry Points ---- */

bms_status_t stm32_bms_app_init(const bms_ecm_params_t *calibrated_params, bms_real_t init_soc) {
    const bms_real_t p0[BMS_STATE_DIM] = { BMS_REAL(1e-2f), BMS_REAL(1e-4f), BMS_REAL(1e-4f) };
    const bms_real_t q0[BMS_STATE_DIM] = { BMS_REAL(1e-6f), BMS_REAL(1e-6f), BMS_REAL(1e-6f) };
    const bms_aekf_config_t cfg = {
        .window_size  = 30U,
        .alpha_r      = BMS_REAL(0.08f),
        .alpha_q      = BMS_REAL(0.02f),
        .r_min        = BMS_REAL(1e-5f),
        .r_max        = BMS_REAL(5e-1f),
        .q_soc_min    = BMS_REAL(1e-8f),
        .q_soc_max    = BMS_REAL(1e-3f),
        .outlier_gate = BMS_REAL(3.5f)
    };
    return bms_aekf_init(&g_bms_aekf, calibrated_params, init_soc, p0, q0, BMS_REAL(4e-4f), &cfg);
}

/**
 * @brief Invoke from a periodic timer callback (e.g., TIM2 at 1 Hz or 10 Hz).
 * @param dt_s Exact elapsed period since last call in seconds (e.g., 0.1f for 10 Hz).
 */
bms_status_t stm32_bms_timer_tick(bms_real_t dt_s) {
    bms_real_t v_meas = hal_read_cell_voltage_v();
    bms_real_t i_meas = hal_read_cell_current_a();
    return bms_aekf_step(&g_bms_aekf, i_meas, v_meas, dt_s, &g_last_telemetry);
}

bms_real_t stm32_bms_get_soc_percent(void) {
    return g_last_telemetry.soc * BMS_REAL(100.0f);
}
