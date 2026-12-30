/**
 * @file bms_types.h
 * @brief Core scalar types, export macros, and static-memory limits for TinyBMS-SIL.
 *
 * Design principles:
 *  - Pure ISO C99, zero dynamic memory allocation (no malloc/calloc/free).
 *  - Compile-time switch between float64 (SIL golden reference) and float32 (MCU FPU).
 */

#ifndef TINYBMS_TYPES_H
#define TINYBMS_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Cross-platform shared library export macro */
#if defined(_WIN32) || defined(__CYGWIN__)
    #ifdef BMS_BUILD_DLL
        #define BMS_API __declspec(dllexport)
    #else
        #define BMS_API
    #endif
#else
    #define BMS_API __attribute__((visibility("default")))
#endif

/* Compile-time numeric precision switch */
#ifdef BMS_USE_FLOAT32
    typedef float bms_real_t;
    #define BMS_REAL(x) ((float)(x))
    #define BMS_EXP(x)  expf(x)
    #define BMS_SQRT(x) sqrtf(x)
    #define BMS_FABS(x) fabsf(x)
#else
    typedef double bms_real_t;
    #define BMS_REAL(x) ((double)(x))
    #define BMS_EXP(x)  exp(x)
    #define BMS_SQRT(x) sqrt(x)
    #define BMS_FABS(x) fabs(x)
#endif

/* Fixed static capacity constants (zero malloc guarantee) */
#define BMS_STATE_DIM       3U      /* [SOC, V1, V2] */
#define BMS_MAX_OCV_POINTS  101U    /* Up to 1% SOC resolution LUT */
#define BMS_MAX_AEKF_WIN    64U     /* Maximum innovation ring buffer size */

/* Status return codes */
typedef enum {
    BMS_OK = 0,
    BMS_ERR_NULL_PTR = -1,
    BMS_ERR_INVALID_PARAM = -2,
    BMS_ERR_LUT_SIZE = -3
} bms_status_t;

/* 2-RC Equivalent Circuit Model parameters */
typedef struct {
    bms_real_t q_nom_ah;        /* Nominal / effective cell capacity [Ah] */
    bms_real_t eta_coulomb;     /* Coulombic efficiency (typically ~1.0) */
    bms_real_t r0;              /* Ohmic internal resistance [Ohm] */
    bms_real_t r1;              /* Fast polarization resistance [Ohm] */
    bms_real_t c1;              /* Fast polarization capacitance [F] */
    bms_real_t r2;              /* Slow polarization resistance [Ohm] */
    bms_real_t c2;              /* Slow polarization capacitance [F] */
    uint32_t   ocv_len;         /* Number of LUT points (2..BMS_MAX_OCV_POINTS) */
    bms_real_t ocv_soc[BMS_MAX_OCV_POINTS]; /* Ascending SOC breakpoints in [0, 1] */
    bms_real_t ocv_v[BMS_MAX_OCV_POINTS];   /* Open-circuit voltage [V] */
} bms_ecm_params_t;

/* Diagnostic telemetry produced at every filter step */
typedef struct {
    bms_real_t soc;             /* Posterior SOC estimate in [0, 1] */
    bms_real_t v1;              /* Posterior fast RC polarization voltage [V] */
    bms_real_t v2;              /* Posterior slow RC polarization voltage [V] */
    bms_real_t v_pred;          /* Prior predicted terminal voltage [V] */
    bms_real_t innovation;      /* Voltage residual e_k = V_meas - V_pred [V] */
    bms_real_t innov_var;       /* Innovation variance S_k [V^2] */
    bms_real_t r_eff;           /* Effective measurement noise variance R_k [V^2] */
    bms_real_t q_soc_eff;       /* Effective SOC process noise variance Q_00 */
    bms_real_t soc_std;         /* Posterior SOC 1-sigma uncertainty sqrt(P_00) */
} bms_step_out_t;

#ifdef __cplusplus
}
#endif

#endif /* TINYBMS_TYPES_H */
