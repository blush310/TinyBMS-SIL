"""Automated SIL regression suite verifying bit-level parity between ISO C99 and Python."""

from __future__ import annotations

import numpy as np
import pytest

from tinybms.reference.ekf_ref import AEKFConfig, ECMParams, PythonAEKF, PythonEKF
from tinybms.sil_bridge.c_bridge import load_native_core
from tinybms.sil_bridge.fault_injector import SensorFaultProfile, inject_sensor_faults


def _synthetic_cell_params() -> ECMParams:
    soc = np.linspace(0.0, 1.0, 101)
    # Realistic NMC 18650 monotonic OCV curve
    ocv = 3.05 + 1.12 * soc - 0.12 * np.exp(-18.0 * soc) + 0.04 * (soc**3)
    ocv = np.maximum.accumulate(ocv)
    return ECMParams(
        q_nom_ah=2.9,
        eta_coulomb=1.0,
        r0=0.032,
        r1=0.018,
        c1=850.0,
        r2=0.024,
        c2=9500.0,
        ocv_soc=soc,
        ocv_v=ocv,
    )


def _synthetic_dynamic_profile(n: int = 600):
    params = _synthetic_cell_params()
    rng = np.random.default_rng(7)
    dts = np.ones(n, dtype=np.float64)
    currents = np.zeros(n, dtype=np.float64)
    for k in range(n):
        phase = (k // 30) % 4
        if phase == 0:
            currents[k] = 2.5
        elif phase == 1:
            currents[k] = -0.8
        elif phase == 2:
            currents[k] = 4.2
        else:
            currents[k] = 0.0
    # Simulate true terminal voltage with 2-RC model
    from tinybms.reference.ekf_ref import simulate_ecm_open_loop

    soc_true, v_true = simulate_ecm_open_loop(params, currents, dts, init_soc=0.92)
    v_meas = v_true + rng.normal(0.0, 0.008, size=n)
    return params, currents, v_meas, dts, soc_true


def test_c99_memory_footprint_and_abi():
    native_f64 = load_native_core("f64")
    native_f32 = load_native_core("f32")
    fp64 = native_f64.memory_footprint_bytes()
    fp32 = native_f32.memory_footprint_bytes()

    assert fp64["real_bytes"] == 8
    assert fp32["real_bytes"] == 4
    # Static RAM budget suitable for small Cortex-M4F MCUs (< 2 KB in float32)
    assert fp32["ekf_struct_bytes"] < 1500
    assert fp32["aekf_struct_bytes"] < 2048


def test_ekf_c99_f64_vs_python_parity():
    params, currents, v_meas, dts, _ = _synthetic_dynamic_profile(600)
    p0 = (1e-2, 1e-4, 1e-4)
    q0 = (1e-6, 1e-6, 1e-6)
    r_meas = 4e-4
    init_soc = 0.72  # 20% initial error

    py_res = PythonEKF(params, init_soc, p0, q0, r_meas).run_batch(currents, v_meas, dts)
    c_res = load_native_core("f64").run_ekf(params, currents, v_meas, dts, init_soc, p0, q0, r_meas)

    max_soc_diff = float(np.max(np.abs(py_res["soc"] - c_res["soc"])))
    max_vp_diff = float(np.max(np.abs(py_res["v_pred"] - c_res["v_pred"])))
    assert max_soc_diff < 1e-10, f"EKF SOC parity mismatch: {max_soc_diff}"
    assert max_vp_diff < 1e-10, f"EKF V_pred parity mismatch: {max_vp_diff}"


def test_aekf_c99_f64_vs_python_parity_with_faults():
    params, currents, v_meas, dts, _ = _synthetic_dynamic_profile(600)
    i_bad, v_bad = inject_sensor_faults(
        currents,
        v_meas,
        SensorFaultProfile(
            v_burst_std_v=0.06,
            v_spike_prob=0.03,
            v_spike_amp_v=0.35,
            i_bias_a=0.08,
            seed=99,
        ),
    )
    p0 = (2e-2, 1e-4, 1e-4)
    q0 = (1e-6, 1e-6, 1e-6)
    r_meas = 4e-4
    cfg = AEKFConfig(window_size=25, alpha_r=0.10, alpha_q=0.02, outlier_gate=3.5)

    py_res = PythonAEKF(params, 0.75, p0, q0, r_meas, cfg).run_batch(i_bad, v_bad, dts)
    c_res = load_native_core("f64").run_aekf(params, i_bad, v_bad, dts, 0.75, p0, q0, r_meas, cfg)

    max_soc_diff = float(np.max(np.abs(py_res["soc"] - c_res["soc"])))
    max_r_diff = float(np.max(np.abs(py_res["r_eff"] - c_res["r_eff"])))
    assert max_soc_diff < 1e-10, f"AEKF SOC parity mismatch: {max_soc_diff}"
    assert max_r_diff < 1e-10, f"AEKF R_eff parity mismatch: {max_r_diff}"


def test_f32_mcu_precision_stays_close_to_f64():
    params, currents, v_meas, dts, soc_true = _synthetic_dynamic_profile(600)
    p0 = (2e-2, 1e-4, 1e-4)
    q0 = (1e-6, 1e-6, 1e-6)
    r_meas = 4e-4
    cfg = AEKFConfig()

    c64 = load_native_core("f64").run_aekf(params, currents, v_meas, dts, 0.72, p0, q0, r_meas, cfg)
    c32 = load_native_core("f32").run_aekf(params, currents, v_meas, dts, 0.72, p0, q0, r_meas, cfg)

    max_f32_drift = float(np.max(np.abs(c64["soc"] - c32["soc"])))
    assert max_f32_drift < 1e-4, f"float32 quantization drift too large: {max_f32_drift}"
    assert np.all(np.isfinite(c32["soc"]))
    # Verify convergence from 20% initial error
    tail_rmse = float(np.sqrt(np.mean((c32["soc"][-150:] - soc_true[-150:]) ** 2)))
    assert tail_rmse < 0.02


def test_aekf_outperforms_ekf_under_voltage_spikes_and_burst_noise():
    params, currents, v_meas, dts, soc_true = _synthetic_dynamic_profile(600)
    i_bad, v_bad = inject_sensor_faults(
        currents,
        v_meas,
        SensorFaultProfile(
            v_burst_start_frac=0.25,
            v_burst_end_frac=0.85,
            v_burst_std_v=0.09,
            v_spike_prob=0.04,
            v_spike_amp_v=0.45,
            seed=123,
        ),
    )
    p0 = (1e-2, 1e-4, 1e-4)
    q0 = (2e-6, 1e-6, 1e-6)
    r_meas = 2e-4
    cfg = AEKFConfig(window_size=25, alpha_r=0.12, alpha_q=0.01, outlier_gate=3.0)

    c_ekf = load_native_core("f64").run_ekf(params, i_bad, v_bad, dts, 0.92, p0, q0, r_meas)
    c_aekf = load_native_core("f64").run_aekf(params, i_bad, v_bad, dts, 0.92, p0, q0, r_meas, cfg)

    rmse_ekf = float(np.sqrt(np.mean((c_ekf["soc"] - soc_true) ** 2)))
    rmse_aekf = float(np.sqrt(np.mean((c_aekf["soc"] - soc_true) ** 2)))
    assert rmse_aekf < rmse_ekf * 0.75, f"Expected AEKF ({rmse_aekf:.4f}) << EKF ({rmse_ekf:.4f})"
