"""Joint nonlinear least-squares identification of 2-RC ECM and monotonic OCV-SOC LUT.

Identifies:
  - R0 (ohmic resistance)
  - R1, tau1 = R1*C1 (fast polarization branch)
  - R2, tau2 = R2*C2 (slow polarization branch)
  - Strictly monotonic piecewise-linear OCV(SOC) LUT (101 points, 1% SOC grid)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from tinybms.datasets.loaders import DriveCycleData
from tinybms.reference.ekf_ref import ECMParams, simulate_ecm_open_loop


@dataclass
class IdentificationResult:
    """Identified 2-RC parameters and open-loop voltage fit metrics."""

    params: ECMParams
    v_rmse_mv: float
    v_mae_mv: float
    v_max_err_mv: float
    v_sim: np.ndarray


def _build_monotonic_ocv_lut(
    knot_socs: np.ndarray, v0: float, dv_increments: np.ndarray, lut_size: int = 101
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a guaranteed-monotonic 101-point OCV-SOC LUT from positive increments."""
    knot_v = np.concatenate([[v0], v0 + np.cumsum(dv_increments)])
    pchip = PchipInterpolator(knot_socs, knot_v)
    soc_grid = np.linspace(0.0, 1.0, lut_size)
    ocv_grid = pchip(soc_grid)
    # Enforce strict numerical monotonicity (dOCV/dSOC >= 0.05 V/unit)
    for i in range(1, lut_size):
        min_v = ocv_grid[i - 1] + 5e-4
        if ocv_grid[i] < min_v:
            ocv_grid[i] = min_v
    return soc_grid, ocv_grid


def _simulate_rc_voltage_drop(
    currents_a: np.ndarray,
    dts_s: np.ndarray,
    r0: float,
    r1: float,
    tau1: float,
    r2: float,
    tau2: float,
) -> np.ndarray:
    """Fast vectorized/loop simulation of total impedance voltage drop R0*I + V1 + V2."""
    n = len(currents_a)
    v_drop = np.empty(n, dtype=np.float64)
    v1 = 0.0
    v2 = 0.0
    a1_arr = np.exp(-np.maximum(dts_s, 0.0) / tau1)
    a2_arr = np.exp(-np.maximum(dts_s, 0.0) / tau2)
    for k in range(n):
        cur_prev = currents_a[k - 1] if k > 0 else currents_a[0]
        a1 = a1_arr[k]
        a2 = a2_arr[k]
        v1 = a1 * v1 + r1 * (1.0 - a1) * cur_prev
        v2 = a2 * v2 + r2 * (1.0 - a2) * cur_prev
        v_drop[k] = r0 * currents_a[k] + v1 + v2
    return v_drop


def identify_2rc_ecm(
    cycle: DriveCycleData,
    stride: int = 2,
    n_knots: int = 15,
) -> IdentificationResult:
    """Jointly identify 2-RC parameters + monotonic OCV-SOC LUT from a drive cycle.

    Uses scipy Trust-Region Reflective nonlinear least squares with physically
    bounded RC time constants (fast tau1 in [2, 60]s, slow tau2 in [60, 1800]s).
    """
    # Non-uniform knots denser at low SOC (< 20%) where OCV bends steeply
    knot_socs = np.unique(
        np.concatenate(
            [
                np.array([0.0, 0.03, 0.06, 0.10, 0.15]),
                np.linspace(0.20, 0.90, max(n_knots - 7, 5)),
                np.array([0.95, 1.0]),
            ]
        )
    )
    n_inc = len(knot_socs) - 1

    # Initial rough OCV estimate by binning measured V + 0.04*I over SOC
    v_rough = cycle.voltage_v + 0.04 * cycle.current_a
    order = np.argsort(cycle.soc_ref)
    soc_sorted = cycle.soc_ref[order]
    v_sorted = v_rough[order]
    knot_v_init = np.interp(knot_socs, soc_sorted, v_sorted)
    # Extrapolate slightly below min observed SOC (typically ~6.8%) down to 0%
    if soc_sorted[0] > 0.01:
        slope_low = max((knot_v_init[3] - knot_v_init[2]) / (knot_socs[3] - knot_socs[2]), 1.5)
        for idx in range(len(knot_socs)):
            if knot_socs[idx] < soc_sorted[0]:
                knot_v_init[idx] = v_sorted[0] - slope_low * (soc_sorted[0] - knot_socs[idx])
    knot_v_init = np.maximum.accumulate(knot_v_init + np.linspace(0.0, 0.01, len(knot_socs)))
    dv_init = np.maximum(np.diff(knot_v_init), 0.015)

    # Parameter vector: [r0, r1, tau1, r2, tau2, v0, dv_1..dv_K]
    x0 = np.concatenate([[0.035, 0.020, 15.0, 0.025, 200.0, float(knot_v_init[0])], dv_init])
    lb = np.concatenate([[0.005, 0.001, 2.0, 0.001, 50.0, 2.50], np.full(n_inc, 0.005)])
    ub = np.concatenate([[0.250, 0.200, 60.0, 0.300, 2000.0, 3.60], np.full(n_inc, 0.600)])
    x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

    currents = cycle.current_a
    dts = cycle.dt_s
    voltages = cycle.voltage_v
    socs = cycle.soc_ref
    eval_idx = np.arange(0, len(currents), max(1, stride))

    def residuals(theta: np.ndarray) -> np.ndarray:
        r0, r1, tau1, r2, tau2, v0 = theta[:6]
        dvs = theta[6:]
        soc_grid, ocv_grid = _build_monotonic_ocv_lut(knot_socs, v0, dvs, lut_size=101)
        ocv_pred = np.interp(socs[eval_idx], soc_grid, ocv_grid)
        v_drop = _simulate_rc_voltage_drop(currents, dts, r0, r1, tau1, r2, tau2)[eval_idx]
        v_pred = ocv_pred - v_drop
        # Small curvature regularization on OCV increments to prevent overfitting noise
        reg = 0.015 * np.diff(dvs)
        return np.concatenate([(v_pred - voltages[eval_idx]), reg])

    res = least_squares(residuals, x0, bounds=(lb, ub), max_nfev=120, verbose=0)
    r0, r1, tau1, r2, tau2, v0 = res.x[:6]
    dvs = res.x[6:]
    soc_grid, ocv_grid = _build_monotonic_ocv_lut(knot_socs, v0, dvs, lut_size=101)

    params = ECMParams(
        q_nom_ah=float(cycle.q_nom_ah),
        eta_coulomb=1.0,
        r0=float(r0),
        r1=float(r1),
        c1=float(tau1 / r1),
        r2=float(r2),
        c2=float(tau2 / r2),
        ocv_soc=soc_grid,
        ocv_v=ocv_grid,
    )

    _, v_sim = simulate_ecm_open_loop(params, currents, dts, init_soc=float(socs[0]))
    err_mv = (v_sim - voltages) * 1000.0
    return IdentificationResult(
        params=params,
        v_rmse_mv=float(np.sqrt(np.mean(err_mv**2))),
        v_mae_mv=float(np.mean(np.abs(err_mv))),
        v_max_err_mv=float(np.max(np.abs(err_mv))),
        v_sim=v_sim,
    )


def save_ecm_json(params: ECMParams, path: Path) -> None:
    """Serialize identified ECMParams to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "q_nom_ah": params.q_nom_ah,
        "eta_coulomb": params.eta_coulomb,
        "r0": params.r0,
        "r1": params.r1,
        "c1": params.c1,
        "tau1_s": params.r1 * params.c1,
        "r2": params.r2,
        "c2": params.c2,
        "tau2_s": params.r2 * params.c2,
        "ocv_soc": [round(float(x), 6) for x in params.ocv_soc],
        "ocv_v": [round(float(x), 6) for x in params.ocv_v],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_ecm_json(path: Path) -> ECMParams:
    """Load ECMParams from JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ECMParams(
        q_nom_ah=float(payload["q_nom_ah"]),
        eta_coulomb=float(payload["eta_coulomb"]),
        r0=float(payload["r0"]),
        r1=float(payload["r1"]),
        c1=float(payload["c1"]),
        r2=float(payload["r2"]),
        c2=float(payload["c2"]),
        ocv_soc=np.asarray(payload["ocv_soc"], dtype=np.float64),
        ocv_v=np.asarray(payload["ocv_v"], dtype=np.float64),
    )
