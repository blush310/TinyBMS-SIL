"""Golden-reference Python 2-RC ECM, Coulomb Counting, EKF, and AEKF implementations.

Numerically aligned step-for-step with the ISO C99 core (`core_c/src/bms_*.c`)
so pytest SIL regression tests can assert < 1e-6 (typically < 1e-12) parity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class ECMParams:
    """Second-order RC Equivalent Circuit Model parameters.

    Sign convention: discharge current > 0, charge current < 0.
    """

    q_nom_ah: float
    eta_coulomb: float
    r0: float
    r1: float
    c1: float
    r2: float
    c2: float
    ocv_soc: np.ndarray  # ascending breakpoints in [0, 1]
    ocv_v: np.ndarray    # open-circuit voltages [V]

    def __post_init__(self) -> None:
        self.ocv_soc = np.asarray(self.ocv_soc, dtype=np.float64)
        self.ocv_v = np.asarray(self.ocv_v, dtype=np.float64)


@dataclass
class AEKFConfig:
    """Configuration for Innovation-based Adaptive EKF (matches bms_aekf_config_t)."""

    window_size: int = 30
    alpha_r: float = 0.08
    alpha_q: float = 0.02
    r_min: float = 1e-5
    r_max: float = 0.5
    q_soc_min: float = 1e-8
    q_soc_max: float = 1e-3
    outlier_gate: float = 3.5


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def ocv_lookup(params: ECMParams, soc: float) -> Tuple[float, float]:
    """Piecewise-linear OCV(SOC) lookup and analytical derivative dOCV/dSOC."""
    s_grid = params.ocv_soc
    v_grid = params.ocv_v
    n = len(s_grid)
    s = _clamp(float(soc), float(s_grid[0]), float(s_grid[-1]))

    if s <= s_grid[0]:
        slope = (v_grid[1] - v_grid[0]) / (s_grid[1] - s_grid[0])
        return float(v_grid[0]), float(slope)
    if s >= s_grid[-1]:
        slope = (v_grid[-1] - v_grid[-2]) / (s_grid[-1] - s_grid[-2])
        return float(v_grid[-1]), float(slope)

    lo = 0
    hi = n - 1
    while (hi - lo) > 1:
        mid = (lo + hi) // 2
        if s_grid[mid] <= s:
            lo = mid
        else:
            hi = mid

    slope = (v_grid[hi] - v_grid[lo]) / (s_grid[hi] - s_grid[lo])
    ocv = v_grid[lo] + slope * (s - s_grid[lo])
    return float(ocv), float(slope)


def ecm_propagate(
    params: ECMParams, x_in: np.ndarray, current_a: float, dt_s: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Propagate [SOC, V1, V2] one discrete step forward."""
    dt = max(float(dt_s), 0.0)
    a1 = float(np.exp(-dt / (params.r1 * params.c1)))
    a2 = float(np.exp(-dt / (params.r2 * params.c2)))
    q_coulombs = 3600.0 * params.q_nom_ah
    eta = params.eta_coulomb if current_a < 0.0 else 1.0

    soc_next = _clamp(float(x_in[0]) - (eta * dt / q_coulombs) * current_a, 0.0, 1.0)
    v1_next = a1 * float(x_in[1]) + params.r1 * (1.0 - a1) * current_a
    v2_next = a2 * float(x_in[2]) + params.r2 * (1.0 - a2) * current_a

    return np.array([soc_next, v1_next, v2_next], dtype=np.float64), np.array(
        [1.0, a1, a2], dtype=np.float64
    )


def simulate_ecm_open_loop(
    params: ECMParams,
    currents_a: np.ndarray,
    dts_s: np.ndarray,
    init_soc: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate open-loop 2-RC terminal voltage and SOC trajectory."""
    n = len(currents_a)
    soc_arr = np.empty(n, dtype=np.float64)
    v_arr = np.empty(n, dtype=np.float64)
    x = np.array([_clamp(init_soc, 0.0, 1.0), 0.0, 0.0], dtype=np.float64)

    for k in range(n):
        cur_prop = float(currents_a[k - 1]) if k > 0 else float(currents_a[0])
        x, _ = ecm_propagate(params, x, cur_prop, float(dts_s[k]))
        ocv, _ = ocv_lookup(params, x[0])
        soc_arr[k] = x[0]
        v_arr[k] = ocv - x[1] - x[2] - params.r0 * float(currents_a[k])
    return soc_arr, v_arr


def coulomb_counting(
    currents_a: np.ndarray,
    dts_s: np.ndarray,
    q_nom_ah: float,
    init_soc: float,
    eta_coulomb: float = 1.0,
) -> np.ndarray:
    """Open-loop Coulomb counting baseline (sign convention: discharge > 0)."""
    n = len(currents_a)
    soc = np.empty(n, dtype=np.float64)
    s = _clamp(float(init_soc), 0.0, 1.0)
    q_coulombs = 3600.0 * q_nom_ah
    for k in range(n):
        cur_prop = float(currents_a[k - 1]) if k > 0 else float(currents_a[0])
        dt = max(float(dts_s[k]), 0.0)
        eta = eta_coulomb if cur_prop < 0.0 else 1.0
        s = _clamp(s - (eta * dt / q_coulombs) * cur_prop, 0.0, 1.0)
        soc[k] = s
    return soc


class PythonEKF:
    """Golden-reference standard EKF (Joseph stabilized form)."""

    def __init__(
        self,
        params: ECMParams,
        init_soc: float,
        p0_diag: Tuple[float, float, float],
        q_diag: Tuple[float, float, float],
        r_meas: float,
    ) -> None:
        self.params = params
        self.x = np.array([_clamp(init_soc, 0.0, 1.0), 0.0, 0.0], dtype=np.float64)
        self.P = np.diag(np.asarray(p0_diag, dtype=np.float64))
        self.Q = np.diag(np.asarray(q_diag, dtype=np.float64))
        self.R = float(r_meas)
        self.current_prev = 0.0
        self.initialized = False

    def step(self, current_a: float, voltage_v: float, dt_s: float) -> Dict[str, float]:
        cur_prop = self.current_prev if self.initialized else float(current_a)
        x_pred, a_diag = ecm_propagate(self.params, self.x, cur_prop, dt_s)
        P_pred = (a_diag[:, None] * self.P * a_diag[None, :]) + self.Q

        ocv_pred, docv = ocv_lookup(self.params, x_pred[0])
        v_pred = ocv_pred - x_pred[1] - x_pred[2] - self.params.r0 * float(current_a)
        innov = float(voltage_v) - v_pred

        H = np.array([docv, -1.0, -1.0], dtype=np.float64)
        PHt = P_pred @ H
        S = max(float(H @ PHt + self.R), 1e-12)
        K = PHt / S

        self.x = x_pred + K * innov
        self.x[0] = _clamp(float(self.x[0]), 0.0, 1.0)

        I_KH = np.eye(3, dtype=np.float64) - np.outer(K, H)
        P_post = I_KH @ P_pred @ I_KH.T + np.outer(K, K) * self.R
        P_post = 0.5 * (P_post + P_post.T)
        for i in range(3):
            if P_post[i, i] < 1e-12:
                P_post[i, i] = 1e-12
        self.P = P_post

        self.current_prev = float(current_a)
        self.initialized = True

        return {
            "soc": float(self.x[0]),
            "v1": float(self.x[1]),
            "v2": float(self.x[2]),
            "v_pred": float(v_pred),
            "innovation": float(innov),
            "innov_var": float(S),
            "r_eff": float(self.R),
            "q_soc_eff": float(self.Q[0, 0]),
            "soc_std": float(np.sqrt(self.P[0, 0])),
        }

    def run_batch(
        self, currents_a: np.ndarray, voltages_v: np.ndarray, dts_s: np.ndarray
    ) -> Dict[str, np.ndarray]:
        n = len(currents_a)
        soc = np.empty(n, dtype=np.float64)
        v_pred = np.empty(n, dtype=np.float64)
        innov = np.empty(n, dtype=np.float64)
        soc_std = np.empty(n, dtype=np.float64)
        for k in range(n):
            r = self.step(float(currents_a[k]), float(voltages_v[k]), float(dts_s[k]))
            soc[k] = r["soc"]
            v_pred[k] = r["v_pred"]
            innov[k] = r["innovation"]
            soc_std[k] = r["soc_std"]
        return {"soc": soc, "v_pred": v_pred, "innovation": innov, "soc_std": soc_std}


class PythonAEKF:
    """Golden-reference Innovation-based Adaptive EKF (matches core_c/src/bms_aekf.c)."""

    def __init__(
        self,
        params: ECMParams,
        init_soc: float,
        p0_diag: Tuple[float, float, float],
        q_diag: Tuple[float, float, float],
        r_meas: float,
        cfg: AEKFConfig | None = None,
    ) -> None:
        self.base = PythonEKF(params, init_soc, p0_diag, q_diag, r_meas)
        self.cfg = cfg if cfg is not None else AEKFConfig()
        self.buf = np.zeros(self.cfg.window_size, dtype=np.float64)
        self.buf_head = 0
        self.buf_count = 0
        self.innov_sq_sum = 0.0

    def step(self, current_a: float, voltage_v: float, dt_s: float) -> Dict[str, float]:
        ekf = self.base
        cfg = self.cfg
        cur_prop = ekf.current_prev if ekf.initialized else float(current_a)
        x_pred, a_diag = ecm_propagate(ekf.params, ekf.x, cur_prop, dt_s)
        P_pred = (a_diag[:, None] * ekf.P * a_diag[None, :]) + ekf.Q

        ocv_pred, docv = ocv_lookup(ekf.params, x_pred[0])
        v_pred = ocv_pred - x_pred[1] - x_pred[2] - ekf.params.r0 * float(current_a)
        innov = float(voltage_v) - v_pred
        innov_sq = innov * innov

        H = np.array([docv, -1.0, -1.0], dtype=np.float64)
        PHt = P_pred @ H
        hPh = float(H @ PHt)

        S_nom = max(hPh + ekf.R, 1e-12)
        norm_innov = abs(innov) / float(np.sqrt(S_nom))

        if cfg.outlier_gate > 0.0 and norm_innov > cfg.outlier_gate:
            gate = cfg.outlier_gate
            inflate = (norm_innov * norm_innov) / (gate * gate)
            r_step = _clamp(ekf.R * inflate, cfg.r_min, cfg.r_max)
            innov_for_win = (gate * gate) * S_nom
        else:
            r_step = ekf.R
            innov_for_win = innov_sq

        if self.buf_count < cfg.window_size:
            self.buf[self.buf_head] = innov_for_win
            self.innov_sq_sum += innov_for_win
            self.buf_count += 1
        else:
            self.innov_sq_sum -= self.buf[self.buf_head]
            self.buf[self.buf_head] = innov_for_win
            self.innov_sq_sum += innov_for_win
            if self.innov_sq_sum < 0.0:
                self.innov_sq_sum = 0.0
        self.buf_head = (self.buf_head + 1) % cfg.window_size

        c_innov = self.innov_sq_sum / float(self.buf_count)

        if self.buf_count >= cfg.window_size and cfg.alpha_r > 0.0:
            raw_r = c_innov - hPh
            r_est = _clamp(raw_r, cfg.r_min, cfg.r_max)
            ekf.R = _clamp((1.0 - cfg.alpha_r) * ekf.R + cfg.alpha_r * r_est, cfg.r_min, cfg.r_max)
            if r_step < ekf.R:
                r_step = ekf.R

        S = max(hPh + r_step, 1e-12)
        K = PHt / S

        ekf.x = x_pred + K * innov
        ekf.x[0] = _clamp(float(ekf.x[0]), 0.0, 1.0)

        I_KH = np.eye(3, dtype=np.float64) - np.outer(K, H)
        P_post = I_KH @ P_pred @ I_KH.T + np.outer(K, K) * r_step
        P_post = 0.5 * (P_post + P_post.T)
        for i in range(3):
            if P_post[i, i] < 1e-12:
                P_post[i, i] = 1e-12
        ekf.P = P_post

        if self.buf_count >= cfg.window_size and cfg.alpha_q > 0.0:
            q_soc_est = _clamp(float(K[0] * K[0] * c_innov), cfg.q_soc_min, cfg.q_soc_max)
            ekf.Q[0, 0] = _clamp(
                (1.0 - cfg.alpha_q) * ekf.Q[0, 0] + cfg.alpha_q * q_soc_est,
                cfg.q_soc_min,
                cfg.q_soc_max,
            )

        ekf.current_prev = float(current_a)
        ekf.initialized = True

        return {
            "soc": float(ekf.x[0]),
            "v1": float(ekf.x[1]),
            "v2": float(ekf.x[2]),
            "v_pred": float(v_pred),
            "innovation": float(innov),
            "innov_var": float(S),
            "r_eff": float(r_step),
            "q_soc_eff": float(ekf.Q[0, 0]),
            "soc_std": float(np.sqrt(ekf.P[0, 0])),
        }

    def run_batch(
        self, currents_a: np.ndarray, voltages_v: np.ndarray, dts_s: np.ndarray
    ) -> Dict[str, np.ndarray]:
        n = len(currents_a)
        soc = np.empty(n, dtype=np.float64)
        v_pred = np.empty(n, dtype=np.float64)
        innov = np.empty(n, dtype=np.float64)
        r_eff = np.empty(n, dtype=np.float64)
        q_soc = np.empty(n, dtype=np.float64)
        soc_std = np.empty(n, dtype=np.float64)
        for k in range(n):
            r = self.step(float(currents_a[k]), float(voltages_v[k]), float(dts_s[k]))
            soc[k] = r["soc"]
            v_pred[k] = r["v_pred"]
            innov[k] = r["innovation"]
            r_eff[k] = r["r_eff"]
            q_soc[k] = r["q_soc_eff"]
            soc_std[k] = r["soc_std"]
        return {
            "soc": soc,
            "v_pred": v_pred,
            "innovation": innov,
            "r_eff": r_eff,
            "q_soc": q_soc,
            "soc_std": soc_std,
        }
