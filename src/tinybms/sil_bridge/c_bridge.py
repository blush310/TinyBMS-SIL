"""Zero-copy ctypes SIL bridge to the ISO C99 TinyBMS core (float64 and float32).

Automatically verifies struct layout parity against C `sizeof(...)` at load time.
"""

from __future__ import annotations

import ctypes
import platform
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from tinybms.reference.ekf_ref import AEKFConfig, ECMParams

BMS_STATE_DIM = 3
BMS_MAX_OCV_POINTS = 101
BMS_MAX_AEKF_WIN = 64


def _make_structs(c_real):
    class CEcmParams(ctypes.Structure):
        _fields_ = [
            ("q_nom_ah", c_real),
            ("eta_coulomb", c_real),
            ("r0", c_real),
            ("r1", c_real),
            ("c1", c_real),
            ("r2", c_real),
            ("c2", c_real),
            ("ocv_len", ctypes.c_uint32),
            ("ocv_soc", c_real * BMS_MAX_OCV_POINTS),
            ("ocv_v", c_real * BMS_MAX_OCV_POINTS),
        ]

    class CStepOut(ctypes.Structure):
        _fields_ = [
            ("soc", c_real),
            ("v1", c_real),
            ("v2", c_real),
            ("v_pred", c_real),
            ("innovation", c_real),
            ("innov_var", c_real),
            ("r_eff", c_real),
            ("q_soc_eff", c_real),
            ("soc_std", c_real),
        ]

    class CEkfState(ctypes.Structure):
        _fields_ = [
            ("params", CEcmParams),
            ("x", c_real * BMS_STATE_DIM),
            ("P", (c_real * BMS_STATE_DIM) * BMS_STATE_DIM),
            ("Q", (c_real * BMS_STATE_DIM) * BMS_STATE_DIM),
            ("R", c_real),
            ("current_prev", c_real),
            ("initialized", ctypes.c_uint8),
        ]

    class CAekfConfig(ctypes.Structure):
        _fields_ = [
            ("window_size", ctypes.c_uint32),
            ("alpha_r", c_real),
            ("alpha_q", c_real),
            ("r_min", c_real),
            ("r_max", c_real),
            ("q_soc_min", c_real),
            ("q_soc_max", c_real),
            ("outlier_gate", c_real),
        ]

    class CAekfState(ctypes.Structure):
        _fields_ = [
            ("base", CEkfState),
            ("cfg", CAekfConfig),
            ("innov_sq_buf", c_real * BMS_MAX_AEKF_WIN),
            ("buf_head", ctypes.c_uint32),
            ("buf_count", ctypes.c_uint32),
            ("innov_sq_sum", c_real),
        ]

    return CEcmParams, CStepOut, CEkfState, CAekfConfig, CAekfState


def _default_lib_path(precision: str) -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    sys_name = platform.system()
    ext = ".dll" if sys_name == "Windows" else (".dylib" if sys_name == "Darwin" else ".so")
    return repo_root / "core_c" / "build" / f"tinybms_{precision}{ext}"


class TinyBMSNative:
    """Wrapper around compiled C99 tinybms shared library for SIL verification."""

    def __init__(self, precision: str = "f64", lib_path: Path | None = None) -> None:
        if precision not in ("f64", "f32"):
            raise ValueError("precision must be 'f64' or 'f32'")
        self.precision = precision
        self.c_real = ctypes.c_double if precision == "f64" else ctypes.c_float
        self.np_dtype = np.float64 if precision == "f64" else np.float32
        self.lib_path = lib_path or _default_lib_path(precision)
        if not self.lib_path.exists():
            raise FileNotFoundError(
                f"Compiled C99 library not found: {self.lib_path}. Run `python core_c/build_c.py` first."
            )

        self.lib = ctypes.CDLL(str(self.lib_path))
        (
            self.CEcmParams,
            self.CStepOut,
            self.CEkfState,
            self.CAekfConfig,
            self.CAekfState,
        ) = _make_structs(self.c_real)
        self._bind_signatures()
        self._verify_abi_layout()

    def _bind_signatures(self) -> None:
        c_real = self.c_real
        c_real_p = ctypes.POINTER(c_real)

        self.lib.bms_sizeof_ekf.restype = ctypes.c_uint32
        self.lib.bms_sizeof_aekf.restype = ctypes.c_uint32
        self.lib.bms_sizeof_real.restype = ctypes.c_uint32

        self.lib.bms_ekf_init.argtypes = [
            ctypes.POINTER(self.CEkfState),
            ctypes.POINTER(self.CEcmParams),
            c_real,
            c_real_p,
            c_real_p,
            c_real,
        ]
        self.lib.bms_ekf_init.restype = ctypes.c_int

        self.lib.bms_ekf_step.argtypes = [
            ctypes.POINTER(self.CEkfState),
            c_real,
            c_real,
            c_real,
            ctypes.POINTER(self.CStepOut),
        ]
        self.lib.bms_ekf_step.restype = ctypes.c_int

        self.lib.bms_ekf_run_batch.argtypes = [
            ctypes.POINTER(self.CEkfState),
            c_real_p,
            c_real_p,
            c_real_p,
            ctypes.c_uint32,
            c_real_p,
            c_real_p,
            c_real_p,
            c_real_p,
        ]
        self.lib.bms_ekf_run_batch.restype = ctypes.c_int

        self.lib.bms_aekf_init.argtypes = [
            ctypes.POINTER(self.CAekfState),
            ctypes.POINTER(self.CEcmParams),
            c_real,
            c_real_p,
            c_real_p,
            c_real,
            ctypes.POINTER(self.CAekfConfig),
        ]
        self.lib.bms_aekf_init.restype = ctypes.c_int

        self.lib.bms_aekf_step.argtypes = [
            ctypes.POINTER(self.CAekfState),
            c_real,
            c_real,
            c_real,
            ctypes.POINTER(self.CStepOut),
        ]
        self.lib.bms_aekf_step.restype = ctypes.c_int

        self.lib.bms_aekf_run_batch.argtypes = [
            ctypes.POINTER(self.CAekfState),
            c_real_p,
            c_real_p,
            c_real_p,
            ctypes.c_uint32,
            c_real_p,
            c_real_p,
            c_real_p,
            c_real_p,
            c_real_p,
            c_real_p,
        ]
        self.lib.bms_aekf_run_batch.restype = ctypes.c_int

    def _verify_abi_layout(self) -> None:
        c_real_sz = int(self.lib.bms_sizeof_real())
        c_ekf_sz = int(self.lib.bms_sizeof_ekf())
        c_aekf_sz = int(self.lib.bms_sizeof_aekf())
        if c_real_sz != ctypes.sizeof(self.c_real):
            raise RuntimeError(f"ABI mismatch: real size C={c_real_sz} vs Py={ctypes.sizeof(self.c_real)}")
        if c_ekf_sz != ctypes.sizeof(self.CEkfState):
            raise RuntimeError(f"ABI mismatch: ekf_t size C={c_ekf_sz} vs Py={ctypes.sizeof(self.CEkfState)}")
        if c_aekf_sz != ctypes.sizeof(self.CAekfState):
            raise RuntimeError(f"ABI mismatch: aekf_t size C={c_aekf_sz} vs Py={ctypes.sizeof(self.CAekfState)}")

    def memory_footprint_bytes(self) -> Dict[str, int]:
        """Return exact static RAM footprint of EKF and AEKF structs in bytes."""
        return {
            "real_bytes": int(self.lib.bms_sizeof_real()),
            "ekf_struct_bytes": int(self.lib.bms_sizeof_ekf()),
            "aekf_struct_bytes": int(self.lib.bms_sizeof_aekf()),
        }

    def _pack_ecm(self, params: ECMParams):
        c_p = self.CEcmParams()
        c_p.q_nom_ah = params.q_nom_ah
        c_p.eta_coulomb = params.eta_coulomb
        c_p.r0 = params.r0
        c_p.r1 = params.r1
        c_p.c1 = params.c1
        c_p.r2 = params.r2
        c_p.c2 = params.c2
        n = len(params.ocv_soc)
        if n > BMS_MAX_OCV_POINTS:
            raise ValueError(f"OCV LUT exceeds BMS_MAX_OCV_POINTS={BMS_MAX_OCV_POINTS}")
        c_p.ocv_len = n
        for i in range(n):
            c_p.ocv_soc[i] = float(params.ocv_soc[i])
            c_p.ocv_v[i] = float(params.ocv_v[i])
        return c_p

    def _pack_aekf_cfg(self, cfg: AEKFConfig):
        c_cfg = self.CAekfConfig()
        c_cfg.window_size = int(cfg.window_size)
        c_cfg.alpha_r = cfg.alpha_r
        c_cfg.alpha_q = cfg.alpha_q
        c_cfg.r_min = cfg.r_min
        c_cfg.r_max = cfg.r_max
        c_cfg.q_soc_min = cfg.q_soc_min
        c_cfg.q_soc_max = cfg.q_soc_max
        c_cfg.outlier_gate = cfg.outlier_gate
        return c_cfg

    def run_ekf(
        self,
        params: ECMParams,
        currents_a: np.ndarray,
        voltages_v: np.ndarray,
        dts_s: np.ndarray,
        init_soc: float,
        p0_diag: Tuple[float, float, float],
        q_diag: Tuple[float, float, float],
        r_meas: float,
    ) -> Dict[str, np.ndarray | float]:
        """Run C99 EKF in batch SIL mode and record exact per-step execution time."""
        c_p = self._pack_ecm(params)
        state = self.CEkfState()
        p0_arr = (self.c_real * BMS_STATE_DIM)(*p0_diag)
        q_arr = (self.c_real * BMS_STATE_DIM)(*q_diag)
        rc = self.lib.bms_ekf_init(
            ctypes.byref(state), ctypes.byref(c_p), init_soc, p0_arr, q_arr, r_meas
        )
        if rc != 0:
            raise RuntimeError(f"bms_ekf_init failed with code {rc}")

        cur = np.ascontiguousarray(currents_a, dtype=self.np_dtype)
        vol = np.ascontiguousarray(voltages_v, dtype=self.np_dtype)
        dts = np.ascontiguousarray(dts_s, dtype=self.np_dtype)
        n = len(cur)

        soc_out = np.empty(n, dtype=self.np_dtype)
        v_pred_out = np.empty(n, dtype=self.np_dtype)
        innov_out = np.empty(n, dtype=self.np_dtype)
        std_out = np.empty(n, dtype=self.np_dtype)

        ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(self.c_real))
        t0 = time.perf_counter()
        rc = self.lib.bms_ekf_run_batch(
            ctypes.byref(state),
            ptr(cur),
            ptr(vol),
            ptr(dts),
            n,
            ptr(soc_out),
            ptr(v_pred_out),
            ptr(innov_out),
            ptr(std_out),
        )
        elapsed_s = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"bms_ekf_run_batch failed with code {rc}")

        return {
            "soc": soc_out.astype(np.float64),
            "v_pred": v_pred_out.astype(np.float64),
            "innovation": innov_out.astype(np.float64),
            "soc_std": std_out.astype(np.float64),
            "elapsed_s": elapsed_s,
            "us_per_step": (elapsed_s / max(n, 1)) * 1e6,
        }

    def run_aekf(
        self,
        params: ECMParams,
        currents_a: np.ndarray,
        voltages_v: np.ndarray,
        dts_s: np.ndarray,
        init_soc: float,
        p0_diag: Tuple[float, float, float],
        q_diag: Tuple[float, float, float],
        r_meas: float,
        cfg: AEKFConfig | None = None,
    ) -> Dict[str, np.ndarray | float]:
        """Run C99 AEKF in batch SIL mode and record exact per-step execution time."""
        cfg = cfg if cfg is not None else AEKFConfig()
        c_p = self._pack_ecm(params)
        c_cfg = self._pack_aekf_cfg(cfg)
        state = self.CAekfState()
        p0_arr = (self.c_real * BMS_STATE_DIM)(*p0_diag)
        q_arr = (self.c_real * BMS_STATE_DIM)(*q_diag)
        rc = self.lib.bms_aekf_init(
            ctypes.byref(state),
            ctypes.byref(c_p),
            init_soc,
            p0_arr,
            q_arr,
            r_meas,
            ctypes.byref(c_cfg),
        )
        if rc != 0:
            raise RuntimeError(f"bms_aekf_init failed with code {rc}")

        cur = np.ascontiguousarray(currents_a, dtype=self.np_dtype)
        vol = np.ascontiguousarray(voltages_v, dtype=self.np_dtype)
        dts = np.ascontiguousarray(dts_s, dtype=self.np_dtype)
        n = len(cur)

        soc_out = np.empty(n, dtype=self.np_dtype)
        v_pred_out = np.empty(n, dtype=self.np_dtype)
        innov_out = np.empty(n, dtype=self.np_dtype)
        r_eff_out = np.empty(n, dtype=self.np_dtype)
        q_soc_out = np.empty(n, dtype=self.np_dtype)
        std_out = np.empty(n, dtype=self.np_dtype)

        ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(self.c_real))
        t0 = time.perf_counter()
        rc = self.lib.bms_aekf_run_batch(
            ctypes.byref(state),
            ptr(cur),
            ptr(vol),
            ptr(dts),
            n,
            ptr(soc_out),
            ptr(v_pred_out),
            ptr(innov_out),
            ptr(r_eff_out),
            ptr(q_soc_out),
            ptr(std_out),
        )
        elapsed_s = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"bms_aekf_run_batch failed with code {rc}")

        return {
            "soc": soc_out.astype(np.float64),
            "v_pred": v_pred_out.astype(np.float64),
            "innovation": innov_out.astype(np.float64),
            "r_eff": r_eff_out.astype(np.float64),
            "q_soc": q_soc_out.astype(np.float64),
            "soc_std": std_out.astype(np.float64),
            "elapsed_s": elapsed_s,
            "us_per_step": (elapsed_s / max(n, 1)) * 1e6,
        }


def load_native_core(precision: str = "f64") -> TinyBMSNative:
    """Convenience loader for compiled C99 core."""
    return TinyBMSNative(precision=precision)
