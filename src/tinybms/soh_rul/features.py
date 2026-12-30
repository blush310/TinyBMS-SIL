"""Physics-interpretable Health Indicator (HI) extraction & Incremental Capacity (IC) analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from tinybms.datasets.loaders import NASABatteryData, NASACycle

FEATURE_COLUMNS = [
    "t_cc_s",
    "t_ev_38_41_s",
    "ic_peak_val",
    "ic_peak_v",
    "ic_area_38_41",
    "v_mean_cc",
]


@dataclass
class ICCurveSample:
    """Smoothed Incremental Capacity (dQ/dV) curve snapshot for visualization."""

    cycle_idx: int
    soh: float
    v_grid: np.ndarray
    dq_dv: np.ndarray


@dataclass
class CellFeatureTable:
    """Extracted feature table and representative IC curves for one NASA cell."""

    cell_id: str
    df: pd.DataFrame
    ic_snapshots: List[ICCurveSample]


def _extract_single_cycle_ic(
    cycle: NASACycle,
    v_min: float = 3.75,
    v_max: float = 4.18,
    n_grid: int = 120,
) -> tuple[np.ndarray, np.ndarray, Dict[str, float]] | None:
    """Compute smoothed IC (dQ/dV) curve and physical health indicators from CC charge stage."""
    t = cycle.chg_time_s
    v = cycle.chg_voltage_v
    i = cycle.chg_current_a

    # Keep strictly positive charging points during constant-current (CC) ascent (I > 0.5 A, V < 4.195 V)
    valid = np.isfinite(t) & np.isfinite(v) & np.isfinite(i) & (i > 0.5) & (v >= 3.30) & (v <= 4.195)
    if int(np.sum(valid)) < 25:
        return None

    t_cc = t[valid]
    v_cc = v[valid]
    i_cc = i[valid]

    # Exclude partial top-up cycles (e.g., cycle 1 pre-conditioning charge starting > 3.92 V)
    if float(np.min(v_cc)) > 3.92 or float(np.max(v_cc)) < 4.15:
        return None

    # Cumulative charged capacity Q(t) in Ah via trapezoidal integration
    dt = np.diff(t_cc, prepend=t_cc[0])
    dt = np.clip(dt, 0.0, 60.0)
    q_ah = np.cumsum(i_cc * dt) / 3600.0

    # Equal-voltage rise duration (3.80 V -> 4.10 V)
    mask_ev = (v_cc >= 3.80) & (v_cc <= 4.10)
    if int(np.sum(mask_ev)) < 10:
        return None
    t_ev = float(t_cc[mask_ev][-1] - t_cc[mask_ev][0])
    q_ev = float(q_ah[mask_ev][-1] - q_ah[mask_ev][0])
    t_cc_dur = float(t_cc[-1] - t_cc[0])
    v_mean_cc = float(np.mean(v_cc))

    # Build monotonic voltage sequence for dQ/dV resampling
    v_mono = np.maximum.accumulate(v_cc)
    if v_mono[-1] < v_max - 0.02 or v_mono[0] > v_min + 0.05:
        # Use available overlap safely
        lo_v = max(v_min, float(v_mono[0]) + 0.005)
        hi_v = min(v_max, float(v_mono[-1]) - 0.005)
        if hi_v - lo_v < 0.15:
            return None
    else:
        lo_v, hi_v = v_min, v_max

    v_grid = np.linspace(lo_v, hi_v, n_grid)
    # Deduplicate voltage samples via monotonic interpolation
    uniq_v, uniq_idx = np.unique(v_mono, return_index=True)
    if len(uniq_v) < 15:
        return None
    q_grid = np.interp(v_grid, uniq_v, q_ah[uniq_idx])

    dv = float(v_grid[1] - v_grid[0])
    # Savitzky-Golay derivative filter for noise-robust dQ/dV (window=19, poly=3)
    win = min(19, (n_grid // 2) * 2 - 1)
    if win < 7:
        win = 7
    dq_dv = savgol_filter(q_grid, window_length=win, polyorder=3, deriv=1, delta=dv)
    dq_dv = np.clip(dq_dv, 0.0, None)

    # Focus peak search on the main intercalation peak region [3.80, 4.14] V
    peak_mask = (v_grid >= 3.80) & (v_grid <= 4.14)
    if int(np.sum(peak_mask)) < 5:
        return None
    sub_v = v_grid[peak_mask]
    sub_ic = dq_dv[peak_mask]
    p_idx = int(np.argmax(sub_ic))

    feats = {
        "t_cc_s": t_cc_dur,
        "t_ev_38_41_s": t_ev,
        "ic_peak_val": float(sub_ic[p_idx]),
        "ic_peak_v": float(sub_v[p_idx]),
        "ic_area_38_41": q_ev,
        "v_mean_cc": v_mean_cc,
    }
    return v_grid, dq_dv, feats


def extract_cell_features(battery: NASABatteryData) -> CellFeatureTable:
    """Extract per-cycle physical health indicators and representative IC curves."""
    rows = []
    ic_all: List[ICCurveSample] = []

    for cyc in battery.cycles:
        res = _extract_single_cycle_ic(cyc)
        if res is None:
            continue
        v_grid, dq_dv, feats = res
        row = {
            "cell_id": battery.cell_id,
            "cycle_idx": cyc.cycle_idx,
            "capacity_ah": cyc.capacity_ah,
            "soh": cyc.soh,
            **feats,
        }
        rows.append(row)
        ic_all.append(
            ICCurveSample(
                cycle_idx=cyc.cycle_idx,
                soh=cyc.soh,
                v_grid=v_grid,
                dq_dv=dq_dv,
            )
        )

    df = pd.DataFrame(rows)
    # Pick 5 evenly spaced aging snapshots for clean IC evolution plotting
    snapshots: List[ICCurveSample] = []
    if ic_all:
        idxs = np.unique(np.linspace(0, len(ic_all) - 1, min(5, len(ic_all)), dtype=int))
        snapshots = [ic_all[int(i)] for i in idxs]

    return CellFeatureTable(cell_id=battery.cell_id, df=df, ic_snapshots=snapshots)


def extract_fleet_features(
    fleet: Dict[str, NASABatteryData]
) -> Dict[str, CellFeatureTable]:
    """Extract feature tables for all cells in the NASA PCoE fleet."""
    return {cid: extract_cell_features(bat) for cid, bat in fleet.items()}
