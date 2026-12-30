"""Unit tests for Incremental Capacity (IC) feature extraction and LOBO SOH/RUL pipeline."""

from __future__ import annotations

import numpy as np

from tinybms.datasets.loaders import NASABatteryData, NASACycle
from tinybms.soh_rul.features import FEATURE_COLUMNS, extract_cell_features
from tinybms.soh_rul.prognostics import run_lobo_soh_benchmark, run_rul_forecast


def _make_synthetic_nasa_cell(cell_id: str, n_cycles: int = 35, seed: int = 0) -> NASABatteryData:
    rng = np.random.default_rng(seed)
    cycles = []
    for k in range(1, n_cycles + 1):
        soh = 0.96 - 0.008 * k + float(rng.normal(0.0, 0.002))
        cap = 2.0 * soh
        # Realistic monotonic CC charge from 3.55V -> 4.19V whose duration scales with SOH
        dur = 2600.0 * soh
        t = np.linspace(0.0, dur, 160)
        frac = t / dur
        # Smooth sigmoid-like OCV rise producing a clear dQ/dV intercalation peak around 3.95-4.02 V
        v = 3.55 + 0.64 * (0.30 * frac + 0.70 / (1.0 + np.exp(-9.0 * (frac - 0.55))))
        v = np.maximum.accumulate(v)
        i = np.full_like(t, 1.5)
        temp = np.full_like(t, 24.0)
        cycles.append(
            NASACycle(
                cycle_idx=k,
                capacity_ah=cap,
                soh=soh,
                chg_time_s=t,
                chg_voltage_v=v,
                chg_current_a=i,
                chg_temp_c=temp,
                dis_time_s=t[:40],
                dis_voltage_v=v[:40],
                dis_current_a=-i[:40],
                dis_temp_c=temp[:40],
            )
        )
    return NASABatteryData(
        cell_id=cell_id,
        rated_capacity_ah=2.0,
        initial_capacity_ah=cycles[0].capacity_ah,
        cycles=cycles,
    )


def test_ic_feature_extraction_and_lobo_pipeline():
    fleet = {
        "C1": _make_synthetic_nasa_cell("C1", 35, seed=1),
        "C2": _make_synthetic_nasa_cell("C2", 35, seed=2),
        "C3": _make_synthetic_nasa_cell("C3", 35, seed=3),
    }
    tables = {cid: extract_cell_features(bat) for cid, bat in fleet.items()}
    for cid, tbl in tables.items():
        assert len(tbl.df) == 35
        assert all(col in tbl.df.columns for col in FEATURE_COLUMNS)
        assert len(tbl.ic_snapshots) == 5

    lobo = run_lobo_soh_benchmark(tables)
    assert set(lobo.folds.keys()) == {"C1", "C2", "C3"}
    assert lobo.folds["C1"].metrics["GPR"]["rmse_pct"] < 2.0
    assert np.all(lobo.folds["C1"].gpr_std > 0.0)

    rul = run_rul_forecast(lobo.folds["C1"], start_cycle=18, eol_soh=0.72)
    assert rul.true_rul > 0
    assert rul.pred_rul > 0
    assert rul.rul_abs_error <= 6
