"""Standardized dataset downloaders and parsers for TinyBMS-SIL.

Datasets supported:
1. McMaster University LG 18650HG2 (3.0 Ah nominal) dynamic driving schedules:
   - 25 degC UDDS (1 Hz, full discharge 100% -> 6.8% SOC)
   - 10 degC US06 (1 Hz, cold aggressive drive cycle 100% -> 6.3% SOC)
   - 25 degC US06 (10 Hz high-rate excerpt)
2. NASA Prognostics Center of Excellence (PCoE) Li-ion Aging Dataset:
   - B0005, B0006, B0007, B0018 (2.0 Ah nominal 18650 cells cycled to EOL)
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.io import loadmat

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"

NASA_URLS: Dict[str, str] = {
    cell: f"https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/main/{cell}.mat"
    for cell in ("B0005", "B0006", "B0007", "B0018")
}

LG_HG2_URLS: Dict[str, str] = {
    "25degC_UDDS.csv": "https://raw.githubusercontent.com/Sas1997/bms-soc-estimation/main/demo/replay/25degC_UDDS.csv",
    "10degC_US06.csv": "https://raw.githubusercontent.com/Sas1997/bms-soc-estimation/main/demo/replay/10degC_US06.csv",
    "25degC_551_US06.csv": "https://raw.githubusercontent.com/aqjole/EKF_SoC_Estimator/main/c/tests/fixtures/25degC_551_US06.csv",
}


@dataclass
class DriveCycleData:
    """Standardized dynamic drive-cycle measurement series (discharge current > 0)."""

    name: str
    time_s: np.ndarray
    dt_s: np.ndarray
    current_a: np.ndarray   # positive = discharge, negative = regen/charge
    voltage_v: np.ndarray
    temp_degc: np.ndarray
    soc_ref: np.ndarray     # laboratory reference SOC in [0, 1]
    q_nom_ah: float


@dataclass
class NASACycle:
    """Single paired charge + discharge cycle record from NASA PCoE dataset."""

    cycle_idx: int
    capacity_ah: float
    soh: float
    chg_time_s: np.ndarray
    chg_voltage_v: np.ndarray
    chg_current_a: np.ndarray
    chg_temp_c: np.ndarray
    dis_time_s: np.ndarray
    dis_voltage_v: np.ndarray
    dis_current_a: np.ndarray
    dis_temp_c: np.ndarray


@dataclass
class NASABatteryData:
    """Parsed aging trajectory for one NASA PCoE 18650 cell."""

    cell_id: str
    rated_capacity_ah: float
    initial_capacity_ah: float
    cycles: List[NASACycle]


def download_all_datasets(force: bool = False) -> None:
    """Download public LG 18650HG2 and NASA PCoE datasets if missing."""
    nasa_dir = RAW_DATA_DIR / "nasa"
    lg_dir = RAW_DATA_DIR / "lg_hg2"
    nasa_dir.mkdir(parents=True, exist_ok=True)
    lg_dir.mkdir(parents=True, exist_ok=True)

    for cell, url in NASA_URLS.items():
        dst = nasa_dir / f"{cell}.mat"
        if force or not dst.exists():
            print(f"[datasets] Downloading NASA {cell}.mat ...")
            urllib.request.urlretrieve(url, dst)

    for fn, url in LG_HG2_URLS.items():
        dst = lg_dir / fn
        if force or not dst.exists():
            print(f"[datasets] Downloading LG 18650HG2 {fn} ...")
            urllib.request.urlretrieve(url, dst)


def _estimate_effective_capacity_ah(
    current_a: np.ndarray, dt_s: np.ndarray, soc_ref: np.ndarray
) -> float:
    """Estimate effective Ah capacity consistent with laboratory reference SOC."""
    ah_discharged = float(np.sum(current_a[:-1] * dt_s[1:]) / 3600.0)
    delta_soc = float(soc_ref[0] - soc_ref[-1])
    if delta_soc > 0.05 and ah_discharged > 0.1:
        return ah_discharged / delta_soc
    return 2.9


def load_lg_hg2_profile(profile: str = "udds_25c") -> DriveCycleData:
    """Load one McMaster LG 18650HG2 dynamic drive-cycle CSV.

    Supported profiles:
      - 'udds_25c' : 25 degC UDDS (1 Hz, 15,965 samples, 100% -> 6.8% SOC)
      - 'us06_10c' : 10 degC US06 (1 Hz, 3,871 samples, 100% -> 6.3% SOC)
      - 'us06_25c' : 25 degC US06 (10 Hz, 6,000 samples, 100% -> 86.9% SOC)
    """
    lg_dir = RAW_DATA_DIR / "lg_hg2"
    mapping = {
        "udds_25c": ("25degC_UDDS.csv", "LG-HG2 25°C UDDS (1 Hz)"),
        "us06_10c": ("10degC_US06.csv", "LG-HG2 10°C US06 (1 Hz)"),
        "us06_25c": ("25degC_551_US06.csv", "LG-HG2 25°C US06 (10 Hz)"),
    }
    if profile not in mapping:
        raise ValueError(f"Unknown profile '{profile}'. Choose from {list(mapping.keys())}.")

    filename, display_name = mapping[profile]
    path = lg_dir / filename
    if not path.exists():
        download_all_datasets(force=False)

    df = pd.read_csv(path)
    if "time_s" in df.columns:
        time_s = df["time_s"].to_numpy(dtype=np.float64)
        dt_s = np.diff(time_s, prepend=time_s[0])
        current_a = df["current_a"].to_numpy(dtype=np.float64)
        voltage_v = df["voltage_v"].to_numpy(dtype=np.float64)
        temp_degc = df["temp_degc"].to_numpy(dtype=np.float64)
        soc_ref = df["soc_ref"].to_numpy(dtype=np.float64)
    else:
        dt_s = df["dt_s"].to_numpy(dtype=np.float64)
        time_s = np.cumsum(dt_s)
        current_a = df["i_a"].to_numpy(dtype=np.float64)
        voltage_v = df["v_v"].to_numpy(dtype=np.float64)
        temp_degc = df["t_degc"].to_numpy(dtype=np.float64)
        soc_ref = df["soc_expected"].to_numpy(dtype=np.float64)

    # Ensure discharge current is positive (when SOC drops, integrated current > 0)
    if (soc_ref[0] - soc_ref[-1]) > 0.01 and np.sum(current_a * dt_s) < 0.0:
        current_a = -current_a

    q_eff = _estimate_effective_capacity_ah(current_a, dt_s, soc_ref)
    return DriveCycleData(
        name=display_name,
        time_s=time_s,
        dt_s=dt_s,
        current_a=current_a,
        voltage_v=voltage_v,
        temp_degc=temp_degc,
        soc_ref=soc_ref,
        q_nom_ah=q_eff,
    )


def load_nasa_battery(cell_id: str = "B0005", rated_capacity_ah: float = 2.0) -> NASABatteryData:
    """Parse one NASA PCoE `.mat` battery file into paired charge/discharge aging cycles."""
    path = RAW_DATA_DIR / "nasa" / f"{cell_id}.mat"
    if not path.exists():
        download_all_datasets(force=False)

    mat = loadmat(path)
    raw_cycles = mat[cell_id][0, 0]["cycle"][0]

    last_charge = None
    paired_cycles: List[NASACycle] = []
    dis_idx = 0

    for entry in raw_cycles:
        ctype = str(entry["type"][0]).strip().lower()
        data = entry["data"][0, 0]

        if ctype == "charge":
            t = np.asarray(data["Time"][0], dtype=np.float64)
            v = np.asarray(data["Voltage_measured"][0], dtype=np.float64)
            i = np.asarray(data["Current_measured"][0], dtype=np.float64)
            temp = np.asarray(data["Temperature_measured"][0], dtype=np.float64)
            # Only retain valid full charge profiles (not short pre-test glitches)
            if len(t) >= 50 and float(np.nanmax(v)) > 4.15 and float(np.nanmin(v)) < 3.90:
                last_charge = (t, v, i, temp)

        elif ctype == "discharge":
            cap_arr = np.asarray(data["Capacity"]).ravel()
            if cap_arr.size == 0 or not np.isfinite(cap_arr[0]) or cap_arr[0] <= 0.5:
                continue
            cap = float(cap_arr[0])
            t = np.asarray(data["Time"][0], dtype=np.float64)
            v = np.asarray(data["Voltage_measured"][0], dtype=np.float64)
            i = np.asarray(data["Current_measured"][0], dtype=np.float64)
            temp = np.asarray(data["Temperature_measured"][0], dtype=np.float64)
            if len(t) < 20 or last_charge is None:
                continue
            dis_idx += 1
            paired_cycles.append(
                NASACycle(
                    cycle_idx=dis_idx,
                    capacity_ah=cap,
                    soh=cap / rated_capacity_ah,
                    chg_time_s=last_charge[0],
                    chg_voltage_v=last_charge[1],
                    chg_current_a=last_charge[2],
                    chg_temp_c=last_charge[3],
                    dis_time_s=t,
                    dis_voltage_v=v,
                    dis_current_a=i,
                    dis_temp_c=temp,
                )
            )

    if not paired_cycles:
        raise RuntimeError(f"No valid paired cycles extracted from NASA {cell_id}.mat")

    init_cap = paired_cycles[0].capacity_ah
    return NASABatteryData(
        cell_id=cell_id,
        rated_capacity_ah=rated_capacity_ah,
        initial_capacity_ah=init_cap,
        cycles=paired_cycles,
    )


def load_nasa_fleet(
    cell_ids: tuple[str, ...] = ("B0005", "B0006", "B0007", "B0018")
) -> Dict[str, NASABatteryData]:
    """Load all four benchmark NASA PCoE 18650 aging cells."""
    return {cid: load_nasa_battery(cid) for cid in cell_ids}
