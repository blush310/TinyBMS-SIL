"""Publication-grade Matplotlib figure generators for TinyBMS-SIL benchmarks.

Uses a colorblind-safe Okabe-Ito inspired palette, clean despined axes,
and 300 DPI export suitable for academic papers, slides, and GitHub READMEs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tinybms.datasets.loaders import DriveCycleData
from tinybms.identification.ecm_id import IdentificationResult
from tinybms.soh_rul.features import CellFeatureTable
from tinybms.soh_rul.prognostics import LOBOResult, RULForecastResult

# Colorblind-safe scientific palette
C_REF = "#111827"     # Charcoal / Black (Ground truth)
C_CC = "#6B7280"      # Neutral Slate (Coulomb Counting)
C_EKF = "#D95F02"     # Warm Vermilion (Standard EKF)
C_AEKF = "#0F766E"    # Deep Teal (Adaptive AEKF)
C_BLUE = "#1D4ED8"    # Cobalt Blue
C_PURPLE = "#7C3AED"  # Violet
C_WARN = "#DC2626"    # Crimson Alert


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#E5E7EB",
            "figure.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_ecm_identification(
    cycle: DriveCycleData,
    id_res: IdentificationResult,
    out_path: Path,
) -> None:
    """Figure 1: 2-RC ECM open-loop voltage fit & identified monotonic OCV-SOC LUT."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    t_min = cycle.time_s / 60.0
    err_mv = (id_res.v_sim - cycle.voltage_v) * 1000.0

    # (a) Voltage fit
    ax = axes[0]
    ax.plot(t_min, cycle.voltage_v, color=C_REF, lw=1.1, label="Measured $V_t$")
    ax.plot(t_min, id_res.v_sim, color=C_AEKF, lw=0.95, ls="--", label="2-RC Model $\\hat{V}_t$")
    ax.set_title("(a) 2-RC Open-Loop Voltage Fit (25°C UDDS)")
    ax.set_xlabel("Time [min]")
    ax.set_ylabel("Terminal Voltage [V]")
    ax.legend(loc="lower left", fontsize=8.5)

    # (b) Voltage residual
    ax = axes[1]
    ax.plot(t_min, err_mv, color=C_BLUE, lw=0.7, alpha=0.85)
    ax.axhline(0.0, color=C_REF, lw=0.8, ls=":")
    ax.set_title("(b) Terminal Voltage Residual")
    ax.set_xlabel("Time [min]")
    ax.set_ylabel("Error ($\\hat{V}_t - V_t$) [mV]")
    ax.text(
        0.04,
        0.92,
        f"RMSE = {id_res.v_rmse_mv:.1f} mV\nMAE  = {id_res.v_mae_mv:.1f} mV",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    # (c) Monotonic OCV-SOC LUT + dOCV/dSOC
    ax = axes[2]
    soc_pct = id_res.params.ocv_soc * 100.0
    ocv = id_res.params.ocv_v
    docv = np.gradient(ocv, id_res.params.ocv_soc)
    l1 = ax.plot(soc_pct, ocv, color=C_AEKF, lw=1.8, label="OCV(SOC) [V]")
    ax.set_title("(c) Identified OCV-SOC LUT & Slope")
    ax.set_xlabel("SOC [%]")
    ax.set_ylabel("OCV [V]", color=C_AEKF)
    ax.tick_params(axis="y", labelcolor=C_AEKF)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(soc_pct, docv, color=C_EKF, lw=1.2, ls="--", alpha=0.85, label="dOCV/dSOC [V/unit]")
    ax2.set_ylabel("dOCV/dSOC [V / unit SOC]", color=C_EKF)
    ax2.tick_params(axis="y", labelcolor=C_EKF)
    ax2.grid(False)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=8.0)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_dynamic_soc_comparison(
    cycle: DriveCycleData,
    soc_cc: np.ndarray,
    soc_ekf: np.ndarray,
    soc_aekf: np.ndarray,
    init_err_soc_cc: np.ndarray,
    init_err_soc_ekf: np.ndarray,
    init_err_soc_aekf: np.ndarray,
    init_err_pct: float,
    out_path: Path,
) -> None:
    """Figure 2: Dynamic drive cycle SOC tracking (nominal & 20% initial offset convergence)."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 6.8), sharex=True)
    t_min = cycle.time_s / 60.0
    ref = cycle.soc_ref * 100.0

    # (a) Nominal tracking
    ax = axes[0, 0]
    ax.plot(t_min, ref, color=C_REF, lw=1.6, label="Reference SOC")
    ax.plot(t_min, soc_cc * 100.0, color=C_CC, lw=1.1, ls=":", label="Coulomb Counting")
    ax.plot(t_min, soc_ekf * 100.0, color=C_EKF, lw=1.2, ls="--", label="C99 EKF")
    ax.plot(t_min, soc_aekf * 100.0, color=C_AEKF, lw=1.2, label="C99 AEKF")
    ax.set_title(f"(a) Dynamic Tracking — {cycle.name} (Nominal Init)")
    ax.set_ylabel("SOC [%]")
    ax.legend(loc="upper right", fontsize=8.5)

    # (b) 20% initial error recovery
    ax = axes[0, 1]
    ax.plot(t_min, ref, color=C_REF, lw=1.6, label="Reference SOC")
    ax.plot(t_min, init_err_soc_cc * 100.0, color=C_CC, lw=1.1, ls=":", label="Coulomb Counting")
    ax.plot(t_min, init_err_soc_ekf * 100.0, color=C_EKF, lw=1.2, ls="--", label="C99 EKF")
    ax.plot(t_min, init_err_soc_aekf * 100.0, color=C_AEKF, lw=1.2, label="C99 AEKF")
    ax.set_title(f"(b) Convergence under -{init_err_pct:.0f}% Initial SOC Offset")
    ax.set_ylabel("SOC [%]")
    ax.legend(loc="upper right", fontsize=8.5)

    # (c) Nominal error
    ax = axes[1, 0]
    ax.plot(t_min, soc_cc * 100.0 - ref, color=C_CC, lw=1.0, ls=":", label="CC Error")
    ax.plot(t_min, soc_ekf * 100.0 - ref, color=C_EKF, lw=1.1, alpha=0.9, label="EKF Error")
    ax.plot(t_min, soc_aekf * 100.0 - ref, color=C_AEKF, lw=1.1, alpha=0.95, label="AEKF Error")
    ax.axhline(0.0, color=C_REF, lw=0.7)
    ax.axhspan(-2.0, 2.0, color="#10B981", alpha=0.08, label="±2% Band")
    ax.set_title("(c) Estimation Error (Nominal)")
    ax.set_xlabel("Time [min]")
    ax.set_ylabel("SOC Error [%]")
    ax.legend(loc="lower left", fontsize=8.0, ncol=2)

    # (d) 20% initial offset error zoom
    ax = axes[1, 1]
    ax.plot(t_min, init_err_soc_cc * 100.0 - ref, color=C_CC, lw=1.0, ls=":", label="CC Error")
    ax.plot(t_min, init_err_soc_ekf * 100.0 - ref, color=C_EKF, lw=1.1, label="EKF Error")
    ax.plot(t_min, init_err_soc_aekf * 100.0 - ref, color=C_AEKF, lw=1.1, label="AEKF Error")
    ax.axhline(0.0, color=C_REF, lw=0.7)
    ax.axhspan(-2.0, 2.0, color="#10B981", alpha=0.08, label="±2% Band")
    ax.set_title(f"(d) Error Decay from -{init_err_pct:.0f}% Initial Offset")
    ax.set_xlabel("Time [min]")
    ax.set_ylabel("SOC Error [%]")
    ax.legend(loc="lower right", fontsize=8.0, ncol=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_aekf_fault_robustness(
    cycle: DriveCycleData,
    v_corrupted: np.ndarray,
    soc_cc: np.ndarray,
    res_ekf: Dict[str, np.ndarray],
    res_aekf: Dict[str, np.ndarray],
    burst_window_min: tuple[float, float],
    r_fixed_ekf: float,
    out_path: Path,
) -> None:
    """Figure 3: Sensor noise burst + EMI spike + current bias robustness (EKF vs AEKF)."""
    _apply_style()
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 7.8), sharex=True)
    t_min = cycle.time_s / 60.0
    ref = cycle.soc_ref * 100.0
    b0, b1 = burst_window_min

    # (a) Corrupted terminal voltage input
    ax = axes[0]
    ax.axvspan(b0, b1, color="#FEE2E2", alpha=0.55, label="Noise Burst + EMI Spikes Window")
    ax.plot(t_min, v_corrupted, color="#9CA3AF", lw=0.6, alpha=0.85, label="Corrupted Sensor $V_{meas}$")
    ax.plot(t_min, cycle.voltage_v, color=C_REF, lw=1.0, label="Clean Lab Voltage")
    ax.set_title("(a) Injected Instrumentation Faults: Voltage Burst Noise, EMI Spikes & Current Bias")
    ax.set_ylabel("Voltage [V]")
    ax.legend(loc="lower left", fontsize=8.5, ncol=3)

    # (b) SOC error comparison
    ax = axes[1]
    err_cc = soc_cc * 100.0 - ref
    err_ekf = res_ekf["soc"] * 100.0 - ref
    err_aekf = res_aekf["soc"] * 100.0 - ref
    rmse_cc = float(np.sqrt(np.mean(err_cc**2)))
    rmse_ekf = float(np.sqrt(np.mean(err_ekf**2)))
    rmse_aekf = float(np.sqrt(np.mean(err_aekf**2)))

    ax.axvspan(b0, b1, color="#FEE2E2", alpha=0.45)
    ax.plot(t_min, err_cc, color=C_CC, lw=1.0, ls=":", label=f"Coulomb Counting (RMSE={rmse_cc:.2f}%)")
    ax.plot(t_min, err_ekf, color=C_EKF, lw=1.1, alpha=0.88, label=f"Standard C99 EKF (RMSE={rmse_ekf:.2f}%)")
    ax.plot(t_min, err_aekf, color=C_AEKF, lw=1.3, label=f"Adaptive C99 AEKF (RMSE={rmse_aekf:.2f}%)")
    ax.axhline(0.0, color=C_REF, lw=0.7)
    ax.set_title("(b) SOC Estimation Error under Sensor Degradation")
    ax.set_ylabel("SOC Error [%]")
    ax.legend(loc="upper left", fontsize=8.5)

    # (c) Adaptive R_eff online response
    ax = axes[2]
    ax.axvspan(b0, b1, color="#FEE2E2", alpha=0.45)
    ax.semilogy(t_min, res_aekf["r_eff"], color=C_PURPLE, lw=1.0, label="AEKF Adaptive $R_{eff}(k)$ [V²]")
    ax.axhline(r_fixed_ekf, color=C_EKF, lw=1.2, ls="--", label=f"Fixed EKF $R_0 = {r_fixed_ekf:.1e}$ V²")
    ax.set_title("(c) AEKF Real-Time Innovation-Matched Noise Variance Adaptation")
    ax.set_xlabel("Time [min]")
    ax.set_ylabel("$R_{eff}$ [V²] (log)")
    ax.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_embedded_benchmark(
    timing_dict: Dict[str, float],
    ram_dict: Dict[str, int],
    f64_vs_py_diff: np.ndarray,
    f32_vs_f64_diff: np.ndarray,
    time_min: np.ndarray,
    out_path: Path,
) -> None:
    """Figure 4: Embedded C99 feasibility — execution latency, static RAM, & float32 quantization."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))

    # (a) Per-step execution time
    ax = axes[0]
    labels = list(timing_dict.keys())
    vals = [timing_dict[k] for k in labels]
    colors = [C_CC, C_BLUE, C_EKF, C_AEKF][: len(labels)]
    bars = ax.bar(labels, vals, color=colors, width=0.55, edgecolor="#1F2937", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylim(min(vals) * 0.45, max(vals) * 3.5)
    ax.set_title("(a) Per-Step Latency (Log Scale)")
    ax.set_ylabel("Execution Time [µs / step]")
    ax.tick_params(axis="x", rotation=18, labelsize=8.3)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v * 1.25,
            f"{v:.2f} µs",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    # (b) Static RAM footprint
    ax = axes[1]
    r_labels = list(ram_dict.keys())
    r_vals = [ram_dict[k] for k in r_labels]
    bars2 = ax.bar(r_labels, r_vals, color=[C_BLUE, C_AEKF, C_EKF, C_PURPLE][: len(r_labels)], width=0.52, edgecolor="#1F2937", linewidth=0.6)
    ax.set_ylim(0, max(r_vals) * 1.22)
    ax.axhline(2048, color=C_WARN, ls="--", lw=1.0, label="2 KB MCU Budget")
    ax.set_title("(b) Zero-Malloc Static RAM Footprint")
    ax.set_ylabel("Struct Size [Bytes]")
    ax.tick_params(axis="x", rotation=15, labelsize=8.3)
    ax.legend(loc="upper left", fontsize=8.0)
    for bar, v in zip(bars2, r_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 60,
            f"{v} B",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    # (c) Numerical drift: C99 f32 vs f64 & C99 f64 vs Python
    ax = axes[2]
    ax.plot(
        time_min,
        np.abs(f32_vs_f64_diff) * 100.0,
        color=C_AEKF,
        lw=1.0,
        label=f"|C99 f32 - f64| (max={np.max(np.abs(f32_vs_f64_diff))*100:.4f}%)",
    )
    ax.plot(
        time_min,
        np.abs(f64_vs_py_diff) * 100.0,
        color=C_BLUE,
        lw=0.9,
        ls="--",
        label=f"|C99 f64 - Py| (max={np.max(np.abs(f64_vs_py_diff))*100:.1e}%)",
    )
    ax.set_title("(c) SIL Parity & float32 Quantization Drift")
    ax.set_xlabel("Time [min]")
    ax.set_ylabel("Absolute SOC Difference [%]")
    ax.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_nasa_ic_and_soh_rul(
    b0005_table: CellFeatureTable,
    lobo: LOBOResult,
    rul: RULForecastResult,
    out_path: Path,
) -> None:
    """Figure 5: NASA PCoE IC curve aging evolution, LOBO SOH estimation, & GPR RUL CI."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0))

    # (a) IC (dQ/dV) aging evolution for B0005
    ax = axes[0]
    cmap = plt.cm.viridis(np.linspace(0.15, 0.90, len(b0005_table.ic_snapshots)))
    for snap, col in zip(b0005_table.ic_snapshots, cmap):
        ax.plot(
            snap.v_grid,
            snap.dq_dv,
            color=col,
            lw=1.5,
            label=f"Cyc {snap.cycle_idx} (SOH {snap.soh*100:.1f}%)",
        )
    ax.set_title("(a) NASA B0005 IC (dQ/dV) Aging Evolution")
    ax.set_xlabel("Charging Voltage [V]")
    ax.set_ylabel("Incremental Capacity dQ/dV [Ah/V]")
    ax.legend(loc="upper left", fontsize=7.8)

    # (b) Held-out B0005 SOH prediction (LOBO CV)
    ax = axes[1]
    fold = lobo.folds["B0005"]
    cyc = fold.cycles
    y_true = fold.soh_true * 100.0
    y_gpr = fold.preds["GPR"] * 100.0
    y_svr = fold.preds["SVR"] * 100.0
    y_std = fold.gpr_std * 100.0

    ax.fill_between(
        cyc,
        y_gpr - 1.96 * y_std,
        y_gpr + 1.96 * y_std,
        color=C_AEKF,
        alpha=0.20,
        label="GPR 95% CI",
    )
    ax.plot(cyc, y_true, color=C_REF, lw=1.6, label="True SOH")
    ax.plot(cyc, y_svr, color=C_EKF, lw=1.1, ls="--", label=f"SVR (RMSE={fold.metrics['SVR']['rmse_pct']:.2f}%)")
    ax.plot(cyc, y_gpr, color=C_AEKF, lw=1.3, label=f"GPR (RMSE={fold.metrics['GPR']['rmse_pct']:.2f}%)")
    ax.set_title("(b) Leave-One-Battery-Out SOH (Test: B0005)")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("SOH [% of 2.0 Ah]")
    ax.legend(loc="lower left", fontsize=8.0)

    # (c) Online GPR RUL forecast with 95% CI
    ax = axes[2]
    eol_pct = rul.eol_soh * 100.0
    ax.plot(rul.cycles_all, rul.soh_true_all * 100.0, color=C_REF, lw=1.5, label="Actual SOH Trajectory")
    ax.axvline(rul.start_cycle, color=C_BLUE, ls=":", lw=1.2, label=f"Forecast Start (Cyc {rul.start_cycle})")
    ax.axhline(eol_pct, color=C_WARN, ls="--", lw=1.0, label=f"EOL Threshold ({eol_pct:.0f}%)")
    ax.fill_between(
        rul.cycles_future,
        (rul.soh_pred_mean - 1.96 * rul.soh_pred_std) * 100.0,
        (rul.soh_pred_mean + 1.96 * rul.soh_pred_std) * 100.0,
        color=C_PURPLE,
        alpha=0.20,
        label="GPR 95% Forecast CI",
    )
    ax.plot(rul.cycles_future, rul.soh_pred_mean * 100.0, color=C_PURPLE, lw=1.5, label="GPR Extrapolation")
    ax.set_title(f"(c) Online RUL Forecast ({rul.cell_id})")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("SOH [%]")
    ax.text(
        0.04,
        0.12,
        f"True RUL: {rul.true_rul} cyc\nPred RUL: {rul.pred_rul} cyc\n|Error| : {rul.rul_abs_error} cyc",
        transform=ax.transAxes,
        va="bottom",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    ax.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
