"""Master benchmark runner executing all 5 TinyBMS-SIL experiments end-to-end.

Outputs:
  - results/ecm_params_lg_hg2.json         : Identified 2-RC + OCV LUT parameters
  - results/experiment_summary.json        : All quantitative metrics for tables & README
  - results/summary_tables.md              : Ready-to-paste Markdown metrics tables
  - docs/assets/fig1_ecm_identification.png
  - docs/assets/fig2_dynamic_soc_tracking.png
  - docs/assets/fig3_fault_robustness_aekf.png
  - docs/assets/fig4_embedded_c99_benchmark.png
  - docs/assets/fig5_nasa_ic_soh_rul.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tinybms.datasets.loaders import load_lg_hg2_profile, load_nasa_fleet
from tinybms.identification.ecm_id import identify_2rc_ecm, save_ecm_json
from tinybms.reference.ekf_ref import AEKFConfig, PythonAEKF, PythonEKF, coulomb_counting
from tinybms.sil_bridge.c_bridge import load_native_core
from tinybms.sil_bridge.fault_injector import SensorFaultProfile, inject_sensor_faults
from tinybms.soh_rul.features import extract_fleet_features
from tinybms.soh_rul.prognostics import run_lobo_soh_benchmark, run_rul_forecast
from tinybms.viz.paper_plots import (
    plot_aekf_fault_robustness,
    plot_dynamic_soc_comparison,
    plot_ecm_identification,
    plot_embedded_benchmark,
    plot_nasa_ic_and_soh_rul,
)

RESULTS_DIR = REPO_ROOT / "results"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"


def _soc_metrics(soc_est: np.ndarray, soc_ref: np.ndarray) -> Dict[str, float]:
    err_pct = (soc_est - soc_ref) * 100.0
    return {
        "rmse_pct": float(np.sqrt(np.mean(err_pct**2))),
        "mae_pct": float(np.mean(np.abs(err_pct))),
        "max_err_pct": float(np.max(np.abs(err_pct))),
    }


def _convergence_time_s(
    soc_est: np.ndarray, soc_ref: np.ndarray, time_s: np.ndarray, tol_pct: float = 2.0
) -> float | None:
    """First time when |error| stays <= tol_pct for at least 30 consecutive samples."""
    err_pct = np.abs(soc_est - soc_ref) * 100.0
    n = len(err_pct)
    streak = 30
    for k in range(0, max(1, n - streak)):
        if np.all(err_pct[k : k + streak] <= tol_pct):
            return float(time_s[k] - time_s[0])
    return None


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [1/5] Loading LG 18650HG2 dynamic drive cycles & identifying 2-RC ECM ===")
    udds_25c = load_lg_hg2_profile("udds_25c")
    us06_10c = load_lg_hg2_profile("us06_10c")
    us06_25c = load_lg_hg2_profile("us06_25c")

    id_res = identify_2rc_ecm(udds_25c, stride=2, n_knots=15)
    params = id_res.params
    save_ecm_json(params, RESULTS_DIR / "ecm_params_lg_hg2.json")
    print(
        f"  Identified 2-RC: R0={params.r0*1000:.2f} mOhm, "
        f"R1={params.r1*1000:.2f} mOhm (tau1={params.r1*params.c1:.1f}s), "
        f"R2={params.r2*1000:.2f} mOhm (tau2={params.r2*params.c2:.1f}s) | "
        f"Fit RMSE={id_res.v_rmse_mv:.2f} mV, MAE={id_res.v_mae_mv:.2f} mV"
    )
    plot_ecm_identification(udds_25c, id_res, ASSETS_DIR / "fig1_ecm_identification.png")

    native_f64 = load_native_core("f64")
    native_f32 = load_native_core("f32")

    # Shared EKF/AEKF baseline tuning
    p0_nom = (5e-3, 1e-4, 1e-4)
    p0_err = (5e-2, 1e-4, 1e-4)
    q_nom = (2e-6, 1e-6, 1e-6)
    r_nom = 4e-4
    aekf_cfg = AEKFConfig(
        window_size=30,
        alpha_r=0.10,
        alpha_q=0.015,
        r_min=1e-5,
        r_max=0.5,
        q_soc_min=1e-8,
        q_soc_max=1e-3,
        outlier_gate=3.2,
    )

    print("=== [2/5] Exp 1 & 2: Dynamic drive-cycle tracking & -20% initial SOC recovery ===")
    exp1_results = {}
    for key, cyc in (("udds_25c", udds_25c), ("us06_25c", us06_25c), ("us06_10c", us06_10c)):
        p_cyc = params
        p_cyc_copy = type(params)(
            q_nom_ah=cyc.q_nom_ah,
            eta_coulomb=p_cyc.eta_coulomb,
            r0=p_cyc.r0,
            r1=p_cyc.r1,
            c1=p_cyc.c1,
            r2=p_cyc.r2,
            c2=p_cyc.c2,
            ocv_soc=p_cyc.ocv_soc,
            ocv_v=p_cyc.ocv_v,
        )
        init_true = float(cyc.soc_ref[0])
        init_off = max(0.05, init_true - 0.20)

        cc_nom = coulomb_counting(cyc.current_a, cyc.dt_s, cyc.q_nom_ah, init_true)
        ekf_nom = native_f64.run_ekf(
            p_cyc_copy, cyc.current_a, cyc.voltage_v, cyc.dt_s, init_true, p0_nom, q_nom, r_nom
        )
        aekf_nom = native_f64.run_aekf(
            p_cyc_copy, cyc.current_a, cyc.voltage_v, cyc.dt_s, init_true, p0_nom, q_nom, r_nom, aekf_cfg
        )

        cc_off = coulomb_counting(cyc.current_a, cyc.dt_s, cyc.q_nom_ah, init_off)
        ekf_off = native_f64.run_ekf(
            p_cyc_copy, cyc.current_a, cyc.voltage_v, cyc.dt_s, init_off, p0_err, q_nom, r_nom
        )
        aekf_off = native_f64.run_aekf(
            p_cyc_copy, cyc.current_a, cyc.voltage_v, cyc.dt_s, init_off, p0_err, q_nom, r_nom, aekf_cfg
        )

        exp1_results[key] = {
            "name": cyc.name,
            "n_samples": len(cyc.time_s),
            "nominal": {
                "cc": _soc_metrics(cc_nom, cyc.soc_ref),
                "ekf": _soc_metrics(ekf_nom["soc"], cyc.soc_ref),
                "aekf": _soc_metrics(aekf_nom["soc"], cyc.soc_ref),
            },
            "init_offset_20pct": {
                "cc": _soc_metrics(cc_off, cyc.soc_ref),
                "ekf": {
                    **_soc_metrics(ekf_off["soc"], cyc.soc_ref),
                    "conv_time_2pct_s": _convergence_time_s(ekf_off["soc"], cyc.soc_ref, cyc.time_s, 2.0),
                },
                "aekf": {
                    **_soc_metrics(aekf_off["soc"], cyc.soc_ref),
                    "conv_time_2pct_s": _convergence_time_s(aekf_off["soc"], cyc.soc_ref, cyc.time_s, 2.0),
                },
            },
        }
        print(
            f"  {cyc.name} | Nominal RMSE -> CC:{exp1_results[key]['nominal']['cc']['rmse_pct']:.2f}%, "
            f"EKF:{exp1_results[key]['nominal']['ekf']['rmse_pct']:.2f}%, "
            f"AEKF:{exp1_results[key]['nominal']['aekf']['rmse_pct']:.2f}% | "
            f"-20% Offset RMSE -> CC:{exp1_results[key]['init_offset_20pct']['cc']['rmse_pct']:.2f}%, "
            f"EKF:{exp1_results[key]['init_offset_20pct']['ekf']['rmse_pct']:.2f}%, "
            f"AEKF:{exp1_results[key]['init_offset_20pct']['aekf']['rmse_pct']:.2f}%"
        )

        if key == "udds_25c":
            plot_dynamic_soc_comparison(
                cyc,
                cc_nom,
                ekf_nom["soc"],
                aekf_nom["soc"],
                cc_off,
                ekf_off["soc"],
                aekf_off["soc"],
                20.0,
                ASSETS_DIR / "fig2_dynamic_soc_tracking.png",
            )

    print("=== [3/5] Exp 3: Sensor fault robustness (burst noise + EMI spikes + current bias) ===")
    fault_profile = SensorFaultProfile(
        v_noise_std_v=0.005,
        v_burst_start_frac=0.30,
        v_burst_end_frac=0.72,
        v_burst_std_v=0.085,
        v_spike_prob=0.015,
        v_spike_amp_v=0.45,
        i_bias_a=0.080,
        seed=42,
    )
    i_bad, v_bad = inject_sensor_faults(udds_25c.current_a, udds_25c.voltage_v, fault_profile)
    init_f = float(udds_25c.soc_ref[0])
    cc_fault = coulomb_counting(i_bad, udds_25c.dt_s, udds_25c.q_nom_ah, init_f)
    ekf_fault = native_f64.run_ekf(params, i_bad, v_bad, udds_25c.dt_s, init_f, p0_nom, q_nom, r_nom)
    aekf_fault = native_f64.run_aekf(
        params, i_bad, v_bad, udds_25c.dt_s, init_f, p0_nom, q_nom, r_nom, aekf_cfg
    )
    exp3_results = {
        "cc": _soc_metrics(cc_fault, udds_25c.soc_ref),
        "ekf": _soc_metrics(ekf_fault["soc"], udds_25c.soc_ref),
        "aekf": _soc_metrics(aekf_fault["soc"], udds_25c.soc_ref),
    }
    ekf_r = exp3_results["ekf"]["rmse_pct"]
    aekf_r = exp3_results["aekf"]["rmse_pct"]
    cc_r = exp3_results["cc"]["rmse_pct"]
    exp3_results["aekf_vs_ekf_rmse_reduction_pct"] = float((ekf_r - aekf_r) / ekf_r * 100.0)
    exp3_results["aekf_vs_cc_rmse_reduction_pct"] = float((cc_r - aekf_r) / cc_r * 100.0)
    print(
        f"  Fault Robustness RMSE -> CC:{cc_r:.2f}%, EKF:{ekf_r:.2f}%, AEKF:{aekf_r:.2f}% "
        f"(AEKF cuts EKF error by {exp3_results['aekf_vs_ekf_rmse_reduction_pct']:.1f}%)"
    )

    t_min_udds = udds_25c.time_s / 60.0
    b0 = float(t_min_udds[int(0.30 * len(t_min_udds))])
    b1 = float(t_min_udds[int(0.72 * len(t_min_udds))])
    plot_aekf_fault_robustness(
        udds_25c,
        v_bad,
        cc_fault,
        ekf_fault,
        aekf_fault,
        (b0, b1),
        r_nom,
        ASSETS_DIR / "fig3_fault_robustness_aekf.png",
    )

    print("=== [4/5] Exp 4: Embedded C99 SIL parity, latency, RAM & float32 quantization ===")
    # Time Python reference AEKF on full 15,965-step UDDS
    t0 = time.perf_counter()
    py_aekf_res = PythonAEKF(params, float(udds_25c.soc_ref[0]) - 0.20, p0_err, q_nom, r_nom, aekf_cfg).run_batch(
        udds_25c.current_a, udds_25c.voltage_v, udds_25c.dt_s
    )
    py_us = (time.perf_counter() - t0) / len(udds_25c.time_s) * 1e6

    # Average C99 timing across 5 warm runs for stable microsecond measurement
    c64_ekf_times, c64_aekf_times, c32_aekf_times = [], [], []
    for _ in range(5):
        r1 = native_f64.run_ekf(
            params, udds_25c.current_a, udds_25c.voltage_v, udds_25c.dt_s, float(udds_25c.soc_ref[0]) - 0.20, p0_err, q_nom, r_nom
        )
        r2 = native_f64.run_aekf(
            params, udds_25c.current_a, udds_25c.voltage_v, udds_25c.dt_s, float(udds_25c.soc_ref[0]) - 0.20, p0_err, q_nom, r_nom, aekf_cfg
        )
        r3 = native_f32.run_aekf(
            params, udds_25c.current_a, udds_25c.voltage_v, udds_25c.dt_s, float(udds_25c.soc_ref[0]) - 0.20, p0_err, q_nom, r_nom, aekf_cfg
        )
        c64_ekf_times.append(float(r1["us_per_step"]))
        c64_aekf_times.append(float(r2["us_per_step"]))
        c32_aekf_times.append(float(r3["us_per_step"]))

    c64_aekf_res = r2
    c32_aekf_res = r3
    f64_vs_py = c64_aekf_res["soc"] - py_aekf_res["soc"]
    f32_vs_f64 = c32_aekf_res["soc"] - c64_aekf_res["soc"]

    fp64 = native_f64.memory_footprint_bytes()
    fp32 = native_f32.memory_footprint_bytes()

    exp4_results = {
        "python_aekf_us_per_step": float(py_us),
        "c99_f64_ekf_us_per_step": float(np.median(c64_ekf_times)),
        "c99_f64_aekf_us_per_step": float(np.median(c64_aekf_times)),
        "c99_f32_aekf_us_per_step": float(np.median(c32_aekf_times)),
        "speedup_c99_f32_vs_python": float(py_us / np.median(c32_aekf_times)),
        "max_abs_diff_c99_f64_vs_py": float(np.max(np.abs(f64_vs_py))),
        "max_abs_diff_c99_f32_vs_f64": float(np.max(np.abs(f32_vs_f64))),
        "rmse_diff_c99_f32_vs_f64_pct": float(np.sqrt(np.mean(f32_vs_f64**2)) * 100.0),
        "ram_bytes_f32_ekf": fp32["ekf_struct_bytes"],
        "ram_bytes_f32_aekf": fp32["aekf_struct_bytes"],
        "ram_bytes_f64_ekf": fp64["ekf_struct_bytes"],
        "ram_bytes_f64_aekf": fp64["aekf_struct_bytes"],
    }
    print(
        f"  C99 Parity max|f64-Py|={exp4_results['max_abs_diff_c99_f64_vs_py']:.2e} | "
        f"max|f32-f64|={exp4_results['max_abs_diff_c99_f32_vs_f64']*100:.4f}% | "
        f"Latency Py={py_us:.2f}us vs C99-f32={exp4_results['c99_f32_aekf_us_per_step']:.2f}us "
        f"({exp4_results['speedup_c99_f32_vs_python']:.0f}x faster) | "
        f"RAM(f32 AEKF)={fp32['aekf_struct_bytes']} B"
    )

    plot_embedded_benchmark(
        {
            "Python AEKF": exp4_results["python_aekf_us_per_step"],
            "C99 f64 EKF": exp4_results["c99_f64_ekf_us_per_step"],
            "C99 f64 AEKF": exp4_results["c99_f64_aekf_us_per_step"],
            "C99 f32 AEKF": exp4_results["c99_f32_aekf_us_per_step"],
        },
        {
            "f32 EKF": fp32["ekf_struct_bytes"],
            "f32 AEKF": fp32["aekf_struct_bytes"],
            "f64 EKF": fp64["ekf_struct_bytes"],
            "f64 AEKF": fp64["aekf_struct_bytes"],
        },
        f64_vs_py,
        f32_vs_f64,
        t_min_udds,
        ASSETS_DIR / "fig4_embedded_c99_benchmark.png",
    )

    print("=== [5/5] Exp 5: NASA PCoE IC health features + Leave-One-Battery-Out SOH & RUL ===")
    fleet = load_nasa_fleet()
    tables = extract_fleet_features(fleet)
    lobo = run_lobo_soh_benchmark(tables)

    # Online RUL forecast on B0005 and B0006 (EOL = 72% of 2.0 Ah = 1.44 Ah)
    rul_b0005 = run_rul_forecast(lobo.folds["B0005"], start_cycle=70, eol_soh=0.72)
    rul_b0006 = run_rul_forecast(lobo.folds["B0006"], start_cycle=60, eol_soh=0.72)
    rul_b0018 = run_rul_forecast(lobo.folds["B0018"], start_cycle=50, eol_soh=0.72)

    lobo_summary_by_model = (
        lobo.summary_df.groupby("model")[["rmse_pct", "mae_pct", "r2", "ci95_coverage_pct"]]
        .mean()
        .to_dict(orient="index")
    )
    print("  LOBO SOH mean metrics across B0005/B0006/B0007/B0018:")
    for m, d in lobo_summary_by_model.items():
        print(f"    {m:6s}: RMSE={d['rmse_pct']:.2f}%, MAE={d['mae_pct']:.2f}%, R2={d['r2']:.4f}, 95%CI={d['ci95_coverage_pct']}")
    print(
        f"  RUL Forecast (EOL=72%): B0005 true={rul_b0005.true_rul} vs pred={rul_b0005.pred_rul} (err={rul_b0005.rul_abs_error} cyc) | "
        f"B0006 true={rul_b0006.true_rul} vs pred={rul_b0006.pred_rul} (err={rul_b0006.rul_abs_error} cyc) | "
        f"B0018 true={rul_b0018.true_rul} vs pred={rul_b0018.pred_rul} (err={rul_b0018.rul_abs_error} cyc)"
    )

    plot_nasa_ic_and_soh_rul(
        tables["B0005"], lobo, rul_b0005, ASSETS_DIR / "fig5_nasa_ic_soh_rul.png"
    )

    summary = {
        "ecm_identification": {
            "dataset": udds_25c.name,
            "q_nom_ah": params.q_nom_ah,
            "r0_mohm": params.r0 * 1000.0,
            "r1_mohm": params.r1 * 1000.0,
            "tau1_s": params.r1 * params.c1,
            "r2_mohm": params.r2 * 1000.0,
            "tau2_s": params.r2 * params.c2,
            "v_rmse_mv": id_res.v_rmse_mv,
            "v_mae_mv": id_res.v_mae_mv,
        },
        "exp1_exp2_dynamic_soc": exp1_results,
        "exp3_fault_robustness": exp3_results,
        "exp4_embedded_c99": exp4_results,
        "exp5_nasa_soh_lobo_mean": lobo_summary_by_model,
        "exp5_nasa_soh_per_cell": lobo.summary_df.to_dict(orient="records"),
        "exp5_nasa_rul": {
            r.cell_id: {
                "start_cycle": r.start_cycle,
                "eol_soh": r.eol_soh,
                "true_eol_cycle": r.true_eol_cycle,
                "pred_eol_cycle": r.pred_eol_cycle,
                "true_rul": r.true_rul,
                "pred_rul": r.pred_rul,
                "rul_abs_error": r.rul_abs_error,
            }
            for r in (rul_b0005, rul_b0006, rul_b0018)
        },
    }
    (RESULTS_DIR / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nAll 5 experiments completed! Summary saved to {RESULTS_DIR / 'experiment_summary.json'}")


if __name__ == "__main__":
    main()
