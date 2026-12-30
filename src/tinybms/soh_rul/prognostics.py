"""Leave-One-Battery-Out (LOBO) SOH estimation and uncertainty-aware GPR RUL forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct, Matern, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .features import CellFeatureTable, FEATURE_COLUMNS


@dataclass
class LOBOFoldPrediction:
    """Predictions for one held-out test battery."""

    test_cell: str
    cycles: np.ndarray
    soh_true: np.ndarray
    preds: Dict[str, np.ndarray]
    gpr_std: np.ndarray
    metrics: Dict[str, Dict[str, float]]


@dataclass
class LOBOResult:
    """Aggregated Leave-One-Battery-Out SOH benchmark across all cells."""

    folds: Dict[str, LOBOFoldPrediction]
    summary_df: pd.DataFrame


@dataclass
class RULForecastResult:
    """Online GPR remaining-useful-life extrapolation with 95% confidence interval."""

    cell_id: str
    eol_soh: float
    start_cycle: int
    cycles_all: np.ndarray
    soh_true_all: np.ndarray
    cycles_future: np.ndarray
    soh_pred_mean: np.ndarray
    soh_pred_std: np.ndarray
    true_eol_cycle: int
    pred_eol_cycle: int
    true_rul: int
    pred_rul: int
    rul_abs_error: int


def _build_models() -> Dict[str, Pipeline]:
    gpr_kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=2.0, length_scale_bounds=(1e-1, 1e3), nu=1.5)
        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e0))
    )
    return {
        "Ridge": Pipeline(
            [("scaler", StandardScaler()), ("reg", Ridge(alpha=3.0))]
        ),
        "SVR": Pipeline(
            [("scaler", StandardScaler()), ("reg", SVR(C=1.5, epsilon=0.005, kernel="rbf"))]
        ),
        "GPR": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "reg",
                    GaussianProcessRegressor(
                        kernel=gpr_kernel,
                        normalize_y=True,
                        n_restarts_optimizer=3,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def run_lobo_soh_benchmark(
    tables: Dict[str, CellFeatureTable]
) -> LOBOResult:
    """Run strict Leave-One-Battery-Out cross-validation across NASA cells."""
    cell_ids = list(tables.keys())
    folds: Dict[str, LOBOFoldPrediction] = {}
    summary_rows: List[Dict[str, object]] = []

    for test_cid in cell_ids:
        train_dfs = [tables[c].df for c in cell_ids if c != test_cid]
        train_df = pd.concat(train_dfs, ignore_index=True)
        test_df = tables[test_cid].df.reset_index(drop=True)

        X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        y_train = train_df["soh"].to_numpy(dtype=np.float64)
        X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        y_test = test_df["soh"].to_numpy(dtype=np.float64)
        cycles = test_df["cycle_idx"].to_numpy(dtype=np.int64)

        models = _build_models()
        preds: Dict[str, np.ndarray] = {}
        metrics: Dict[str, Dict[str, float]] = {}
        gpr_std = np.zeros_like(y_test)

        for name, pipe in models.items():
            pipe.fit(X_train, y_train)
            if name == "GPR":
                X_test_scaled = pipe.named_steps["scaler"].transform(X_test)
                y_pred, y_std = pipe.named_steps["reg"].predict(X_test_scaled, return_std=True)
                gpr_std = np.asarray(y_std, dtype=np.float64)
            else:
                y_pred = pipe.predict(X_test)
            y_pred = np.asarray(y_pred, dtype=np.float64)
            preds[name] = y_pred

            rmse_pct = float(root_mean_squared_error(y_test, y_pred) * 100.0)
            mae_pct = float(mean_absolute_error(y_test, y_pred) * 100.0)
            r2 = float(r2_score(y_test, y_pred))
            row = {
                "test_cell": test_cid,
                "model": name,
                "rmse_pct": rmse_pct,
                "mae_pct": mae_pct,
                "r2": r2,
            }
            if name == "GPR":
                lo = y_pred - 1.96 * gpr_std
                hi = y_pred + 1.96 * gpr_std
                picp = float(np.mean((y_test >= lo) & (y_test <= hi)) * 100.0)
                row["ci95_coverage_pct"] = picp
                metrics[name] = {
                    "rmse_pct": rmse_pct,
                    "mae_pct": mae_pct,
                    "r2": r2,
                    "ci95_coverage_pct": picp,
                }
            else:
                row["ci95_coverage_pct"] = np.nan
                metrics[name] = {"rmse_pct": rmse_pct, "mae_pct": mae_pct, "r2": r2}
            summary_rows.append(row)

        folds[test_cid] = LOBOFoldPrediction(
            test_cell=test_cid,
            cycles=cycles,
            soh_true=y_test,
            preds=preds,
            gpr_std=gpr_std,
            metrics=metrics,
        )

    return LOBOResult(folds=folds, summary_df=pd.DataFrame(summary_rows))


def _first_crossing_cycle(cycles: np.ndarray, soh: np.ndarray, threshold: float) -> int:
    below = np.where(soh <= threshold)[0]
    if len(below) > 0:
        return int(cycles[int(below[0])])
    return int(cycles[-1])


def run_rul_forecast(
    fold: LOBOFoldPrediction,
    start_cycle: int = 70,
    eol_soh: float = 0.72,
    use_gpr_estimated_history: bool = True,
) -> RULForecastResult:
    """Forecast remaining useful life (RUL) via detrended linear-degradation + GPR residual."""
    cycles = fold.cycles
    soh_true = fold.soh_true
    soh_obs = fold.preds["GPR"] if use_gpr_estimated_history else soh_true

    hist_mask = cycles <= start_cycle
    t_hist = cycles[hist_mask].astype(np.float64)
    y_hist = soh_obs[hist_mask].astype(np.float64)

    # 1. Exponentially weighted linear degradation trend (tracks post-knee aging slope)
    weights = np.exp((t_hist - t_hist[-1]) / 30.0)
    slope, intercept = np.polyfit(t_hist, y_hist, deg=1, w=np.sqrt(weights))
    # Enforce physical monotonic capacity fade (slope <= -1e-4 / cycle)
    slope = min(float(slope), -1e-4)
    y_lin_hist = slope * t_hist + intercept
    y_res_hist = y_hist - y_lin_hist

    # 2. Model residual autocorrelation & epistemic uncertainty growth via GPR
    kernel = (
        ConstantKernel(1e-3, (1e-6, 1.0)) * RBF(length_scale=1.5, length_scale_bounds=(0.2, 10.0))
        + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-6, 5e-2))
    )
    scaler = StandardScaler()
    X_hist_s = scaler.fit_transform(t_hist.reshape(-1, 1))
    gpr = GaussianProcessRegressor(
        kernel=kernel, normalize_y=False, n_restarts_optimizer=3, random_state=42
    )
    gpr.fit(X_hist_s, y_res_hist)

    max_cycle = int(max(cycles[-1], start_cycle + 120))
    cycles_future = np.arange(start_cycle, max_cycle + 1, dtype=np.int64)
    X_fut_s = scaler.transform(cycles_future.reshape(-1, 1).astype(np.float64))
    res_mean, res_std = gpr.predict(X_fut_s, return_std=True)
    # Propagate trend-slope uncertainty linearly with forecast horizon
    horizon = np.maximum(cycles_future.astype(np.float64) - start_cycle, 0.0)
    slope_se = float(np.std(y_res_hist)) / max(float(np.std(t_hist)) * np.sqrt(len(t_hist)), 1.0)
    y_mean = (slope * cycles_future.astype(np.float64) + intercept) + np.asarray(res_mean, dtype=np.float64)
    y_std = np.sqrt(np.asarray(res_std, dtype=np.float64) ** 2 + (horizon * slope_se) ** 2)

    true_eol = _first_crossing_cycle(cycles, soh_true, eol_soh)
    pred_eol = _first_crossing_cycle(cycles_future, y_mean, eol_soh)
    true_rul = max(true_eol - start_cycle, 0)
    pred_rul = max(pred_eol - start_cycle, 0)

    return RULForecastResult(
        cell_id=fold.test_cell,
        eol_soh=eol_soh,
        start_cycle=start_cycle,
        cycles_all=cycles,
        soh_true_all=soh_true,
        cycles_future=cycles_future,
        soh_pred_mean=y_mean,
        soh_pred_std=y_std,
        true_eol_cycle=true_eol,
        pred_eol_cycle=pred_eol,
        true_rul=true_rul,
        pred_rul=pred_rul,
        rul_abs_error=abs(pred_rul - true_rul),
    )
