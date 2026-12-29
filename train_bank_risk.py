"""Train, tune, and fairly evaluate NPL_Ratio regression models for FinGuard Recon AI.

Dataset: data/Sri Lanka Bank Performance Data.csv (24 annual observations, 1998-2021)
Target:  NPL_Ratio (Non-Performing Loan Ratio, %)
Models:
  1. Baseline:   Ridge Regression (StandardScaler + Ridge)
  2. Advanced 1: Regularized GradientBoostingRegressor (scikit-learn fallback; shallow depth, low LR, subsampling)
  3. Advanced 2: StackingRegressor (ExtraTreesRegressor + Ridge base, Ridge meta-learner)

Evaluation:
  - Primary:   Leave-One-Out Cross-Validation (LOOCV) - suited for n=24
  - Secondary: 5-split expanding-window TimeSeriesSplit (temporal check)

Outputs:
  - models/finguard_npl_model.joblib
  - models/npl_model_metrics.json
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, TimeSeriesSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/Sri Lanka Bank Performance Data.csv")
MODELS_DIR = Path("models")
MODEL_OUT_PATH = MODELS_DIR / "finguard_npl_model.joblib"
METRICS_OUT_PATH = MODELS_DIR / "npl_model_metrics.json"

TARGET_COLUMN = "NPL_Ratio"
FEATURE_COLUMNS: List[str] = [
    "Log_Total_Assets",
    "Capital_Adequacy",
    "Credit_Deposit_Ratio",
    "Efficiency_Ratio",
    "Interest_Margin",
    "ROA_After_Tax",
]

RISK_THRESHOLDS = {
    "low_max": 6.0,       # Low: < 6%
    "moderate_max": 10.0, # Moderate: 6% - 10%, Elevated: > 10%
}

RANDOM_STATE = 42


def classify_risk_tier(npl_value: float) -> str:
    if npl_value < RISK_THRESHOLDS["low_max"]:
        return "LOW"
    if npl_value <= RISK_THRESHOLDS["moderate_max"]:
        return "MODERATE"
    return "ELEVATED"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def evaluate_loocv(estimator: Any, X: pd.DataFrame, y: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    loo = LeaveOneOut()
    preds = cross_val_predict(clone(estimator), X, y, cv=loo, n_jobs=1)
    return compute_metrics(y, preds), preds


def evaluate_time_series(
    estimator: Any, X: pd.DataFrame, y: np.ndarray, years: np.ndarray, n_splits: int = 5
) -> Tuple[Dict[str, float], List[Dict[str, Any]], List[Dict[str, float]]]:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    y_true_all: List[float] = []
    y_pred_all: List[float] = []
    ts_records: List[Dict[str, Any]] = []
    fold_metrics: List[Dict[str, float]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        model = clone(estimator)
        model.fit(X.iloc[train_idx], y[train_idx])
        fold_preds = model.predict(X.iloc[test_idx])

        y_fold_true = y[test_idx]
        m = compute_metrics(y_fold_true, fold_preds)
        fold_metrics.append(
            {
                "fold": fold_idx,
                "train_years": f"{int(years[train_idx[0]])}-{int(years[train_idx[-1]])}",
                "test_years": f"{int(years[test_idx[0]])}-{int(years[test_idx[-1]])}",
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                **m,
            }
        )

        for idx, pred_val in zip(test_idx, fold_preds):
            y_true_all.append(float(y[idx]))
            y_pred_all.append(float(pred_val))
            ts_records.append(
                {
                    "fold": fold_idx,
                    "year": int(years[idx]),
                    "actual": round(float(y[idx]), 4),
                    "predicted": round(float(pred_val), 4),
                }
            )

    overall = compute_metrics(np.array(y_true_all), np.array(y_pred_all))
    return overall, ts_records, fold_metrics


def tune_ridge(X: pd.DataFrame, y: np.ndarray) -> Tuple[Any, Dict[str, Any], Dict[str, float], np.ndarray]:
    alphas = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    best_rmse = float("inf")
    best_alpha = None
    best_metrics: Dict[str, float] = {}
    best_preds = np.array([])
    best_est = None

    for alpha in alphas:
        est = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=alpha)),
            ]
        )
        metrics, preds = evaluate_loocv(est, X, y)
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_alpha = alpha
            best_metrics = metrics
            best_preds = preds
            best_est = est

    return best_est, {"alpha": best_alpha}, best_metrics, best_preds


def tune_gbr(X: pd.DataFrame, y: np.ndarray) -> Tuple[Any, Dict[str, Any], Dict[str, float], np.ndarray]:
    param_grid = [
        {
            "max_depth": depth,
            "min_samples_leaf": msl,
            "learning_rate": lr,
            "n_estimators": n_est,
            "subsample": sub,
        }
        for depth in [1, 2, 3]
        for msl in [2, 3]
        for lr in [0.03, 0.05]
        for n_est in [100]
        for sub in [0.8]
    ]

    best_rmse = float("inf")
    best_params: Dict[str, Any] = {}
    best_metrics: Dict[str, float] = {}
    best_preds = np.array([])
    best_est = None

    print(f"Tuning GradientBoostingRegressor across {len(param_grid)} regularized configs via LOOCV...", flush=True)
    for params in param_grid:
        est = Pipeline(
            [
                (
                    "model",
                    GradientBoostingRegressor(
                        loss="squared_error",
                        random_state=RANDOM_STATE,
                        **params,
                    ),
                )
            ]
        )
        metrics, preds = evaluate_loocv(est, X, y)
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_params = params
            best_metrics = metrics
            best_preds = preds
            best_est = est

    return best_est, best_params, best_metrics, best_preds


def tune_stacking(X: pd.DataFrame, y: np.ndarray) -> Tuple[Any, Dict[str, Any], Dict[str, float], np.ndarray]:
    param_grid = [
        {
            "et_max_depth": md,
            "et_min_samples_leaf": msl,
            "meta_alpha": ma,
        }
        for md in [2, 3]
        for msl in [2, 3]
        for ma in [1.0, 5.0]
    ]

    best_rmse = float("inf")
    best_params: Dict[str, Any] = {}
    best_metrics: Dict[str, float] = {}
    best_preds = np.array([])
    best_est = None

    print(f"Tuning StackingRegressor across {len(param_grid)} regularized configs via LOOCV...", flush=True)
    for params in param_grid:
        base_estimators = [
            (
                "extra_trees",
                ExtraTreesRegressor(
                    n_estimators=30,
                    max_depth=params["et_max_depth"],
                    min_samples_leaf=params["et_min_samples_leaf"],
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
            (
                "ridge_base",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("ridge", Ridge(alpha=10.0)),
                    ]
                ),
            ),
        ]
        est = Pipeline(
            [
                (
                    "model",
                    StackingRegressor(
                        estimators=base_estimators,
                        final_estimator=Ridge(alpha=params["meta_alpha"]),
                        cv=3,
                        passthrough=False,
                    ),
                )
            ]
        )
        metrics, preds = evaluate_loocv(est, X, y)
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_params = params
            best_metrics = metrics
            best_preds = preds
            best_est = est

    return best_est, best_params, best_metrics, best_preds


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH).sort_values("Year").reset_index(drop=True)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].to_numpy(dtype=float)
    years = df["Year"].to_numpy(dtype=int)

    print(f"Loaded {DATA_PATH} | Shape: {df.shape} | Years: {years[0]}-{years[-1]}")
    print(f"Target: {TARGET_COLUMN} | Features ({len(FEATURE_COLUMNS)}): {FEATURE_COLUMNS}")
    print("-" * 78)

    # 1. Baseline: Ridge
    ridge_est, ridge_params, ridge_loocv, ridge_loocv_preds = tune_ridge(X, y)
    ridge_ts, ridge_ts_records, ridge_ts_folds = evaluate_time_series(ridge_est, X, y, years, n_splits=5)

    # 2. Advanced 1: Regularized Gradient Boosting
    gbr_est, gbr_params, gbr_loocv, gbr_loocv_preds = tune_gbr(X, y)
    gbr_ts, gbr_ts_records, gbr_ts_folds = evaluate_time_series(gbr_est, X, y, years, n_splits=5)

    # 3. Advanced 2: StackingRegressor (ExtraTrees + Ridge meta-learner)
    stack_est, stack_params, stack_loocv, stack_loocv_preds = tune_stacking(X, y)
    stack_ts, stack_ts_records, stack_ts_folds = evaluate_time_series(stack_est, X, y, years, n_splits=5)

    results = {
        "Ridge Regression (Baseline)": {
            "estimator": ridge_est,
            "best_params": ridge_params,
            "loocv": ridge_loocv,
            "loocv_predictions": [round(float(v), 4) for v in ridge_loocv_preds],
            "time_series_split": ridge_ts,
            "time_series_predictions": ridge_ts_records,
            "time_series_folds": ridge_ts_folds,
        },
        "Gradient Boosting (Regularized)": {
            "estimator": gbr_est,
            "best_params": gbr_params,
            "loocv": gbr_loocv,
            "loocv_predictions": [round(float(v), 4) for v in gbr_loocv_preds],
            "time_series_split": gbr_ts,
            "time_series_predictions": gbr_ts_records,
            "time_series_folds": gbr_ts_folds,
        },
        "Stacking Ensemble (ExtraTrees + Ridge)": {
            "estimator": stack_est,
            "best_params": stack_params,
            "loocv": stack_loocv,
            "loocv_predictions": [round(float(v), 4) for v in stack_loocv_preds],
            "time_series_split": stack_ts,
            "time_series_predictions": stack_ts_records,
            "time_series_folds": stack_ts_folds,
        },
    }

    # Select best model honestly based on LOOCV RMSE
    best_model_name = min(results.keys(), key=lambda name: results[name]["loocv"]["rmse"])
    best_info = results[best_model_name]

    # Fit best model on full dataset for deployment inference
    best_pipeline = clone(best_info["estimator"])
    best_pipeline.fit(X, y)

    # Compute per-feature stats for Z-score deviation explainability
    feature_stats: Dict[str, Dict[str, float]] = {}
    for col in FEATURE_COLUMNS:
        series = df[col].astype(float)
        std_val = float(series.std(ddof=1))
        feature_stats[col] = {
            "mean": round(float(series.mean()), 4),
            "std": round(std_val if std_val > 1e-9 else 1.0, 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "median": round(float(series.median()), 4),
        }

    # Extract Ridge coefficients if Ridge won (handy for interpretability)
    model_coefficients: Dict[str, float] = {}
    fitted_ridge = clone(ridge_est)
    fitted_ridge.fit(X, y)
    for col, coef in zip(FEATURE_COLUMNS, fitted_ridge.named_steps["model"].coef_):
        model_coefficients[col] = round(float(coef), 4)

    # Historical summary stats & tier counts
    tier_counts = {"LOW": 0, "MODERATE": 0, "ELEVATED": 0}
    for val in y:
        tier_counts[classify_risk_tier(float(val))] += 1

    historical_summary = {
        "n_years": int(len(df)),
        "start_year": int(years[0]),
        "end_year": int(years[-1]),
        "mean_npl": round(float(np.mean(y)), 4),
        "std_npl": round(float(np.std(y, ddof=1)), 4),
        "min_npl": round(float(np.min(y)), 4),
        "max_npl": round(float(np.max(y)), 4),
        "median_npl": round(float(np.median(y)), 4),
        "latest_year": int(years[-1]),
        "latest_npl": round(float(y[-1]), 4),
        "latest_risk_tier": classify_risk_tier(float(y[-1])),
        "risk_tier_counts": tier_counts,
    }

    historical_series = [
        {
            "Year": int(row["Year"]),
            "NPL_Ratio": round(float(row["NPL_Ratio"]), 2),
            "ROA_After_Tax": round(float(row["ROA_After_Tax"]), 2),
            "Log_Total_Assets": round(float(row["Log_Total_Assets"]), 2),
            "Capital_Adequacy": round(float(row["Capital_Adequacy"]), 2),
            "Credit_Deposit_Ratio": round(float(row["Credit_Deposit_Ratio"]), 2),
            "Efficiency_Ratio": round(float(row["Efficiency_Ratio"]), 2),
            "Interest_Margin": round(float(row["Interest_Margin"]), 2),
            "risk_tier": classify_risk_tier(float(row["NPL_Ratio"])),
        }
        for _, row in df.iterrows()
    ]

    # Save model bundle
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_bundle = {
        "pipeline": best_pipeline,
        "model_name": best_model_name,
        "target_column": TARGET_COLUMN,
        "feature_columns": FEATURE_COLUMNS,
        "feature_stats": feature_stats,
        "risk_thresholds": RISK_THRESHOLDS,
        "best_params": best_info["best_params"],
        "loocv_metrics": best_info["loocv"],
        "time_series_metrics": best_info["time_series_split"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(model_bundle, MODEL_OUT_PATH)

    # Save metrics JSON (strip non-JSON-serializable estimators)
    serializable_models = {}
    for name, info in results.items():
        serializable_models[name] = {
            "best_params": info["best_params"],
            "loocv": info["loocv"],
            "loocv_predictions": info["loocv_predictions"],
            "time_series_split": info["time_series_split"],
            "time_series_predictions": info["time_series_predictions"],
            "time_series_folds": info["time_series_folds"],
        }

    metrics_payload = {
        "dataset": {
            "file": str(DATA_PATH).replace("\\", "/"),
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "year_range": f"{int(years[0])}-{int(years[-1])}",
            "target_column": TARGET_COLUMN,
            "feature_columns": FEATURE_COLUMNS,
            "excluded_columns": ["Year"],
        },
        "selection_criterion": "LOOCV RMSE (lower is better)",
        "best_model": best_model_name,
        "best_params": best_info["best_params"],
        "best_loocv": best_info["loocv"],
        "best_time_series": best_info["time_series_split"],
        "models": serializable_models,
        "ridge_standardized_coefficients": model_coefficients,
        "years": [int(v) for v in years],
        "actual_npl": [round(float(v), 4) for v in y],
        "risk_thresholds": RISK_THRESHOLDS,
        "feature_stats": feature_stats,
        "historical_summary": historical_summary,
        "historical_series": historical_series,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    METRICS_OUT_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Print full honest comparison table
    print("\n" + "=" * 96)
    print("FAIR MODEL COMPARISON TABLE (Target: NPL_Ratio | n=24 annual obs, 1998-2021)")
    print("=" * 96)
    header = (
        f"{'Model':<40} | {'LOOCV MAE':>9} | {'LOOCV RMSE':>10} | {'LOOCV R2':>8} | "
        f"{'TS MAE':>7} | {'TS RMSE':>7} | {'TS R2':>7}"
    )
    print(header)
    print("-" * 96)
    for name, info in results.items():
        marker = " *" if name == best_model_name else ""
        l_m = info["loocv"]
        t_m = info["time_series_split"]
        print(
            f"{name + marker:<40} | {l_m['mae']:>9.4f} | {l_m['rmse']:>10.4f} | {l_m['r2']:>8.4f} | "
            f"{t_m['mae']:>7.4f} | {t_m['rmse']:>7.4f} | {t_m['r2']:>7.4f}"
        )
    print("=" * 96)
    print(f"* Selected Best Model (by LOOCV RMSE): {best_model_name}")
    print("\nChosen Hyperparameters:")
    for name, info in results.items():
        print(f"  - {name}: {info['best_params']}")

    print("\nStandardized Ridge Coefficients (interpretability reference):")
    for col, coef in model_coefficients.items():
        print(f"  - {col:<22}: {coef:+.4f}")

    print(f"\nSaved model bundle -> {MODEL_OUT_PATH}")
    print(f"Saved metrics JSON -> {METRICS_OUT_PATH}")


if __name__ == "__main__":
    main()
