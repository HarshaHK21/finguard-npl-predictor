"""FastAPI Inference & Dashboard Server for FinGuard AI — Sri Lankan Bank Credit Risk & NPL Predictor."""

import io
import json
import math
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field


def resource_path(relative_path: str) -> Path:
    """Resolve resource path for both development and PyInstaller frozen bundles."""
    base_path = getattr(sys, "_MEIPASS", None)
    if base_path is not None:
        return Path(base_path) / relative_path
    return Path(__file__).resolve().parent / relative_path


MODEL_BUNDLE: Dict[str, Any] = joblib.load(resource_path("models/finguard_npl_model.joblib"))
METRICS_DATA: Dict[str, Any] = json.loads(
    resource_path("models/npl_model_metrics.json").read_text(encoding="utf-8")
)

PIPELINE = MODEL_BUNDLE["pipeline"]
MODEL_NAME: str = MODEL_BUNDLE.get("model_name", "Gradient Boosting (Regularized)")
FEATURE_COLUMNS: List[str] = MODEL_BUNDLE["feature_columns"]
FEATURE_STATS: Dict[str, Dict[str, float]] = MODEL_BUNDLE["feature_stats"]
RISK_THRESHOLDS: Dict[str, float] = MODEL_BUNDLE.get(
    "risk_thresholds", {"low_max": 6.0, "moderate_max": 10.0}
)

app = FastAPI(
    title="FinGuard AI — Sri Lankan Bank Credit Risk & NPL Predictor",
    description="Real CBSL-sourced banking ratio regression engine predicting Non-Performing Loan (NPL) Ratio",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class BankRiskInput(BaseModel):
    Label: Optional[str] = Field(default="Simulated Bank Profile")
    Year: Optional[int] = Field(default=None, ge=1990, le=2050)
    Log_Total_Assets: float = Field(..., examples=[6.14])
    Capital_Adequacy: float = Field(..., gt=0, examples=[16.3])
    Credit_Deposit_Ratio: float = Field(..., gt=0, examples=[65.6])
    Efficiency_Ratio: float = Field(..., gt=0, examples=[49.3])
    Interest_Margin: float = Field(..., ge=0, examples=[3.2])
    ROA_After_Tax: float = Field(..., examples=[1.0])


def _classify_risk_tier(npl_ratio: float) -> str:
    low_max = float(RISK_THRESHOLDS.get("low_max", 6.0))
    moderate_max = float(RISK_THRESHOLDS.get("moderate_max", 10.0))
    if npl_ratio < low_max:
        return "LOW_RISK"
    if npl_ratio <= moderate_max:
        return "MODERATE_RISK"
    return "ELEVATED_RISK"


def _compute_top_deviations(row: pd.Series, top_k: int = 6) -> List[Dict[str, Any]]:
    deviations = []
    for col in FEATURE_COLUMNS:
        val = float(row[col])
        mean = float(FEATURE_STATS[col]["mean"])
        std = float(FEATURE_STATS[col]["std"])
        z = (val - mean) / std if std > 1e-9 else 0.0
        deviations.append(
            {
                "feature": col,
                "value": round(val, 2),
                "baseline_mean": round(mean, 2),
                "z_score": round(z, 2),
                "abs_z": abs(z),
                "direction": "HIGH" if z >= 0 else "LOW",
            }
        )
    deviations.sort(key=lambda item: item["abs_z"], reverse=True)
    for item in deviations:
        item.pop("abs_z", None)
    return deviations[:top_k]


@app.get("/")
def serve_dashboard() -> FileResponse:
    index_file = resource_path("static/index.html")
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard static/index.html not found")
    return FileResponse(index_file, media_type="text/html")


@app.get("/api/metrics")
def get_metrics() -> JSONResponse:
    return JSONResponse(content=METRICS_DATA)


@app.post("/api/predict")
def predict_single(entry: BankRiskInput) -> Dict[str, Any]:
    payload = entry.model_dump()
    df_row = pd.DataFrame([{col: float(payload[col]) for col in FEATURE_COLUMNS}])
    raw_pred = float(PIPELINE.predict(df_row)[0])
    predicted_npl = round(max(0.0, raw_pred), 2)
    risk_tier = _classify_risk_tier(predicted_npl)
    top_deviations = _compute_top_deviations(df_row.iloc[0], top_k=6)

    # Scale NPL ratio onto a 0-100 gauge bar (0% -> 0, 18% -> 100)
    meter_pct = round(float(np.clip((predicted_npl / 18.0) * 100.0, 0.0, 100.0)), 1)

    return {
        "label": payload["Label"],
        "year": payload["Year"],
        "predicted_npl_ratio": predicted_npl,
        "risk_tier": risk_tier,
        "meter_pct": meter_pct,
        "model_name": MODEL_NAME,
        "risk_thresholds": RISK_THRESHOLDS,
        "top_deviations": top_deviations,
    }


async def _run_batch_prediction(file: UploadFile) -> Dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")

    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns: {', '.join(missing_cols)}",
        )

    X_batch = df[FEATURE_COLUMNS].astype(float)
    preds = np.clip(PIPELINE.predict(X_batch), 0.0, None)
    has_actual = "NPL_Ratio" in df.columns
    has_year = "Year" in df.columns

    tier_counts = {"LOW_RISK": 0, "MODERATE_RISK": 0, "ELEVATED_RISK": 0}
    rows: List[Dict[str, Any]] = []
    abs_errors: List[float] = []
    sq_errors: List[float] = []

    for idx in range(len(df)):
        pred_val = round(float(preds[idx]), 2)
        tier = _classify_risk_tier(pred_val)
        tier_counts[tier] += 1

        top_devs = _compute_top_deviations(X_batch.iloc[idx], top_k=2)
        driver_summary = ", ".join(
            f"{d['feature']} ({d['z_score']:+.1f}σ)" for d in top_devs
        )

        row_obj: Dict[str, Any] = {
            "row_id": int(df.iloc[idx]["Year"]) if has_year else f"ROW-{idx + 1:03d}",
            "year": int(df.iloc[idx]["Year"]) if has_year else None,
            "log_total_assets": round(float(X_batch.iloc[idx]["Log_Total_Assets"]), 2),
            "capital_adequacy": round(float(X_batch.iloc[idx]["Capital_Adequacy"]), 2),
            "credit_deposit_ratio": round(float(X_batch.iloc[idx]["Credit_Deposit_Ratio"]), 2),
            "efficiency_ratio": round(float(X_batch.iloc[idx]["Efficiency_Ratio"]), 2),
            "interest_margin": round(float(X_batch.iloc[idx]["Interest_Margin"]), 2),
            "roa_after_tax": round(float(X_batch.iloc[idx]["ROA_After_Tax"]), 2),
            "predicted_npl_ratio": pred_val,
            "risk_tier": tier,
            "primary_drivers": driver_summary,
        }

        if has_actual:
            actual_val = float(df.iloc[idx]["NPL_Ratio"])
            err = pred_val - actual_val
            abs_errors.append(abs(err))
            sq_errors.append(err * err)
            row_obj["actual_npl_ratio"] = round(actual_val, 2)
            row_obj["error"] = round(err, 2)
        else:
            row_obj["actual_npl_ratio"] = None
            row_obj["error"] = None

        rows.append(row_obj)

    avg_pred = round(float(np.mean(preds)), 2)
    batch_mae = round(float(np.mean(abs_errors)), 4) if has_actual else None
    batch_rmse = round(float(math.sqrt(np.mean(sq_errors))), 4) if has_actual else None

    return {
        "model_name": MODEL_NAME,
        "total_scanned": len(df),
        "avg_predicted_npl": avg_pred,
        "low_risk_count": tier_counts["LOW_RISK"],
        "moderate_risk_count": tier_counts["MODERATE_RISK"],
        "elevated_risk_count": tier_counts["ELEVATED_RISK"],
        "has_actual_npl": has_actual,
        "batch_mae": batch_mae,
        "batch_rmse": batch_rmse,
        "predictions": rows[:500],
    }


@app.post("/api/batch-predict")
async def batch_predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    return await _run_batch_prediction(file)


@app.post("/api/batch-reconcile")
async def batch_reconcile_alias(file: UploadFile = File(...)) -> Dict[str, Any]:
    return await _run_batch_prediction(file)


def _open_browser(port: int) -> None:
    time.sleep(1.2)
    webbrowser.open(f"http://127.0.0.1:{port}")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    if os.environ.get("FINGUARD_NO_BROWSER") != "1":
        threading.Thread(target=_open_browser, args=(port,), daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
