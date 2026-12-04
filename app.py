"""AI-Based Disaster Impact Prediction and Resource Shortage Analysis System.

Single primary application entry point (`python app.py`).
Opens directly on the prediction and resource shortage analysis dashboard
without login, signup, or database setup.
"""

from __future__ import annotations

import io
from math import asin, ceil, cos, isfinite, pi, radians, sin, sqrt
from pathlib import Path
from typing import Literal

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator
import uvicorn

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data" / "final_dataset.csv"
INVENTORY_PATH = BASE_DIR / "data" / "inventory.csv"
MODEL_PATH = BASE_DIR / "model" / "impact_model.joblib"

FEATURE_COLUMNS = [
    "Magnitude",
    "WeatherScore",
    "WindSpeed",
    "PopulationDensity",
    "InfrastructureScore",
]

DISASTER_TYPES = ("Earthquake", "Flood", "Cyclone", "Landslide", "Wildfire", "Drought")
RESPONSE_RADIUS_KM = 25.0
RESPONSE_AREA_KM2 = pi * (RESPONSE_RADIUS_KM ** 2)

RESOURCE_UNITS: dict[str, str] = {
    "Food Packets": "packets",
    "Water Bottles": "bottles (1 L)",
    "Medical Kits": "kits",
    "Blankets": "blankets",
    "Temporary Tents": "tents (5-person)",
    "Rescue Teams": "teams",
    "Ambulances": "ambulances",
    "Boats": "boats",
    "Helicopters": "helicopters",
    "Trucks": "trucks (8-ton)",
}


# ---------------------------------------------------------------------------
# Artifact Loading & Preprocessing Bounds
# ---------------------------------------------------------------------------
def _load_artifacts() -> tuple[object, pd.DataFrame, pd.DataFrame, dict[str, tuple[float, float]]]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Processed dataset not found at {DATASET_PATH}")
    if not INVENTORY_PATH.is_file():
        raise FileNotFoundError(f"Warehouse inventory dataset not found at {INVENTORY_PATH}")

    pipeline = joblib.load(MODEL_PATH)
    dataset = pd.read_csv(DATASET_PATH)
    inventory = pd.read_csv(INVENTORY_PATH)

    required_inv_cols = {
        "WarehouseID",
        "WarehouseName",
        "State",
        "Latitude",
        "Longitude",
        "Resource",
        "AvailableQuantity",
    }
    missing_inv = required_inv_cols.difference(inventory.columns)
    if missing_inv:
        raise ValueError(f"Inventory dataset missing columns: {sorted(missing_inv)}")

    bounds = {
        "Temperature": (float(dataset["Temperature"].min()), float(dataset["Temperature"].max())),
        "Humidity": (float(dataset["Humidity"].min()), float(dataset["Humidity"].max())),
        "Rainfall": (float(dataset["Rainfall"].min()), float(dataset["Rainfall"].max())),
    }
    return pipeline, dataset, inventory, bounds


MODEL_PIPELINE, HISTORICAL_DF, INVENTORY_DF, TRAINING_BOUNDS = _load_artifacts()


# ---------------------------------------------------------------------------
# Domain & ML Functions
# ---------------------------------------------------------------------------
class PredictionInput(BaseModel):
    disaster_type: str = Field(default="Flood", description="Type of disaster event")
    latitude: float = Field(default=13.0827, ge=-90.0, le=90.0)
    longitude: float = Field(default=80.2707, ge=-180.0, le=180.0)
    magnitude: float = Field(default=6.4, ge=0.1, le=10.0)
    affected_population: int = Field(default=185000, ge=1, le=50_000_000)
    temperature: float = Field(default=30.0, ge=-50.0, le=60.0)
    humidity: float = Field(default=85.0, ge=0.0, le=100.0)
    rainfall: float = Field(default=120.0, ge=0.0, le=2000.0)
    wind_speed: float = Field(default=65.0, ge=0.0, le=400.0)
    nearby_facilities: int = Field(default=18, ge=0, le=500)
    allocation_mode: Literal["nearest", "network"] = Field(default="nearest")

    @field_validator("disaster_type")
    @classmethod
    def validate_disaster_type(cls, value: str) -> str:
        cleaned = value.strip().title()
        if cleaned not in DISASTER_TYPES:
            allowed = ", ".join(DISASTER_TYPES)
            raise ValueError(f"Unsupported disaster type '{value}'. Choose from: {allowed}.")
        return cleaned

    @field_validator("latitude", "longitude", "magnitude", "temperature", "humidity", "rainfall", "wind_speed")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("Numeric input must be a finite number.")
        return value


def _minmax_clamp(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return min(max((value - low) / (high - low), 0.0), 1.0)


def preprocess_inputs(payload: PredictionInput) -> dict[str, float]:
    """Apply the same feature engineering used to build the training dataset."""
    t_low, t_high = TRAINING_BOUNDS["Temperature"]
    h_low, h_high = TRAINING_BOUNDS["Humidity"]
    r_low, r_high = TRAINING_BOUNDS["Rainfall"]

    temp_norm = _minmax_clamp(payload.temperature, t_low, t_high)
    hum_norm = _minmax_clamp(payload.humidity, h_low, h_high)
    rain_norm = _minmax_clamp(payload.rainfall, r_low, r_high)
    weather_score = round((temp_norm + hum_norm + rain_norm) / 3.0, 6)

    population_density = round(payload.affected_population / RESPONSE_AREA_KM2, 6)
    infrastructure_score = round(min(max(payload.nearby_facilities / 50.0, 0.0), 1.0), 6)

    return {
        "Magnitude": float(payload.magnitude),
        "WeatherScore": weather_score,
        "WindSpeed": float(payload.wind_speed),
        "PopulationDensity": population_density,
        "InfrastructureScore": infrastructure_score,
    }


def predict_impact_score(features: dict[str, float]) -> float:
    """Run inference through the saved StandardScaler + XGBRegressor pipeline."""
    frame = pd.DataFrame([[features[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    raw_pred = float(MODEL_PIPELINE.predict(frame)[0])
    if not isfinite(raw_pred):
        raise ValueError("Model returned a non-finite prediction.")
    return round(min(max(raw_pred, 0.0), 100.0), 2)


def classify_impact(score: float) -> str:
    if score >= 70.0:
        return "Critical"
    if score >= 60.0:
        return "High"
    if score >= 45.0:
        return "Moderate"
    return "Low"


def calculate_required_resources(
    affected_population: int,
    disaster_type: str,
    impact_score: float,
) -> dict[str, int]:
    """Calculate 3-day emergency relief requirements across all 10 stocked resources."""
    children = affected_population * 0.27
    adults = affected_population * 0.60
    elderly = affected_population * 0.13
    critical_patients = ceil(affected_population * 0.05)
    surge_multiplier = 1.25 if impact_score >= 70.0 else 1.0

    requirements = {
        "Food Packets": ceil(affected_population * 3 * 3 * surge_multiplier),
        "Water Bottles": ceil(affected_population * 5 * 3 * surge_multiplier),
        "Medical Kits": ceil((children * 0.10 + adults * 0.05 + elderly * 0.15) * surge_multiplier),
        "Blankets": ceil(affected_population * surge_multiplier),
        "Temporary Tents": ceil(affected_population / 5),
        "Rescue Teams": ceil(affected_population / 250),
        "Ambulances": ceil(critical_patients / 4),
        "Boats": ceil(affected_population / 5000) if disaster_type.lower() == "flood" else 0,
        "Helicopters": ceil(critical_patients / 400) if impact_score >= 70.0 else 0,
    }
    total_weight_kg = (
        requirements["Food Packets"] * 0.5
        + requirements["Water Bottles"] * 1.0
        + requirements["Medical Kits"] * 0.3
        + requirements["Blankets"] * 2.5
        + requirements["Temporary Tents"] * 20.0
    )
    requirements["Trucks"] = ceil(total_weight_kg / 8000)
    return requirements


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_lat1, r_lon1, r_lat2, r_lon2 = map(radians, (lat1, lon1, lat2, lon2))
    dlat = r_lat2 - r_lat1
    dlon = r_lon2 - r_lon1
    a = sin(dlat / 2) ** 2 + cos(r_lat1) * cos(r_lat2) * sin(dlon / 2) ** 2
    return 2.0 * 6371.0 * asin(sqrt(a))


def analyze_shortages(
    latitude: float,
    longitude: float,
    requirements: dict[str, int],
    mode: Literal["nearest", "network"],
) -> dict[str, object]:
    """Compare required resources against warehouse inventory and compute shortages."""
    warehouses_meta = (
        INVENTORY_DF[["WarehouseID", "WarehouseName", "State", "Latitude", "Longitude"]]
        .drop_duplicates(subset="WarehouseID")
        .copy()
    )
    warehouses_meta["DistanceKm"] = warehouses_meta.apply(
        lambda row: round(haversine_km(latitude, longitude, float(row["Latitude"]), float(row["Longitude"])), 2),
        axis=1,
    )
    warehouses_sorted = warehouses_meta.sort_values("DistanceKm").to_dict("records")
    nearest = warehouses_sorted[0]

    stock_by_wh: dict[str, dict[str, int]] = {}
    network_totals: dict[str, int] = {}
    for row in INVENTORY_DF.to_dict("records"):
        wh_id = str(row["WarehouseID"])
        res_name = str(row["Resource"])
        qty = int(row["AvailableQuantity"])
        stock_by_wh.setdefault(wh_id, {})[res_name] = qty
        network_totals[res_name] = network_totals.get(res_name, 0) + qty

    rows = []
    shortage_items = 0
    total_required_units = 0
    total_allocated_units = 0

    for resource, required in requirements.items():
        nearest_avail = stock_by_wh.get(str(nearest["WarehouseID"]), {}).get(resource, 0)
        network_avail = network_totals.get(resource, 0)
        available = nearest_avail if mode == "nearest" else network_avail

        allocated = min(required, available)
        shortage = max(0, required - available)
        if required == 0:
            fulfillment_pct = 100.0
            status = "Not Required"
        elif shortage > 0:
            fulfillment_pct = round((allocated / required) * 100.0, 1)
            status = "Shortage"
            shortage_items += 1
        else:
            fulfillment_pct = 100.0
            status = "Sufficient"

        total_required_units += required
        total_allocated_units += allocated

        rows.append({
            "resource": resource,
            "unit": RESOURCE_UNITS.get(resource, "units"),
            "required": required,
            "available": available,
            "nearest_available": nearest_avail,
            "network_available": network_avail,
            "allocated": allocated,
            "shortage": shortage,
            "fulfillment_pct": fulfillment_pct,
            "status": status,
        })

    overall_fulfillment = (
        round((total_allocated_units / total_required_units) * 100.0, 1)
        if total_required_units > 0
        else 100.0
    )

    return {
        "mode": mode,
        "nearest_warehouse": {
            "id": str(nearest["WarehouseID"]),
            "name": str(nearest["WarehouseName"]),
            "state": str(nearest["State"]),
            "distance_km": float(nearest["DistanceKm"]),
        },
        "total_warehouses": len(warehouses_sorted),
        "shortage_count": shortage_items,
        "overall_fulfillment_pct": overall_fulfillment,
        "overall_status": "Action Required — Shortages Detected" if shortage_items > 0 else "All Requirements Covered",
        "items": rows,
    }


def _fig_to_svg(fig: plt.Figure) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    svg = buf.getvalue()
    idx = svg.find("<svg")
    return svg[idx:] if idx != -1 else svg


def build_charts(
    impact_score: float,
    shortage_report: dict[str, object],
) -> dict[str, str]:
    """Generate two SVG charts directly from actual model & shortage outputs."""
    # Chart 1: Resource Fulfillment vs Shortage (%) with exact unit annotations
    active_items = [item for item in shortage_report["items"] if item["required"] > 0]
    labels = [item["resource"] for item in active_items][::-1]
    fulfilled_pcts = [min(100.0, (item["allocated"] / item["required"]) * 100.0) for item in active_items][::-1]
    shortage_pcts = [max(0.0, 100.0 - pct) for pct in fulfilled_pcts]
    annotations = [
        f"Req: {item['required']:,} | Avail: {item['available']:,}"
        + (f" | Gap: -{item['shortage']:,}" if item["shortage"] > 0 else " (OK)")
        for item in active_items
    ][::-1]

    fig1, ax1 = plt.subplots(figsize=(7.2, 4.3))
    y_pos = np.arange(len(labels))
    ax1.barh(y_pos, fulfilled_pcts, color="#15803d", alpha=0.88, height=0.58, label="Fulfilled (%)")
    ax1.barh(y_pos, shortage_pcts, left=fulfilled_pcts, color="#dc2626", alpha=0.85, height=0.58, label="Shortage (%)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlim(0, 152)
    ax1.set_xlabel("Share of Required Relief Supply (%)", fontsize=9)
    scope_title = "Nearest Warehouse" if shortage_report["mode"] == "nearest" else "All 16 Regional Warehouses"
    ax1.set_title(f"Resource Fulfillment vs. Shortage ({scope_title})", fontsize=10.5, fontweight="bold")
    for idx, text in enumerate(annotations):
        ax1.text(102.0, idx, text, va="center", ha="left", fontsize=7.8, color="#1e293b")
    ax1.axvline(100, color="#64748b", linestyle="--", linewidth=0.9)
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="x", alpha=0.2)
    fig1.tight_layout()
    shortage_svg = _fig_to_svg(fig1)

    # Chart 2: Predicted Impact Score vs Historical Distribution + Model Feature Importance
    fig2, (ax_dist, ax_imp) = plt.subplots(1, 2, figsize=(7.4, 4.1))

    hist_scores = HISTORICAL_DF["ImpactScore"].values
    percentile = float(np.mean(hist_scores <= impact_score) * 100.0)
    ax_dist.hist(hist_scores, bins=26, color="#cbd5e1", edgecolor="white")
    ax_dist.axvline(
        impact_score,
        color="#dc2626",
        linewidth=2.2,
        label=f"Predicted: {impact_score:.1f}\n({percentile:.0f}th pct.)",
    )
    ax_dist.set_title("Historical Impact Distribution", fontsize=10, fontweight="bold")
    ax_dist.set_xlabel("Impact Score (0-100)", fontsize=8.5)
    ax_dist.set_ylabel("Historical Events", fontsize=8.5)
    ax_dist.legend(fontsize=8, loc="upper right")
    ax_dist.grid(axis="y", alpha=0.2)

    xgb_model = MODEL_PIPELINE.named_steps["model"]
    importances = xgb_model.feature_importances_
    order = np.argsort(importances)
    sorted_feats = [FEATURE_COLUMNS[i] for i in order]
    sorted_vals = importances[order]
    ax_imp.barh(sorted_feats, sorted_vals, color="#1d4ed8", alpha=0.88, height=0.55)
    ax_imp.set_title("XGBoost Feature Importance", fontsize=10, fontweight="bold")
    ax_imp.set_xlabel("Relative Importance", fontsize=8.5)
    ax_imp.grid(axis="x", alpha=0.2)

    fig2.tight_layout()
    model_svg = _fig_to_svg(fig2)

    return {
        "shortage_chart_svg": shortage_svg,
        "model_chart_svg": model_svg,
    }


def evaluate_scenario(payload: PredictionInput) -> dict[str, object]:
    features = preprocess_inputs(payload)
    impact_score = predict_impact_score(features)
    severity = classify_impact(impact_score)
    requirements = calculate_required_resources(
        payload.affected_population,
        payload.disaster_type,
        impact_score,
    )
    shortage_report = analyze_shortages(
        payload.latitude,
        payload.longitude,
        requirements,
        payload.allocation_mode,
    )
    charts = build_charts(impact_score, shortage_report)
    percentile = round(float(np.mean(HISTORICAL_DF["ImpactScore"].values <= impact_score) * 100.0), 1)

    return {
        "inputs": payload.model_dump(),
        "engineered_features": features,
        "prediction": {
            "impact_score": impact_score,
            "severity": severity,
            "surge_multiplier": 1.25 if impact_score >= 70.0 else 1.0,
            "historical_percentile": percentile,
        },
        "shortage_analysis": shortage_report,
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# FastAPI Application & Routes
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI-Based Disaster Impact Prediction and Resource Shortage Analysis",
    version="1.0.0",
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError):
    messages = []
    for err in exc.errors():
        loc = " -> ".join(str(part) for part in err.get("loc", []) if part != "body")
        msg = err.get("msg", "Invalid value")
        messages.append(f"{loc}: {msg}" if loc else msg)
    return JSONResponse(
        status_code=422,
        content={"detail": " | ".join(messages) or "Invalid input parameters."},
    )


@app.get("/api/health")
def health_check() -> dict[str, object]:
    return {
        "status": "ok",
        "dataset_rows": int(len(HISTORICAL_DF)),
        "warehouses": int(INVENTORY_DF["WarehouseID"].nunique()),
        "model_features": FEATURE_COLUMNS,
    }


@app.post("/api/predict")
def run_prediction(payload: PredictionInput) -> dict[str, object]:
    try:
        return evaluate_scenario(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Disaster Impact Prediction &amp; Resource Shortage Analysis</title>
  <style>
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --primary: #1d4ed8;
      --primary-hover: #1e40af;
      --green: #15803d;
      --green-bg: #dcfce7;
      --amber: #b45309;
      --amber-bg: #fef3c7;
      --red: #b91c1c;
      --red-bg: #fee2e2;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 16px 24px;
    }
    .container {
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px 24px 40px;
    }
    .header-inner {
      max-width: 1280px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }
    h1 { margin: 0; font-size: 20px; font-weight: 700; }
    .subtitle { margin: 2px 0 0; font-size: 13px; color: var(--muted); }
    .presets { display: flex; flex-wrap: wrap; gap: 8px; }
    .btn-preset {
      background: #f1f5f9;
      border: 1px solid var(--border);
      color: var(--text);
      padding: 6px 11px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-preset:hover { background: #e2e8f0; }
    .layout {
      display: grid;
      grid-template-columns: 350px 1fr;
      gap: 20px;
      align-items: start;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px;
    }
    .card h2 {
      margin: 0 0 14px;
      font-size: 15px;
      font-weight: 700;
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }
    .form-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    .field { display: flex; flex-direction: column; gap: 4px; margin-bottom: 8px; }
    .field.full { grid-column: span 2; }
    label { font-size: 12px; font-weight: 600; color: var(--muted); }
    input, select {
      height: 36px;
      padding: 0 10px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      font-size: 13px;
      background: #fff;
      color: var(--text);
    }
    input:focus, select:focus {
      outline: 2px solid rgba(29, 78, 216, 0.25);
      border-color: var(--primary);
    }
    .btn-submit {
      width: 100%;
      height: 40px;
      margin-top: 6px;
      border: 0;
      border-radius: 6px;
      background: var(--primary);
      color: #fff;
      font-size: 13.5px;
      font-weight: 700;
      cursor: pointer;
    }
    .btn-submit:hover { background: var(--primary-hover); }
    .btn-submit:disabled { opacity: 0.65; cursor: wait; }
    .error-banner {
      display: none;
      margin-bottom: 14px;
      padding: 10px 14px;
      border-radius: 8px;
      background: var(--red-bg);
      color: var(--red);
      border: 1px solid #fecaca;
      font-size: 13px;
      font-weight: 600;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      margin-bottom: 16px;
    }
    .kpi {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }
    .kpi span { display: block; font-size: 11.5px; font-weight: 600; color: var(--muted); }
    .kpi strong { display: block; font-size: 24px; margin: 4px 0 2px; }
    .kpi small { font-size: 11.5px; color: var(--muted); }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
    }
    .badge.low, .badge.sufficient { background: var(--green-bg); color: var(--green); }
    .badge.moderate, .badge.high { background: var(--amber-bg); color: var(--amber); }
    .badge.critical, .badge.shortage { background: var(--red-bg); color: var(--red); }
    .badge-neutral { background: #f1f5f9; color: var(--muted); }
    .feature-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 16px;
      padding: 10px 14px;
      background: #f1f5f9;
      border-radius: 8px;
      font-size: 12px;
    }
    .feature-strip div { margin-right: 12px; }
    .charts-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-top: 16px;
    }
    .chart-box svg { width: 100%; height: auto; display: block; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td {
      padding: 9px 10px;
      border-bottom: 1px solid var(--border);
      text-align: right;
    }
    th:first-child, td:first-child,
    th:nth-child(2), td:nth-child(2) { text-align: left; }
    th {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.4px;
      color: var(--muted);
      background: #f8fafc;
    }
    td.shortage-cell { color: var(--red); font-weight: 700; }
    @media (max-width: 1024px) {
      .layout, .charts-grid { grid-template-columns: 1fr; }
      .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div>
        <h1>AI-Based Disaster Impact Prediction &amp; Resource Shortage Analysis</h1>
        <p class="subtitle">XGBoost Regression Pipeline (R² = 0.9949) &middot; 16 Regional Relief Warehouses &middot; 3-Day Emergency Supply Model</p>
      </div>
      <div class="presets">
        <button type="button" class="btn-preset" onclick="applyPreset('flood')">Preset 1: Chennai Flood</button>
        <button type="button" class="btn-preset" onclick="applyPreset('quake')">Preset 2: Assam Earthquake</button>
        <button type="button" class="btn-preset" onclick="applyPreset('cyclone')">Preset 3: Odisha Severe Cyclone</button>
      </div>
    </div>
  </header>

  <main class="container">
    <div id="errorBanner" class="error-banner" role="alert"></div>

    <div class="layout">
      <section class="card">
        <h2>1. Disaster Scenario Input</h2>
        <form id="predictForm" novalidate>
          <div class="form-grid">
            <div class="field full">
              <label for="disaster_type">Disaster Type</label>
              <select id="disaster_type" name="disaster_type" required>
                <option value="Flood">Flood</option>
                <option value="Earthquake">Earthquake</option>
                <option value="Cyclone">Cyclone</option>
                <option value="Landslide">Landslide</option>
                <option value="Wildfire">Wildfire</option>
                <option value="Drought">Drought</option>
              </select>
            </div>
            <div class="field">
              <label for="latitude">Latitude (-90 to 90)</label>
              <input id="latitude" name="latitude" type="number" step="any" min="-90" max="90" value="13.0827" required />
            </div>
            <div class="field">
              <label for="longitude">Longitude (-180 to 180)</label>
              <input id="longitude" name="longitude" type="number" step="any" min="-180" max="180" value="80.2707" required />
            </div>
            <div class="field">
              <label for="magnitude">Magnitude / Intensity (0.1-10)</label>
              <input id="magnitude" name="magnitude" type="number" step="0.1" min="0.1" max="10" value="6.4" required />
            </div>
            <div class="field">
              <label for="affected_population">Affected Population</label>
              <input id="affected_population" name="affected_population" type="number" step="1" min="1" max="50000000" value="185000" required />
            </div>
            <div class="field">
              <label for="temperature">Temperature (&deg;C)</label>
              <input id="temperature" name="temperature" type="number" step="0.1" min="-50" max="60" value="30.0" required />
            </div>
            <div class="field">
              <label for="humidity">Humidity (%)</label>
              <input id="humidity" name="humidity" type="number" step="0.1" min="0" max="100" value="85.0" required />
            </div>
            <div class="field">
              <label for="rainfall">Rainfall (mm)</label>
              <input id="rainfall" name="rainfall" type="number" step="0.1" min="0" max="2000" value="120.0" required />
            </div>
            <div class="field">
              <label for="wind_speed">Wind Speed (km/h)</label>
              <input id="wind_speed" name="wind_speed" type="number" step="0.1" min="0" max="400" value="65.0" required />
            </div>
            <div class="field full">
              <label for="nearby_facilities">Nearby Facilities within 25 km (Hospitals/Clinics/Schools)</label>
              <input id="nearby_facilities" name="nearby_facilities" type="number" step="1" min="0" max="500" value="18" required />
            </div>
            <div class="field full">
              <label for="allocation_mode">Inventory Comparison Scope</label>
              <select id="allocation_mode" name="allocation_mode">
                <option value="nearest">Nearest Regional Warehouse (Immediate Response)</option>
                <option value="network">All 16 Regional Warehouses (National Network)</option>
              </select>
            </div>
          </div>
          <button id="submitBtn" class="btn-submit" type="submit">Predict Impact &amp; Analyze Shortages</button>
        </form>
      </section>

      <section>
        <div class="kpi-grid">
          <article class="kpi">
            <span>Predicted Impact Score</span>
            <strong id="kpiScore">—</strong>
            <small id="kpiSeverity">Severity: —</small>
          </article>
          <article class="kpi">
            <span>Nearest Relief Warehouse</span>
            <strong id="kpiWarehouse" style="font-size:16px; margin-top:7px;">—</strong>
            <small id="kpiDistance">—</small>
          </article>
          <article class="kpi">
            <span>Resources in Shortage</span>
            <strong id="kpiShortages">—</strong>
            <small id="kpiOverallStatus">—</small>
          </article>
          <article class="kpi">
            <span>Supply Fulfillment Rate</span>
            <strong id="kpiFulfillment">—</strong>
            <small id="kpiSurge">—</small>
          </article>
        </div>

        <div class="feature-strip" id="featureStrip">
          <div><strong>Preprocessed Model Inputs:</strong></div>
          <div>Magnitude: <code id="fMag">—</code></div>
          <div>WeatherScore: <code id="fWeather">—</code></div>
          <div>WindSpeed: <code id="fWind">—</code> km/h</div>
          <div>PopulationDensity: <code id="fDensity">—</code> /km&sup2;</div>
          <div>InfrastructureScore: <code id="fInfra">—</code></div>
        </div>

        <article class="card">
          <h2>2. Required Resources vs. Available Inventory &amp; Shortage Analysis</h2>
          <div style="overflow-x:auto;">
            <table>
              <thead>
                <tr>
                  <th>Resource</th>
                  <th>Unit</th>
                  <th>Required (3-Day)</th>
                  <th>Available Stock</th>
                  <th>Allocated</th>
                  <th>Shortage</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody id="shortageTableBody"></tbody>
            </table>
          </div>
        </article>

        <div class="charts-grid">
          <article class="card chart-box">
            <h2>3. Shortage &amp; Fulfillment Breakdown</h2>
            <div id="shortageChart"></div>
          </article>
          <article class="card chart-box">
            <h2>4. Model Context &amp; Feature Importance</h2>
            <div id="modelChart"></div>
          </article>
        </div>
      </section>
    </div>
  </main>

  <script>
    const PRESETS = {
      flood: {
        disaster_type: "Flood", latitude: 13.0827, longitude: 80.2707,
        magnitude: 6.4, affected_population: 185000, temperature: 30.0,
        humidity: 85.0, rainfall: 120.0, wind_speed: 65.0, nearby_facilities: 18,
        allocation_mode: "nearest"
      },
      quake: {
        disaster_type: "Earthquake", latitude: 26.1445, longitude: 91.7362,
        magnitude: 5.2, affected_population: 12000, temperature: 24.0,
        humidity: 68.0, rainfall: 8.0, wind_speed: 18.0, nearby_facilities: 26,
        allocation_mode: "nearest"
      },
      cyclone: {
        disaster_type: "Cyclone", latitude: 20.2961, longitude: 85.8245,
        magnitude: 7.6, affected_population: 650000, temperature: 29.0,
        humidity: 94.0, rainfall: 210.0, wind_speed: 145.0, nearby_facilities: 12,
        allocation_mode: "nearest"
      }
    };

    function applyPreset(name) {
      const p = PRESETS[name];
      if (!p) return;
      for (const [key, val] of Object.entries(p)) {
        const el = document.getElementById(key);
        if (el) el.value = val;
      }
      runAnalysis();
    }

    function showError(msg) {
      const banner = document.getElementById("errorBanner");
      if (!msg) {
        banner.style.display = "none";
        banner.textContent = "";
        return;
      }
      banner.textContent = msg;
      banner.style.display = "block";
    }

    async function runAnalysis(event) {
      if (event) event.preventDefault();
      showError("");
      const form = document.getElementById("predictForm");
      const btn = document.getElementById("submitBtn");
      const raw = Object.fromEntries(new FormData(form).entries());

      const numericFields = [
        "latitude", "longitude", "magnitude", "affected_population",
        "temperature", "humidity", "rainfall", "wind_speed", "nearby_facilities"
      ];
      for (const key of numericFields) {
        if (raw[key] === "" || raw[key] === undefined || Number.isNaN(Number(raw[key]))) {
          showError("Please provide a valid numeric value for '" + key.replace(/_/g, " ") + "'.");
          return;
        }
      }

      const payload = {
        disaster_type: raw.disaster_type,
        latitude: Number(raw.latitude),
        longitude: Number(raw.longitude),
        magnitude: Number(raw.magnitude),
        affected_population: Math.trunc(Number(raw.affected_population)),
        temperature: Number(raw.temperature),
        humidity: Number(raw.humidity),
        rainfall: Number(raw.rainfall),
        wind_speed: Number(raw.wind_speed),
        nearby_facilities: Math.trunc(Number(raw.nearby_facilities)),
        allocation_mode: raw.allocation_mode
      };

      if (Number(raw.affected_population) !== payload.affected_population || payload.affected_population < 1) {
        showError("Affected population must be a positive whole number (>= 1).");
        return;
      }

      btn.disabled = true;
      btn.textContent = "Calculating Prediction...";
      try {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Unable to evaluate scenario.");
        }
        renderResult(data);
      } catch (err) {
        showError(err instanceof Error ? err.message : "Unexpected error occurred.");
      } finally {
        btn.disabled = false;
        btn.textContent = "Predict Impact & Analyze Shortages";
      }
    }

    function renderResult(data) {
      const pred = data.prediction;
      const feat = data.engineered_features;
      const sa = data.shortage_analysis;
      const sevClass = pred.severity.toLowerCase();

      document.getElementById("kpiScore").textContent = pred.impact_score.toFixed(2) + " / 100";
      document.getElementById("kpiSeverity").innerHTML =
        'Severity: <span class="badge ' + sevClass + '">' + pred.severity + '</span> (' +
        pred.historical_percentile + 'th pct.)';

      document.getElementById("kpiWarehouse").textContent = sa.nearest_warehouse.name;
      document.getElementById("kpiDistance").textContent =
        sa.nearest_warehouse.state + " · " + sa.nearest_warehouse.distance_km.toFixed(1) + " km away";

      document.getElementById("kpiShortages").textContent = sa.shortage_count + " / 10";
      document.getElementById("kpiOverallStatus").textContent = sa.overall_status;

      document.getElementById("kpiFulfillment").textContent = sa.overall_fulfillment_pct.toFixed(1) + "%";
      document.getElementById("kpiSurge").textContent =
        pred.surge_multiplier > 1 ? "1.25x High-Impact Surge Active" : "1.0x Standard 3-Day Plan";

      document.getElementById("fMag").textContent = feat.Magnitude.toFixed(2);
      document.getElementById("fWeather").textContent = feat.WeatherScore.toFixed(4);
      document.getElementById("fWind").textContent = feat.WindSpeed.toFixed(1);
      document.getElementById("fDensity").textContent = feat.PopulationDensity.toFixed(3);
      document.getElementById("fInfra").textContent = feat.InfrastructureScore.toFixed(3);

      const tbody = document.getElementById("shortageTableBody");
      tbody.innerHTML = sa.items.map((item) => {
        const badgeClass =
          item.status === "Shortage" ? "shortage" :
          item.status === "Sufficient" ? "sufficient" : "badge-neutral";
        return `<tr>
          <td><strong>${item.resource}</strong></td>
          <td>${item.unit}</td>
          <td>${item.required.toLocaleString()}</td>
          <td>${item.available.toLocaleString()}</td>
          <td>${item.allocated.toLocaleString()}</td>
          <td class="${item.shortage > 0 ? "shortage-cell" : ""}">${item.shortage.toLocaleString()}</td>
          <td><span class="badge ${badgeClass}">${item.status}</span></td>
        </tr>`;
      }).join("");

      document.getElementById("shortageChart").innerHTML = data.charts.shortage_chart_svg;
      document.getElementById("modelChart").innerHTML = data.charts.model_chart_svg;
    }

    document.getElementById("predictForm").addEventListener("submit", runAnalysis);
    window.addEventListener("DOMContentLoaded", () => runAnalysis());
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    return HTMLResponse(content=DASHBOARD_HTML)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
