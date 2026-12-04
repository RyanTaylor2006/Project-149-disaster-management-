# Disaster Response Management Backend

A simple local FastAPI backend for a college project. The core workflow is:

1. Create a disaster report.
2. Run the trained local ML model to estimate impact.
3. Calculate resource requirements.
4. Allocate available warehouse stock and manage response teams.
5. View incident history and basic analytics.

## What has been simplified

- No login, sign-up, JWT, or password flow.
- No PostgreSQL server. SQLite creates `disaster.db` locally.
- No live weather, map-routing, or OpenStreetMap API calls. Weather inputs can be entered with a report; sensible demo defaults are provided.
- No IndicTrans2 / multilingual model download or translation runtime.
- Route distance and ETA are local straight-line estimates, not road navigation. Treat route safety as requiring manual review.

This is suitable for a local college demonstration, not deployment as a public or production emergency system. It has no authentication or access control.

## Requirements

Use Python 3.10 or newer. FastAPI is pinned to `0.121.3` to avoid a newer native telemetry/OpenTelemetry compatibility issue that can cause request-time 500 errors in some local environments. This project does not use request tracing or telemetry. From this `backend` folder run:

```powershell
python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you already created a virtual environment with a newer FastAPI version, run the install command again after extracting this updated backend. For a clean setup, remove the old `venv` folder and recreate it with the commands above.

## Run

Run from the `backend` folder so the SQLite file is created here:

```powershell
python -m uvicorn app.main:app --reload
```

Open:

- API: http://127.0.0.1:8000
- Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

No account is required. The dashboard should call the API directly.

## ML model

The included `impact_prediction_model.pkl` is loaded locally by the prediction service. The service checks this file first, then checks `../notebooks/impact_prediction_model.pkl`.

The model expects these features in this order: `Magnitude`, `WeatherScore`, `WindSpeed`, `PopulationDensity`, and `InfrastructureScore`.

## Optional project datasets

For warehouse inventory and shelter recommendations, place the original project data files in the repository-level `datasets` folder (one level above `backend`):

- `datasets/inventory.csv`
- `datasets/shelter_infrastructure.parquet`

These source datasets were not included in the backend ZIP supplied for this cleanup. Without them, the ML impact-prediction endpoint can still run, but inventory allocation and shelter recommendations need the relevant dataset files.

## Offline report inputs

`POST /api/v1/disaster-reports` accepts the usual disaster details plus optional local environment inputs:

- `temperature` (default 25 °C)
- `humidity` (default 50%)
- `rainfall` (default 0 mm)
- `wind_speed` (default 15 km/h)
- `infrastructure_score` (default 0.5, from 0 to 1)

These defaults are demonstration values, not live measurements.
