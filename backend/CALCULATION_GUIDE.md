# ML and Calculation Guide

This guide describes the local college-project implementation. The backend uses FastAPI, SQLAlchemy, and a local SQLite database (`disaster.db`). No login, PostgreSQL server, live weather API, map-routing API, or translation model is required.

## Disaster report inputs

`POST /api/v1/disaster-reports` saves the report and local feature inputs. Required fields are `disaster_type`, `latitude`, `longitude`, `magnitude`, and `affected_population`. Optional environment fields are accepted directly from the form:

| Field | Default | Notes |
|---|---:|---|
| `temperature` | 25.0 | Celsius |
| `humidity` | 50.0 | Percent |
| `rainfall` | 0.0 | Millimetres |
| `wind_speed` | 15.0 | km/h; passed to the ML model |
| `infrastructure_score` | 0.5 | Demo score from 0 to 1 |

These defaults are placeholders for local demonstration, not live sensor or weather measurements. A user can supply better local values in the form.

## Engineered features

The weather score uses temperature, humidity, and rainfall:

```text
temperature_score = clamp(temperature_celsius / 50, 0, 1)
humidity_score    = clamp(relative_humidity_percent / 100, 0, 1)
rainfall_score    = clamp(rainfall_mm / 50, 0, 1)
weather_score     = round((temperature_score + humidity_score + rainfall_score) / 3, 6)
```

Population density is estimated over a circular 25 km response area:

```text
response_area_km2 = pi * 25^2
population_density = round(affected_population / response_area_km2, 6)
```

The infrastructure score is supplied locally (default `0.5`) because the simplified backend no longer calls OpenStreetMap.

## ML impact prediction

The included model file is `backend/impact_prediction_model.pkl`. It is loaded locally and cached after the first request. The prediction endpoint is `POST /api/v1/predictions/impact`; report-based prediction is `POST /api/v1/disaster-reports/{report_id}/predict`.

The saved model receives these features in this exact order:

```text
[Magnitude, WeatherScore, WindSpeed, PopulationDensity, InfrastructureScore]
```

The output is `predicted_impact_score`. The model is a serialized trained pipeline, so its output is produced by the learned model rather than a hand-written formula. `scikit-learn==1.7.2` is pinned to match the scikit-learn version recorded in the model file.

## Resource requirements and allocation

After prediction, `resource_planning_service.py` estimates food, water, medical kits, blankets, tents, rescue teams, ambulances, boats, helicopters, and trucks. These are rule-based planning calculations; they are separate from the ML prediction.

Warehouse allocation uses the original `datasets/inventory.csv` file and Haversine distance to rank warehouses. For the warehouse features to work, place the original inventory file in the repository-level `datasets` folder (one level above `backend`). Shelter recommendations similarly need `datasets/shelter_infrastructure.parquet`. Those two dataset files were not included in the backend ZIP provided for this cleanup.

## Route estimate limitation

Routes are now estimated locally as straight lines using geographic distance and a nominal 40 km/h speed. The geometry is useful for a demo map, but it is not road navigation. When road-risk records exist, the API marks the route as `manual_review_required`; it does not query a live routing service or calculate a real detour.
