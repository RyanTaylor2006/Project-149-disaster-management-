# AI-Based Disaster Impact Prediction and Resource Shortage Analysis System

## 1. Problem Statement
During natural disasters such as floods, earthquakes, and cyclones, emergency response agencies face two immediate bottlenecks:
1. Accurately estimating overall disaster severity from heterogeneous environmental, demographic, and infrastructure signals.
2. Quantifying required emergency relief supplies against available regional warehouse stock to identify critical shortages before dispatch.

Manual assessments and fragmented data sources delay relief coordination and lead to misallocated emergency supplies.

## 2. Proposed Solution
This project combines a supervised Machine Learning regression pipeline with a 3-day emergency resource planning and warehouse shortage engine:
- **ML Impact Prediction:** A leak-free `scikit-learn` + `XGBoost` pipeline predicts a continuous **Disaster Impact Score (`0–100`)** using disaster magnitude, normalized weather conditions, wind speed, exposed population density, and nearby critical infrastructure availability.
- **Resource Requirement & Shortage Analysis:** Based on affected population, disaster type, and predicted impact severity (applying a `1.25x` surge multiplier when `ImpactScore >= 70`), the system computes 3-day relief requirements across 10 stocked resource categories and compares them against 16 Indian regional relief warehouses using Haversine distance.

## 3. Dataset Description and Sources
The processed dataset (`data/final_dataset.csv`) contains **2,374 India-region disaster records** with **25 features** and zero missing values, constructed from four public geospatial and meteorological sources:
- **USGS Earthquake Catalog:** Epicenter coordinates (`Latitude`, `Longitude`), `Magnitude` (`3.5–7.7`), and focal `Depth`.
- **Open-Meteo Historical Weather API:** Event-local `Temperature` (`°C`), `Humidity` (`%`), `Rainfall` (`mm`), and `WindSpeed` (`km/h`), normalized into `WeatherScore` (`0–1`).
- **WorldPop Population Data:** Exposed `Population` and `PopulationDensity` (`people/km²`) within a 25 km response radius.
- **OpenStreetMap (OSM):** Proximity and 25 km facility counts for hospitals, clinics, schools, and fire stations, combined into `InfrastructureScore` (`0–1`).

Warehouse stock (`data/inventory.csv`) contains **160 inventory records** across **16 regional warehouses** in India covering 10 emergency relief resources (`Food Packets`, `Water Bottles`, `Medical Kits`, `Blankets`, `Temporary Tents`, `Rescue Teams`, `Ambulances`, `Boats`, `Helicopters`, and `Trucks`).

## 4. Machine Learning Model
Eight regression models were trained and compared on an `80% / 20%` train-test split (`1,899` training samples, `475` test samples, `random_state=42`) using a `Pipeline` with `ColumnTransformer(StandardScaler)` fitted strictly on the training split.

**Selected Model:** `XGBoost Regressor` (`n_estimators=300`, `learning_rate=0.05`, `max_depth=5`, `objective="reg:squarederror"`), saved as a complete fitted pipeline in `model/impact_model.joblib`.

## 5. Model Evaluation Results

| Model | R² Score | MAE | RMSE |
|---|---:|---:|---:|
| **XGBoost (Selected)** | **0.9949** | **0.3466** | **0.5239** |
| Gradient Boosting | 0.9946 | 0.4064 | 0.5387 |
| Extra Trees | 0.9894 | 0.4752 | 0.7555 |
| Random Forest | 0.9887 | 0.5176 | 0.7788 |
| Decision Tree | 0.9674 | 0.8918 | 1.3230 |
| Linear Regression | 0.4871 | 4.5039 | 5.2468 |
| Ridge Regression | 0.4871 | 4.5038 | 5.2469 |
| Lasso Regression | 0.4082 | 4.7336 | 5.6363 |

`XGBoost` was selected because it achieves the highest $R^2$ (`0.9949`) and lowest prediction error (`MAE = 0.3466`, `RMSE = 0.5239`), capturing non-linear relationships between logarithmic population density, magnitude, and weather conditions that linear models underfit.

## 6. Key Application Features
- **Direct Dashboard Access:** Opens immediately on the prediction and shortage analysis dashboard with no login, signup, or database dependency.
- **Validated Scenario Input & Presets:** Supports custom disaster parameters (`Flood`, `Earthquake`, `Cyclone`, `Landslide`, `Wildfire`, `Drought`) with client/server input validation plus three one-click Indian disaster presets.
- **Live ML Inference & Preprocessing Breakdown:** Displays engineered `WeatherScore`, `PopulationDensity`, and `InfrastructureScore` alongside the predicted `ImpactScore`, severity tier, and historical percentile.
- **Warehouse Inventory & Shortage Analysis:** Identifies the nearest regional warehouse via Haversine distance (or aggregates all 16 warehouses) and computes required, available, allocated, and shortage quantities with explicit units.
- **Dynamic Analytical Charts:** Renders two Matplotlib SVG visualizations from live model and shortage outputs: (1) *Resource Fulfillment vs. Shortage Breakdown* and (2) *Historical Impact Distribution & XGBoost Feature Importance*.

## 7. Repository Structure

```text
.
├── data/
│   ├── final_dataset.csv
│   └── inventory.csv
├── notebooks/
│   ├── 1_EDA_and_Preprocessing.ipynb
│   └── 2_Model_Training_and_Comparison.ipynb
├── model/
│   └── impact_model.joblib
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 8. Installation Instructions

```bash
git clone https://github.com/RyanTaylor2006/Project-149-disaster-management-.git
cd Project-149-disaster-management-
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

## 9. One-Command Application Startup

```bash
python app.py
```

Open `http://127.0.0.1:8000` in your browser to use the dashboard directly.

## 10. Limitations
- Historical training observations in `data/final_dataset.csv` are predominantly seismic events within the Indian subcontinent; non-seismic hazards use the same physical magnitude/intensity and environmental exposure scale during simulation.
- Resource requirements use standardized 3-day demographic planning ratios (`27%` children, `60%` adults, `13%` elderly, `5%` critical injury rate) rather than real-time hospital triage feeds.
- Warehouse stock in `data/inventory.csv` represents static baseline regional reserves unless updated externally.

## 11. Future Scope
- Integrate live meteorological and seismic alert feeds (IMD, USGS, GDACS) for automated event ingestion.
- Incorporate road-network travel times and multi-warehouse linear programming optimization to minimize delivery latency under roadblock constraints.
- Expand historical training records with balanced multi-hazard impact observations across floods, cyclones, and landslides.
