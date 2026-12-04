from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = BACKEND_ROOT.parent
MODEL_CANDIDATES = (
    BACKEND_ROOT / "impact_prediction_model.pkl",
    REPOSITORY_ROOT / "notebooks" / "impact_prediction_model.pkl",
)
FEATURE_COLUMNS = ["Magnitude", "WeatherScore", "WindSpeed", "PopulationDensity", "InfrastructureScore"]


def _model_path() -> Path:
    for path in MODEL_CANDIDATES:
        if path.is_file():
            return path
    expected = " or ".join(str(path) for path in MODEL_CANDIDATES)
    raise FileNotFoundError(f"Trained ML model not found. Expected it at: {expected}")


@lru_cache
def load_model():
    """Load the trained local ML pipeline once, not on every request."""
    return joblib.load(_model_path())


def predict_impact(features: dict[str, float]) -> float:
    """Run inference using the exact feature order used when the model was trained."""
    input_frame = pd.DataFrame([[features[column] for column in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    return float(load_model().predict(input_frame)[0])
