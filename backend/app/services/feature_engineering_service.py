"""Small, local feature calculations used by the disaster impact model."""


def calculate_weather_score(weather: dict[str, float]) -> float:
    """Create a 0-1 weather score from user-entered weather values."""
    temperature_score = min(max(weather["temperature"] / 50.0, 0.0), 1.0)
    humidity_score = min(max(weather["humidity"] / 100.0, 0.0), 1.0)
    rainfall_score = min(max(weather["rainfall"] / 50.0, 0.0), 1.0)
    return round((temperature_score + humidity_score + rainfall_score) / 3, 6)


def estimate_population_density(affected_population: int) -> float:
    """Estimate people per square kilometre over a 25 km response radius."""
    return round(affected_population / (3.141592653589793 * 25 ** 2), 6)
