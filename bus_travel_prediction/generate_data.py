"""Generate a reproducible synthetic dataset of public bus trips in Chattogram."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "chattogram_bus_data.csv"
RANDOM_STATE = 42
ROWS = 2_500

ROUTES = {
    "GEC Circle to Agrabad": 6.5,
    "New Market to Bahaddarhat": 5.8,
    "Muradpur to Patenga": 18.0,
    "Oxygen to Chawkbazar": 6.2,
    "AK Khan to New Market": 9.5,
    "Bahaddarhat to Agrabad": 9.0,
    "2 No. Gate to Halishahar": 7.5,
    "Nasirabad to EPZ": 11.5,
}

TRAFFIC_MULTIPLIERS = {"Low": 1.0, "Medium": 1.25, "High": 1.65, "Severe": 2.15}
WEATHER_MULTIPLIERS = {"Clear": 1.0, "Cloudy": 1.04, "Rainy": 1.22, "Heavy Rain": 1.48}
ROAD_MULTIPLIERS = {"Good": 1.0, "Average": 1.12, "Poor": 1.30}
LOAD_MULTIPLIERS = {"Low": 1.0, "Medium": 1.06, "High": 1.13}


def _weighted_choice(rng: np.random.Generator, values: list[str], weights: list[float]) -> str:
    return str(rng.choice(values, p=weights))


def generate_dataset(rows: int = ROWS, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Create trip inputs and plausible travel times with independent random noise."""
    rng = np.random.default_rng(random_state)
    route_names = list(ROUTES)
    traffic_names = list(TRAFFIC_MULTIPLIERS)
    weather_names = list(WEATHER_MULTIPLIERS)
    road_names = list(ROAD_MULTIPLIERS)
    load_names = list(LOAD_MULTIPLIERS)
    records = []

    for _ in range(rows):
        route = str(rng.choice(route_names))
        hour = int(rng.integers(6, 23))
        is_rush_hour = int(8 <= hour <= 10 or 16 <= hour <= 19)
        traffic_weights = (
            [0.08, 0.30, 0.42, 0.20]
            if is_rush_hour
            else [0.35, 0.42, 0.18, 0.05]
        )
        traffic = _weighted_choice(rng, traffic_names, traffic_weights)
        weather = _weighted_choice(rng, weather_names, [0.55, 0.22, 0.18, 0.05])
        road = _weighted_choice(rng, road_names, [0.35, 0.45, 0.20])
        passenger_load = _weighted_choice(rng, load_names, [0.28, 0.47, 0.25])

        base_time = ROUTES[route] / 22.0 * 60.0
        rush_multiplier = 1.15 if is_rush_hour else 1.0
        travel_time = (
            base_time
            * TRAFFIC_MULTIPLIERS[traffic]
            * WEATHER_MULTIPLIERS[weather]
            * ROAD_MULTIPLIERS[road]
            * LOAD_MULTIPLIERS[passenger_load]
            * rush_multiplier
            + rng.normal(0.0, max(1.0, base_time * 0.07))
        )
        records.append(
            {
                "Route": route,
                "Distance_km": ROUTES[route],
                "Departure_Hour": hour,
                "Is_Rush_Hour": is_rush_hour,
                "Traffic_Level": traffic,
                "Weather": weather,
                "Road_Condition": road,
                "Passenger_Load": passenger_load,
                "Travel_Time_Min": round(max(4.0, travel_time), 2),
            }
        )

    data = pd.DataFrame.from_records(records)
    for column in ("Weather", "Road_Condition", "Traffic_Level"):
        missing_indices = rng.choice(data.index, size=round(rows * 0.02), replace=False)
        data.loc[missing_indices, column] = np.nan
    return data


if __name__ == "__main__":
    dataset = generate_dataset()
    dataset.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(dataset):,} trip records: {OUTPUT_PATH}")
    print(f"Missing values by column:\n{dataset.isna().sum().to_string()}")
