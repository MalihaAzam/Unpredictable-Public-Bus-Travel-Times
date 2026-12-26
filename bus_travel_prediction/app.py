"""Flask web application for predicting Chattogram bus travel times."""

import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from generate_data import ROUTES


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "bus_travel_model.pkl"
METRICS_PATH = ROOT / "model_metrics.json"
app = Flask(__name__)
MODEL = None

TRAFFIC_OPTIONS = {"Low", "Medium", "High", "Severe"}
WEATHER_OPTIONS = {"Clear", "Cloudy", "Rainy", "Heavy Rain"}
ROAD_OPTIONS = {"Good", "Average", "Poor"}
PASSENGER_OPTIONS = {"Low", "Medium", "High"}


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run generate_data.py and train_model.py first."
        )
    return joblib.load(MODEL_PATH)


def rush_hour(hour: int) -> int:
    return int(8 <= hour <= 10 or 16 <= hour <= 19)


def make_prediction_input(
    route: str, hour: int, traffic: str, weather: str, road: str, passenger_load: str
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Route": route,
                "Distance_km": ROUTES[route],
                "Departure_Hour": hour,
                "Is_Rush_Hour": rush_hour(hour),
                "Traffic_Level": traffic,
                "Weather": weather,
                "Road_Condition": road,
                "Passenger_Load": passenger_load,
            }
        ]
    )


@app.get("/")
def index():
    return render_template("index.html", routes=ROUTES)


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Request body must be a JSON object."), 400

    route = payload.get("route")
    if route not in ROUTES:
        return jsonify(error="Please select a supported route."), 400
    try:
        hour = int(payload.get("departure_hour"))
    except (TypeError, ValueError):
        return jsonify(error="Departure hour must be an integer from 6 to 22."), 400
    if not 6 <= hour <= 22:
        return jsonify(error="Departure hour must be from 6 to 22."), 400

    selections = {
        "traffic": (payload.get("traffic"), TRAFFIC_OPTIONS),
        "weather": (payload.get("weather"), WEATHER_OPTIONS),
        "road": (payload.get("road"), ROAD_OPTIONS),
        "passenger_load": (payload.get("passenger_load"), PASSENGER_OPTIONS),
    }
    for field, (value, allowed) in selections.items():
        if value not in allowed:
            return jsonify(error=f"Invalid {field.replace('_', ' ')} selection."), 400

    input_row = make_prediction_input(
        route, hour, selections["traffic"][0], selections["weather"][0],
        selections["road"][0], selections["passenger_load"][0]
    )
    normal_row = make_prediction_input(route, hour, "Medium", "Clear", "Good", "Low")
    estimated_time = float(MODEL.predict(input_row)[0])
    normal_time = float(MODEL.predict(normal_row)[0])
    delay = max(0.0, estimated_time - normal_time)
    if delay >= 15:
        advisory = "Expect significant delays. Allow extra time and check live traffic before departure."
    elif delay >= 6:
        advisory = "Some delays are likely. Consider leaving a little earlier."
    elif rush_hour(hour):
        advisory = "Traffic may build during rush hour. Keep a small time buffer."
    else:
        advisory = "Conditions look manageable. Travel time may still vary with local traffic."

    return jsonify(
        estimated_time=round(estimated_time, 1),
        normal_time=round(normal_time, 1),
        delay=round(delay, 1),
        distance_km=ROUTES[route],
        is_rush_hour=bool(rush_hour(hour)),
        advisory=advisory,
    )


@app.get("/metrics")
def metrics():
    if not METRICS_PATH.exists():
        return jsonify(error="Model metrics are not available. Run train_model.py first."), 503
    with METRICS_PATH.open(encoding="utf-8") as metrics_file:
        return jsonify(json.load(metrics_file))


if __name__ == "__main__":
    MODEL = load_model()
    app.run(host="127.0.0.1", port=5000, debug=False)
