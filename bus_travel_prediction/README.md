# RouteWise — Chattogram Bus Travel Time Prediction

**A Machine Learning-Based Prediction System for Unpredictable Public Bus Travel Times**  
Course: **CSE-466, Python Based Project**

RouteWise is a Flask web application that estimates public bus travel times for selected routes in Chattogram, Bangladesh. It uses a Random Forest regression pipeline trained on a reproducible synthetic dataset. The responsive browser interface provides trip forecasts, model metrics, and training charts without a page reload.

## Features

- 2,500 synthetic trip records spanning eight Chattogram routes, with weather, traffic, road, load, and departure-time inputs.
- Preprocessing with modal categorical imputation and a scikit-learn `ColumnTransformer` / `Pipeline`.
- Random Forest model with MAE, RMSE, and R² evaluation.
- Feature importance measured by permutation on the held-out test set (mean R² decrease when a feature is shuffled).
- Interactive Flask prediction form, route-distance and rush-hour indicators, travel advisory, and model insight charts.

## Requirements

- Python 3.11 or newer (the current unpinned dependencies require Python 3.11+)
- pip

## Setup and run

From this directory, create and activate a virtual environment, install dependencies, and generate the model artifacts:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python generate_data.py
python train_model.py
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). To regenerate the data and model, rerun `generate_data.py` and `train_model.py` in that order.

Generated files:

- `chattogram_bus_data.csv`
- `bus_travel_model.pkl`
- `model_metrics.json`
- `static/plots/actual_vs_predicted.png`
- `static/plots/feature_importance.png`

## API

`POST /predict` accepts JSON fields `route`, `departure_hour` (6–22), `traffic`, `weather`, `road`, and `passenger_load`. It returns `estimated_time`, `normal_time`, `delay`, `distance_km`, `is_rush_hour`, and `advisory`.

`GET /metrics` returns the saved evaluation metrics.

The generated records are synthetic and the displayed estimates are for educational demonstration; they are not live traffic predictions.
