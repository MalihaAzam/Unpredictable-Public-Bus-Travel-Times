"""Preprocess trip data, train a random forest, and save metrics and charts."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "chattogram_bus_data.csv"
MODEL_PATH = ROOT / "bus_travel_model.pkl"
METRICS_PATH = ROOT / "model_metrics.json"
PLOTS_DIR = ROOT / "static" / "plots"
TARGET = "Travel_Time_Min"
CATEGORICAL_FEATURES = [
    "Route",
    "Traffic_Level",
    "Weather",
    "Road_Condition",
    "Passenger_Load",
]
NUMERICAL_FEATURES = ["Distance_km", "Departure_Hour", "Is_Rush_Hour"]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def train() -> dict[str, float]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run generate_data.py first.")

    data = pd.read_csv(DATA_PATH).dropna(subset=[TARGET]).copy()
    if data.empty:
        raise ValueError("The dataset has no rows with a valid travel-time target.")
    for column in CATEGORICAL_FEATURES:
        if data[column].isna().any():
            mode = data[column].mode(dropna=True)
            if mode.empty:
                raise ValueError(f"Cannot impute {column}: the column has no observed values.")
            data[column] = data[column].fillna(mode.iloc[0])

    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numerical", "passthrough", NUMERICAL_FEATURES),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=150, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "mae": round(float(mean_absolute_error(y_test, predictions)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 3),
        "r2": round(float(r2_score(y_test, predictions)), 4),
        "test_rows": int(len(y_test)),
        "training_rows": int(len(y_train)),
    }

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    fig, axis = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=predictions, alpha=0.65, s=42, color="#2474d2", ax=axis)
    lower = float(min(y_test.min(), predictions.min()))
    upper = float(max(y_test.max(), predictions.max()))
    axis.plot([lower, upper], [lower, upper], linestyle="--", color="#e06b4f", linewidth=2)
    axis.set(
        title="Actual vs. predicted travel time",
        xlabel="Actual travel time (minutes)",
        ylabel="Predicted travel time (minutes)",
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "actual_vs_predicted.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    permutation = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="r2",
        n_jobs=-1,
    )
    importance_data = pd.DataFrame(
        {
            "Feature": FEATURES,
            "Importance": permutation.importances_mean,
            "Std": permutation.importances_std,
        }
    )
    importance_data = importance_data.nlargest(8, "Importance").sort_values("Importance")
    fig, axis = plt.subplots(figsize=(9, 6))
    axis.barh(
        importance_data["Feature"].str.replace("_", " "),
        importance_data["Importance"],
        xerr=importance_data["Std"],
        color="#2878c8",
        capsize=3,
    )
    axis.axvline(0, color="#8190a1", linewidth=1)
    axis.set(
        title="Permutation feature importance (held-out test set)",
        xlabel="Decrease in test R² when shuffled",
        ylabel="",
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Trained model saved: {MODEL_PATH}")
    print(f"Evaluation metrics: {json.dumps(metrics)}")
    print("Held-out permutation importance (mean R² decrease):")
    print(importance_data.to_string(index=False, formatters={"Importance": "{:.4f}".format}))
    print(f"Charts saved in: {PLOTS_DIR}")
    return metrics


if __name__ == "__main__":
    train()
