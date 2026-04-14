from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "delivery_time_model.joblib"
METRICS_PATH = MODEL_DIR / "delivery_time_metrics.json"


FEATURES = [
    "City",
    "Area",
    "Food type",
    "Price",
    "Avg ratings",
    "Total ratings",
    "Cuisine Count",
    "Log Total Ratings",
]
TARGET = "Delivery time"


def train_delivery_time_model(df: pd.DataFrame) -> dict:
    train_df = df.dropna(subset=[TARGET]).copy()
    X = train_df[FEATURES]
    y = train_df[TARGET]

    cat_cols = ["City", "Area", "Food type"]
    num_cols = ["Price", "Avg ratings", "Total ratings", "Cuisine Count", "Log Total Ratings"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=350,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, pred))
    metrics = {
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(rmse),
        "r2": float(r2_score(y_test, pred)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def load_delivery_model() -> Pipeline:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run src/train.py first.")
    return joblib.load(MODEL_PATH)
