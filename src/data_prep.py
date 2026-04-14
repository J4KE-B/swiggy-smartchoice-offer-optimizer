from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


NUMERIC_COLS = ["Price", "Avg ratings", "Total ratings", "Delivery time"]


def resolve_data_path() -> Path:
    candidates = [
        Path("data/swiggy.csv"),
        Path("swiggy.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("swiggy.csv not found in data/ or project root")


def load_data(path: Path | None = None) -> pd.DataFrame:
    file_path = path or resolve_data_path()
    df = pd.read_csv(file_path)

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Food type"] = df["Food type"].fillna("Unknown")
    df["Area"] = df["Area"].fillna("Unknown")
    df["City"] = df["City"].fillna("Unknown")
    df["Restaurant"] = df["Restaurant"].fillna("Unknown")

    cuisine_counts = df["Food type"].str.split(",").apply(len)
    df["Cuisine Count"] = cuisine_counts.astype(float)

    df["Log Total Ratings"] = np.log1p(df["Total ratings"])
    df["Value Score"] = (df["Avg ratings"] * np.log1p(df["Total ratings"])) / (df["Price"] + 1)

    return df


def add_offer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Area-cuisine peer group helps identify local underperformers.
    out["AreaCuisineKey"] = out["City"] + "|" + out["Area"] + "|" + out["Food type"].str.split(",").str[0]
    peer_avg_ratings = out.groupby("AreaCuisineKey")["Total ratings"].transform("mean")
    peer_avg_delivery = out.groupby("AreaCuisineKey")["Delivery time"].transform("mean")

    out["Demand Weakness"] = np.clip((peer_avg_ratings - out["Total ratings"]) / (peer_avg_ratings + 1), 0, 1)
    out["Delivery Friction"] = np.clip((out["Delivery time"] - peer_avg_delivery) / (peer_avg_delivery + 1), 0, 1)

    city_competition = out.groupby("City")["Restaurant"].transform("count")
    out["Competition Pressure"] = (city_competition - city_competition.min()) / (
        city_competition.max() - city_competition.min() + 1e-9
    )

    out["Low Sales Flag"] = (out["Total ratings"] <= out["Total ratings"].quantile(0.3)).astype(int)

    return out
