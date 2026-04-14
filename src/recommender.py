from __future__ import annotations

import pandas as pd


def build_restaurant_score(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    rating_n = (out["Avg ratings"] - out["Avg ratings"].min()) / (
        out["Avg ratings"].max() - out["Avg ratings"].min() + 1e-9
    )
    popularity_n = (out["Log Total Ratings"] - out["Log Total Ratings"].min()) / (
        out["Log Total Ratings"].max() - out["Log Total Ratings"].min() + 1e-9
    )
    price_n = 1 - (out["Price"] - out["Price"].min()) / (out["Price"].max() - out["Price"].min() + 1e-9)
    speed_n = 1 - (out["Delivery time"] - out["Delivery time"].min()) / (
        out["Delivery time"].max() - out["Delivery time"].min() + 1e-9
    )

    out["SmartChoice Score"] = (
        0.35 * rating_n
        + 0.25 * popularity_n
        + 0.2 * speed_n
        + 0.2 * price_n
    ) * 100

    return out


def get_recommendations(
    scored_df: pd.DataFrame,
    city: str,
    budget: float,
    max_delivery_time: float,
    cuisine_keyword: str,
    top_k: int = 10,
) -> pd.DataFrame:
    filtered = scored_df[scored_df["City"] == city].copy()
    filtered = filtered[filtered["Price"] <= budget]
    filtered = filtered[filtered["Delivery time"] <= max_delivery_time]

    if cuisine_keyword.strip():
        kw = cuisine_keyword.strip().lower()
        filtered = filtered[filtered["Food type"].str.lower().str.contains(kw, na=False)]

    cols = [
        "Restaurant",
        "Area",
        "City",
        "Food type",
        "Price",
        "Avg ratings",
        "Total ratings",
        "Delivery time",
        "SmartChoice Score",
    ]

    return filtered.sort_values("SmartChoice Score", ascending=False)[cols].head(top_k)
