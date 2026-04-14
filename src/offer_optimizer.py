from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BudgetConfig:
    swiggy_budget: float = 200_000
    restaurant_budget: float = 150_000


def _offer_uplift_proxy(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Proxy uplift scores due to no order/cohort table in this dataset.
    out["Acquisition Potential"] = 0.45 * out["Demand Weakness"] + 0.35 * out["Competition Pressure"] + 0.2 * (
        1 - np.clip(out["Avg ratings"] / 5, 0, 1)
    )
    out["Retention Risk"] = 0.5 * out["Delivery Friction"] + 0.3 * (1 - np.clip(out["Avg ratings"] / 5, 0, 1)) + 0.2 * out[
        "Demand Weakness"
    ]
    out["Sales Recovery Need"] = 0.7 * out["Demand Weakness"] + 0.3 * out["Low Sales Flag"]

    return out


def optimize_offers(df: pd.DataFrame, budget: BudgetConfig = BudgetConfig()) -> pd.DataFrame:
    out = _offer_uplift_proxy(df)

    out["Swiggy Offer"] = "No Offer"
    out["Restaurant Offer"] = "No Offer"
    out["Expected Uplift Score"] = 0.0
    out["Swiggy Cost"] = 0.0
    out["Restaurant Cost"] = 0.0

    swiggy_sorted = out.sort_values(["Acquisition Potential", "Retention Risk"], ascending=False).index
    restaurant_sorted = out.sort_values(["Sales Recovery Need", "Demand Weakness"], ascending=False).index

    swiggy_spent = 0.0
    for idx in swiggy_sorted:
        if swiggy_spent >= budget.swiggy_budget:
            break

        row = out.loc[idx]
        if row["Retention Risk"] > 0.45:
            offer = "FREE DELIVERY"
            cost = 35.0
            uplift = 0.22
        elif row["Acquisition Potential"] > 0.5:
            offer = "FLAT 100 OFF"
            cost = 100.0
            uplift = 0.28
        else:
            continue

        if swiggy_spent + cost <= budget.swiggy_budget:
            out.at[idx, "Swiggy Offer"] = offer
            out.at[idx, "Swiggy Cost"] = cost
            out.at[idx, "Expected Uplift Score"] += uplift
            swiggy_spent += cost

    restaurant_spent = 0.0
    for idx in restaurant_sorted:
        if restaurant_spent >= budget.restaurant_budget:
            break

        row = out.loc[idx]
        if row["Sales Recovery Need"] > 0.55:
            offer = "50% OFF up to 120"
            cost = 80.0
            uplift = 0.33
        elif row["Sales Recovery Need"] > 0.4:
            offer = "30% OFF up to 75"
            cost = 45.0
            uplift = 0.19
        else:
            continue

        if restaurant_spent + cost <= budget.restaurant_budget:
            out.at[idx, "Restaurant Offer"] = offer
            out.at[idx, "Restaurant Cost"] = cost
            out.at[idx, "Expected Uplift Score"] += uplift
            restaurant_spent += cost

    out["Offer Strategy"] = np.select(
        [
            (out["Swiggy Offer"] != "No Offer") & (out["Restaurant Offer"] != "No Offer"),
            (out["Swiggy Offer"] != "No Offer") & (out["Restaurant Offer"] == "No Offer"),
            (out["Swiggy Offer"] == "No Offer") & (out["Restaurant Offer"] != "No Offer"),
        ],
        ["Hybrid", "Swiggy-Funded", "Restaurant-Funded"],
        default="No Offer",
    )

    return out


def offer_summary(optimized_df: pd.DataFrame) -> dict:
    return {
        "restaurants_targeted": int((optimized_df["Offer Strategy"] != "No Offer").sum()),
        "low_sales_targeted": int(
            ((optimized_df["Offer Strategy"] != "No Offer") & (optimized_df["Low Sales Flag"] == 1)).sum()
        ),
        "swiggy_cost_total": float(optimized_df["Swiggy Cost"].sum()),
        "restaurant_cost_total": float(optimized_df["Restaurant Cost"].sum()),
        "avg_expected_uplift": float(optimized_df.loc[optimized_df["Offer Strategy"] != "No Offer", "Expected Uplift Score"].mean()),
    }
