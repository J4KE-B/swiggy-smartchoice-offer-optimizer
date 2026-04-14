from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.data_prep import add_offer_features, load_data
from src.modeling import load_delivery_model
from src.offer_optimizer import BudgetConfig, offer_summary, optimize_offers
from src.recommender import build_restaurant_score, get_recommendations


st.set_page_config(page_title="Swiggy SmartChoice + Offer Optimizer", layout="wide")
st.title("Swiggy SmartChoice + Offer Optimizer")
st.caption("Restaurant intelligence, delivery prediction, recommendations, and offer optimization")


df = load_data()
scored_df = build_restaurant_score(df)


tab1, tab2, tab3, tab4 = st.tabs([
    "Market Insights",
    "Delivery Prediction",
    "Recommendations",
    "Offer Optimizer",
])

with tab1:
    st.subheader("Market Insights")

    col1, col2 = st.columns(2)
    with col1:
        st.write("Top cities by restaurant count")
        st.bar_chart(df["City"].value_counts().head(10))

    with col2:
        st.write("Average delivery time by city")
        city_delivery = df.groupby("City")["Delivery time"].mean().sort_values(ascending=False).head(10)
        st.bar_chart(city_delivery)

    st.write("Price vs Ratings")
    plot_df = df[["Price", "Avg ratings", "Total ratings", "City"]].copy()
    st.scatter_chart(plot_df, x="Price", y="Avg ratings", size="Total ratings", color="City")

with tab2:
    st.subheader("Delivery Time Prediction")
    model_exists = Path("models/delivery_time_model.joblib").exists()

    if not model_exists:
        st.warning("Model not found. Run: .venv/bin/python -m src.train")
    else:
        model = load_delivery_model()

        cities = sorted(df["City"].unique().tolist())
        city = st.selectbox("City", cities)
        area = st.selectbox("Area", sorted(df[df["City"] == city]["Area"].unique().tolist()))
        cuisine = st.text_input("Food type", "North Indian")
        price = st.slider("Price", 0, 2500, 350)
        rating = st.slider("Avg ratings", 2.0, 5.0, 4.0, 0.1)
        total_ratings = st.slider("Total ratings", 20, 10000, 150)

        payload = pd.DataFrame(
            [
                {
                    "City": city,
                    "Area": area,
                    "Food type": cuisine,
                    "Price": float(price),
                    "Avg ratings": float(rating),
                    "Total ratings": float(total_ratings),
                    "Cuisine Count": float(len([x for x in cuisine.split(",") if x.strip()])),
                    "Log Total Ratings": float(np.log1p(total_ratings)),
                }
            ]
        )

        pred = model.predict(payload)[0]
        st.success(f"Predicted delivery time: {pred:.1f} minutes")

with tab3:
    st.subheader("Smart Restaurant Recommendations")
    city = st.selectbox("Select city", sorted(scored_df["City"].unique()), key="rec_city")
    budget = st.slider("Max budget", 0, 2500, 500, key="rec_budget")
    max_time = st.slider("Max delivery time", 20, 109, 60, key="rec_time")
    cuisine_kw = st.text_input("Cuisine keyword", "", key="rec_kw")

    recs = get_recommendations(scored_df, city=city, budget=budget, max_delivery_time=max_time, cuisine_keyword=cuisine_kw)
    st.dataframe(recs, use_container_width=True)

with tab4:
    st.subheader("Offer Optimization")
    st.caption("Combines Swiggy-funded and restaurant-funded offers with budget constraints")

    swiggy_budget = st.slider("Swiggy-funded budget", 50_000, 500_000, 200_000, step=10_000)
    restaurant_budget = st.slider("Restaurant-funded budget", 50_000, 500_000, 150_000, step=10_000)

    offer_df = add_offer_features(scored_df)
    optimized = optimize_offers(offer_df, budget=BudgetConfig(swiggy_budget=swiggy_budget, restaurant_budget=restaurant_budget))
    summary = offer_summary(optimized)

    col1, col2, col3 = st.columns(3)
    col1.metric("Targeted Restaurants", summary["restaurants_targeted"])
    col2.metric("Low-Sales Targeted", summary["low_sales_targeted"])
    col3.metric("Avg Expected Uplift", f"{summary['avg_expected_uplift']:.2f}")

    st.write("Offer strategy split")
    st.bar_chart(optimized["Offer Strategy"].value_counts())

    st.write("Top offer recommendations")
    show_cols = [
        "Restaurant",
        "City",
        "Area",
        "Avg ratings",
        "Total ratings",
        "Delivery time",
        "Low Sales Flag",
        "Swiggy Offer",
        "Restaurant Offer",
        "Offer Strategy",
        "Expected Uplift Score",
    ]
    st.dataframe(
        optimized.sort_values("Expected Uplift Score", ascending=False).head(100)[show_cols],
        use_container_width=True,
    )

metrics_path = Path("outputs/project_metrics.json")
if metrics_path.exists():
    st.divider()
    st.subheader("Latest Offline Training Metrics")
    with metrics_path.open("r", encoding="utf-8") as f:
        st.json(json.load(f))
