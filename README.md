# Swiggy SmartChoice + Offer Optimizer

An internship-ready data science project that uses restaurant-level Swiggy data to deliver:

- market and cuisine insights
- delivery-time prediction
- smart restaurant recommendations
- offer optimization for both Swiggy-funded and restaurant-funded campaigns

This project is designed for GitHub submission with clear code, reproducible runs, and a Streamlit app.

## Project Structure

```text
.
├── app.py
├── requirements.txt
├── swiggy.csv
├── data/
├── models/
├── outputs/
└── src/
    ├── data_prep.py
    ├── modeling.py
    ├── offer_optimizer.py
    ├── recommender.py
    └── train.py
```

## Business Problem

Swiggy offers come from two sources:

1. Swiggy-funded offers
- examples: FLAT 100 OFF, FREE DELIVERY
- objective: customer acquisition and retention

2. Restaurant-funded offers
- examples: 50% OFF up to 120
- objective: boost order volume and visibility

This project optimizes offer allocation under budget constraints while prioritizing low-sales restaurants.

## Methodology

### 1) Data Preparation
- cleans numeric fields
- creates feature columns like cuisine count, log total ratings, value score
- creates offer optimization features:
  - demand weakness
  - delivery friction
  - competition pressure
  - low-sales flag

### 2) Delivery-Time Prediction
- model: RandomForestRegressor
- target: Delivery time
- features: city, area, food type, price, ratings, rating volume, derived features
- outputs: MAE, RMSE, R2

### 3) Recommendation Engine
- builds SmartChoice score from quality, popularity, speed, and affordability
- filters by city, budget, delivery time, and cuisine keyword

### 4) Offer Optimizer
- predicts offer potential via proxy uplift scores:
  - acquisition potential
  - retention risk
  - sales recovery need
- allocates:
  - Swiggy-funded offers for acquisition/retention
  - restaurant-funded offers for low-sales and weak-demand restaurants
- enforces separate budget caps

## Setup

Use Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Training + Optimization

```bash
python -m src.train
```

Generated files:
- outputs/top_restaurants.csv
- outputs/offer_optimized_restaurants.csv
- outputs/project_metrics.json
- models/delivery_time_model.joblib

## Run App

```bash
streamlit run app.py
```

## Deploy (Recommended)

### Streamlit Community Cloud (live app)

1. Go to Streamlit Community Cloud and sign in with GitHub.
2. Create a new app from this repository.
3. Set `app.py` as the main file.
4. Deploy and copy the generated public URL.

### GitHub Pages (project landing page)

This repository includes a static landing page at `docs/index.html`.

Use GitHub Pages with:
- Branch: `main`
- Folder: `/docs`

After enabling, your project page URL is:

`https://j4ke-b.github.io/swiggy-smartchoice-offer-optimizer/`

You can then add your Streamlit live app URL to the landing page.

## Notes on Data Limitations

This dataset is restaurant-level and does not contain user/order/cohort campaign logs.
So acquisition, retention, and sales impacts are estimated via proxy-based simulation.

For production-grade optimization, integrate:
- order history
- campaign redemption logs
- cohort retention labels
- actual margin and take-rate constraints

## Resume / GitHub Value

This project demonstrates:
- feature engineering
- supervised modeling
- constrained offer strategy design
- product-facing analytics dashboarding
- business framing for growth + retention + restaurant success
