from __future__ import annotations

import json
from pathlib import Path

from src.data_prep import add_offer_features, load_data
from src.modeling import train_delivery_time_model
from src.offer_optimizer import offer_summary, optimize_offers
from src.recommender import build_restaurant_score


def main() -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    df = load_data()
    scored_df = build_restaurant_score(df)

    metrics = train_delivery_time_model(scored_df)

    offer_df = add_offer_features(scored_df)
    optimized = optimize_offers(offer_df)
    summary = offer_summary(optimized)

    scored_df.sort_values("SmartChoice Score", ascending=False).head(500).to_csv(
        output_dir / "top_restaurants.csv", index=False
    )
    optimized.sort_values("Expected Uplift Score", ascending=False).to_csv(
        output_dir / "offer_optimized_restaurants.csv", index=False
    )

    with (output_dir / "project_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model_metrics": metrics,
                "offer_summary": summary,
            },
            f,
            indent=2,
        )

    print("Training and optimization complete.")
    print("Saved: outputs/top_restaurants.csv")
    print("Saved: outputs/offer_optimized_restaurants.csv")
    print("Saved: outputs/project_metrics.json")


if __name__ == "__main__":
    main()
