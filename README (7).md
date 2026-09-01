# Dynamic Pricing Engine

Demand-aware fare optimization for ride-hailing platforms, combining rule-based surge pricing, machine learning price prediction, price elasticity estimation, and revenue optimization in a single reproducible pipeline.

## Overview

This project implements an end-to-end dynamic pricing system inspired by real-world surge pricing models used in ride-hailing marketplaces. It moves through the full lifecycle of a pricing engine — from raw trip-level data to a deployable price prediction model — while quantifying how price changes are expected to affect rider demand and platform revenue.

## Features

- **Exploratory Data Analysis** — distribution analysis, demand/supply visualization, correlation structure, and categorical price drivers
- **Feature Engineering** — demand-supply ratio, percentile-based demand/supply signals, encoded categorical and temporal features
- **Rule-Based Pricing Strategy** — percentile-threshold surge multiplier bounded within safe pricing limits
- **Machine Learning Price Prediction** — Linear Regression, Ridge Regression, Random Forest, Gradient Boosting, and XGBoost, with hyperparameter tuning via grid search
- **Model Evaluation** — MAE, RMSE, R², actual-vs-predicted diagnostics, feature importance, and residual analysis
- **Price Elasticity of Demand** — log-log regression to quantify rider sensitivity to price changes
- **Revenue Optimization Simulation** — elasticity-driven multiplier sweep to identify the revenue-maximizing price per ride segment
- **Deployment Artifact** — serialized model, scaler, and encoders with a ready-to-use prediction function

## Project Structure

```
.
├── Dynamic_Pricing_Engine.ipynb   # Main notebook — full pipeline
├── data/                          # Input dataset (not included)
└── README.md
```

## Requirements

```
python>=3.10
numpy
pandas
matplotlib
seaborn
plotly
scikit-learn
xgboost
joblib
```

Install with:

```bash
pip install -r requirements.txt
```

## Usage

1. Place your dataset as `data/dynamic_pricing.csv` with the following columns:

   | Column | Description |
   |---|---|
   | `Number_of_Riders` | Active rider demand at time of booking |
   | `Number_of_Drivers` | Available driver supply at time of booking |
   | `Location_Category` | Urban / Suburban / Rural |
   | `Customer_Loyalty_Status` | Regular / Silver / Gold |
   | `Number_of_Past_Rides` | Rider's historical ride count |
   | `Average_Ratings` | Rider's average rating |
   | `Time_of_Booking` | Morning / Afternoon / Evening / Night |
   | `Vehicle_Type` | Economy / Premium |
   | `Expected_Ride_Duration` | Estimated trip duration (minutes) |
   | `Historical_Cost_of_Ride` | Baseline fare for the trip |

2. Launch the notebook:

   ```bash
   jupyter notebook Dynamic_Pricing_Engine.ipynb
   ```

3. Run all cells sequentially. Trained model artifacts (`dynamic_pricing_xgb_model.pkl`, `dynamic_pricing_scaler.pkl`, `dynamic_pricing_label_encoders.pkl`) are saved to the working directory.

## Methodology

| Stage | Approach |
|---|---|
| Pricing Strategy | Percentile-based demand/supply surge multiplier, clipped to a defined price band |
| Price Prediction | Gradient-boosted regression trees (XGBoost) tuned via 5-fold cross-validated grid search |
| Elasticity Estimation | Log-log OLS regression between price and rider demand |
| Revenue Optimization | Per-segment simulation across a range of price multipliers to locate the revenue-maximizing point |

## Results Summary

The tuned XGBoost model outperforms linear and ensemble baselines on RMSE and R², and is used as the production price predictor. Feature importance analysis identifies demand-supply imbalance, location category, and vehicle type as the strongest price drivers. The elasticity estimate is used to bound simulated price multipliers to a range that avoids excessive demand loss.

## Possible Extensions

- Real-time streaming feature pipeline (Kafka / Spark Structured Streaming)
- Multi-armed bandit or contextual bandit approaches for live price experimentation
- Geo-spatial zone clustering for location-aware pricing
- Reinforcement learning for sequential, state-dependent pricing decisions
- REST API wrapper around the serialized model for production inference

## License

MIT
