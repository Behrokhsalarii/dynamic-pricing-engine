# Model card: dynamic pricing engine (fare model and surge policy)

## Model details
- **Name:** dynamic-pricing-engine, version 1.0.0.
- **Type:** two layers. (1) Histogram gradient-boosting regressor (scikit-learn 1.6.1) predicting the observed
  base passenger fare. (2) A bounded linear surge policy on demand pressure.
- **Served feature set:** zones, request hour and weekday, platform code, shared and WAV flags, trip miles, trip
  minutes (`no_market`). Demand pressure is **not** an input to the fare model.
- **Policy:** `multiplier = clip(1 + 0.3 × (pressure − 1), 0.8, 1.5)`. `dynamic_price = base_fare × multiplier`.
- **Artefact:** `models/pricing_bundle.joblib` (see `docs/METHODOLOGY.md` section 11).
- **Owner and licence:** repository author. MIT, as declared by the original repository. Confirm before publishing.

## Intended use
- Research and portfolio demonstration of a leakage-free, baseline-first fare model and a transparent policy
  layer on real public trip data.
- Illustrating how a bounded surge rule is evaluated against a no-surge baseline.

## Out-of-scope use
- **Not for live pricing of rides.** The model is trained on observed prices, not on counterfactual prices.
- **Not for elasticity or demand-response claims.** The data do not identify them (`docs/METHODOLOGY.md` section 8).
- **Not for rider- or driver-level decisions** (eligibility, pay, or pricing that could disadvantage groups).
- **Not for any city, platform or period other than NYC HVFHS 2024 Q1 without re-validation.**

## Training and evaluation data
- NYC TLC High-Volume FHV trip records, January–March 2024, Uber, Lyft, Via and Juno trips
  (`data/raw/SOURCE.md`). Modelling frame: 0.5% seeded sample of valid trips.
- Training: January–February 2024 (185,566 sample trips, 60 days). Locked test: March 2024 (101,357, 31 days).

## Metrics (headline, from `docs/RESULTS.md`)
- Served fare model, locked test: MAE 3.7883, RMSE 7.2463, R² 0.8279, MdAPE 0.112.
- Cross-validated MAE (20 folds, training months): 3.5442 for the served model; 3.5266 for the full-feature winner.
- Baselines on test: global mean MAE 11.79; distance–time linear MAE 4.58.

## Fairness and subgroup performance
- Subgroup MAE varies by segment (`reports/error_by_segment.csv`): Bronx 2.40 to Manhattan 4.90; trips under 2 miles
  2.24 to trips over 10 miles 8.87; Uber 3.93, Lyft 3.39.
- These are fare-accuracy differences, not outcome fairness. No protected attribute is used. Pickup borough and
  distance are correlated with income and demographics, so differences may carry real-world equity effects.
  No fairness audit was performed.

## Known limitations and failure modes
- **Systematic underprediction:** bias −0.93 on test (mean prediction − actual). Largest on trips over 10 miles
  (−2.64). Predictions are below observed fares on average.
- **Route inputs are realised values.** Quote-time estimates would be noisier. Fare errors are therefore optimistic.
- **Observational data.** Surge-related associations are descriptive. Coefficients are not causal.
- **Demand responses are assumed.** Simulator outputs depend on scenarios, not data. Several scenarios sit on the
  grid edge and carry no market optimum.
- **Rule-based policy.** Ratio-based and bounded. The surge branch covers about 61% of trips and the discount
  branch about 38% (test month). That distribution is a property of the rule, not evidence about demand.
- **Thin margins.** Mean realised margin is $5.52 per trip, so percentage uplifts are unstable.
- **Unseen inputs are rejected**, not imputed: zones outside the 260 served zones, unknown platform codes, bad
  flags, and non-positive trip estimates raise an error.
- **Time drift.** A driver-pay rate change took effect on 1 March 2024 (TLC Industry Notice 24-02). It falls in the
  test month and is not modelled. Retraining is required when the pay rules or fare structure change.
- **Cost basis.** The profit simulator uses observed driver pay only.

## Ethical considerations
- Prices in this project are illustrative. A real system that surge-prices riders can cause harm during emergencies
  and to low-income riders. Any deployment needs regulatory review, consumer-protection checks and a monitored
  appeal path.

## Reproducibility
- Pinned dependencies, fixed seeds, SHA-256 verified inputs, `make all`, golden fresh-process check.
