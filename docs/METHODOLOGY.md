# Methodology

Scope: a historical fare model, a bounded surge policy, and a profit simulator built on NYC TLC High-Volume
For-Hire Vehicle (HVFHV) trip records for January–March 2024. The data are real platform trips. The study is
observational. It does not estimate price elasticity of demand, and it makes no causal or ROI claim.

## 1. Problem framing and decision link

A ride-hailing platform must quote a price for each trip request. Two decisions follow:

1. **What is the no-surge fare for this request?** The model predicts the observed `base_passenger_fare`
   (before tolls, tips, taxes and fees) from request-time information and the route estimate.
2. **How much should the fare be scaled for current demand?** A policy multiplies the predicted fare by a
   bounded factor that rises with demand pressure. The dynamic price is `base fare × multiplier`.

The model is never trained on a price that the policy produced. The fare model's target is the historical
fare, and the policy sits on top of it as a separate, explicit layer (DP-R2).

## 2. Data

| Item | Value | Source |
|---|---|---|
| Raw trip rows, Jan–Mar 2024 | 60,303,866 | Parquet footers, `data/raw/SOURCE.md` |
| Rows kept by validity rules | 57,361,878 (95.1%) | `reports/cleaning_report.json` |
| Modelling sample | 286,923 trips (0.5%, seeded per row group) | `reports/cleaning_report.json` |
| Modelling frame | 185,566 training trips (60 days), 101,357 test trips (31 days) | `reports/split_summary.json` |

The modelling frame is a **0.5% seeded sample** of the valid trips. All model, CV, test and simulator numbers in
this repository are sample-based. The full-population aggregates are computed over all valid trips in the January–March stream, not the sample:
the request counts that feed demand pressure, the training demand profile, and the identification audit.

Dropped rows by rule (sum = 2,941,988):

| Rule | Rows |
|---|---|
| Pickup zone not in the taxi-zone service area | 2,294,784 |
| Pickup before request time | 565,796 |
| Access-a-Ride (administered by the MTA) trips | 45,416 |
| Base fare missing or non-positive | 16,685 |
| Trip miles missing or non-positive | 7,578 |
| Driver pay missing or non-positive | 10,861 |
| Request outside the window 2024-01-01 to 2024-04-01 | 864 |
| Dropoff not after pickup | 4 |
| Trip time missing or non-positive | 0 |

Platform codes (`hvfhs_license_num`): HV0002 Juno, HV0003 Uber, HV0004 Via, HV0005 Lyft.

## 3. Target, features and leakage rules

**Target:** `base_passenger_fare`.

**Banned as features** (enforced in `pricing.features.BANNED_AS_FEATURES` and checked in `scripts/validate_data.py`
and the test suite): the target, `driver_pay`, `cost_per_minute`, `tips`, `tolls`, `bcf`, `sales_tax`,
`congestion_surcharge`, `airport_fee`, settlement and outcome fields, timestamps after the request
(`on_scene`, `pickup`, `dropoff`), derived price fields (`dynamic_price`, `multiplier`, `policy_branch`), and the
split key.

**Feature sets** (`pricing.features.FEATURE_SETS`):

| Set | Columns |
|---|---|
| `full` | zones, time, platform, route, market state |
| `no_market` | zones, time, platform, route (**served fare model**) |
| `no_route` | zones, time, platform, market state (ablation) |
| `booking_only` | zones, time, platform (ablation) |

- Zones: `PULocationID`, `DOLocationID`.
- Time: `hour`, `dow` of the request (local time).
- Platform: `hvfhs_license_num`, `shared_request_flag`, `wav_request_flag`.
- Route: `trip_miles`, `trip_minutes`.
- Market state: `recent_requests_60m` (requests in the four 15-minute slots before the request slot) and
  `expected_requests_60m` (the same four slots in the training-only typical profile). They enter the model as
  `demand_pressure = (recent + s) / (expected + s)` with smoothing `s = 1`, plus log transforms.

**Route-proxy caveat.** `trip_miles` and `trip_minutes` are the realised trip distance and duration. A
quote-time system would use a routing-engine estimate instead. These values are therefore proxies, and the
fare-model errors reported here are optimistic relative to a quote-time estimate. They are reported as such.

**Market-state leakage.** The recent count is computed only from earlier slots of the same zone. The expected
count comes from a profile fitted on training days only (`profile_uses_test_days: false`). Serving and training
use the same arithmetic. A test checks that `expected_for_timestamp` (serving) equals `lagged_window`
(training) to 1e-12 (`tests/test_market.py`).

## 4. Split and validation design

- **Split key:** `request_datetime`, not the file month. Splitting by file month put 26 sample rows on the wrong
  side and created a train/test day overlap. That bug was found and fixed; the audit trail is in `AUDIT.md`.
- **Training:** January–February 2024 (60 days). **Locked test:** March 2024 (31 days). All training days precede
  all test days, and no calendar day is shared.
- **Model selection:** repeated grouped cross-validation on training months only. Folds are grouped by calendar
  day, so no day is split across train and validation. Each family runs **5 outer folds × 4 repeats**. Folds are
  identical across models, so every comparison is paired.
- **Equal tuning budget:** each tuned family (ridge, histogram gradient boosting, random forest) gets 8
  configurations, scored by a 3-fold inner day-grouped CV on the training months (`reports/tuning_results.csv`).
- **Test:** each selected model is fitted once on all training months and predicted once on March. The test set
  is not used for tuning, feature choice or alpha selection.
- **Uncertainty:** bootstrap intervals resample whole days (`pricing.evaluate.cluster_bootstrap_difference`,
  2,000 draws). Paired fold differences are reported with a t-interval that is labelled indicative, because
  repeated folds are correlated.

Baselines in every table:

- `global_mean`: predicts the training mean fare.
- `distance_time_linear`: ordinary least squares on miles and minutes.
- No-surge baseline: the served no-surge fare is the base model itself. Policy uplift is measured against
  multiplier 1 (no surge) on the same trips.

Models: ridge regression, histogram gradient boosting (HGB), random forest (RF). One scikit-learn `Pipeline` per
model holds the encoders, scalers and estimator. Every encoder and scaler is fitted inside the pipeline on
training folds only.

## 5. Results of the comparison

See `docs/RESULTS.md` for the full tables. Summary: HGB has the lowest CV and test MAE among the candidates,
and every baseline is beaten with a day-clustered bootstrap interval that excludes zero.

## 6. Served fare model and why it has no market features

The winner by CV MAE is HGB on the `full` feature set. The **served** fare model is HGB on `no_market`
(zones, time, platform, route). The reason is structural. If the fare model learned from demand pressure, the
historical fare would already contain the platform's own surge response. The policy would then multiply a
price that already includes surge, and the layers would be double-counted. Keeping market state out of the fare
model means demand pressure reaches the price only through the explicit policy layer.

The cost is measured and reported. In CV, `no_market` is 0.0176 MAE worse than `full` (95% paired interval
[0.0134, 0.0218]). On the locked test the two are equal to four decimals (3.7883 vs 3.7886). Permutation
importance and partial dependence use the `full` model, because they interpret the winner.

## 7. Interpretation (DP-R5)

- **Grouped permutation importance** on a seeded sample of 30,000 locked-test rows, with 3 repeats per feature
  group. The rows are the held-out test month rather than inside-CV folds (a deviation from DP-R5's wording). No
  choice was made on this sample after it was used. Columns are permuted together within a group so that correlated inputs are not split apart.
  Baseline MAE on that sample is 3.7604.
- **Partial-dependence curves** (`reports/partial_dependence.csv`) for demand pressure and trip miles, on the same
  sample. Demand-pressure curves move the recent count jointly with pressure, so they are not a pure
  single-variable effect.
- **Error by segment** (`reports/error_by_segment.csv`) over the full test month, by pickup borough, time band,
  distance band, platform and shared flag. Bias is defined as mean(prediction − actual). A negative bias means
  predictions are below the observed fare.
- **Observed multiplier:** observed fare ÷ no-surge prediction, by demand-pressure decile. This is descriptive.
  Spearman ρ between pressure and the observed multiplier is 0.043 on test (n = 101,357) and 0.039 on training
  out-of-fold predictions. These are weak associations, not causal effects.

## 8. Elasticity identification audit (DP-R6)

Zone × hour-of-week cells with at least 10 trips (488,091 cells, full population of valid trips) are regressed on
log trip count against log mean fare, in three specifications:

| Specification | Fare coefficient | HC1 SE |
|---|---|---|
| 1. pooled | +0.4195 | 0.0065 |
| 2. plus trip mix (log mean miles) | +2.6197 | 0.0068 |
| 3. zone and hour-of-week fixed effects | +1.1256 | 0.0095 |

The coefficient changes by 2.20 across specifications. Fixed effects are absorbed by alternating-projection
demeaning, which avoids a dummy matrix (too large for the 1 GB sandbox). Demeaning does not reduce degrees of
freedom, so HC1 intervals are slightly optimistic. The verdict, emitted by code and checked by a test, is:

> Price elasticity of demand is not identified from this dataset; the simulator's scenarios are assumptions, not estimates.

No elasticity is reported. Prices are set by the platform, so the fare moves with unobserved demand and supply
at the same time. Both channels cannot be separated in this data.

## 9. Policy layer (DP-R8)

```
pressure  = (recent + s) / (expected + s)          s = 1, training profile
multiplier = clip(1 + alpha * (pressure - 1), lower, upper)     lower = 0.8, upper = 1.5
dynamic_price = base_fare * multiplier
```

- **Alpha** is selected on training months only. Out-of-fold base predictions and observed driver pay are used.
  The objective is mean profit uplift across the five demand scenarios (`reports/policy_alpha_selection.csv`).
  The selected alpha is **0.3**.
- **Branches** are mutually exclusive and sum to 100% of trips: `neutral`, `surge`, `capped_surge`, `discount`,
  `floored_discount`. Shares are in `reports/policy_trigger_rates.csv`. No branch is dead; `floored_discount`
  is active but rare (0.09%).
- **Thresholds are ratio-based**, not learned from test data, and nothing on the test month is tuned.

## 10. Profit simulator (DP-R7)

Profit for a segment with multiplier `m` is:

    profit(m) = sum_i (m · F_i − c_i) · D(m)     with D(1) = 1

where `F_i` is the base fare and `c_i` is the cost, set to the **observed driver pay** on each trip. The
simulator accepts any `c ≥ 0`, but the release does not expose a separate cost configuration. The tested
invariant below uses c = 0.

- **Demand scenarios** (assumptions, not estimates): constant elasticity e ∈ {−0.3, −0.8, −1.2, −2.0} and one
  logistic response (slope 4, midpoint 1.2). Multipliers apply to the base fare.
- **Grid:** m ∈ [0.7, 2.5], step 0.01, endpoints included.
- **Boundary flags:** an argmax on the first or last grid point is labelled `boundary` and reports no market
  optimum. It means the grid is too narrow or the objective is monotone.
- **Closed form:** for constant elasticity e < −1 and c > 0, the first-order condition gives
  `m* = e·C / (F·(1 + e))`. The code reports it next to the grid argmax.
- **Segment sweeps:** pickup borough × time band (25 segments × 5 scenarios) in `reports/simulator_segments.csv`.

**Degeneracy invariant (tested):** with c = 0 and −1 < e < 0, profit = F·m^(1+e) rises in m, so the argmax sits
on the grid edge and is flagged. `tests/test_simulator.py` checks this.

## 11. Serving bundle and API (DP-R9)

`models/pricing_bundle.joblib` is one joblib file containing the served pipeline, policy parameters, the
training-only demand profile, the zone list, the feature specification, metadata and golden records.

Metadata: package version, Python and library versions, git SHA, data fingerprint (`data_sha256`, the digest of
the pinned raw-file digests, the zone-lookup digest, the modelling-frame digest and the profile digest), config
SHA-256, bundle SHA-256, and the selected hyperparameters.

```python
engine.predict_price(features, base_fare=None)
# -> {"base_fare_pred", "base_fare_source", "demand_pressure", "multiplier", "dynamic_price", "policy_branch", ...}
```

- `base_fare` is optional. When it is supplied, it replaces the model prediction and is labelled
  `base_fare_source = "supplied"`. Multipliers always apply to the base fare.
- **Unseen-category policy:** requests for zones outside the 260 zones seen in training, unknown platform codes,
  flags other than Y/N, missing keys, and non-positive trip estimates are **rejected with an explicit error**.
  Nothing is imputed silently. Rare training categories (fewer than 30 rows) are grouped by the encoder's
  infrequent-category handling.
- **Golden test:** the bundle stores five golden requests with expected outputs. A fresh Python process loads the
  bundle and must reproduce them to 1e-9 (`tests/test_fixture_pipeline.py`).

## 12. Reproducibility

- Pinned runtime and development dependencies (`requirements.txt`, `requirements-dev.txt`), matching the
  imports; Python 3.13.
- Fixed seeds (`project.seed`) and `PYTHONHASHSEED=0`. No global warning suppression.
- Every raw file and the zone lookup is verified against a SHA-256 pin before use.
- `make all` runs: `data → features → validate → fit → policy → score → notebook → test`.
- CI runs ruff (lint and format), mypy, and pytest, including the fixture pipeline and the fresh-process golden
  check. CI does not download the 1.4 GB raw files. The full reproduction is local or in a clean environment.

## 13. Known limitations (summary; see MODEL_CARD.md)

- Observational data. Price-to-demand relationships are not identified (section 8).
- Route inputs are realised values, not quote-time estimates (section 3).
- The modelling frame is a 0.5% sample of valid trips.
- Demand responses are assumed. Simulator percentage uplifts are unstable because the baseline margin is small
  (mean realised margin $5.52 per trip; see RESULTS.md).
- Several simulator scenarios sit on the grid edge and report no market optimum.
- The served fare model is biased low on average (−0.93, mean prediction − actual) and most biased on long trips.
- The cost basis is observed driver pay only.
- The test month contains a driver-pay rate change effective 1 March 2024 (TLC Industry Notice 24-02). Its effect
  is not modelled.
