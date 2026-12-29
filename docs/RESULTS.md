# Results

All figures come from the artefacts in `reports/` and `figures/`. The full configuration was run as
`scripts/run_model_stage.py` (5 outer folds × 4 repeats). Every value below is traceable to a file named in its
section. The notebook `notebooks/01_pricing_report.ipynb` reprints the same tables with committed outputs.

Currency is USD (NYC trips). Fares and errors are per trip.

## 1. Cross-validated model comparison (training months, 20 folds)

Source: `reports/cv_summary.csv` (full feature set unless noted), `reports/cv_paired_differences.csv`.

| Model | MAE mean | MAE SD | RMSE mean | R² mean |
|---|---|---|---|---|
| Global mean (baseline) | 11.2170 | 0.1620 | 16.1408 | −0.0004 |
| Distance–time linear (baseline) | 4.4263 | 0.1273 | 7.9559 | 0.7567 |
| Ridge | 4.0277 | 0.1209 | 7.1703 | 0.8022 |
| Random forest | 3.8388 | 0.1133 | 7.1762 | 0.8020 |
| **Histogram gradient boosting (winner)** | **3.5266** | 0.1230 | 6.7767 | 0.8234 |
| HGB, no market features (served) | 3.5442 | 0.1197 | 6.7885 | 0.8228 |
| HGB, no route (ablation) | 5.8113 | 0.1164 | 9.4274 | 0.6585 |
| HGB, booking only (ablation) | 5.8195 | 0.1581 | 9.4469 | 0.6570 |

Paired differences (MAE; negative favours the first model), 20 folds:

| Comparison | Mean difference | Interval (t, indicative) |
|---|---|---|
| HGB − global mean | −7.6904 | [−7.7680, −7.6128] |
| HGB − distance–time linear | −0.8997 | [−0.9190, −0.8803] |
| HGB − ridge | −0.5011 | [−0.5176, −0.4846] |
| HGB − random forest | −0.3122 | [−0.3295, −0.2948] |
| HGB no-market − HGB full | +0.0176 | [+0.0134, +0.0218] |
| HGB no-route − HGB full | +2.2846 | [+2.2560, +2.3132] |

Tuning used an equal budget of 8 configurations per tuned family (`reports/tuning_results.csv`).

## 2. Locked test month (March 2024, 101,357 trips)

Source: `reports/test_results.csv`, `reports/test_bootstrap_differences.csv`. The test was used once.

| Model | Role | MAE | RMSE | R² | MdAPE | P90 abs error | Bias (pred − actual) |
|---|---|---|---|---|---|---|---|
| Global mean | baseline | 11.7876 | 17.5168 | −0.0057 | 0.4689 | 21.7841 | −1.3185 |
| Distance–time linear | baseline | 4.5818 | 8.4478 | 0.7661 | 0.1377 | 10.2410 | −0.7836 |
| Ridge | candidate | 4.2050 | 7.6052 | 0.8104 | 0.1342 | 8.8823 | −0.8294 |
| Random forest | candidate | 4.0487 | 7.6606 | 0.8077 | 0.1189 | 8.9235 | −0.7884 |
| **HGB full** | **winner** | **3.7886** | **7.2484** | **0.8278** | **0.1119** | **8.4203** | **−0.9300** |
| **HGB no-market (served)** | base fare model | **3.7883** | 7.2463 | 0.8279 | 0.1121 | 8.3964 | −0.9331 |
| HGB no-route | ablation | 6.1874 | 10.2508 | 0.6556 | 0.2247 | 12.6479 | −1.2461 |
| HGB booking only | ablation | 6.2161 | 10.3037 | 0.6520 | 0.2260 | 12.6328 | −1.2542 |

Day-clustered bootstrap differences (2,000 draws; MAE):

| Comparison | Difference | 95% interval |
|---|---|---|
| HGB − global mean | −7.9990 | [−8.2023, −7.7786] |
| HGB − distance–time linear | −0.7932 | [−0.8487, −0.7350] |
| HGB − random forest | −0.2601 | [−0.2954, −0.2270] |

The served model (no-market) and the winner (full) are equal on test. CV favoured the full model by 0.0176 MAE.
The served model was chosen for the structural reason in METHODOLOGY section 6.

**Calibration note.** Bias is −0.93 on test, so predictions average about $0.93 below observed fares. This is a
systematic underprediction, not noise. It is largest for long trips (section 3).

## 3. Where the fare model is wrong (test month)

Source: `reports/error_by_segment.csv`. Bias = mean(prediction − actual).

| Segment | Level | Trips | MAE | Bias |
|---|---|---|---|---|
| Distance | under 2 mi | 37,526 | 2.2377 | −0.3873 |
| Distance | 2–5 mi | 34,559 | 3.3345 | −0.7565 |
| Distance | 5–10 mi | 18,509 | 4.8270 | −1.3609 |
| Distance | over 10 mi | 10,763 | 8.8685 | −2.6387 |
| Borough (pickup) | Bronx | 12,494 | 2.4004 | −0.7459 |
| Borough (pickup) | Brooklyn | 28,071 | 3.0535 | −0.6816 |
| Borough (pickup) | Manhattan | 38,913 | 4.9023 | −1.1302 |
| Borough (pickup) | Queens | 20,390 | 3.6184 | −1.0023 |
| Borough (pickup) | Staten Island | 1,489 | 2.5214 | −0.9378 |
| Time band | evening peak | 28,246 | 3.9926 | −1.3383 |
| Time band | late evening | 21,098 | 3.7839 | −0.8939 |
| Time band | midday | 22,681 | 3.7199 | −0.7552 |
| Time band | morning peak | 16,945 | 3.6400 | −0.7315 |
| Time band | overnight | 12,387 | 3.6607 | −0.6524 |
| Platform | HV0003 Uber | 74,564 | 3.9314 | −1.0366 |
| Platform | HV0005 Lyft | 26,793 | 3.3911 | −0.6334 |
| Shared request | N | 97,335 | 3.8114 | −0.9566 |
| Shared request | Y | 4,022 | 3.2367 | −0.2864 |

Errors are largest for long trips and Manhattan. Those are the areas where route estimates matter most.

## 4. Interpretation

**Grouped permutation importance** (`reports/permutation_importance.csv`). Held-out test sample of 30,000 rows,
3 repeats. Baseline MAE 3.7604.

| Feature group | MAE increase when permuted | SD |
|---|---|---|
| Route estimate (miles, minutes) | 10.9157 | 0.0407 |
| Zones (pickup, dropoff) | 1.2216 | 0.0189 |
| Platform and flags | 0.2748 | 0.0029 |
| Time of request (hour, weekday) | 0.0759 | 0.0025 |
| Market state (recent requests, demand pressure) | 0.0173 | 0.0029 |

Route dominates. Market state is small, but it is non-zero and has a CV gain (section 1).

**Partial dependence** (`reports/partial_dependence.csv`, full model, same sample). Mean predicted fare:

- Trip miles: 0.5 mi → 9.38; 1 → 9.76; 2 → 14.43; 3 → 19.68; 5 → 28.13; 8 → 40.38; 12 → 54.22; 20 → 79.49.
- Demand pressure (joint with the recent count): 0.5 → 22.43; 1.0 → 22.62; 1.5 → 22.96; 2.0 → 26.79; 3.0 → 27.35.

The pressure curve rises mainly above 2.0. This is a model-implied shape, not a causal effect.

**Observed multiplier by demand pressure** (`reports/observed_multiplier_by_pressure.csv`, descriptive). Mean
observed fare ÷ no-surge prediction, by decile of pressure, ranges from 1.030 to 1.062 across the ten deciles, with no monotone trend. The lowest-pressure decile is 1.036
and the highest is 1.062.
The Spearman association is ρ = 0.043 on test (p ≈ 2e-42, n = 101,357) and ρ = 0.039 on training out-of-fold
predictions. The observed multiplier is weakly associated with pressure. This is a descriptive association, not an
identified demand response.

## 5. Elasticity identification audit (DP-R6)

Source: `reports/identification_audit.csv`, `reports/identification_audit.json`. 488,091 zone × hour-of-week cells.

| Specification | Fare coefficient | HC1 SE |
|---|---|---|
| 1. Pooled | +0.4195 | 0.0065 |
| 2. Plus trip mix | +2.6197 | 0.0068 |
| 3. Zone and hour-of-week FE | +1.1256 | 0.0095 |

Coefficient spread across specifications: 2.20. Signs are all positive, but the size moves by a factor of six.

> Price elasticity of demand is not identified from this dataset; the simulator's scenarios are assumptions, not estimates.

No elasticity is reported.

## 6. Policy layer (DP-R8)

Source: `reports/policy_alpha_selection.csv`, `reports/policy_trigger_rates.csv`, `reports/policy_evaluation_test.csv`.

Alpha selection on training months (mean profit uplift per 1,000 trips across the five demand scenarios):

| alpha | 0.0 | 0.1 | 0.2 | **0.3** | 0.4 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| Mean uplift per 1,000 | 0.00 | 54.61 | 77.04 | **78.88** | 70.96 | 59.32 | 29.08 | 8.98 |

Trigger rates on the test month (multiplier bounds 0.8 and 1.5):

| Branch | Trips | Share |
|---|---|---|
| Neutral | 210 | 0.21% |
| Surge | 61,926 | 61.10% |
| Capped surge | 138 | 0.14% |
| Discount | 38,989 | 38.47% |
| Floored discount | 94 | 0.09% |

Locked-test profit uplift per 1,000 trips, against no surge, under each demand scenario. Baseline profit is
4,588.92 per 1,000 trips:

| Scenario | Uplift per 1,000 | Uplift % | Mean multiplier | Mean demand factor |
|---|---|---|---|---|
| Constant e = −0.3 | +387.07 | 8.43% | 1.0199 | 0.9948 |
| Constant e = −0.8 | +316.87 | 6.91% | 1.0199 | 0.9868 |
| Constant e = −1.2 | +265.09 | 5.78% | 1.0199 | 0.9811 |
| Constant e = −2.0 | +172.22 | 3.75% | 1.0199 | 0.9713 |
| Logistic (k = 4, midpoint 1.2) | +201.67 | 4.39% | 1.0199 | 0.9722 |

These are **simulated** numbers. Each depends on the assumed demand response. The uplift is positive in every
scenario, but its size is set by the scenario, not by the data. Positive uplift here means only that the
policy beats no surge under those assumptions.

## 7. Profit simulator (DP-R7)

Source: `reports/simulator_population.csv`, `reports/simulator_segments.csv`, `figures/simulator_profit_curves.png`.
Grid m ∈ [0.7, 2.5].

| Scenario | Grid argmax m* | Flag | Closed-form interior m* |
|---|---|---|---|
| Constant e = −0.3 | 2.50 | **boundary** | none (e > −1) |
| Constant e = −0.8 | 2.50 | **boundary** | none (e > −1) |
| Constant e = −1.2 | 2.50 | **boundary** | 4.79 (outside the grid) |
| Constant e = −2.0 | 1.60 | interior | 1.60 |
| Logistic (k = 4, midpoint 1.2) | 1.25 | interior | none |

Three of five population scenarios are boundary cases. In the segment sweep, 75 of 125 rows (60%) are boundary,
all from the three scenarios flagged at population level. **Boundary rows report no market
optimum and their uplift must not be quoted.** Uplift percentages for interior scenarios are also unstable.
Population uplift at e = −2.0 is +55.2% of baseline profit, because the baseline margin is thin.

The closed form at e = −2.0 (1.5964) matches the grid argmax (1.60) within the grid step. The degeneracy test
(c = 0, e > −1 gives a boundary result) passes.

**Economics context.** Mean base fare on test is $23.67. Mean driver pay is $18.15. Median driver share of the
fare is 0.739. Mean realised margin per trip (fare − driver pay, excluding tolls, tips and fees) is $5.52
(`reports/metrics.json`, `realized_economics_test`). A thin margin makes percentage uplifts very large.

## 8. Served bundle and example pricing

Source: `models/bundle_manifest.json`, `outputs/example_predictions.json` (generated by `make score`).

- Winner family: HGB. Served feature set: `no_market`. Policy alpha: 0.3. Bounds: [0.8, 1.5].
- Golden records: 5, reproduced in a fresh process (see `tests/test_fixture_pipeline.py`).
- Served zone IDs: 260 (the zones seen in training). Requests for other zones are rejected.

## 9. Data-level checks

Source: `reports/split_summary.json`, `reports/cleaning_report.json`.

- Split: 185,566 training trips over 60 days; 101,357 test trips over 31 days. No shared day.
- The demand profile uses training days only (`profile_uses_test_days: false`).
- 26 sample rows sit in a file for an adjacent month. They are assigned by request time, not by file.
- Cleaning reconciles: input 60,303,866 = kept 57,361,878 + dropped 2,941,988 (`scripts/validate_data.py`).
