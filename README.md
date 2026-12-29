# Dynamic Pricing Engine: historical fare model and bounded surge policy

> **Data scope.** This project uses **real, observed ride-hailing trips**: NYC TLC High-Volume For-Hire Vehicle
> trip records for **January–March 2024** (Uber, Lyft, Via and Juno). It is an **observational study**. The
> dataset does **not** identify price elasticity of demand. The profit simulator's demand responses are
> **assumptions, not estimates**. No causal, ROI or uplift claim is made. Provenance and SHA-256 pins are in
> [`data/raw/SOURCE.md`](data/raw/SOURCE.md).

The project predicts the no-surge fare for a trip request, applies a bounded surge multiplier on top of it, and
evaluates the policy against a no-surge baseline on a locked test month. It is built to be checked: every number
traces to a file, every input is hash-verified, and the serving bundle is reproduced in a fresh process.

## Key results (from `docs/RESULTS.md`)

| Question | Answer | Source |
|---|---|---|
| How accurate is the served fare model on the locked March test? | MAE **$3.79**, RMSE 7.25, R² 0.828 (sample of 101,357 trips) | `reports/test_results.csv` |
| Does it beat the baselines? | Yes. Global mean MAE 11.79; distance–time linear 4.58. Day-clustered 95% intervals exclude zero. | `reports/test_bootstrap_differences.csv` |
| Does a market-state signal help? | Only slightly, in CV (0.018 MAE). On test it adds nothing measurable. It is kept out of the fare model on purpose. | `reports/cv_paired_differences.csv` |
| Is demand elasticity identified? | **No.** Price elasticity of demand is not identified from this dataset. The simulator's scenarios are assumptions, not estimates. | `reports/identification_audit.json` |
| What does the policy do? | Alpha 0.3 (selected on training months), bounds [0.8, 1.5]. Surge on 61% of test trips, discount on 38%. | `reports/policy_trigger_rates.csv` |
| Which simulator results are reliable? | Only the interior optima. Three of five scenarios hit the grid edge and report no market optimum. | `reports/simulator_population.csv` |

**Known weakness.** The fare model underpredicts on average by $0.93 (test bias) and most on trips over 10 miles.
Route inputs are realised trip values used as proxies for a quote-time estimate, so errors are optimistic.
See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Quick start

Python 3.13 is required. The pins in `requirements*.txt` match every reported result.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
make all          # data -> features -> validate -> fit -> policy -> score -> notebook -> test
```

`make data` downloads about 1.4 GB of TLC files and checks each SHA-256 pin. A mismatch stops the pipeline.

Individual steps:

| Target | What it does |
|---|---|
| `make data` | Download the three trip months and the zone lookup; verify SHA-256 |
| `make features` | Aggregate valid trips, build the modelling frame, run the identification audit |
| `make validate` | Check digests, reconciliation, train/test separation and feature bans |
| `make fit` | Tune (equal budget), run 5×4 grouped CV, lock the March test, write the bundle |
| `make policy` | Check that alpha, trigger table and test evaluation agree with the bundle |
| `make score` | Price example requests in a fresh process that loads only the bundle |
| `make notebook` | Execute `notebooks/01_pricing_report.ipynb` in place |
| `make test` | Run pytest (unit tests, fixture pipeline, fresh-process golden check) |
| `make lint` | ruff and mypy |

Using the served model:

```python
import sys; sys.path.insert(0, "src")
from pricing.pricing_engine import PricingEngine

engine = PricingEngine.load("models/pricing_bundle.joblib")
engine.predict_price({
    "PULocationID": 132, "DOLocationID": 230, "hvfhs_license_num": "HV0003",
    "shared_request_flag": "N", "wav_request_flag": "N",
    "request_datetime": "2024-03-04T18:00:00", "trip_miles": 8.2, "trip_minutes": 32.0,
    "recent_requests_60m": 900.0,
})  # -> base_fare_pred, base_fare_source, multiplier, dynamic_price, policy_branch, ...
```

Pass `base_fare=...` to supply the no-surge fare yourself. Unseen zones, unknown platform codes and bad inputs
raise an explicit error.

## Method in one page

1. **Target:** the historical `base_passenger_fare` (before tolls, tips and fees). `driver_pay` is never a feature.
2. **Split:** training on January–February 2024 trips, locked test on March 2024. Split by request time, with no
   shared calendar day.
3. **Baselines first:** global mean and distance–time linear, in every table.
4. **Models:** ridge, histogram gradient boosting, random forest. One scikit-learn `Pipeline` per model. Equal tuning
   budgets. Repeated 5-fold × 4 day-grouped CV with paired folds. The test set is touched once.
5. **Policy:** `multiplier = clip(1 + alpha·(pressure − 1), 0.8, 1.5)`, applied to the base fare.
   Demand pressure uses only past requests and a training-only profile.
6. **Identification audit:** three specifications with zone and hour-of-week fixed effects. No elasticity is reported.
7. **Simulator:** profit (m·F − c)·D(m) under four constant-elasticity scenarios and one logistic scenario.
   Boundary optima are flagged, not reported as market optima.

Full methodology: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Repository layout

```
config/config.yaml        all parameters (seeds, folds, bounds, grid, hashes)
src/pricing/              package: data, features, models, evaluate, policy, simulator,
                          elasticity_audit, interpretation, market, pipeline_*, pricing_engine, plots
scripts/                  download_data, run_data_stages, validate_data, run_model_stage,
                          check_policy, score_examples
notebooks/                thin, executed results report (committed outputs)
tests/                    unit tests, fixture pipeline (17k-trip real-data fixture), data contracts
reports/                  every table cited in the docs (committed)
figures/                  report figures (committed)
docs/                     METHODOLOGY, RESULTS, MODEL_CARD, AUDIT
data/raw, data/processed  downloaded and derived data (git-ignored)
models/, outputs/         bundle and generated outputs (git-ignored)
```

`reports/` and `figures/` are tracked on purpose, so the documents can cite them and reviewers can check them
without rerunning the full pipeline. The bundle and outputs are regenerated by `make`.

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request: ruff (lint and format), mypy, and pytest. The
pytest suite includes an end-to-end run on a committed real-data fixture with reduced budgets, and a fresh-process
check of the golden predictions. CI does not download the 1.4 GB raw files. The full reproduction is local, via
`make all`.

## Limitations

- Observational data. Coefficients are associations. Demand response is assumed in the simulator.
- Route inputs are realised trip values, used as proxies for a quote-time estimate.
- The modelling frame is a 0.5% seeded sample of valid trips (286,923 trips). All CV, test and simulator numbers
  are sample-based.
- Simulator percentage uplifts are unstable, since the baseline margin is about $5.52 per trip.
- The test month includes a TLC driver-pay rate change (1 March 2024). It is not modelled.
- Single city, single period. Not for live pricing or any decision about individual riders or drivers.

## Project status and self-assessment

The self-score, the named deductions and the evidence of the clean-environment reproduction are in
[`docs/AUDIT.md`](docs/AUDIT.md).

## Licence

MIT (see [`LICENSE`](LICENSE)). The data are NYC TLC public trip records. Check the City's open-data terms
before redistribution. This repository redistributes no raw trip data.
