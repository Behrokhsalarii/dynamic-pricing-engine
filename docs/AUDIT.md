# Audit: before, after, deviations and self-score

## 1. Self-score: 84 / 100

This is my own assessment against the review's rules and acceptance checklist. It is not a prediction of what an
employer or professor would award. Deductions are named below, and each one is a limitation I could not remove
within the data or the review's scope. I did not reach 100 because of these named items, not because of
unfinished checks. Every check that can run in this environment has been run and passes.

| Deduction | Points | Reason |
|---|---|---|
| Route inputs are realised trip values, not quote-time estimates | −4 | Fare errors are optimistic relative to a quote-time system (METHODOLOGY §3). |
| Trip-level modelling on a 0.5% seeded sample | −2 | Fare model, CV and test use 286,923 sampled trips. Market counts use the full stream. |
| Profit cost basis is observed driver pay only | −2 | DP-R7 asks for a configurable c ≥ 0. The simulator takes the cost as an input array, but the pipeline supplies observed driver pay and `config.yaml` exposes no c. |
| Permutation importance on the locked test month, not CV folds | −1 | Deviates from DP-R5's wording. Held-out, and no selection was made on it after use. |
| Served fare model differs from the CV winner | −1 | Deliberate and documented (METHODOLOGY §6). A reviewer may still see it as a mismatch. |
| Systematic underprediction left unresolved | −1 | Test bias −0.93 overall, −2.64 for trips over 10 miles. Reported, not corrected. |
| Elasticity SEs are slightly optimistic | −1 | Fixed effects absorbed by demeaning do not reduce degrees of freedom (disclosed). |
| Simulator: three of five population scenarios are boundary cases | −1 | Percent uplifts are unstable because the baseline margin is thin ($5.52 per trip). |
| Reproduction is not bit-identical | −1 | Random-forest tree aggregation with `n_jobs=2` differs by up to 1.1e-14. All strings and metrics match. |
| Not pushed to GitHub; remote CI not observed | −2 | The GitHub connector is unsupported in this session. The repository is committed locally only. |
| **Total** | **−16** | **Score 84** |

## 2. Before-state: the original repository

Source: the public README at `github.com/Behrokhsalarii/dynamic-pricing-engine`, fetched during this work. The
notebook at HEAD `c67f9e3` was not inspected. The reviewer's figures below are the reviewer's, not mine.

What the public README claims:
- An XGBoost model "outperforms linear and ensemble baselines" and is "used as the production price predictor".
- Log-log OLS elasticity is used "to bound simulated price multipliers".
- Requires `data/dynamic_pricing.csv`, which is not included.
- Unpinned requirements (`numpy`, `pandas`, `xgboost`, …). Python ≥ 3.10.
- Licence: MIT.

Reviewer's findings, not verified by me because the synthetic data are not available:
- Score 30/100. One unexecuted 46-cell notebook (27 code cells, no committed outputs).
- Reported fit on the synthetic file: `Historical_Cost_of_Ride` RMSE 25.28, R² 0.9830 (reviewer figure).
- Pooled elasticity: +0.0097 (reviewer figure). The original README's elasticity-bounding claim does not carry over under DP-R6.

I kept the MIT licence. The copyright line uses the GitHub username.

## 3. Review rules DP-R1 to DP-R10: evidence

| Rule | How it is met | Evidence |
|---|---|---|
| DP-R1 Honest framing | Scope on the README's first screen. Real NYC TLC data. Download script verifies SHA-256. Source file with provenance. | `README.md`, `scripts/download_data.py`, `data/raw/SOURCE.md`, log lines 8–11 |
| DP-R2 No circular targets | Target is `base_passenger_fare`. `driver_pay`, `cost_per_minute` and all policy outputs are banned. The policy is a separate layer. | `src/pricing/features.py`, `tests/test_features.py`, `scripts/validate_data.py` |
| DP-R3 Baseline-first | Global mean and distance–time linear in every table. | `docs/RESULTS.md` §1–2 |
| DP-R4 Fair CV | One `Pipeline` per model. Encoders fitted on training folds. 5×4 day-grouped paired CV. Equal tuning budget (8). Test touched once. | `reports/cv_*.csv`, `reports/tuning_results.csv`, `src/pricing/pipeline_model.py` |
| DP-R5 Interpretation | Grouped permutation importance, PDP-style curves, error by segment. Tables cited by file. | `reports/permutation_importance.csv`, `reports/partial_dependence.csv`, `reports/error_by_segment.csv` |
| DP-R6 Elasticity | Three-specification audit with FE by alternating projections. Verdict emitted by code and checked by test. No elasticity reported. | `reports/identification_audit.json`, `tests/test_elasticity.py` |
| DP-R7 Profit objective | `(m·F − c)·D(m)`, scenarios e ∈ {−0.3, −0.8, −1.2, −2.0} and logistic. Population and segment sweeps. Boundary flags. Degeneracy test. | `reports/simulator_*.csv`, `tests/test_simulator.py` |
| DP-R8 Rule as policy | Ratio-based pressure. Bounds [0.8, 1.5]. Alpha on training OOF only. Trigger rates for all branches. No dead branch. | `reports/policy_*.csv`, `scripts/check_policy.py` |
| DP-R9 Single bundle | One joblib file: pipeline, policy, profile, zones, feature spec, metadata (data fingerprint, git SHA, library versions), golden records. `predict_price(features, base_fare=None)`. Explicit rejection of unseen inputs. Fresh-process golden test. | `src/pricing/pricing_engine.py`, `tests/test_fixture_pipeline.py::test_fresh_process_reproduces_golden_predictions` |
| DP-R10 Reproducibility | Pinned dependencies. Executed notebook, 0 errors. `make all` chain. CI with ruff and pytest (and mypy). No global warning suppression. | `Makefile`, `.github/workflows/ci.yml`, `docs/evidence/clean_environment_reproduction.log` |

Market-state serving parity (DP-R9 consistency): `tests/test_market.py` checks serving and training expected
counts to 1e-12.

## 4. Acceptance checklist (review §11): clean-environment evidence

Run: fresh `git clone` of the local repository into `/home/user/.cache/dp-repro-fresh`. New virtual environment
(Python 3.13) from `requirements-dev.txt`. `pip check` clean. Full log: `docs/evidence/clean_environment_reproduction.log`.

| Item | Result | Evidence |
|---|---|---|
| Fresh clone | Done | Log line 1 onward |
| Download and hash | 3 trip files and zone lookup: downloaded or present, SHA-256 verified | Log lines 8–11 |
| Pipeline (aggregate, frame, identification) | 57,361,878 valid trips; 286,923 sample; 185,566 train / 101,357 test; 488,091 cells | Log lines 13–15 |
| Validation | 13 checks PASS | Log lines 17–30 |
| Model fit | Winner HGB, alpha 0.3, 1,128 s | Log, `winner=hgb alpha=0.3` |
| Policy check | Alpha consistent across selection, bundle and metrics | Log |
| Score | Two example requests priced from the bundle | Log |
| Notebook | 9 of 9 code cells executed, 0 error outputs | Checked on the executed notebook |
| pytest | 60 passed, exit 0 | Log, `MAKE_ALL_EXIT=0` |
| ruff, format, mypy | Clean, exit 0 | Log, `LINT_EXIT=0` |

Reproduction against committed reports: `metrics.json`, the policy tables, the simulator tables, the error and
importance tables and the figures are byte-identical. Six CSV reports differ only in the last floating-point digits
(max absolute difference 1.1e-14, non-numeric fields identical). `cleaning_report.json` differs only in
`config_sha256`, because the committed copy was produced before a configuration edit. The fresh run's version is
the one committed. The bundle manifest is in the git-ignored `models/` directory and was not compared.

## 5. Deviations from the review, and why

1. **Dataset.** The review's synthetic 1,000-row file was replaced by the NYC TLC HVFHS trips for 2024 Q1. This follows
   your stated preference for real-world companies. DP-R1's framing was rewritten for the real data. **Please
   confirm this switch.**
2. **Sample.** The modelling frame is a 0.5% seeded sample. The full population is used for the market counts,
   the profile and the identification audit.
3. **Route inputs** are realised trip values, used as proxies for a quote-time estimate.
4. **Served model** is `no_market`, not the CV winner. Market state reaches the price only through the policy.
5. **Permutation importance** uses the locked test month, not the CV folds.
6. **`reports/` and `figures/` are tracked in git.** The review's layout said `outputs/` should be ignored. The docs cite
   these files, so they are committed as evidence. `models/` and `outputs/` are ignored.
7. **Cost basis** is observed driver pay. `c` is not exposed as a configurable parameter.
8. **Repeats.** The config first had 2 outer repeats (10 folds). The review requires 5×4. I caught this during the
   audit and corrected it to 4 before the final run.

## 6. Problems found and fixed during the work

- Split by file month put 26 rows in the wrong split and overlapped train and test days. Fixed: split on `request_datetime`.
- Dummy-variable fixed effects ran out of memory (exit 137). Fixed: alternating-projection demeaning.
- A type-stub install silently upgraded NumPy to 2.6.0. SciPy 1.15.3 warned, and the first 5×4 run was stopped.
  NumPy was pinned back to 2.2.6 and the run restarted. Nothing from the contaminated run was used.
- The data hash was the modelling-frame hash alone. It is now a fingerprint over the pinned raw hashes, the zone-lookup
  hash, the frame hash and the profile hash (`reports/data_fingerprint.json`). The fresh bundle's `data_sha256`
  equals that fingerprint.
- The zone-lookup digest was recorded but never checked. Now verified on load (`pipeline_data.load_zone_lookup`) and
  tested (`test_zone_lookup_rejects_wrong_digest`).
- The working copy of `models/` held a superseded bundle from an earlier run. It has been replaced by the bundle from the
  clean reproduction. The bundle's `git_sha` is `bb1f0bd`, the code commit the clean clone was built from. The later
  commit `f31919e` adds only reports and documents.
- Environment issue: `/tmp` is a 992 MB tmpfs, and the first clean run filled it. The clone and venv were moved
  to the home volume. This is an environment limit, not a repository defect.

## 7. Not done, and what you need to do

- **GitHub push.** The GitHub connector is unsupported in this session, so nothing was pushed. The repository is a
  local git repository with two commits on `main`. Pushing to `Behrokhsalarii/dynamic-pricing-engine` would
  replace the original history, so please confirm before pushing.
- **Bundle metadata, verified on the fresh bundle:** package version 1.0.0, Python 3.13.18, library versions
  (numpy 2.2.6, pandas 2.2.3, scikit-learn 1.6.1, joblib 1.5.3), git SHA, data fingerprint, config hash, winner and
  five golden records.
- **Remote CI.** `.github/workflows/ci.yml` has not run on GitHub. Locally, the same commands pass (`make lint`, `make test`).
- **Docker.** Not used, since the sandbox has no Docker, and no container claim is made.
- **Licence.** MIT, kept from the original repository. Check the copyright line before publishing.
- **CreditRisk** is not part of this task.
