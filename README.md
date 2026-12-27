# FraudScope | Temporal fraud prediction and analyst review

A reproducible fraud detection study by Sileshi Hirpa. The primary experiment compares predictive models on authorized real IEEE-CIS transactions. A separate synthetic investigation workbench demonstrates point-in-time features, historical links, shadow graph scoring and human review controls. Neither system is approved for financial decisions.

[Audit](docs/AUDIT.md) · [Benchmark protocol](docs/BENCHMARK_PROTOCOL.md) · [Interview guide](docs/INTERVIEW_GUIDE.md) · [CI](https://github.com/sileshith/fraudscope/actions)

## Real-data benchmark

**Problem:** prioritize likely fraud for a limited analyst review budget while maintaining measurable ranking, probability calibration and cost assumptions. No credit underwriting or actual fraud recoveries are claimed.

IEEE-CIS provides labeled payment transactions and optional anonymized identity fields. The pipeline validates keys and labels, left-joins identity rows, creates numeric and categorical variables, frequency-encodes high-cardinality fields using training rows only, and compares native-categorical LightGBM with a weight-of-evidence logistic scorecard. Training, calibration, validation and testing are chronological (55/15/10/20% of elapsed time) with an assumed two-day label-maturity delay. Tuning uses expanding training-only folds. Raw scores rank transactions, and calibrated probabilities set the validation-selected review policy. Both models use the same untouched held-out period.

<!-- IEEE_RESULTS_START -->
Evaluated **590,540 labeled transactions** (3.50% fraud overall). The held-out period contains 104,637 transactions (3.40% fraud). The validation-cost selection was **lightgbm**.

| Metric | LightGBM (95% interval) | WoE logistic scorecard (95% interval) |
|---|---:|---:|
| Average precision | 0.4973 [0.4611, 0.5325] | 0.1839 [0.1570, 0.2159] |
| ROC-AUC | 0.8921 [0.8835, 0.8997] | 0.7713 [0.7590, 0.7848] |
| Gini | 0.7841 [0.7669, 0.7994] | 0.5425 [0.5181, 0.5696] |
| KS | 0.6234 [0.6045, 0.6444] | 0.4037 [0.3788, 0.4333] |
| Brier (lower is better) | 0.0232 [0.0218, 0.0243] | 0.0302 [0.0285, 0.0317] |
| Recall in top 5% | 54.66% [52.46%, 56.59%] | 34.00% [30.06%, 37.05%] |
| Precision in top 5% | 37.22% [33.70%, 40.10%] | 23.15% [19.92%, 26.48%] |
| Fraud value captured in top 5% | 46.31% [41.94%, 49.36%] | 16.34% [13.83%, 18.80%] |

Paired AP difference (LightGBM minus scorecard): **+0.3134** (95% day-cluster interval [+0.2825, +0.3352]). LightGBM had higher test AP.

The fixed validation-selected thresholds reviewed 5.56% of the test period for LightGBM and 4.66% for the scorecard. The LightGBM threshold exceeded the 5% target on test; the fixed-budget ranking metrics above are a separate retrospective comparison.

The original preprocessing would create a 1,431-column float64 training matrix (3.98 GB, calculated from fitted category counts). The new encoded training frame occupied 0.58 GB; full benchmark peak process RSS was 9.69 GB. Elapsed runtime before plotting: 3.1 minutes on the recorded environment. These are different memory scopes, not equivalent peak-memory comparisons.

Source: [aggregate JSON](reports/ieee_summary/summary.json), [pre-test selection](reports/ieee_summary/selection.json), and [reliability plot](reports/ieee_summary/reliability.png).
<!-- IEEE_RESULTS_END -->

![Held-out probability reliability by model](reports/ieee_summary/reliability.png)

[Weekly performance and score stability chart](reports/ieee_summary/weekly_monitoring.png)

A five-percent retrospective ranking is distinct from the fixed review threshold. The cost rule, day-cluster bootstrap intervals, label-delay sensitivity, population stability, weekly metrics, training-only variable selection and anonymized aggregate reason profiles are saved with the result. Vesta's anonymized variables cannot be fully checked for timing; the chronological split does not establish full point-in-time feature availability. This is **fraud detection** and does not demonstrate credit-risk scorecard experience.

## Reproduce

Use Python 3.12. On macOS, install LightGBM's OpenMP runtime first (`brew install libomp`). No GPU is required for the primary benchmark; PyTorch is optional for the graph research.

| Task | Command from repository root |
|---|---|
| Setup | `python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements.dev.lock && .venv/bin/python -m pip install -e . --no-deps` |
| Tests | `.venv/bin/python -m pytest` |
| Synthetic demo | `.venv/bin/python -m fraudscope.cli demo --rows 60000 --seeds 42 73 101` |
| IEEE benchmark | `.venv/bin/python -m fraudscope.cli benchmark --data /path/to/authorized/ieee-csvs --out reports/ieee_local_run` |
| Verify README evidence | `.venv/bin/python scripts/update_readme_results.py --check` |

Obtain authorized files from the [Kaggle IEEE-CIS data page](https://www.kaggle.com/competitions/ieee-fraud-detection/data). Supply `train_transaction.csv` and preferably `train_identity.csv`. Use a fresh output folder for each authorized run; preserve the published aggregate results and disclose any new held-out evaluation. No Kaggle data, row-level predictions, or real trained model is in this repository. The benchmark writes only aggregate JSON and a reliability plot. See [run details](docs/IEEE_BENCHMARK.md).

## Secondary research: synthetic workbench and temporal graphs

The [workbench](applications/workbench) is a separate synthetic-data demonstration using the unchanged `pit-v1` feature contract and exported logistic/GNN models. Active logistic review decisions remain distinct from GNN shadow scores. The [three-seed synthetic evidence](reports/gnn/multi_seed_summary.json) does not establish a graph advantage on real data or justify model promotion. The original simulator is reproducible; `--legitimate-shared-devices` creates an alternative sharing assumption, not a replication of IEEE-CIS.

With Node 22.13+ and pnpm 11.25.0, run from `applications/workbench`:

```bash
pnpm install --frozen-lockfile && cp -n .openai/hosting.example.json .openai/hosting.json && pnpm test && pnpm run check && pnpm run review:verify
```

The isolated local tour verifies scoring, model parity, retries, review state and audit integrity. It is not a live hosted or load test. See [hiring-manager review](docs/HIRING_MANAGER_REVIEW.md) and [synthetic GNN evidence](docs/GNN_MODEL_CARD.md).

## Scope and integrity

This is an AI-assisted engineering and research reference. Present work you can independently explain and reproduce. Model selection precedes final testing; all published performance is tied to aggregate evidence. The original synthetic exports remain unchanged. A real operational deployment would require documented feature timestamps, verified outcome availability, cost validation, security/model-risk review and load testing. Original code and synthetic examples are MIT licensed. Data and dependencies retain their own terms. See [sources](docs/SOURCES.md) and [release scope](docs/RELEASE_SCOPE.md).
