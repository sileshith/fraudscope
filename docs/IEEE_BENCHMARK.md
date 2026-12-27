# Reproduce the real IEEE-CIS benchmark

The primary implementation is `fraudscope/benchmark.py`, `ieee_models.py`, and `ieee_evaluation.py`. Read the fixed [protocol](BENCHMARK_PROTOCOL.md) before running. The [saved aggregate evidence](../reports/ieee_summary/summary.json) is the source of the README results. No artificial fixture is used as a real benchmark.

Obtain authorized `train_transaction.csv` and optional `train_identity.csv` from [Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data). Use Python 3.12 and the locked development requirements. On macOS install `libomp` (for example `brew install libomp`). Provide sufficient RAM for the full joined frame. Run from the repository root with a **new** output directory:

```bash
.venv/bin/python -m fraudscope.cli benchmark --data /path/to/authorized/ieee-csvs --out reports/ieee_local_run
```

The readout guard refuses to overwrite a completed or started holdout evaluation. Retain aggregate selection, readout-status and summary files. If execution fails after readout starts, document why a new run is necessary, and preserve the first run's evidence. Do not share real CSVs or trained objects. This is not a Kaggle submission or leaderboard claim.

The summary includes input file SHA-256 checksums, row counts and prevalence, seed, packages, commit and source hash, protocol evidence, test metrics and intervals, sensitivity studies, score PSI, weekly results, calibration bins, aggregate scorecard reason profiles and resource measurements. The review and recovery costs are assumed values, not demonstrated savings. `scripts/update_readme_results.py --check` verifies the published results block against saved JSON.

The synthetic graph adapter is experimental and separate. Its proxy relationships and results are not claimed as validated real identities. Vesta anonymized features may have unobservable timing. The project is fraud modeling, not a credit-risk scorecard.
