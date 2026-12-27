# Interview guide: analytic scientist

## Explain the business problem in 30 seconds

I compare two predictive fraud models on real, labeled IEEE-CIS transactions using a prospective time split. The aim is to identify fraud within a limited review budget, not simply maximize accuracy. I validate and join transaction/identity data, fit transformations only on mature training rows, tune with earlier time folds, compare calibration separately, freeze a review threshold on validation, and report holdout ranking, uncertainty, drift, and cost assumptions. The graph workbench is a separate synthetic demonstration.

## Data cleaning, variable creation and selection

- `fraudscope/benchmark.py:load_ieee`: require unique transaction keys, binary labels, valid positive amounts and nonnegative event times. Left-join identity and keep transactions without identity. Exclude target, ID, raw time and unexpected fields. Numeric float32 reduces representation size; preserve missingness. Create log-amount, relative within-day cyclic time, identity availability and missing-value counts.
- `fraudscope/ieee_models.py:IEEEEncoder`: fit category sets and relative frequencies on training rows, with unseen levels mapped to missing or zero. This avoids a wide dense one-hot matrix and keeps `card1` frequency information. A global category dtype from file parsing does not set the model's known category set.
- `WoEScorecard.fit_bins`: train-only quantile boundaries, explicit missing bins and smoothed log fraud/nonfraud frequency ratios. Training information value ranks variables; logistic regression learns coefficients on selected WoE columns. Validation/test outcomes do not set bins or feature selection. Coarse bins and smoothing limit sparse-cell instability; this is an interpretable **fraud** scorecard, not credit-risk experience.
- Use every eligible record for training. The only diagnostic sample is the predeclared, seeded validation permutation subset. The bootstrap resamples days, not isolated transactions, to respect within-day dependence.

## Splits, leakage and selection

`fraudscope/splits.py:temporal_split` divides elapsed relative time at 55/70/80% boundaries. Mature labels precede each next stage; the two-day delay is assumed, not observed in IEEE-CIS. Calibration and validation are distinct stages. `benchmark.py:_tuning_folds` uses two expanding folds wholly inside training. A fixed search budget avoids opportunistic test search. `reports/ieee_summary/selection.json` preserves the chosen configurations, Brier-based calibration choices and cost-minimizing threshold before holdout readout. Full feature-timing guarantees are impossible for anonymized Vesta variables; a chronological split does not cure unknown timing.

## Metrics and policy

- AP measures precision-recall performance under rare fraud. ROC-AUC is the probability of a correct fraud/nonfraud ranking; Gini is twice ROC-AUC minus one. KS is the maximum separation of positive and negative cumulative score distributions. Brier is average squared probability error, lower is better. Reliability bins compare mean predicted probability and observed fraud rate.
- Rank on raw margins because isotonic calibration can create score ties and change AP. Compare isotonic and Platt on validation Brier after fitting both on the calibration period. Fixed raw-score ties are ordered chronologically. See `ieee_evaluation.py:calibrate` and `primary_metrics`.
- Given review flag r, observed fraud y, amount a, recovery fraction rho, analyst fee c and legitimate-review friction f, hypothetical cost is `sum(y*a*(1-rho*r)+c*r+f*r*(1-y))`. `metrics.py:select_policy` freezes the lowest validation cost threshold satisfying its capacity target. Test review rate may exceed capacity. Top-5% metrics instead rank a fixed fraction retrospectively; fraud value capture weights caught fraud by transaction amount.
- Explain paired day bootstrap intervals: the same sampled days generate both model scores, making the model difference interpretable under clustered reweighting. It is not a guarantee of deployment performance. PSI compares score distributions against training quantile bins, with smoothing. Label-lag sensitivity uses all predeclared delays without retuning on test.

## Answer from evidence, not memory

Open `reports/ieee_summary/summary.json` and `README.md`. State model winner based on **validation cost**, then compare the held-out raw AP and its paired uncertainty, ROC-AUC, Gini, KS, Brier, top-budget metrics, weekly shifts, and fixed-threshold cost sensitivity. If LightGBM fails to exceed the scorecard, say so. Avoid causal claims from permutation importance or WoE contributions. Aggregate reason profiles report feature names and mean contributions for large cohorts only; they are not consumer adverse-action reasons or individual model explanations.

Use the checksums and seed to show provenance, package versions for reproducibility, and runtime/RSS for resource discussion. No result should be quoted without its dataset and scope. No customer, credit, deployment, or actual loss-prevention claim is supported.

## Main results to explain (from the saved readout)

- On the common held-out period of 104,637 transactions, LightGBM AP was 0.4973; scorecard AP was 0.1839. The paired difference was +0.3134, 95% day-cluster interval [+0.2825, +0.3352]. LightGBM was also chosen by validation cost. Explain why that selection is distinct from the held-out comparison.
- In the top 5%, LightGBM recall was 54.66% and fraud value capture was 46.31%. Its frozen threshold reviewed 5.56% of test, above the validation capacity target. This illustrates the risk of a fixed threshold under drift.
- The LightGBM validation isotonic transform reduced distinct score levels from 42,290 to 90; it had the lower validation Brier score, but ranking on those calibrated values lowered AP. The scorecard used Platt validation selection. See `selection.json` and the held-out reliability plot; the plot shows departures from perfect calibration.
- Label-delay sensitivity reused the original tuned configurations: LightGBM AP at the additional 0-, 7-, and 14-day assumptions was 0.5007, 0.5007, and 0.4944. Review the saved weekly AP/PSI chart and avoid treating these scenarios as observed true label timing.

Numerical source for all statements: [summary JSON](../reports/ieee_summary/summary.json), [pre-test selection JSON](../reports/ieee_summary/selection.json), [reliability](../reports/ieee_summary/reliability.png) and [weekly monitoring](../reports/ieee_summary/weekly_monitoring.png).

## Separate synthetic track

`fraudscope/features.py`, `synthetic.py`, `graph_experiment.py`, and `applications/workbench/model-data/` retain the original synthetic study and serving exports. Its graph-friendly scenario may favor graph methods; the new legitimate-device-sharing option is a deliberately separate scenario. The historical three-seed result is descriptive. The live-reference model is unchanged. The project is AI-assisted; be ready to explain the source, tests, and limitations independently.
