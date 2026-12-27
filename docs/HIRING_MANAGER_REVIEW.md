# Hiring-manager verification

## Inspect the real benchmark first

Clone the public repository and record the branch and commit. Read the README, the [audit](AUDIT.md), [fixed protocol](BENCHMARK_PROTOCOL.md), and [aggregate evidence](../reports/ieee_summary/summary.json). Run the README setup and tests, then `python scripts/update_readme_results.py --check` in the environment. To reproduce the benchmark, supply authorized IEEE-CIS files and a fresh local output directory.

Ask how the train-only native category and frequency handling prevents leakage, how the scorecard bins and selects features, how validation-only calibration and threshold selection differ from retrospective ranking, and how paired day bootstrap intervals are interpreted. The [interview guide](INTERVIEW_GUIDE.md) identifies the relevant source files. Vesta feature timing remains uncertain, costs and label delays are assumed, and fraud modeling is not credit-risk experience.

## Optional synthetic workbench verification

Use Node 22.13+ and pnpm 11.25.0. From `applications/workbench`:

```bash
pnpm install --frozen-lockfile
cp -n .openai/hosting.example.json .openai/hosting.json
pnpm test
pnpm run check
pnpm run review:verify
```

This runs an isolated local synthetic reviewer tour, validates feature and model parity, and exercises retries, review persistence, CSV export and audit integrity. The deployed-reference decision policy and graph shadow models remain unchanged. It is not a hosted sign-in, load or real-data inference test. Review `model-data/provenance.json`, the parity fixtures and `lib/inference.mjs` to inspect the existing models.

## Demonstration boundary

Use the aggregate real-data report for the primary modeling discussion and the local reviewer tour for the secondary engineering demonstration. Describe saved results as saved evidence and avoid claiming production authorization, realized savings, a leaderboard score, or credit underwriting expertise. AI assistance is disclosed; reproduce and explain the implementation independently.
