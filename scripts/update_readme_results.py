"""Generate the public IEEE result block from the saved aggregate report."""

import argparse
import json
from pathlib import Path

START = "<!-- IEEE_RESULTS_START -->"
END = "<!-- IEEE_RESULTS_END -->"


def render(summary):
    if summary["dataset"] != "ieee_cis" or summary["test_readouts"] != 1:
        raise ValueError("Only the single real-data readout may populate README")
    lines = [
        f"Evaluated **{summary['rows']:,} labeled transactions** ({summary['fraud_rate']:.2%} fraud overall). "
        f"The held-out period contains {summary['split']['counts']['test']:,} transactions ({summary['split']['fraud_rates']['test']:.2%} fraud). "
        f"The validation-cost selection was **{summary['winner'].replace('_', ' ')}**.",
        "",
        "| Metric | LightGBM (95% interval) | WoE logistic scorecard (95% interval) |",
        "|---|---:|---:|",
    ]
    names = [
        ("average_precision", "Average precision"),
        ("roc_auc", "ROC-AUC"),
        ("gini", "Gini"),
        ("ks", "KS"),
        ("brier", "Brier (lower is better)"),
        ("recall_at_5pct", "Recall in top 5%"),
        ("precision_at_5pct", "Precision in top 5%"),
        ("value_capture_at_5pct", "Fraud value captured in top 5%"),
    ]
    for key, title in names:
        values = []
        for model in ["lightgbm", "woe_scorecard"]:
            value = summary["models"][model]["metrics"][key]
            ci = summary["day_cluster_intervals"]["models"][model][key]
            if key.endswith("5pct"):
                values.append(f"{value:.2%} [{ci['low']:.2%}, {ci['high']:.2%}]")
            else:
                values.append(f"{value:.4f} [{ci['low']:.4f}, {ci['high']:.4f}]")
        lines.append(f"| {title} | {' | '.join(values)} |")
    delta = (
        summary["models"]["lightgbm"]["metrics"]["average_precision"]
        - summary["models"]["woe_scorecard"]["metrics"]["average_precision"]
    )
    ci = summary["day_cluster_intervals"]["paired_lightgbm_minus_woe"][
        "average_precision"
    ]
    lines += [
        "",
        f"Paired AP difference (LightGBM minus scorecard): **{delta:+.4f}** (95% day-cluster interval [{ci['low']:+.4f}, {ci['high']:+.4f}]). "
        + (
            "LightGBM had higher test AP."
            if delta > 0
            else "LightGBM did not beat the scorecard on test AP."
        ),
    ]
    light_rate = summary["models"]["lightgbm"]["policy"]["review_rate"]
    woe_rate = summary["models"]["woe_scorecard"]["policy"]["review_rate"]
    lines += [
        "",
        f"The fixed validation-selected thresholds reviewed {light_rate:.2%} of the test period for LightGBM and {woe_rate:.2%} for the scorecard. The LightGBM threshold exceeded the 5% target on test; the fixed-budget ranking metrics above are a separate retrospective comparison.",
    ]
    audit = summary["legacy_audit"]
    encoded = summary["selection"]["primary_validation"]["encoded_training_bytes"]
    lines += [
        "",
        f"The original preprocessing would create a {audit['legacy_dense_width_from_train_counts']:,}-column float64 training matrix ({audit['legacy_float64_matrix_bytes']/1e9:.2f} GB, calculated from fitted category counts). "
        f"The new encoded training frame occupied {encoded/1e9:.2f} GB; full benchmark peak process RSS was {summary['peak_rss_bytes']/1e9:.2f} GB. "
        f"Elapsed runtime before plotting: {summary['runtime_seconds']['total_before_plot']/60:.1f} minutes on the recorded environment. These are different memory scopes, not equivalent peak-memory comparisons.",
        "",
        "Source: [aggregate JSON](reports/ieee_summary/summary.json), [pre-test selection](reports/ieee_summary/selection.json), and [reliability plot](reports/ieee_summary/reliability.png).",
    ]
    return START + "\n" + "\n".join(lines) + "\n" + END


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    README = root / "README.md"
    summary = json.loads((root / "reports/ieee_summary/summary.json").read_text())
    old = README.read_text()
    a = old.index(START)
    b = old.index(END) + len(END)
    expected = old[:a] + render(summary) + old[b:]
    if args.check:
        if expected != old:
            raise SystemExit(
                "README IEEE result block differs from saved aggregate JSON"
            )
    else:
        README.write_text(expected)


if __name__ == "__main__":
    main()
