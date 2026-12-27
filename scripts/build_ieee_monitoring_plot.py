"""Visualize already-saved weekly IEEE aggregates without reopening raw data."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
report = root / "reports/ieee_summary"
summary = json.loads((report / "summary.json").read_text())
if summary["dataset"] != "ieee_cis":
    raise ValueError("Expected real aggregate benchmark")
fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
for name, title, color in [
    ("lightgbm", "LightGBM", "#235f99"),
    ("woe_scorecard", "WoE scorecard", "#b95b35"),
]:
    weekly = summary["models"][name]["weekly"]
    axes[0].plot(
        [r["relative_week"] for r in weekly],
        [r.get("average_precision", float("nan")) for r in weekly],
        marker="o",
        label=title,
        color=color,
    )
    axes[1].plot(
        [r["relative_week"] for r in weekly],
        [r["psi"] for r in weekly],
        marker="o",
        color=color,
    )
axes[0].set(ylabel="Average precision", title="IEEE-CIS held-out weekly performance")
axes[0].legend(loc="best")
axes[1].set(ylabel="Score PSI vs. training", xlabel="Relative competition week")
for ax in axes:
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(report / "weekly_monitoring.png", dpi=150)
