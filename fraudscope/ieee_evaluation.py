"""Aggregate-only IEEE metrics, clustered uncertainty, and calibration."""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from .metrics import review_cost, select_policy


class Platt:
    def fit(self, raw, y):
        self.model = LogisticRegression(C=1e4, max_iter=300).fit(
            np.asarray(raw).reshape(-1, 1), y
        )
        return self

    def predict(self, raw):
        return self.model.predict_proba(np.asarray(raw).reshape(-1, 1))[:, 1]


def calibrate(raw_cal, y_cal, raw_val, y_val, amount):
    methods = {
        "platt": Platt().fit(raw_cal, y_cal),
        "isotonic": IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
            raw_cal, y_cal
        ),
    }
    validation = {}
    for name, model in methods.items():
        p = model.predict(raw_val)
        validation[name] = {
            "brier": float(brier_score_loss(y_val, p)),
            "ap_if_ranked_on_probability": float(average_precision_score(y_val, p)),
            "unique_probability_count": int(len(np.unique(p))),
            "raw_unique_count": int(len(np.unique(raw_val))),
            "raw_average_precision": float(average_precision_score(y_val, raw_val)),
        }
    winner = min(methods, key=lambda k: (validation[k]["brier"], k != "platt"))
    calibration = methods[winner]
    p = calibration.predict(raw_val)
    return (
        calibration,
        select_policy(y_val, p, amount),
        {"chosen": winner, "validation": validation},
    )


def primary_metrics(y, raw, p, amount):
    y, raw, p, amount = (np.asarray(z) for z in (y, raw, p, amount))
    if len(np.unique(y)) != 2:
        raise ValueError("Both classes required")
    if not np.isfinite(raw).all() or not np.isfinite(p).all():
        raise ValueError("Nonfinite score")
    k = max(1, int(np.floor(0.05 * len(y))))
    # Stable chronological order breaks exact raw-score ties, never outcomes.
    top = np.argsort(-raw, kind="stable")[:k]
    auc = float(roc_auc_score(y, raw))
    fpr, tpr, _ = roc_curve(y, raw)
    return {
        "average_precision": float(average_precision_score(y, raw)),
        "roc_auc": auc,
        "gini": 2 * auc - 1,
        "ks": float(np.max(tpr - fpr)),
        "brier": float(brier_score_loss(y, p)),
        "recall_at_5pct": float(y[top].sum() / y.sum()),
        "precision_at_5pct": float(y[top].mean()),
        "value_capture_at_5pct": float(np.dot(y[top], amount[top]) / np.dot(y, amount)),
    }


def policy_metrics(y, p, amount, policy):
    reviewed = p >= policy["threshold"]
    cost = review_cost(
        y,
        amount,
        reviewed,
        policy["review_fee"],
        policy["false_alarm_friction"],
        policy["fraud_recovery_fraction"],
    )
    return {
        "review_rate": float(reviewed.mean()),
        "recall": float(y[reviewed].sum() / y.sum()),
        "estimated_cost": float(cost),
        "no_review_cost": float(np.dot(y, amount)),
        "estimated_savings": float(np.dot(y, amount) - cost),
    }


def reliability(y, p):
    bins = np.clip(np.floor(p * 10).astype(int), 0, 9)
    return [
        {
            "bin": i,
            "n": int((bins == i).sum()),
            "mean_probability": float(p[bins == i].mean()),
            "observed_rate": float(y[bins == i].mean()),
        }
        for i in range(10)
        if (bins == i).sum() >= 30
    ]


def day_cluster_intervals(y, predictions, amount, times, seed, repeats=200):
    days = np.floor(times / 86400).astype(int)
    unique = np.unique(days)
    groups = [np.flatnonzero(days == d) for d in unique]
    rng = np.random.default_rng(seed)
    values = {name: {} for name in predictions}
    delta = {}
    for _ in range(repeats):
        ix = np.concatenate(
            [groups[i] for i in rng.integers(0, len(groups), len(groups))]
        )
        ix.sort(kind="stable")
        if len(np.unique(y[ix])) != 2:
            continue
        sample = {}
        for name, (raw, p) in predictions.items():
            result = primary_metrics(y[ix], raw[ix], p[ix], amount[ix])
            sample[name] = result
            for key, value in result.items():
                values[name].setdefault(key, []).append(value)
        for key in sample["lightgbm"]:
            delta.setdefault(key, []).append(
                sample["lightgbm"][key] - sample["woe_scorecard"][key]
            )

    def summarize(series):
        return {
            k: {
                "low": float(np.quantile(v, 0.025)),
                "high": float(np.quantile(v, 0.975)),
                "replicates": len(v),
            }
            for k, v in series.items()
        }

    return {
        "day_count": len(unique),
        "models": {n: summarize(v) for n, v in values.items()},
        "paired_lightgbm_minus_woe": summarize(delta),
    }


def psi_reference(raw):
    edges = np.r_[
        -np.inf, np.unique(np.quantile(raw, np.linspace(0, 1, 11)[1:-1])), np.inf
    ]
    counts = np.histogram(raw, bins=edges)[0]
    return edges, counts


def population_stability(reference, raw):
    edges, counts = reference
    actual = np.histogram(raw, bins=edges)[0]
    expected = (counts + 0.5) / (counts.sum() + 0.5 * len(counts))
    observed = (actual + 0.5) / (actual.sum() + 0.5 * len(actual))
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def weekly_metrics(y, raw, p, amount, times, reference):
    weeks = np.floor(times / (7 * 86400)).astype(int)
    result = []
    for week in np.unique(weeks):
        m = weeks == week
        if m.sum() < 30:
            continue
        row = {
            "relative_week": int(week),
            "n": int(m.sum()),
            "fraud_rate": float(y[m].mean()),
            "psi": population_stability(reference, raw[m]),
        }
        if len(np.unique(y[m])) == 2:
            row.update(primary_metrics(y[m], raw[m], p[m], amount[m]))
        result.append(row)
    return result
