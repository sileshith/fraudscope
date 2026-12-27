"""Aggregate-only, authorized local IEEE-CIS benchmark. No data download."""

import gc
import hashlib
import importlib.metadata as metadata
import os
import platform
import re
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .ieee_evaluation import (
    calibrate,
    day_cluster_intervals,
    policy_metrics,
    population_stability,
    primary_metrics,
    psi_reference,
    reliability,
    weekly_metrics,
)
from .ieee_models import (
    IEEEEncoder,
    LIGHTGBM_CONFIGS,
    SCORECARD_CONFIGS,
    WoEScorecard,
    fit_lightgbm,
    raw_lightgbm,
)
from .metrics import review_cost
from .pipeline import source_hash, write_json
from .splits import temporal_split

FIXED = {
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
}
REQUIRED = {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud"}


def _allowed(c):
    return c in FIXED or bool(re.fullmatch(r"(?:C|D|M|V)\d+|id_\d+", c))


def _categorical(c):
    return (
        c in {"ProductCD", "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo"}
        or c.startswith(("card", "addr", "M"))
        or (c.startswith("id_") and int(c[3:]) >= 12)
    )


def _read(path):
    columns = pd.read_csv(path, nrows=0).columns
    keep = [c for c in columns if c in REQUIRED or _allowed(c)]
    dtype = {c: ("category" if _categorical(c) else "float32") for c in keep}
    dtype.update(
        {
            c: t
            for c, t in {
                "TransactionID": "int64",
                "TransactionDT": "float64",
                "isFraud": "int8",
            }.items()
            if c in keep
        }
    )
    return pd.read_csv(path, usecols=keep, dtype=dtype)


def load_ieee(directory):
    root = Path(directory)
    tx, identity = root / "train_transaction.csv", root / "train_identity.csv"
    if not tx.exists():
        raise FileNotFoundError(
            "Place authorized train_transaction.csv in the supplied directory. See docs/BENCHMARK_PROTOCOL.md"
        )
    df = _read(tx)
    if not REQUIRED.issubset(df):
        raise ValueError(f"Missing columns: {REQUIRED-set(df.columns)}")
    if df.TransactionID.isna().any() or df.TransactionID.duplicated().any():
        raise ValueError("TransactionID must be unique and nonnull")
    if identity.exists():
        identities = _read(identity)
        if (
            "TransactionID" not in identities
            or identities.TransactionID.isna().any()
            or identities.TransactionID.duplicated().any()
        ):
            raise ValueError("Identity TransactionID must be unique and nonnull")
        if (set(df) & set(identities)) != {"TransactionID"}:
            raise ValueError("Unexpected overlapping identity columns")
        df = df.merge(
            identities,
            on="TransactionID",
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        present = (df.pop("_merge") == "both").to_numpy()
        df["identity_present"] = present.astype("float32")
    else:
        df["identity_present"] = np.float32(0.0)
    if not df.isFraud.isin([0, 1]).all():
        raise ValueError("isFraud must be binary")
    if not np.isfinite(df.TransactionDT).all() or (df.TransactionDT < 0).any():
        raise ValueError("Invalid TransactionDT")
    if not np.isfinite(df.TransactionAmt).all() or (df.TransactionAmt <= 0).any():
        raise ValueError("Invalid TransactionAmt")
    df = df.sort_values(
        ["TransactionDT", "TransactionID"], kind="stable", ignore_index=True
    )
    allowed = [c for c in df if _allowed(c)]
    categorical = [c for c in allowed if _categorical(c)]
    numeric = [c for c in allowed if c not in categorical]
    x = df[allowed].copy(deep=False)
    for c in numeric:
        if np.isinf(x[c]).any():
            x[c] = x[c].replace([np.inf, -np.inf], np.nan)
    x["log_transaction_amount"] = np.log1p(df.TransactionAmt).astype("float32")
    angle = df.TransactionDT.to_numpy() % 86400 / 86400 * 2 * np.pi
    x["relative_hour_sin"] = np.sin(angle).astype("float32")
    x["relative_hour_cos"] = np.cos(angle).astype("float32")
    x["identity_present"] = df.identity_present
    for prefix in ["V", "id_"]:
        cols = [c for c in allowed if c.startswith(prefix)]
        new = f"{prefix}_missing_count"
        x[new] = df[cols].isna().sum(axis=1).astype("float32")
        numeric.append(new)
    numeric += [
        "log_transaction_amount",
        "relative_hour_sin",
        "relative_hour_cos",
        "identity_present",
    ]
    return df, x, numeric, categorical


def _file_hash(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def _peak_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss * (1 if platform.system() == "Darwin" else 1024))


def _legacy_audit(x, numeric, categorical, train):
    # Reconstruct the previous fitted one-hot width without allocating its dense matrix.
    old_numeric = [c for c in numeric if _allowed(c)]
    train_x = x.iloc[train]
    indicator_count = int(train_x[old_numeric].isna().any().sum())
    cat_width = 0
    for c in categorical:
        counts = train_x[c].value_counts(dropna=True)
        counts = counts[counts > 0].to_numpy()
        missing = int(train_x[c].isna().sum())
        if missing:
            counts = np.r_[counts, missing]
        cat_width += min(32, int((counts >= 10).sum()) + int(np.any(counts < 10)))
    width = len(old_numeric) + indicator_count + cat_width
    return {
        "train_rows": len(train),
        "legacy_feature_count": len(old_numeric) + len(categorical),
        "legacy_dense_width_from_train_counts": width,
        "legacy_float64_matrix_bytes": len(train) * width * 8,
        "legacy_permutation_passes": 1 + 3 * (len(old_numeric) + len(categorical)),
        "train_card1_unique_nonnull": int(train_x.card1.nunique())
        if "card1" in train_x
        else None,
        "legacy_cardinality_cap": 32,
    }


def _tuning_folds(times, train, lag):
    a, b = times[train[0]], times[train[-1]]
    for start, end in [(0.5, 0.75), (0.75, 1.0)]:
        lo, hi = a + (b - a) * start, a + (b - a) * end
        tr = train[(times[train] < lo) & (times[train] + lag * 86400 < lo)]
        va = train[
            (times[train] >= lo)
            & (times[train] <= hi)
            & (times[train] + lag * 86400 < hi)
        ]
        if min(len(tr), len(va)) < 20:
            raise ValueError("Insufficient mature tuning data")
        yield tr, va


def _tune(x, y, times, train, numeric, categorical, seed, lag):
    configs = {"lightgbm": LIGHTGBM_CONFIGS, "woe_scorecard": SCORECARD_CONFIGS}
    rows = {
        n: [{"config": dict(c), "fold_ap": []} for c in cs] for n, cs in configs.items()
    }
    folds = []
    for i, (tr, va) in enumerate(_tuning_folds(times, train, lag), 1):
        print(
            f"Tuning fold {i}/2: {len(tr):,} train, {len(va):,} validation", flush=True
        )
        fold = {
            "train_rows": len(tr),
            "validation_rows": len(va),
            "train_max_time": float(times[tr[-1]]),
            "validation_min_time": float(times[va[0]]),
        }
        folds.append(fold)
        encoder = IEEEEncoder(numeric, categorical).fit(x.iloc[tr])
        a, b = encoder.transform(x.iloc[tr]), encoder.transform(x.iloc[va])
        print(
            f"  encoded training bytes: {int(a.memory_usage(deep=True).sum()):,}",
            flush=True,
        )
        for j, config in enumerate(configs["lightgbm"]):
            m = fit_lightgbm(a, y[tr], config, seed)
            rows["lightgbm"][j]["fold_ap"].append(
                float(average_precision_score(y[va], raw_lightgbm(m, b)))
            )
            del m
        card = WoEScorecard().fit_bins(a, y[tr])
        wtr, wva = card.transform(a), card.transform(b)
        for j, config in enumerate(configs["woe_scorecard"]):
            m = LogisticRegression(C=config["C"], max_iter=300, random_state=seed).fit(
                wtr, y[tr]
            )
            rows["woe_scorecard"][j]["fold_ap"].append(
                float(average_precision_score(y[va], m.decision_function(wva)))
            )
        del a, b, card, wtr, wva, m, encoder
        gc.collect()
    chosen = {}
    for n, candidates in rows.items():
        for c in candidates:
            c["mean_fold_ap"] = float(np.mean(c["fold_ap"]))
        chosen[n] = max(candidates, key=lambda c: c["mean_fold_ap"])["config"]
    return chosen, {"folds": folds, "candidates": rows, "chosen": chosen}


def _predict(name, model, x):
    return raw_lightgbm(model, x) if name == "lightgbm" else model.predict(x)


def _fit_stages(
    x, y, amount, idx, numeric, categorical, chosen, seed, importance=False
):
    tr, ca, va = (idx[s] for s in ["train", "calibration", "validation"])
    encoder = IEEEEncoder(numeric, categorical).fit(x.iloc[tr])
    a = encoder.transform(x.iloc[tr])
    training_bytes = int(a.memory_usage(deep=True).sum())
    print(f"  fit LightGBM, {len(tr):,} training rows", flush=True)
    started = time.perf_counter()
    light = fit_lightgbm(a, y[tr], chosen["lightgbm"], seed)
    light_seconds = time.perf_counter() - started
    print("  fit WoE scorecard", flush=True)
    started = time.perf_counter()
    card = WoEScorecard().fit(a, y[tr], chosen["woe_scorecard"]["C"])
    card_seconds = time.perf_counter() - started
    models = {"lightgbm": light, "woe_scorecard": card}
    references = {
        name: psi_reference(_predict(name, model, a)) for name, model in models.items()
    }
    del a
    gc.collect()
    b, c = encoder.transform(x.iloc[ca]), encoder.transform(x.iloc[va])
    calibration, policies, evidence = {}, {}, {}
    for name, model in models.items():
        raw_cal, raw_val = _predict(name, model, b), _predict(name, model, c)
        calibration[name], policies[name], comparison = calibrate(
            raw_cal, y[ca], raw_val, y[va], amount[va]
        )
        p = calibration[name].predict(raw_val)
        evidence[name] = {
            "calibration": comparison,
            "policy": policies[name],
            "validation": primary_metrics(y[va], raw_val, p, amount[va]),
            "validation_policy": policy_metrics(y[va], p, amount[va], policies[name]),
        }
    winner = min(models, key=lambda n: (policies[n]["validation_cost"], n))
    diagnostics = []
    if importance:
        rng = np.random.default_rng(seed)
        sample = np.sort(rng.choice(len(c), min(2000, len(c)), replace=False))
        v = c.iloc[sample].copy()
        labels = y[va][sample]
        if len(np.unique(labels)) == 2:
            base = average_precision_score(labels, raw_lightgbm(light, v))
            importance_by_feature = dict(zip(c.columns, light.feature_importances_))
            columns = sorted(
                c.columns,
                key=lambda col: (
                    -importance_by_feature[col],
                    col,
                ),
            )[:12]
            for col in columns:
                perm = v.copy()
                perm[col] = v[col].array[rng.permutation(len(v))]
                diagnostics.append(
                    {
                        "feature": col,
                        "raw_ap_drop": float(
                            base
                            - average_precision_score(labels, raw_lightgbm(light, perm))
                        ),
                    }
                )
    del b, c
    gc.collect()
    evidence.update(
        {
            "winner": winner,
            "encoded_training_bytes": training_bytes,
            "encoded_feature_count": len(encoder.columns_),
            "frequency_encoded_fields": sorted(encoder.frequencies_),
            "native_category_fields": sorted(encoder.categories_),
            "scorecard_selected_fields": [
                {"feature": c, "training_iv": card.specs_[c]["iv"]}
                for c in card.selected_
            ],
            "fit_seconds": {"lightgbm": light_seconds, "woe_scorecard": card_seconds},
            "validation_permutation": diagnostics,
        }
    )
    return encoder, models, calibration, policies, references, evidence


def _test_stages(x, y, amount, times, te, fitted, seed, primary=False, repeats=200):
    encoder, models, calibration, policies, references, _ = fitted
    a = encoder.transform(x.iloc[te])
    labels, amounts, ts = y[te], amount[te], times[te]
    predictions, result = {}, {}
    for name, model in models.items():
        raw = _predict(name, model, a)
        p = calibration[name].predict(raw)
        predictions[name] = (raw, p)
        row = {
            "metrics": primary_metrics(labels, raw, p, amounts),
            "policy": policy_metrics(labels, p, amounts, policies[name]),
        }
        if primary:
            row.update(
                reliability=reliability(labels, p),
                psi=population_stability(references[name], raw),
                weekly=weekly_metrics(labels, raw, p, amounts, ts, references[name]),
            )
            row["cost_sensitivity"] = [
                {
                    "review_fee": fee,
                    "recovery": recovery,
                    "estimated_cost": review_cost(
                        labels,
                        amounts,
                        p >= policies[name]["threshold"],
                        fee,
                        policies[name]["false_alarm_friction"],
                        recovery,
                    ),
                }
                for fee in [1.0, 3.0, 10.0]
                for recovery in [0.3, 0.5, 0.8]
            ]
        result[name] = row
    if primary:
        raw, p = predictions["woe_scorecard"]
        card = models["woe_scorecard"]
        contribution = card.contributions(a)
        q50, q95 = np.quantile(raw, [0.50, 0.95])
        reasons = []
        for name, mask in [
            ("lower_half", raw < q50),
            ("middle", (raw >= q50) & (raw < q95)),
            ("upper_5_percent_band", raw >= q95),
        ]:
            if mask.sum() < 30:
                continue
            means = contribution[mask].mean(axis=0)
            top = np.argsort(-means)[:3]
            reasons.append(
                {
                    "cohort": name,
                    "n": int(mask.sum()),
                    "mean_calibrated_probability": float(p[mask].mean()),
                    "positive_average_contributions": [
                        {
                            "feature": card.selected_[i],
                            "mean_log_odds_contribution": float(means[i]),
                        }
                        for i in top
                        if means[i] > 0
                    ],
                }
            )
        result["scorecard_aggregate_reason_profiles"] = reasons
        print(f"  day-cluster bootstrap ({repeats} replicates)", flush=True)
        result["day_cluster_intervals"] = day_cluster_intervals(
            labels, predictions, amounts, ts, seed, repeats
        )
    return result


def _split_meta(idx, split, y):
    return {
        **split,
        "fraud_counts": {n: int(y[ix].sum()) for n, ix in idx.items()},
        "fraud_rates": {n: float(y[ix].mean()) for n, ix in idx.items()},
    }


def _reliability_plot(summary, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for name in ["lightgbm", "woe_scorecard"]:
        rows = summary["models"][name]["reliability"]
        ax.plot(
            [r["mean_probability"] for r in rows],
            [r["observed_rate"] for r in rows],
            "o-",
            label=name.replace("_", " "),
        )
    ax.set(
        xlabel="Mean predicted fraud probability",
        ylabel="Observed fraud rate",
        title="IEEE-CIS held-out reliability (bins with ≥30 rows)",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=150)
    plt.close(fig)


def run_ieee(
    directory, out="reports/ieee_summary", seed=42, lag_days=2, *, fixture=False
):
    if lag_days != 2 and not fixture:
        raise ValueError(
            "The protocol fixes primary lag at 2 days and runs all sensitivity delays together"
        )
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "readout_status.json").exists() or (out / "summary.json").exists():
        raise FileExistsError(
            "A held-out readout already exists or started. Preserve it and document any necessary rerun in a new output directory."
        )
    root = Path(directory)
    print("Loading IEEE schema (float32 numeric, categorical codes)", flush=True)
    df, x, numeric, categorical = load_ieee(root)
    times, y, amount = (
        df.TransactionDT.to_numpy(),
        df.isFraud.to_numpy(int),
        df.TransactionAmt.to_numpy(float),
    )
    idx, split = temporal_split(df, time_col="TransactionDT", lag_days=lag_days)
    split = _split_meta(idx, split, y)
    audit = _legacy_audit(x, numeric, categorical, idx["train"])
    del df
    gc.collect()
    load_seconds = time.perf_counter() - started
    print(
        f"  {len(x):,} rows, {len(x.columns)} features, peak RSS {_peak_bytes():,} bytes",
        flush=True,
    )
    tune_started = time.perf_counter()
    chosen, tuning = _tune(
        x, y, times, idx["train"], numeric, categorical, seed, lag_days
    )
    tune_seconds = time.perf_counter() - tune_started
    print("Final primary training and validation", flush=True)
    fitted = _fit_stages(
        x, y, amount, idx, numeric, categorical, chosen, seed, importance=True
    )
    selection = {
        "dataset": "artificial_schema_fixture" if fixture else "ieee_cis",
        "test_used_for_selection": False,
        "tuning": tuning,
        "primary_validation": fitted[-1],
        "label_lag_days": lag_days,
        "legacy_audit": audit,
    }
    # Freeze primary and all sensitivity candidates before reading held-out scores.
    sensitivity = {}
    sensitivity_fits = {}
    if not fixture:
        for lag in [0, 7, 14]:
            print(f"Label-lag sensitivity fit: {lag} days", flush=True)
            frame = pd.DataFrame({"TransactionDT": times})
            six, smeta = temporal_split(frame, time_col="TransactionDT", lag_days=lag)
            sf = _fit_stages(x, y, amount, six, numeric, categorical, chosen, seed)
            sensitivity_fits[lag] = (six, sf)
            sensitivity[str(lag)] = {
                "split": _split_meta(six, smeta, y),
                "validation": sf[-1],
            }
    selection["sensitivity_validation"] = sensitivity
    write_json(out / "selection.json", selection)
    # Single predeclared test readout begins here; no model selection from this point.
    write_json(
        out / "readout_status.json",
        {"status": "started", "dataset": selection["dataset"]},
    )
    print("Beginning single held-out readout", flush=True)
    result = _test_stages(
        x,
        y,
        amount,
        times,
        idx["test"],
        fitted,
        seed,
        primary=True,
        repeats=10 if fixture else 200,
    )
    for lag, (six, sf) in sensitivity_fits.items():
        sensitivity[str(lag)]["test"] = _test_stages(
            x, y, amount, times, six["test"], sf, seed
        )
    winner = fitted[-1]["winner"]
    summary = {
        "dataset": selection["dataset"],
        "benchmark_status": "artificial_schema_plumbing_only"
        if fixture
        else "local_temporal_benchmark_not_leaderboard",
        "seed": seed,
        "rows": len(x),
        "fraud_rate": float(y.mean()),
        "split": split,
        "feature_count": len(x.columns),
        "feature_names": list(x.columns),
        "input_sha256": {
            p.name: _file_hash(p)
            for p in [root / "train_transaction.csv", root / "train_identity.csv"]
            if p.exists()
        },
        "implementation_commit": os.environ.get("FRAUDSCOPE_IMPLEMENTATION_COMMIT")
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "implementation_tree": subprocess.check_output(
            ["git", "rev-parse", "HEAD^{tree}"], text=True
        ).strip(),
        "local_implementation_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_sha256": source_hash(),
        "versions": {
            n: metadata.version(n)
            for n in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "lightgbm",
                "matplotlib",
            ]
        },
        "python": platform.python_version(),
        "platform": platform.system(),
        "legacy_audit": audit,
        "selection": selection,
        "winner": winner,
        "models": {n: result[n] for n in ["lightgbm", "woe_scorecard"]},
        "day_cluster_intervals": result["day_cluster_intervals"],
        "scorecard_aggregate_reason_profiles": result[
            "scorecard_aggregate_reason_profiles"
        ],
        "sensitivity": sensitivity,
        "test": {"n": len(idx["test"]), **result[winner]["metrics"]},
        "runtime_seconds": {
            "load": load_seconds,
            "tuning": tune_seconds,
            "total_before_plot": time.perf_counter() - started,
        },
        "peak_rss_bytes": _peak_bytes(),
        "production_approved": False,
        "test_readouts": 1,
    }
    write_json(out / "summary.json", summary)
    _reliability_plot(summary, out)
    write_json(
        out / "readout_status.json",
        {"status": "complete", "dataset": selection["dataset"], "test_readouts": 1},
    )
    return summary
