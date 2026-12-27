"""Train-fitted IEEE preprocessing and interpretable fraud model.

Separate from the pit-v1 synthetic/serving feature contract.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


class IEEEEncoder:
    """Train-only native categories and relative frequencies; no dense one-hot."""

    def __init__(self, numeric, categorical, max_native=64):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.max_native = max_native

    def fit(self, x):
        self.categories_ = {}
        self.frequencies_ = {}
        for c in self.categorical:
            counts = x[c].value_counts(dropna=True)
            counts = counts[counts > 0]
            if len(counts) > self.max_native:
                self.frequencies_[c] = (counts / len(x)).to_dict()
            else:
                self.categories_[c] = sorted(counts.index.tolist(), key=str)
        self.columns_ = self.numeric + self.categorical
        return self

    def transform(self, x):
        data = {c: x[c].astype("float32", copy=False) for c in self.numeric}
        for c, categories in self.categories_.items():
            data[c] = pd.Series(
                pd.Categorical(x[c], categories=categories), index=x.index
            )
        for c, freq in self.frequencies_.items():
            data[c] = x[c].map(freq).astype("float32").fillna(0.0)
        return pd.DataFrame(data, index=x.index)[self.columns_]

    def fit_transform(self, x):
        return self.fit(x).transform(x)


class WoEScorecard:
    """Quantile-bin and smoothed WoE logistic regression, fitted only on train."""

    def __init__(self, max_features=24, bins=5, smoothing=0.5):
        self.max_features = max_features
        self.bins = bins
        self.smoothing = smoothing

    @staticmethod
    def _codes(col, spec):
        if spec["kind"] == "category":
            codes = col.cat.codes.to_numpy(dtype="int32")
            return np.where(codes < 0, spec["n"] - 1, codes)
        vals = col.to_numpy(dtype="float32", na_value=np.nan)
        edges = spec["edges"]
        return np.where(
            np.isfinite(vals), np.searchsorted(edges, vals, side="right"), spec["n"] - 1
        )

    def fit_bins(self, x, y):
        y = np.asarray(y, dtype=int)
        if len(np.unique(y)) != 2:
            raise ValueError("Scorecard training requires both classes")
        specs = {}
        for c in x.columns:
            col = x[c]
            if isinstance(col.dtype, pd.CategoricalDtype):
                spec = {"kind": "category", "n": len(col.cat.categories) + 1}
            else:
                vals = col.to_numpy(dtype="float32", na_value=np.nan)
                valid = vals[np.isfinite(vals)]
                edges = (
                    np.unique(
                        np.quantile(valid, np.linspace(0, 1, self.bins + 1)[1:-1])
                    )
                    if len(valid)
                    else np.empty(0)
                )
                spec = {"kind": "numeric", "edges": edges, "n": len(edges) + 2}
            codes = self._codes(col, spec)
            bad = np.bincount(codes, weights=y, minlength=spec["n"])
            total = np.bincount(codes, minlength=spec["n"])
            good = total - bad
            # Empty/unseen bins receive neutral WoE, not a spurious risk estimate.
            active = total > 0
            k = int(active.sum())
            b = (bad + self.smoothing) / (bad.sum() + self.smoothing * k)
            g = (good + self.smoothing) / (good.sum() + self.smoothing * k)
            woe = np.where(active, np.log(b / g), 0.0)
            iv = float(np.sum(np.where(active, (b - g) * woe, 0.0)))
            specs[c] = {**spec, "woe": woe.astype("float32"), "iv": iv}
        self.selected_ = [
            c
            for c in sorted(specs, key=lambda c: (-specs[c]["iv"], c))
            if specs[c]["iv"] > 0
        ][: self.max_features]
        if not self.selected_:
            raise ValueError("No positive-IV scorecard features")
        self.specs_ = {c: specs[c] for c in self.selected_}
        return self

    def transform(self, x):
        return np.column_stack(
            [
                self.specs_[c]["woe"][self._codes(x[c], self.specs_[c])]
                for c in self.selected_
            ]
        ).astype("float32", copy=False)

    def fit(self, x, y, c=1.0):
        self.fit_bins(x, y)
        self.model_ = LogisticRegression(C=c, max_iter=300, random_state=42).fit(
            self.transform(x), y
        )
        return self

    def predict(self, x):
        return self.model_.decision_function(self.transform(x))

    def contributions(self, x):
        return self.transform(x) * self.model_.coef_[0]


LIGHTGBM_CONFIGS = (
    {"n_estimators": 80, "num_leaves": 31, "learning_rate": 0.08},
    {"n_estimators": 140, "num_leaves": 63, "learning_rate": 0.06},
)
SCORECARD_CONFIGS = ({"C": 0.1}, {"C": 1.0})


def fit_lightgbm(x, y, config, seed):
    from lightgbm import LGBMClassifier

    model = LGBMClassifier(
        **config,
        max_bin=63,
        min_child_samples=60,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=4,
        force_col_wise=True,
        verbosity=-1,
        deterministic=True,
    )
    model.fit(
        x,
        y,
        categorical_feature=[
            c for c in x if isinstance(x[c].dtype, pd.CategoricalDtype)
        ],
    )
    return model


def raw_lightgbm(model, x):
    return model.predict(x, raw_score=True)
