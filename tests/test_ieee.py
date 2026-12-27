import numpy as np
import pandas as pd
import pytest
from fraudscope.benchmark import load_ieee, run_ieee


def fixture_files(path, n=3000):
    rng = np.random.default_rng(5)
    x = pd.DataFrame(
        {
            "TransactionID": np.arange(n),
            "TransactionDT": np.linspace(0, 120 * 86400, n),
            "TransactionAmt": rng.uniform(10, 1000, n),
            "ProductCD": rng.choice(["W", "C"], n),
            "card1": rng.integers(1, 10, n),
            "C1": rng.exponential(3, n),
            "V1": rng.normal(size=n),
            "isFraud": (rng.random(n) < 0.08).astype(int),
            "target_leak": 1,
        }
    )
    x.to_csv(path / "train_transaction.csv", index=False)
    pd.DataFrame(
        {
            "TransactionID": np.arange(0, n, 2),
            "DeviceType": ["desktop"] * ((n + 1) // 2),
            "id_12": ["Found"] * ((n + 1) // 2),
        }
    ).to_csv(path / "train_identity.csv", index=False)
    return x


def test_ieee_left_join_allowlist_and_missing_identity(tmp_path):
    original = fixture_files(tmp_path)
    df, x, num, cat = load_ieee(tmp_path)
    assert len(df) == len(original) and df.DeviceType.isna().sum() == 1500
    assert not {"isFraud", "TransactionID", "TransactionDT", "target_leak"} & set(x)
    assert "card1" in cat and "TransactionAmt" in num


def test_ieee_duplicate_identity_rejected(tmp_path):
    fixture_files(tmp_path)
    p = tmp_path / "train_identity.csv"
    x = pd.read_csv(p)
    pd.concat([x, x.head(1)]).to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_ieee(tmp_path)


def test_ieee_absent_data_clear_failure(tmp_path):
    with pytest.raises(FileNotFoundError, match="authorized"):
        load_ieee(tmp_path)


def test_ieee_pipeline_on_artificial_schema_fixture(tmp_path):
    fixture_files(tmp_path)
    result = run_ieee(tmp_path, tmp_path / "output", fixture=True)
    assert result["dataset"] == "artificial_schema_fixture"
    assert result["benchmark_status"] == "artificial_schema_plumbing_only"
    assert result["test"]["n"] > 500
    # This test verifies plumbing only. The fixture is not real IEEE-CIS data.

    assert not list((tmp_path / "output").glob("*.csv"))
    assert not list((tmp_path / "output").glob("*.joblib"))


def test_train_fitted_encoder_unseen_levels_and_frequency():
    from fraudscope.ieee_models import IEEEEncoder

    train = pd.DataFrame(
        {
            "low": pd.Categorical(["a", "a", "b"]),
            "high": pd.Categorical(["x", "y", "z"]),
            "number": [1.0, 2.0, 3.0],
        }
    )
    test = pd.DataFrame(
        {
            "low": pd.Categorical(["a", "future"]),
            "high": pd.Categorical(["x", "unknown"]),
            "number": [4.0, 5.0],
        }
    )
    encoder = IEEEEncoder(["number"], ["low", "high"], max_native=2).fit(train)
    result = encoder.transform(test)
    assert list(result.low.cat.categories) == ["a", "b"]
    assert pd.isna(result.low.iloc[1])
    assert result.high.iloc[0] == pytest.approx(1 / 3) and result.high.iloc[1] == 0
    assert result.number.dtype == np.float32
    assert "unknown" not in encoder.frequencies_["high"]


def test_scorecard_bins_training_only_and_unseen_missing():
    from fraudscope.ieee_models import IEEEEncoder, WoEScorecard

    train = pd.DataFrame(
        {"x": np.arange(100.0), "cat": pd.Categorical(["a"] * 50 + ["b"] * 50)}
    )
    labels = np.r_[np.zeros(50), np.ones(50)].astype(int)
    enc = IEEEEncoder(["x"], ["cat"]).fit(train)
    model = WoEScorecard().fit(enc.transform(train), labels)
    edges = model.specs_["x"]["edges"].copy()
    test = pd.DataFrame({"x": [1e8, np.nan], "cat": pd.Categorical(["future", None])})
    assert np.isfinite(model.predict(enc.transform(test))).all()
    np.testing.assert_array_equal(edges, model.specs_["x"]["edges"])
    assert edges.max() < train.x.max()


def test_raw_ranking_is_independent_of_probability_ties():
    from fraudscope.ieee_evaluation import primary_metrics

    y = np.array([0, 1] * 20)
    raw = np.linspace(0, 1, len(y)) + y
    p = np.ones(len(y)) * 0.5
    r = primary_metrics(y, raw, p, np.ones(len(y)))
    assert r["average_precision"] == 1 and r["precision_at_5pct"] == 1
    assert r["brier"] == pytest.approx(0.25)


def test_no_identity_file_is_supported(tmp_path):
    fixture_files(tmp_path)
    (tmp_path / "train_identity.csv").unlink()
    df, x, _, _ = load_ieee(tmp_path)
    assert len(x) == len(df) and x.identity_present.sum() == 0
