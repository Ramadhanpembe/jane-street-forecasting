"""Tests on a tiny synthetic dataset shaped like the competition data. Every model trains in seconds."""
import numpy as np
import pandas as pd
import polars as pl
import pytest

from js_forecast.config import CONFIG
from js_forecast.data import DataLoader, add_lags, latest_lags, make_lags, time_split
from js_forecast.inference import Predictor
from js_forecast.metrics import js_score
from js_forecast.models import MODELS
from js_forecast.train import train


def synthetic(n_dates=20, n_times=5, n_symbols=4, seed=0):
    rng = np.random.default_rng(seed)
    rows = [(d, t, s) for d in range(n_dates) for t in range(n_times) for s in range(n_symbols)]
    df = pd.DataFrame(rows, columns=CONFIG.id_cols)
    df["weight"] = rng.uniform(0.5, 3, len(df))
    X = rng.normal(size=(len(df), len(CONFIG.feature_cols)))
    X[rng.random(X.shape) < 0.05] = np.nan  # the real data has gaps too
    df[CONFIG.feature_cols] = X
    signal = np.nan_to_num(X[:, 0]) * 0.5
    for i, col in enumerate(CONFIG.responder_cols):
        df[col] = signal + rng.normal(scale=0.5, size=len(df)) + i * 0.01
    return df


@pytest.fixture
def data():
    return synthetic()


@pytest.fixture
def data_dir(tmp_path, data):
    # two partitions, split by date like the real ones
    for i, part in enumerate((data[data.date_id < 10], data[data.date_id >= 10])):
        path = tmp_path / "train.parquet" / f"partition_id={i}"
        path.mkdir(parents=True)
        part.to_parquet(path / "part-0.parquet", index=False)
    return tmp_path


def test_metric():
    y = np.array([1.0, -1.0, 2.0])
    w = np.array([1.0, 2.0, 1.0])
    assert js_score(y, y, w) == 1.0
    assert js_score(y, np.zeros(3), w) == 0.0
    assert js_score(y, -y, w) == -3.0


def test_time_split_never_puts_future_dates_in_training(data):
    train_df, valid_df = time_split(data, valid_dates=0.2)
    assert train_df.date_id.max() < valid_df.date_id.min()
    assert len(train_df) + len(valid_df) == len(data)


def test_lags_are_yesterdays_last_value(data):
    lags = make_lags(data)
    row = lags[(lags.date_id == 5) & (lags.symbol_id == 2)].iloc[0]
    expected = data[(data.date_id == 4) & (data.symbol_id == 2)].sort_values("time_id").iloc[-1]
    assert row["responder_6_lag_1"] == expected["responder_6"]

    merged = add_lags(data)
    assert len(merged) == len(data)
    assert (merged.loc[merged.date_id == 0, CONFIG.lag_cols] == 0).all().all()  # no yesterday on day 0


def test_latest_lags_keeps_last_time_id(data):
    api_lags = make_lags(data).merge(data[["date_id", "time_id", "symbol_id"]], on=["date_id", "symbol_id"])
    latest = latest_lags(api_lags)
    assert len(latest) == latest[["date_id", "symbol_id"]].drop_duplicates().shape[0]


def test_loader_sample_is_sorted(data_dir):
    df = DataLoader(data_dir).load_sample(num_samples=150, partitions=[0, 1], with_lags=True)
    assert len(df) == 300
    assert df[CONFIG.id_cols].equals(df[CONFIG.id_cols].sort_values(CONFIG.id_cols, ignore_index=True))
    assert set(CONFIG.lag_cols) <= set(df.columns)


SMALL = {
    "gbdt": {"n_estimators": 5},
    "distill": {"epochs": 1},
    "lag-nn": {"epochs": 1},
    "lag-lgbm": {"n_estimators": 5},
}


@pytest.mark.parametrize("name", list(MODELS))
def test_model_trains_saves_and_loads(name, data, tmp_path):
    data = add_lags(data) if MODELS[name].uses_lags else data
    model, report = train(name, data=data, out=tmp_path, **SMALL[name])

    assert np.isfinite(report["scores"][name])
    reloaded = MODELS[name].load(tmp_path / name)
    _, valid_df = time_split(data)
    assert np.allclose(model.predict(valid_df), reloaded.predict(valid_df), atol=1e-5)


def test_predictor_matches_the_api_contract(data, tmp_path):
    model, _ = train("lag-lgbm", data=add_lags(data), out=tmp_path, n_estimators=5)
    predictor = Predictor(model)

    test = data[data.date_id == 19].drop(columns=CONFIG.responder_cols).reset_index(drop=True)
    test.insert(0, "row_id", range(len(test)))
    api_lags = make_lags(data).merge(data[["date_id", "time_id", "symbol_id"]], on=["date_id", "symbol_id"])

    out = predictor(pl.from_pandas(test), pl.from_pandas(api_lags[api_lags.date_id == 19]))
    assert out.columns == ["row_id", "responder_6"]
    assert len(out) == len(test)

    # later batches of the same day come without lags and reuse the stored ones
    assert len(predictor(pl.from_pandas(test.head(4)), None)) == 4
