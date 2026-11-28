from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONFIG


class DataLoader:
    """
    Consists of all utility functions used to load the competition data
    """

    def __init__(self, data_dir=None):
        self.data_dir = Path(data_dir or CONFIG.data_dir)

    def __path(self, index=0):
        return self.data_dir / "train.parquet" / f"partition_id={index}" / "part-0.parquet"

    def load(self, index=0, **kwargs):
        """Loads one of the 10 training partitions"""
        return pd.read_parquet(self.__path(index), **kwargs)

    def load_all(self, n=CONFIG.n_partitions, reverse=False):
        """Loads n partitions in sequence, the last n when reverse is set"""
        start = CONFIG.n_partitions - n if reverse else 0
        return pd.concat([self.load(i) for i in range(start, start + n)], ignore_index=True)

    def load_sample(self, num_samples=CONFIG.rows_per_partition, partitions=None, with_lags=False):
        """Loads a random sample of rows from each partition, kept in time order.

        with_lags adds yesterday's responders, computed on the full partition before sampling.
        """
        samples = []
        for i in partitions if partitions is not None else range(CONFIG.n_partitions):
            sample = self.load(index=i)
            if with_lags:
                sample = add_lags(sample)
            if num_samples and num_samples < len(sample):
                sample = sample.sample(n=num_samples, random_state=CONFIG.seed)
            samples.append(sample)
            print(f"Partition {i}: {len(sample):,} rows")
        data = pd.concat(samples, ignore_index=True)
        return data.sort_values(CONFIG.id_cols, ignore_index=True)


def time_split(data, valid_dates=CONFIG.valid_dates):
    """Holds out the last share of date_ids. A random split would leak future days into training."""
    dates = np.sort(data["date_id"].unique())
    cutoff = dates[int(len(dates) * (1 - valid_dates))]
    train = data[data["date_id"] < cutoff].reset_index(drop=True)
    valid = data[data["date_id"] >= cutoff].reset_index(drop=True)
    print(f"Train: dates {dates[0]}-{cutoff - 1} ({len(train):,} rows) | Valid: dates {cutoff}-{dates[-1]} ({len(valid):,} rows)")
    return train, valid


def make_lags(data):
    """Yesterday's last responder values for every symbol, keyed on today's date_id.

    This matches what the competition API gives at inference time: the lags of
    the previous date arrive with the first batch of each day.
    """
    lags = data[["date_id", "symbol_id"] + CONFIG.responder_cols]
    lags = lags.rename(columns=dict(zip(CONFIG.responder_cols, CONFIG.lag_cols)))
    lags = lags.assign(date_id=lags["date_id"] + 1)
    return lags.groupby(["date_id", "symbol_id"]).tail(1).reset_index(drop=True)


def add_lags(data, lags=None):
    """Merges the lag features onto the rows. Missing lags (first day, new symbols) become 0."""
    lags = make_lags(data) if lags is None else lags
    keys = ["date_id", "symbol_id"]
    merged = data.merge(lags[keys + CONFIG.lag_cols], on=keys, how="left")
    merged[CONFIG.lag_cols] = merged[CONFIG.lag_cols].fillna(0.0)
    return merged


def latest_lags(lags):
    """From the lags the API hands over (every time_id of yesterday), keep each symbol's last row"""
    lags = lags.sort_values(CONFIG.id_cols)
    return lags.groupby(["date_id", "symbol_id"]).tail(1).reset_index(drop=True)
