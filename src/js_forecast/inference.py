"""Glue between a trained model and the competition's inference server.

The server calls predict(test, lags) once per time_id batch. `lags` is only given on
the first batch of each date: yesterday's responders for every symbol.
"""
from .config import CONFIG
from .data import add_lags, latest_lags


class Predictor:
    def __init__(self, model):
        self.model = model
        self.lags = None

    def __call__(self, test, lags=None):
        import polars as pl

        if lags is not None:
            self.lags = latest_lags(lags.to_pandas())

        data = test.to_pandas()
        if self.model.uses_lags:
            if self.lags is None:
                data[CONFIG.lag_cols] = 0.0
            else:
                data = add_lags(data, self.lags)

        predictions = test.select("row_id").with_columns(
            pl.Series(CONFIG.target_col, self.model.predict(data).astype("float64")))

        assert predictions.columns == ["row_id", CONFIG.target_col]
        assert len(predictions) == len(test)
        return predictions
