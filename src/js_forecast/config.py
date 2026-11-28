import os
from pathlib import Path


class CONFIG:
    """
    This class stores the default constants.
    """
    weight_col = "weight"
    target_col = "responder_6"
    id_cols = ["date_id", "time_id", "symbol_id"]
    feature_cols = [f"feature_{idx:02d}" for idx in range(79)]
    responder_cols = [f"responder_{idx}" for idx in range(9)]
    # every responder except the target, only known at training time
    other_responder_cols = [f"responder_{idx}" for idx in range(9) if idx != 6]
    lag_cols = [f"responder_{idx}_lag_1" for idx in range(9)]

    # Kaggle path by default, override with JS_DATA_DIR to point at a local copy
    data_dir = Path(os.getenv("JS_DATA_DIR", "/kaggle/input/jane-street-real-time-market-data-forecasting"))
    n_partitions = 10

    seed = 42
    rows_per_partition = 500_000   # sample size per partition, the full training set is tens of millions of rows
    valid_dates = 0.1               # last 10% of the dates are held out, so validation is always in the future

    # embedding table size, with room for symbols that only show up later
    max_symbols = 100
    symbol_embedding_dim = 10

    contamination = 0.01            # share of training rows IsolationForest drops as anomalies
