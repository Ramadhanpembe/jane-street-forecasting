import json
import time
from pathlib import Path

from .config import CONFIG
from .data import DataLoader, time_split
from .metrics import js_score
from .models import MODELS


def evaluate(model, valid):
    """Competition metric on the held-out dates, for the model and each ensemble member"""
    y, w = valid[CONFIG.target_col].values, valid[CONFIG.weight_col].values
    scores = {model.name: round(float(js_score(y, model.predict(valid), w)), 6)}
    if hasattr(model, "predict_each"):
        for name, preds in model.predict_each(valid).items():
            scores[name] = round(float(js_score(y, preds, w)), 6)
    return scores


def train(model_name, data_dir=None, rows=CONFIG.rows_per_partition, partitions=None, out="models",
          data=None, **model_kwargs):
    """Loads a sample, holds out the last dates, trains, scores and saves the model"""
    model = MODELS[model_name](**model_kwargs)

    if data is None:
        data = DataLoader(data_dir).load_sample(rows, partitions, with_lags=model.uses_lags)
    train_df, valid_df = time_split(data)

    t0 = time.perf_counter()
    model.fit(train_df, valid_df)
    seconds = time.perf_counter() - t0

    scores = evaluate(model, valid_df)
    print(f"\nWeighted zero-mean R2 on held-out dates: {json.dumps(scores, indent=4)}")

    out = Path(out) / model_name
    model.save(out)
    report = {
        "model": model_name,
        "train_rows": len(train_df),
        "valid_rows": len(valid_df),
        "valid_dates": [int(valid_df["date_id"].min()), int(valid_df["date_id"].max())],
        "train_seconds": round(seconds),
        "scores": scores,
        "params": {k: v for k, v in model_kwargs.items()},
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=4))
    print(f"Saved model and metrics to {out}")
    return model, report
