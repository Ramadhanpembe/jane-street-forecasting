# Jane Street Forecasting

Models for Kaggle's [Jane Street Real-Time Market Data Forecasting](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting) competition (October 2024 to January 2025, with a forecasting phase on live data after that).

The task is to predict `responder_6`, an anonymized market return, for each financial instrument (`symbol_id`) at each time step, from 79 anonymized features. The data is real trading data from Jane Street's systems: noisy, fat-tailed and non-stationary. Predictions are scored with a sample-weighted zero-mean R²:

$$R^2 = 1 - \frac{\sum w_i (y_i - \hat y_i)^2}{\sum w_i y_i^2}$$

Predicting 0 for everything scores exactly 0, so anything above 0 is signal. Scores in this competition are tiny: my best was under 0.01.

This repo packages my own notebooks from the competition into a library with a CLI. It has four models:

- **GBDT ensemble.** IsolationForest drops the 1% most anomalous training rows, then XGBoost, LightGBM and CatBoost are averaged. My best submission of my own work.
- **Knowledge distillation.** A teacher network sees the 79 features plus the other 8 responders, which only exist in training. A student network sees just the features and learns from the teacher's soft labels.
- **Lag NN.** Symbol embedding, the features and yesterday's 9 responders, in a two-tower network.
- **Lag LightGBM.** The same lag features in LightGBM.

## Leaderboard results

From my submission history, public leaderboard during the training phase:

| Submission | Public score |
|---|---|
| GBDT ensemble (`PDS_JANE_STREET_KNOWLEDGE_DISTILLATION_INFERENCING` v12) | **0.0053** |
| GBDT ensemble (same notebook, v11) | 0.0052 |
| Early neural baseline (`TIME_SERIES` v6) | -0.0007 |

Despite its name, the inference notebook behind the best score loads the GBDT ensemble trained in `pds-js-anomalies`, not the distilled networks. My highest score overall (0.0081) came from a fork of other people's public notebooks, so it isn't in this repo. Reruns during the forecasting phase errored, so there's no final private score.

## How it works

### Data

The training data comes in 10 parquet partitions. Each row is one symbol at one `time_id` on one `date_id`, with a `weight`, the 79 features and 9 responders. At inference time the competition API sends one `time_id` at a time, and on the first batch of each day it also sends yesterday's responders as lags.

Because the full data doesn't fit comfortably in memory, training uses a random sample from each partition (500k rows by default), sorted back into time order. The last 10% of dates are held out for validation, so the models are always scored on days after the ones they trained on.

### GBDT ensemble

1. Fill missing features with the training mean (the same imputer is saved for inference).
2. Fit an IsolationForest with 1% contamination and drop the rows it flags.
3. Train XGBoost, LightGBM and CatBoost with the row weights as sample weights.
4. Average the three predictions.

### Knowledge distillation

The other 8 responders are strongly related to `responder_6`, but they aren't available when predicting. Distillation is a way to still use them:

1. Standardize the features and rotate them with PCA.
2. Train the teacher: symbol embedding + a dense tower on the features + a dense tower on the other responders.
3. Make soft labels: the average of the teacher's prediction and the true `responder_6`.
4. Train the student, a small dense network on the features alone, on those soft labels.

Only the student is saved and used for prediction.

### Lag models

The lag features are each symbol's last responder values from the previous day, the same thing the API provides at inference. They're computed on each full partition before sampling, so "yesterday's last value" really is the last one. Missing lags (the first day, new symbols) are 0.

## Setup

```bash
git clone https://github.com/Ramadhanpembe/jane-street-forecasting.git
cd jane-street-forecasting
uv sync

# macOS only: LightGBM needs OpenMP
brew install libomp
```

The competition data isn't in this repo; Kaggle's rules don't allow sharing it. Training on the real data is meant for Kaggle, where the data is already mounted and there's enough memory.

## Usage

The simplest way to train everything is the Kaggle notebook in `kaggle/train_evaluate.ipynb`. Push it with `kaggle kernels push -p kaggle` (change the `id` in `kaggle/kernel-metadata.json` to your username first), or run the commands yourself:

```bash
# GBDT ensemble on 500k rows from every partition
js-forecast train --model gbdt --rows 500000

# Knowledge distillation, 1 epoch like the notebook
js-forecast train --model distill --epochs 1

# Lag models on 1.5M rows from each of the last 4 partitions (all 25M rows runs out of memory on Kaggle)
js-forecast train --model lag-nn --rows 1500000 --partitions 6 7 8 9 --epochs 3
js-forecast train --model lag-lgbm --rows 1500000 --partitions 6 7 8 9
```

Each run saves the model and a `metrics.json` with the held-out score to `models/<model>/`. Point `--data-dir` (or `JS_DATA_DIR`) at the competition folder if it isn't at the Kaggle default.

To submit, wrap a trained model in `Predictor` and hand it to the competition's inference server:

```python
from js_forecast.inference import Predictor
from js_forecast.models import GBDTEnsemble
import kaggle_evaluation.jane_street_inference_server

predict = Predictor(GBDTEnsemble.load("models/gbdt"))
server = kaggle_evaluation.jane_street_inference_server.JSInferenceServer(predict)
```

## Results on held-out dates

From the Kaggle notebook (`kaggle/train_evaluate.ipynb`, CPU). Scores are the competition metric on dates the models never trained on.

| Model | Training rows | Held-out dates | Score |
|---|---|---|---|
| **GBDT ensemble** | 4.5M (500k per partition) | 1529 to 1698 | **0.0067** |
| &nbsp;&nbsp;CatBoost alone | | | 0.0070 |
| &nbsp;&nbsp;LightGBM alone | | | 0.0066 |
| &nbsp;&nbsp;XGBoost alone | | | -0.0041 |
| Lag LightGBM | 5.4M (partitions 6 to 9) | 1631 to 1698 | 0.0062 |
| Lag NN | 5.4M (partitions 6 to 9) | 1631 to 1698 | 0.0011 |
| Distilled student | 4.5M | 1529 to 1698 | 0.0005 |

What stands out:

- The GBDT ensemble held up on future dates (0.0067), a bit above its public leaderboard score of 0.0053.
- XGBoost with default settings scores below zero, worse than predicting 0 for everything. CatBoost on its own is slightly better than the three-model average, so dropping or tuning XGBoost is the obvious next step.
- The lag models are scored on a shorter, later window (their data starts at partition 6), so compare them with each other rather than with the first two rows.
- The networks train for 1 to 3 epochs, as in the notebooks. They're well behind the boosted trees at that budget.

## What changed from the notebooks

The original notebooks are in `notebooks/`, numbered in the order I wrote them. While porting them:

- **Time-based validation.** The GBDT notebook split train and validation rows at random, which mixes future days into training and makes validation look better than it should. Validation is now the last 10% of dates.
- **Same gap filling in training and inference.** Training filled missing features with column means, but inference filled them with 0. The fitted imputer is now saved and reused.
- **All 8 other responders reach the teacher.** The distillation notebook picked responder columns with `slice(-9, -1)`, which cut one off, so the teacher saw 7.
- **Gradient clipping in the distillation nets.** They still use SGD like the notebook, but with `clipnorm=1.0`. Without it the student's loss went to NaN within one epoch on 4.5M rows.
- **Stable symbol ids.** The networks numbered symbols in order of first appearance, so the same symbol could get a different embedding index on new data. They now use the raw `symbol_id`.
- **Lags from full partitions.** The lag notebook built lags on the loaded rows; with sampling, that would use whatever row happened to be sampled last. Lags are now built before sampling.
- **One processing path.** Each notebook had its own copy of the loader and processor classes. They're now shared in `data.py` and `models.py`.

## Project layout

```
src/js_forecast/
  config.py      column names, paths, sampling and validation settings
  data.py        partition loader, time split, lag features
  metrics.py     competition metric
  models.py      GBDT ensemble, distillation, lag NN, lag LightGBM
  train.py       sample, split, train, score, save
  inference.py   Predictor for the competition API
  cli.py         js-forecast command
kaggle/          notebook that trains and scores everything on Kaggle
notebooks/       the original Kaggle notebooks
tests/           tests on a tiny synthetic dataset
```

## Running the tests

```bash
uv run pytest
```

The tests build a few hundred rows of synthetic data with the competition's columns and train every model on it, so they don't need the real data.

## License

MIT, see [LICENSE](LICENSE). The competition data has its own terms on Kaggle.
