"""The three model families from the notebooks, behind one small interface:

    model.fit(train_df, valid_df)
    model.predict(df) -> np.ndarray of responder_6 predictions
    model.save(path) / Model.load(path)

GBDTEnsemble and DistilledNet only need the 79 features at inference time.
LagNet and LagLGBM also need yesterday's responders (see data.add_lags).
"""
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import CONFIG


class GBDTEnsemble:
    """IsolationForest drops the most anomalous 1% of training rows, then XGBoost,
    LightGBM and CatBoost are averaged. This is the model behind my best own submissions."""

    name = "gbdt"
    uses_lags = False

    def __init__(self, n_estimators=None):
        from catboost import CatBoostRegressor
        from lightgbm import LGBMRegressor
        from xgboost import XGBRegressor

        # n_estimators=None keeps each library's default, like the notebook
        n = {} if n_estimators is None else {"n_estimators": n_estimators}
        self.imputer = SimpleImputer(strategy="mean")
        self.iso = IsolationForest(contamination=CONFIG.contamination, random_state=CONFIG.seed)
        self.models = {
            "xgb": XGBRegressor(objective="reg:squarederror", random_state=CONFIG.seed, verbosity=0, **n),
            "lgbm": LGBMRegressor(objective="regression", random_state=CONFIG.seed, verbose=-1, **n),
            "cat": CatBoostRegressor(objective="RMSE", random_seed=CONFIG.seed, silent=True, allow_writing_files=False,
                                     **({"iterations": n_estimators} if n_estimators else {})),
        }

    def fit(self, train, valid):
        # the same imputer is used at inference, the notebook trained on means but predicted on zeros
        X_train = self.imputer.fit_transform(train[CONFIG.feature_cols])
        X_valid = self.imputer.transform(valid[CONFIG.feature_cols])
        y_train, w_train = train[CONFIG.target_col].values, train[CONFIG.weight_col].values
        y_valid = valid[CONFIG.target_col].values

        outliers = self.iso.fit_predict(X_train)
        X_train, y_train, w_train = X_train[outliers == 1], y_train[outliers == 1], w_train[outliers == 1]
        print(f"IsolationForest dropped {(outliers == -1).sum():,} anomalous rows")

        for name, model in self.models.items():
            print(f"Training {name}...")
            if name == "cat":
                model.fit(X_train, y_train, sample_weight=w_train, eval_set=[(X_valid, y_valid)], use_best_model=True)
            else:
                model.fit(X_train, y_train, sample_weight=w_train, eval_set=[(X_valid, y_valid)])
        return self

    def predict_each(self, data):
        X = self.imputer.transform(data[CONFIG.feature_cols])
        return {name: model.predict(X) for name, model in self.models.items()}

    def predict(self, data):
        return np.mean(list(self.predict_each(data).values()), axis=0)

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        joblib.dump(self, Path(path) / "gbdt.joblib")

    @staticmethod
    def load(path):
        return joblib.load(Path(path) / "gbdt.joblib")


class FeatureScaler:
    """Mean imputation, StandardScaler and a full PCA rotation of the 79 features"""

    def __init__(self):
        self.imputer = SimpleImputer(strategy="mean")
        self.scaler = StandardScaler()
        self.pca = PCA()

    def fit_transform(self, data):
        X = self.imputer.fit_transform(data[CONFIG.feature_cols])
        return self.pca.fit_transform(self.scaler.fit_transform(X)).astype("float32")

    def transform(self, data):
        X = self.imputer.transform(data[CONFIG.feature_cols])
        return self.pca.transform(self.scaler.transform(X)).astype("float32")


def clipped_sgd():
    """SGD like the notebook, with gradient clipping. Plain SGD on these weighted targets
    can blow up to NaN within one epoch on the full data."""
    import keras

    return keras.optimizers.SGD(learning_rate=0.01, clipnorm=1.0)


def symbol_ids(data):
    # raw ids, clipped into the embedding table. The notebooks re-numbered symbols in order of
    # appearance, which gives the same symbol a different index on different data.
    return np.clip(data["symbol_id"].values, 0, CONFIG.max_symbols - 1).astype("int32")


def symbol_embedding():
    import keras

    symbol_input = keras.Input(shape=(1,), name="symbol_id_input", dtype="int32")
    embedded = keras.layers.Embedding(CONFIG.max_symbols, CONFIG.symbol_embedding_dim)(symbol_input)
    return symbol_input, keras.layers.Flatten()(embedded)


def two_tower_net(n_side_inputs, side_name, optimizer):
    """Symbol embedding + a dense tower for the features + a dense tower for the responders"""
    import keras

    symbol_input, symbol_vector = symbol_embedding()
    feature_inputs = keras.Input(shape=(len(CONFIG.feature_cols),), name="features_input")
    side_inputs = keras.Input(shape=(n_side_inputs,), name=side_name)

    Z1 = keras.layers.Dense(64, activation="relu")(feature_inputs)
    Z1 = keras.layers.Dense(128, activation="relu")(Z1)

    Z2 = keras.layers.Dense(64, activation="relu")(side_inputs)
    Z2 = keras.layers.Dense(128, activation="relu")(Z2)

    Z = keras.layers.Concatenate()([symbol_vector, Z1, Z2])
    outputs = keras.layers.Dense(1)(Z)

    model = keras.Model(inputs=[symbol_input, feature_inputs, side_inputs], outputs=outputs)
    model.compile(loss="mse", optimizer=optimizer)
    return model


class DistilledNet:
    """Knowledge distillation with privileged information.

    The teacher sees the features plus the 8 other responders of the same row, which are
    only known in training. The student only sees the features and learns from soft labels:
    the average of the teacher's prediction and the true responder_6.
    """

    name = "distill"
    uses_lags = False

    def __init__(self, epochs=1, batch_size=1024):
        self.epochs = epochs
        self.batch_size = batch_size
        self.features = FeatureScaler()
        self.teacher = None
        self.student = None

    def fit(self, train, valid):
        import keras

        keras.utils.set_random_seed(CONFIG.seed)
        X = self.features.fit_transform(train)
        X_valid = self.features.transform(valid)
        y, w = train[CONFIG.target_col].values, train[CONFIG.weight_col].values
        responders = train[CONFIG.other_responder_cols].fillna(0.0).values.astype("float32")
        teacher_inputs = {"symbol_id_input": symbol_ids(train), "features_input": X, "responders_input": responders}

        print("Training the teacher...")
        self.teacher = two_tower_net(len(CONFIG.other_responder_cols), "responders_input", optimizer=clipped_sgd())
        self.teacher.fit(teacher_inputs, y, sample_weight=w, epochs=self.epochs, batch_size=self.batch_size)

        soft_labels = (self.teacher.predict(teacher_inputs, batch_size=8192, verbose=0)[:, 0] + y) / 2

        print("Training the student on soft labels...")
        inputs = keras.Input(shape=(len(CONFIG.feature_cols),), name="features_input")
        Z = keras.layers.Dense(64)(inputs)
        Z = keras.layers.Dense(128)(Z)
        Z = keras.layers.Dropout(0.1)(Z)
        outputs = keras.layers.Dense(1)(Z)
        self.student = keras.Model(inputs=inputs, outputs=outputs)
        self.student.compile(loss="mse", optimizer=clipped_sgd())
        self.student.fit(X, soft_labels, sample_weight=w, epochs=self.epochs, batch_size=self.batch_size,
                         validation_data=(X_valid, valid[CONFIG.target_col].values))
        return self

    def predict(self, data):
        return self.student.predict(self.features.transform(data), batch_size=8192, verbose=0)[:, 0]

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.student.save(path / "student.keras")
        joblib.dump({"features": self.features, "epochs": self.epochs, "batch_size": self.batch_size},
                    path / "distill.joblib")

    @staticmethod
    def load(path):
        import keras

        state = joblib.load(Path(path) / "distill.joblib")
        model = DistilledNet(state["epochs"], state["batch_size"])
        model.features = state["features"]
        model.student = keras.models.load_model(Path(path) / "student.keras")
        return model


class LagNet:
    """Symbol embedding + features + yesterday's 9 responders, trained on weighted MSE"""

    name = "lag-nn"
    uses_lags = True

    def __init__(self, epochs=3, batch_size=1024):
        self.epochs = epochs
        self.batch_size = batch_size
        self.features = FeatureScaler()
        self.model = None

    def inputs(self, data, X):
        return {"symbol_id_input": symbol_ids(data), "features_input": X,
                "lags_input": data[CONFIG.lag_cols].values.astype("float32")}

    def fit(self, train, valid):
        import keras

        keras.utils.set_random_seed(CONFIG.seed)
        X = self.features.fit_transform(train)
        X_valid = self.features.transform(valid)

        self.model = two_tower_net(len(CONFIG.lag_cols), "lags_input", optimizer="adam")
        self.model.fit(self.inputs(train, X), train[CONFIG.target_col].values,
                       sample_weight=train[CONFIG.weight_col].values,
                       validation_data=(self.inputs(valid, X_valid), valid[CONFIG.target_col].values),
                       epochs=self.epochs, batch_size=self.batch_size)
        return self

    def predict(self, data):
        return self.model.predict(self.inputs(data, self.features.transform(data)), batch_size=8192, verbose=0)[:, 0]

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(path / "lag_nn.keras")
        joblib.dump({"features": self.features, "epochs": self.epochs, "batch_size": self.batch_size},
                    path / "lag_nn.joblib")

    @staticmethod
    def load(path):
        import keras

        state = joblib.load(Path(path) / "lag_nn.joblib")
        model = LagNet(state["epochs"], state["batch_size"])
        model.features = state["features"]
        model.model = keras.models.load_model(Path(path) / "lag_nn.keras")
        return model


class LagLGBM:
    """LightGBM on symbol_id, time_id, the scaled features and yesterday's responders"""

    name = "lag-lgbm"
    uses_lags = True

    def __init__(self, n_estimators=100):
        from lightgbm import LGBMRegressor

        self.features = FeatureScaler()
        self.model = LGBMRegressor(n_estimators=n_estimators, random_state=CONFIG.seed, verbose=-1)

    def matrix(self, data, X):
        return np.hstack([data[["symbol_id", "time_id"]].values, X, data[CONFIG.lag_cols].values])

    def fit(self, train, valid):
        X = self.matrix(train, self.features.fit_transform(train))
        X_valid = self.matrix(valid, self.features.transform(valid))
        self.model.fit(X, train[CONFIG.target_col].values, sample_weight=train[CONFIG.weight_col].values,
                       eval_set=[(X_valid, valid[CONFIG.target_col].values)])
        return self

    def predict(self, data):
        return self.model.predict(self.matrix(data, self.features.transform(data)))

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        joblib.dump(self, Path(path) / "lag_lgbm.joblib")

    @staticmethod
    def load(path):
        return joblib.load(Path(path) / "lag_lgbm.joblib")


MODELS = {cls.name: cls for cls in (GBDTEnsemble, DistilledNet, LagNet, LagLGBM)}
