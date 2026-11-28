import numpy as np


def sample_weighted_zero_mean_r_squared_score(y_true, y_preds, weights):
    """The competition metric.

    R^2 = 1 - sum(w * (y - y_hat)^2) / sum(w * y^2)

    Zero-mean means the baseline is predicting 0 for everything, which scores exactly 0.
    """
    y_true, y_preds, weights = np.asarray(y_true), np.asarray(y_preds), np.asarray(weights)
    np.testing.assert_equal(y_true.shape, y_preds.shape)
    np.testing.assert_equal(y_true.shape, weights.shape)

    numerator = np.sum(weights * (y_true - y_preds) ** 2)
    denominator = np.sum(weights * y_true ** 2)
    return 1 - (numerator / denominator)


js_score = sample_weighted_zero_mean_r_squared_score
