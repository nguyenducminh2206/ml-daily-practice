import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted


class RidgeRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # only store: clone() re-creates from get_params()

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        x_mean, y_mean = X.mean(0), y.mean()
        Xc = X - x_mean
        self.coef_ = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(X.shape[1]), Xc.T @ (y - y_mean))
        self.intercept_ = y_mean - x_mean @ self.coef_
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self)  # looks for attributes ending in "_"
        return np.asarray(X, float) @ self.coef_ + self.intercept_
