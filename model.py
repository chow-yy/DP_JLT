"""model.py -- linear / ridge / logistic regression.

Non-private linear and ridge regression use scikit-learn.
DP linear/ridge and logistic regression retain the custom (DP-)GD implementation.

One class, one fit().
  model_type : "linear" | "ridge" | "logistic"
  dp         : False | True
"""

import math

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge

MODEL_TYPES = ("linear", "ridge", "logistic")


def calibrate_sigma(epsilon, delta, T):
    """
    Smallest noise multiplier sigma such that T compositions of the Gaussian
    mechanism (L2 sensitivity = clip_norm, noise std = sigma * clip_norm)
    satisfy (epsilon, delta)-DP via zCDP accounting.
    """
    L = math.log(1.0 / delta)
    rho = (math.sqrt(L + epsilon) - math.sqrt(L)) ** 2
    return math.sqrt(T / (2.0 * rho))


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class Model:
    """
    Objectives:
      linear   : ||Xw - Y||_F^2
      ridge    : ||Xw - Y||_F^2 + lam ||W||_F^2
      logistic : sum log(1+e^z) - t z + lam/2 ||w||^2

    The intercept is unpenalized.

    Backend selection:
      - dp=False, linear : sklearn.linear_model.LinearRegression
      - dp=False, ridge  : sklearn.linear_model.Ridge(alpha=lam)
      - logistic         : custom gradient descent
      - dp=True          : custom clipped/noisy gradient descent

    For DP models, per-example gradients are clipped and Gaussian noise is
    added to the summed gradient. The regularizer gradient is data-independent
    and is added without noise.
    """

    def __init__(self, model_type="ridge", lam=1.0, fit_intercept=True,
                 dp=False, epsilon=1.0, delta=1e-5, clip_norm=1.0,
                 lr=None, n_iters=100, seed=None):
        if model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {MODEL_TYPES}")

        self.model_type = model_type
        self.lam = 0.0 if model_type == "linear" else float(lam)
        self.fit_intercept = fit_intercept
        self.dp = dp
        self.epsilon, self.delta = epsilon, delta
        self.clip_norm = clip_norm
        self.lr, self.n_iters, self.seed = lr, n_iters, seed

        self.coef_ = None
        self.intercept_ = 0.0
        self.classes_ = None
        self.sigma_ = None
        self.lr_ = None
        self.backend_ = None
        self.estimator_ = None

    @property
    def is_logistic(self):
        return self.model_type == "logistic"

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        n = X.shape[0]
        if y.shape[0] != n:
            raise ValueError("X and y must contain the same number of samples.")

        self.classes_ = None
        self.sigma_ = None
        self.lr_ = None
        self.estimator_ = None

        # Normalize targets and validate their shapes.
        if self.is_logistic:
            y = y.reshape(-1)
            self.classes_ = np.unique(y)
            if len(self.classes_) != 2:
                raise ValueError("Logistic regression needs exactly two classes.")
            y = (y == self.classes_[1]).astype(float)
        else:
            if y.ndim == 2 and y.shape[1] == 1:
                y = y[:, 0]
            if y.ndim not in (1, 2) or y.shape[0] != n:
                raise ValueError("y must have shape (n,) or (n, k).")

        # Use scikit-learn for non-private linear and ridge regression.
        # sklearn's Ridge objective is ||Xw-y||^2 + alpha*||w||^2,
        # matching the objective optimized by the original implementation.
        if not self.dp and self.model_type in ("linear", "ridge"):
            if self.model_type == "linear":
                estimator = LinearRegression(
                    fit_intercept=self.fit_intercept
                )
                self.backend_ = "sklearn.LinearRegression"
            else:
                estimator = Ridge(
                    alpha=self.lam,
                    fit_intercept=self.fit_intercept
                )
                self.backend_ = "sklearn.Ridge"

            estimator.fit(X, y)
            self.estimator_ = estimator

            coef = np.asarray(estimator.coef_, dtype=float)
            # sklearn stores multi-output coefficients as (n_targets, n_features);
            # this Model class uses (n_features, n_targets).
            if coef.ndim == 2:
                coef = coef.T
            self.coef_ = coef

            intercept = np.asarray(estimator.intercept_, dtype=float)
            self.intercept_ = (
                float(intercept) if intercept.ndim == 0 else intercept
            )
            return self

        # The remaining cases use the original custom GD implementation:
        # DP linear/ridge, and logistic regression (DP or non-DP).
        self.backend_ = "custom.DP-GD" if self.dp else "custom.GD"

        Xa = np.hstack([X, np.ones((n, 1))]) if self.fit_intercept else X
        reg = np.full(
            Xa.shape[1],
            (1.0 if self.is_logistic else 2.0) * self.lam
        )
        if self.fit_intercept:
            reg[-1] = 0.0
        reg = reg.reshape((-1,) + (1,) * (y.ndim - 1))

        lr = self.lr
        if lr is None:
            if self.dp:
                lr = 0.1
            else:
                smax = np.linalg.norm(Xa, 2)
                curv = (
                    (0.25 if self.is_logistic else 2.0) * smax ** 2 / n
                    + reg.max() / n
                )
                lr = 1.0 / curv
        self.lr_ = lr

        T = self.n_iters
        if self.dp:
            self.sigma_ = calibrate_sigma(self.epsilon, self.delta, T)
            rng = np.random.default_rng(self.seed)
            x_norm = np.linalg.norm(Xa, axis=1)

        w = np.zeros((Xa.shape[1],) + y.shape[1:])
        for _ in range(T):
            z = Xa @ w

            if self.is_logistic:
                coef = _sigmoid(z) - y
            else:
                coef = 2.0 * (z - y)

            if self.dp:
                g_norm = x_norm * np.linalg.norm(
                    coef.reshape(n, -1), axis=1
                )
                scale = np.minimum(
                    1.0,
                    self.clip_norm / np.maximum(g_norm, 1e-12)
                )
                coef_clipped = coef * scale.reshape(
                    (-1,) + (1,) * (coef.ndim - 1)
                )
                gsum = Xa.T @ coef_clipped + rng.normal(
                    0.0,
                    self.sigma_ * self.clip_norm,
                    size=w.shape
                )
            else:
                gsum = Xa.T @ coef

            w = w - lr * (gsum + reg * w) / n

        if self.fit_intercept:
            self.coef_ = w[:-1]
            self.intercept_ = float(w[-1]) if w.ndim == 1 else w[-1]
        else:
            self.coef_, self.intercept_ = w, 0.0

        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        if not self.is_logistic:
            raise AttributeError("predict_proba is only for logistic models.")
        p1 = _sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        """Continuous output for linear/ridge; labels for logistic."""
        z = self.decision_function(X)
        if self.is_logistic:
            return np.where(z > 0, self.classes_[1], self.classes_[0])
        return z
