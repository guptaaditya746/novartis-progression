"""Survival rankers with one interface: fit(X, time, event), predict(X) -> risk (higher = earlier)."""
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
from scipy.stats import rankdata


def cox_loss(beta, X, time, event, l2):
    """Negative log partial likelihood (Breslow ties) per event, plus an L2 penalty, and its gradient.

    X must be sorted by time, longest first, so a running sum covers the risk set
    (everyone still under observation).
    """
    eta = X @ beta
    shift = eta.max()
    w = np.exp(eta - shift)
    # Tied times share one risk set: use the running sum at the end of each tie block.
    end = np.searchsorted(-time, -time, side="right") - 1
    risk_sum = np.cumsum(w)[end]
    mean_x = np.cumsum(w[:, None] * X, axis=0)[end] / risk_sum[:, None]
    n = event.sum()
    loss = -(event * (eta - shift - np.log(risk_sum))).sum() / n + 0.5 * l2 * beta @ beta
    grad = -(event[:, None] * (X - mean_x)).sum(axis=0) / n + l2 * beta
    return loss, grad


class RidgeCox:
    """Median imputation, clipping, scaling and Cox weights, all learned from the training fold only."""

    def __init__(self, l2=0.3):
        self.l2 = l2

    def _prepare(self, X):
        Z = X[self.columns].fillna(self.median).clip(self.low, self.high, axis=1)
        return ((Z - self.mean) / self.std).to_numpy(float)

    def fit(self, X, time, event):
        self.columns = [c for c in X if X[c].nunique() > 1]
        X = X[self.columns]
        self.median, self.low, self.high = X.median(), X.quantile(0.01), X.quantile(0.99)
        Z = X.fillna(self.median).clip(self.low, self.high, axis=1)
        self.mean, self.std = Z.mean(), Z.std().replace(0, 1.0)
        order = np.argsort(-np.asarray(time, float), kind="stable")
        args = (self._prepare(X)[order], np.asarray(time, float)[order], np.asarray(event, float)[order], self.l2)
        result = minimize(cox_loss, np.zeros(len(self.columns)), args=args, jac=True, method="L-BFGS-B")
        if not result.success:
            raise RuntimeError(f"Cox fit failed: {result.message}")
        self.beta = result.x
        return self

    def predict(self, X):
        return self._prepare(X) @ self.beta


class XGBCox:
    """Shallow boosted trees on the same Cox loss. Trees handle missing values themselves."""

    def __init__(self, rounds=250, seed=0, **params):
        self.rounds = rounds
        self.params = {
            "objective": "survival:cox", "eta": 0.03, "max_depth": 2, "min_child_weight": 10, "subsample": 0.7,
            "colsample_bytree": 0.4, "lambda": 10.0, "seed": seed, "nthread": 2, **params,
        }

    def fit(self, X, time, event):
        # XGBoost marks censored patients with a negative time.
        label = np.where(np.asarray(event) == 1, time, -np.asarray(time, float))
        self.columns = list(X)
        self.model = xgb.train(self.params, xgb.DMatrix(X, label=label), self.rounds)
        return self

    def predict(self, X):
        return self.model.predict(xgb.DMatrix(X[self.columns]), output_margin=True)


class RankBlend:
    """Average the ranks, because the members' raw scores are on different scales."""

    def __init__(self, *members):
        self.members = members

    def fit(self, X, time, event):
        for member in self.members:
            member.fit(X, time, event)
        return self

    def predict(self, X):
        return np.mean([rankdata(m.predict(X)) / len(X) for m in self.members], axis=0)
