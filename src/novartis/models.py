"""Survival rankers with one interface: fit(X, time, event), predict(X) -> risk (higher = earlier)."""
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit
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
        result = self._optimise(self._prepare(X), np.asarray(time, float), np.asarray(event, float))
        if not result.success:
            raise RuntimeError(f"{type(self).__name__} fit failed: {result.message}")
        self.beta = result.x
        return self

    def _optimise(self, Z, time, event):
        order = np.argsort(-time, kind="stable")
        args = (Z[order], time[order], event[order], self.l2)
        return minimize(cox_loss, np.zeros(Z.shape[1]), args=args, jac=True, method="L-BFGS-B")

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


class XGBAFT:
    """Accelerated failure time: predict log time directly. Censored patients give a lower bound only."""

    def __init__(self, rounds=300, scale=1.0, seed=0, **params):
        self.rounds = rounds
        self.params = {
            "objective": "survival:aft", "aft_loss_distribution": "normal", "aft_loss_distribution_scale": scale,
            "eta": 0.03, "max_depth": 2, "min_child_weight": 10, "subsample": 0.7, "colsample_bytree": 0.4,
            "lambda": 10.0, "seed": seed, "nthread": 2, **params,
        }

    def fit(self, X, time, event):
        time = np.asarray(time, float)
        data = xgb.DMatrix(X)
        data.set_float_info("label_lower_bound", time)
        data.set_float_info("label_upper_bound", np.where(np.asarray(event) == 1, time, np.inf))
        self.columns = list(X)
        self.model = xgb.train({**self.params, "base_score": float(np.median(time))}, data, self.rounds)
        return self

    def predict(self, X):
        return -self.model.predict(xgb.DMatrix(X[self.columns]), output_margin=True)


class CatBoostCox:
    """Cox loss with CatBoost's symmetric trees, which act as extra regularisation."""

    def __init__(self, iterations=400, seed=0):
        self.params = {"loss_function": "Cox", "iterations": iterations, "depth": 4, "learning_rate": 0.03,
                       "l2_leaf_reg": 10, "random_seed": seed, "thread_count": 2, "verbose": False,
                       "allow_writing_files": False}

    def fit(self, X, time, event):
        from catboost import CatBoostRegressor

        label = np.where(np.asarray(event) == 1, time, -np.asarray(time, float))
        self.model = CatBoostRegressor(**self.params).fit(X, label)
        return self

    def predict(self, X):
        return self.model.predict(X)


class SurvivalForest:
    """Random survival forest: each split maximises the difference between survival curves (log-rank)."""

    def __init__(self, trees=300, seed=0):
        self.params = {"n_estimators": trees, "min_samples_leaf": 15, "max_features": 0.3, "low_memory": True,
                       "n_jobs": 2, "random_state": seed}

    def fit(self, X, time, event):
        from sksurv.ensemble import RandomSurvivalForest
        from sksurv.util import Surv

        self.median = X.median()
        y = Surv.from_arrays(np.asarray(event, bool), np.asarray(time, float))
        self.model = RandomSurvivalForest(**self.params).fit(X.fillna(self.median), y)
        return self

    def predict(self, X):
        return self.model.predict(X.fillna(self.median))


def martingale_residuals(time, event):
    """Observed events minus expected events by that time (Nelson-Aalen).

    Early progression gives about +1; long survival gives a large negative value.
    This turns censored data into an ordinary regression target.
    """
    time, event = np.asarray(time, float), np.asarray(event, float)
    unique, inverse = np.unique(time, return_inverse=True)
    at_risk = len(time) - np.searchsorted(np.sort(time), unique, side="left")
    hazard = np.cumsum(np.bincount(inverse, weights=event) / at_risk)
    return event - hazard[inverse]


class MartingaleTrees:
    """Plain regression trees on martingale residuals."""

    def __init__(self, trees=500, seed=0):
        self.params = {"n_estimators": trees, "min_samples_leaf": 15, "max_features": 0.3, "n_jobs": 2,
                       "random_state": seed}

    def fit(self, X, time, event):
        from sklearn.ensemble import ExtraTreesRegressor

        self.median = X.median()
        self.model = ExtraTreesRegressor(**self.params).fit(X.fillna(self.median), martingale_residuals(time, event))
        return self

    def predict(self, X):
        return self.model.predict(X.fillna(self.median))


def pairwise_loss(beta, X, first, second, l2):
    """Logistic loss on comparable pairs: a smooth stand-in for 1 - C-index."""
    score = X @ beta
    margin = score[first] - score[second]
    pull = -expit(-margin) / len(first)
    per_patient = np.bincount(first, pull, len(X)) - np.bincount(second, pull, len(X))
    return np.logaddexp(0, -margin).mean() + 0.5 * l2 * beta @ beta, X.T @ per_patient + l2 * beta


class PairwiseRidge(RidgeCox):
    """Same preparation and linear score as RidgeCox, but trained on the pairs the metric counts."""

    def _optimise(self, Z, time, event):
        earlier = (time[:, None] < time) | ((time[:, None] == time) & (event == 0))
        first, second = np.nonzero(earlier & (event[:, None] == 1))
        return minimize(pairwise_loss, np.zeros(Z.shape[1]), args=(Z, first, second, self.l2), jac=True, method="L-BFGS-B")
