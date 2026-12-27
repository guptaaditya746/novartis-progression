"""Survival rankers with one interface: fit(X, time, event), predict(X) -> risk (higher = earlier)."""
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata


def cox_loss(beta, X, time, event, l2, weight=1.0):
    """Negative log partial likelihood (Breslow ties) per event, plus an L2 penalty, and its gradient.

    X must be sorted by time, longest first, so a running sum covers the risk set
    (everyone still under observation). A patient with weight 2 counts like two identical patients.
    """
    eta = X @ beta
    shift = eta.max()
    w = weight * np.exp(eta - shift)
    event = weight * event
    # Tied times share one risk set: use the running sum at the end of each tie block.
    end = np.searchsorted(-time, -time, side="right") - 1
    risk_sum = np.cumsum(w)[end]
    mean_x = np.cumsum(w[:, None] * X, axis=0)[end] / risk_sum[:, None]
    n = event.sum()
    loss = -(event * (eta - shift - np.log(risk_sum))).sum() / n + 0.5 * l2 * beta @ beta
    grad = -(event[:, None] * (X - mean_x)).sum(axis=0) / n + l2 * beta
    return loss, grad


class Standardiser:
    """Median imputation, clipping and scaling, all learned from the training fold only."""

    def fit(self, X):
        self.columns = [c for c in X if X[c].nunique() > 1]
        X = X[self.columns]
        self.median, self.low, self.high = X.median(), X.quantile(0.01), X.quantile(0.99)
        Z = self._clean(X)
        self.mean, self.std = Z.mean(), Z.std().replace(0, 1.0)
        return self

    def _clean(self, X):
        return X[self.columns].fillna(self.median).clip(self.low, self.high, axis=1)

    def transform(self, X):
        return ((self._clean(X) - self.mean) / self.std).to_numpy(float)


class RidgeCox:
    """Linear risk score trained on the Cox loss."""

    def __init__(self, l2=0.3):
        self.l2 = l2

    def fit(self, X, time, event, weight=None):
        weight = np.ones(len(X)) if weight is None else np.asarray(weight, float)
        self.scaler = Standardiser().fit(X)
        result = self._optimise(self.scaler.transform(X), np.asarray(time, float), np.asarray(event, float), weight)
        if not result.success:
            raise RuntimeError(f"{type(self).__name__} fit failed: {result.message}")
        self.beta = result.x
        return self

    def _optimise(self, Z, time, event, weight):
        order = np.argsort(-time, kind="stable")
        args = (Z[order], time[order], event[order], self.l2, weight[order])
        return minimize(cox_loss, np.zeros(Z.shape[1]), args=args, jac=True, method="L-BFGS-B")

    def predict(self, X):
        return self.scaler.transform(X) @ self.beta


class XGBCox:
    """Shallow boosted trees on the same Cox loss. Trees handle missing values themselves."""

    def __init__(self, rounds=250, seed=0, **params):
        self.rounds = rounds
        self.params = {
            "objective": "survival:cox", "eta": 0.03, "max_depth": 2, "min_child_weight": 10, "subsample": 0.7,
            "colsample_bytree": 0.4, "lambda": 10.0, "seed": seed, "nthread": 2, **params,
        }

    def fit(self, X, time, event, weight=None):
        # XGBoost marks censored patients with a negative time.
        label = np.where(np.asarray(event) == 1, time, -np.asarray(time, float))
        self.columns = list(X)
        self.model = xgb.train(self.params, xgb.DMatrix(X, label=label, weight=weight), self.rounds)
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

    def _optimise(self, Z, time, event, weight):
        if (weight != 1).any():
            raise NotImplementedError("PairwiseRidge has no patient weights")
        earlier = (time[:, None] < time) | ((time[:, None] == time) & (event == 0))
        first, second = np.nonzero(earlier & (event[:, None] == 1))
        return minimize(pairwise_loss, np.zeros(Z.shape[1]), args=(Z, first, second, self.l2), jac=True, method="L-BFGS-B")


def kaplan_meier(time, happened, leaves_first=None):
    """Chance that something has not happened before t, S(t-), as a function.

    leaves_first marks patients who, on a tied day, are gone before the thing could happen to them.
    """
    time, happened = np.asarray(time, float), np.asarray(happened, float)
    unique, inverse = np.unique(time, return_inverse=True)
    at_risk = (len(time) - np.searchsorted(np.sort(time), unique, side="left")).astype(float)
    if leaves_first is not None:
        at_risk -= np.bincount(inverse, weights=np.asarray(leaves_first, float))
    curve = np.concatenate([[1.0], np.cumprod(1 - np.bincount(inverse, weights=happened) / np.maximum(at_risk, 1))])
    return lambda t: curve[np.searchsorted(unique, t, side="left")]


def censoring_survival(time, event):
    """Chance of not yet being lost to follow-up. On a tied day, progression counts as coming first."""
    event = np.asarray(event, int)
    return kaplan_meier(time, 1 - event, leaves_first=event)


def horizon_weights(time, event, horizon, floor=0.1):
    """Labels and IPCW weights for 'progressed by this day?'.

    Patients lost before the horizon have no answer, so they get weight 0. Those we
    could observe count extra, to stand in for similar patients who were lost.
    """
    time, event = np.asarray(time, float), np.asarray(event, int)
    label = ((time <= horizon) & (event == 1)).astype(int)
    known = (label == 1) | (time > horizon)
    still_seen = censoring_survival(time, event)(np.minimum(time, horizon))
    return label, known / np.maximum(still_seen, floor)


TREE_PARAMS = {"objective": "binary:logistic", "eta": 0.03, "max_depth": 2, "min_child_weight": 5, "subsample": 0.7,
               "colsample_bytree": 0.4, "lambda": 10.0, "nthread": 2}


class HorizonClassifiers:
    """One boosted classifier per horizon, with their ranks averaged."""

    def __init__(self, horizons=(250, 400, 700, 1100), rounds=200, seed=0):
        self.horizons, self.rounds, self.params = horizons, rounds, {**TREE_PARAMS, "seed": seed}

    def fit(self, X, time, event):
        self.members = []
        for horizon in self.horizons:
            label, weight = horizon_weights(time, event, horizon)
            self.members.append(xgb.train(self.params, xgb.DMatrix(X, label=label, weight=weight), self.rounds))
        return self

    def predict(self, X):
        return np.mean([rankdata(m.predict(xgb.DMatrix(X), output_margin=True)) / len(X) for m in self.members], axis=0)


class DiscreteHazard:
    """One row per patient per interval: 'still progression-free at the start, progressed during it?'"""

    def __init__(self, intervals=8, rounds=250, seed=0):
        self.intervals, self.rounds, self.params = intervals, rounds, {**TREE_PARAMS, "seed": seed}

    def fit(self, X, time, event):
        time, event = np.asarray(time, float), np.asarray(event, int)
        # Edges at quantiles of progression times, so each interval holds a similar number of events.
        self.edges = np.unique(np.quantile(time[event == 1], np.linspace(0, 1, self.intervals + 1)[1:-1]))
        last = np.searchsorted(self.edges, time, side="left")
        patient = np.repeat(np.arange(len(time)), last + 1)
        interval = np.concatenate([np.arange(k + 1) for k in last])
        label = event[patient] * (interval == last[patient])
        # A patient lost during an interval did not complete it, so that row says nothing.
        keep = (interval < last[patient]) | (event[patient] == 1)
        rows = X.iloc[patient[keep]].assign(interval=interval[keep])
        self.model = xgb.train(self.params, xgb.DMatrix(rows, label=label[keep]), self.rounds)
        return self

    def predict(self, X):
        hazard = [self.model.predict(xgb.DMatrix(X.assign(interval=k))) for k in range(len(self.edges) + 1)]
        return -np.log1p(-np.array(hazard)).sum(axis=0)


def cox_xgb_blend():
    return RankBlend(RidgeCox(), XGBCox())


def kaggle_blend(*extra):
    """One model per family with equal weights, using only libraries in Kaggle's offline image."""
    return RankBlend(RidgeCox(), XGBCox(), MartingaleTrees(), XGBAFT(), PairwiseRidge(l2=0.1), *extra)


def predict_by_study(model, X, study):
    """Predict each study on its own, so rank averaging never mixes the two populations."""
    study, risk = np.asarray(study), np.empty(len(X))
    for value in np.unique(study):
        rows = study == value
        risk[rows] = model.predict(X[rows])
    return risk
