"""Six ways to ask "which features matter?". Each returns one non-negative number per feature.

They answer different questions, so they should not be expected to agree fully:
  coefficients   how strongly the Cox model weighs a feature
  permutation    how much ranking quality is lost when a feature is scrambled
  shap / lime    how far a feature moves individual predictions
  gradients      the same idea for a neural network
  ebm            the size of the curve an interpretable model learned
"""
from math import factorial

import numpy as np
import pandas as pd
import xgboost as xgb

from .metric import cindex
from .models import martingale_residuals


def cox_importance(model):
    return pd.Series(np.abs(model.beta), model.scaler.columns)


def permutation_importance(model, X, time, event, repeats=5, seed=0):
    """Average drop in C-index on held-out patients. Can be negative when a feature is noise."""
    rng = np.random.default_rng(seed)
    base = cindex(time, event, model.predict(X))
    drops = {}
    for column in X:
        scores = [cindex(time, event, model.predict(X.assign(**{column: rng.permutation(X[column].to_numpy())})))
                  for _ in range(repeats)]
        drops[column] = base - np.mean(scores)
    return pd.Series(drops)


def shap_values(model, X):
    """Exact TreeSHAP for a boosted model. Rows sum to the prediction minus the average prediction."""
    import shap

    explanation = shap.TreeExplainer(model.model)(xgb.DMatrix(X[model.columns]))
    return pd.DataFrame(explanation.values, X.index, model.columns), np.asarray(explanation.base_values)


def lime_importance(model, X_train, X, patients=40, seed=0):
    """Fit a small linear model around each of a few patients and average the absolute weights."""
    from lime.lime_tabular import LimeTabularExplainer

    median = X_train.median()  # LIME cannot perturb missing values
    explainer = LimeTabularExplainer(X_train.fillna(median).to_numpy(float), feature_names=list(X_train), mode="regression",
                                     discretize_continuous=False, random_state=seed)
    rows = X.fillna(median).sample(min(patients, len(X)), random_state=seed).to_numpy(float)
    total = np.zeros(X.shape[1])
    for row in rows:
        result = explainer.explain_instance(
            row, lambda values: model.predict(pd.DataFrame(values, columns=X.columns)), num_features=X.shape[1], num_samples=1000)
        for feature, weight in next(iter(result.as_map().values())):
            total[feature] += abs(weight)
    return pd.Series(total / len(rows), X.columns)


def gradient_importance(model, X):
    """Integrated gradients for DeepSurv, measured against an average patient (all zeros after scaling)."""
    import torch
    from captum.attr import IntegratedGradients

    Z = torch.tensor(model.scaler.transform(X), dtype=torch.float32)
    parts = [IntegratedGradients(net).attribute(Z, target=0).detach().abs().mean(0) for net in model.networks]
    return pd.Series(torch.stack(parts).mean(0).numpy(), model.scaler.columns)


class ExplainableBoosting:
    """EBM: one learned curve per feature, added up. The model is its own explanation."""

    def fit(self, X, time, event):
        from interpret.glassbox import ExplainableBoostingRegressor

        self.model = ExplainableBoostingRegressor(interactions=0, outer_bags=4, max_rounds=500, n_jobs=1, random_state=0)
        self.model.fit(X, martingale_residuals(time, event))
        return self

    def predict(self, X):
        return self.model.predict(X)

    def importance(self):
        return pd.Series(self.model.term_importances(), self.model.term_names_)


def exact_shapley(values):
    """Exact Shapley values from the result of every combination of features (or groups of features).

    values[m] is the result when only the players in m are known: player j is known if bit j of m is set.
    Each player's share is its average effect over all orders in which the players could be revealed.
    """
    values = np.asarray(values, float)
    players = int(np.log2(len(values)))
    masks = np.arange(len(values))
    size = np.array([bin(m).count("1") for m in masks])
    out = []
    for j in range(players):
        without = masks[(masks >> j) & 1 == 0]
        share = np.array([factorial(k) * factorial(players - k - 1) for k in size[without]]) / factorial(players)
        out.append(np.tensordot(share, values[without | (1 << j)] - values[without], axes=1))
    return np.array(out)
