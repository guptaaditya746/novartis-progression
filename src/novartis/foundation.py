"""Pretrained tabular models. They are not trained here: the training fold is their context.

Weights are read from resources/models (git-ignored). Nothing is sent anywhere.
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .models import Standardiser, kaggle_blend, martingale_residuals

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")

WEIGHTS = Path(os.environ.get("NOVARTIS_WEIGHTS", Path(__file__).resolve().parents[2] / "resources/models"))


def best_device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class TabPFNMartingale:
    """TabPFN v2 cannot read censored data, so it regresses martingale residuals instead."""

    fit_mode = "fit_preprocessors"  # "fit_with_cache" is a little faster when scoring very many rows

    def __init__(self, estimators=4, seed=0):
        self.estimators, self.seed = estimators, seed

    def fit(self, X, time, event):
        from tabpfn import TabPFNRegressor

        self.model = TabPFNRegressor(model_path=str(WEIGHTS / "tabpfn_v2/tabpfn-v2-regressor.ckpt"), device=best_device(),
                                     n_estimators=self.estimators, random_state=self.seed, fit_mode=self.fit_mode)
        self.model.fit(X.to_numpy(float), martingale_residuals(time, event))
        return self

    def predict(self, X):
        return self.model.predict(X.to_numpy(float))


def tabpfn_blend():
    return kaggle_blend(TabPFNMartingale())


class SurvivalPFN:
    """Reads (features, time, event) directly and returns a survival distribution per patient."""

    def fit(self, X, time, event):
        source = str(WEIGHTS / "survivalpfn/survivalpfn-inference")
        if source not in sys.path:
            sys.path.append(source)
        from survivalpfn import SurvivalEstimator

        self.scaler = Standardiser().fit(X)
        self.model = SurvivalEstimator(device=best_device(), model_path=str(WEIGHTS / "survivalpfn/survivalpfn_v0.1.pt"))
        # Every patient is progression-free at day 99, so time starts there.
        self.model.fit(self.scaler.transform(X), np.asarray(event, float), np.asarray(time, float) - 99)
        return self

    def predict(self, X):
        times = self.model.predict_event_distribution(self.scaler.transform(X))
        return -(rankdata(times.median().cpu().numpy()) + rankdata(times.rmst().cpu().numpy())) / (2 * len(X))
