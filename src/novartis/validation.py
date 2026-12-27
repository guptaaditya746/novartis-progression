"""Repeated stratified cross-validation, so every model is scored on identical folds."""
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from .metric import cindex


def folds(time, event, n_splits=5, n_repeats=3, seed=42):
    # Balance both the event rate and follow-up length across folds.
    quartile = pd.qcut(pd.Series(np.asarray(time)), 4, labels=False).to_numpy()
    strata = np.asarray(event) * 10 + quartile
    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return list(splitter.split(np.zeros(len(strata)), strata))


def fold_scores(make_model, X, time, event, splits):
    time, event = np.asarray(time, float), np.asarray(event, int)
    scores = []
    for train, valid in splits:
        model = make_model().fit(X.iloc[train], time[train], event[train])
        scores.append(cindex(time[valid], event[valid], model.predict(X.iloc[valid])))
    return np.array(scores)
