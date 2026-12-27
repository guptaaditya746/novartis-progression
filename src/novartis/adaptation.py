"""Weight training patients by how much they look like the patients we must score. Uses features only, never outcomes."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .models import Standardiser


def chance_of_target(X_train, X_target, folds=5, seed=0):
    """For every patient, the predicted chance of belonging to the target group, by a model that did not see that patient.

    Returns (chances of training patients, AUC). AUC 0.5 = the groups look alike, 1.0 = they can be told apart perfectly.
    """
    X = pd.concat([X_train, X_target[X_train.columns]], ignore_index=True)
    is_target = np.repeat([0, 1], [len(X_train), len(X_target)])
    chance = np.zeros(len(X))
    for fit, score in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, is_target):
        scaler = Standardiser().fit(X.iloc[fit])
        model = LogisticRegression(C=0.1, max_iter=1000).fit(scaler.transform(X.iloc[fit]), is_target[fit])
        chance[score] = model.predict_proba(scaler.transform(X.iloc[score]))[:, 1]
    return chance[: len(X_train)], roc_auc_score(is_target, chance)


def similarity_weights(chance, power=1.0, cap=10.0):
    """Odds of looking like the target group, relative to the typical training patient. power=0.5 is a gentler version.

    The cap stops a few patients from dominating. The mean weight is 1, so penalties keep their meaning.
    """
    odds = chance / (1 - chance)
    weight = np.clip(odds / np.median(odds), 1 / cap, cap) ** power
    return weight / weight.mean()


def effective_size(weight):
    """How many equally weighted patients carry the same information."""
    return weight.sum() ** 2 / (weight**2).sum()
