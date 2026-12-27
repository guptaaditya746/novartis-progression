"""Compare six explanation methods on held-out patients. Usage: python scripts/run_explain.py"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from run_experiments import WORKERS, dataset

from novartis import explain, models, neural
from novartis.features import feature_sets
from novartis.metric import cindex

REPORTS = Path(__file__).resolve().parents[1] / "reports"
METHODS = ["Cox coefficients", "Permutation (blend)", "Permutation (XGBoost)", "SHAP (XGBoost)", "LIME (XGBoost)",
           "Gradients (DeepSurv)", "EBM curves"]
TOP_K = [3, 5, 10, 20]


def fold_data(fold):
    X, time, event, splits = dataset()
    X = X[feature_sets(X.columns)["history+ecog"]]
    train, valid = splits[f"fold {fold:02d}"]
    time, event = time.to_numpy(float), event.to_numpy()
    return (X.iloc[train], time[train], event[train]), (X.iloc[valid], time[valid], event[valid])


def importance(job):
    method, fold = job
    train, valid = fold_data(fold)
    if method == "Cox coefficients":
        values = explain.cox_importance(models.RidgeCox().fit(*train))
    elif method == "Permutation (blend)":
        values = explain.permutation_importance(models.kaggle_blend().fit(*train), *valid, repeats=3)
    elif method == "Permutation (XGBoost)":
        values = explain.permutation_importance(models.XGBCox().fit(*train), *valid)
    elif method == "SHAP (XGBoost)":
        values = explain.shap_values(models.XGBCox().fit(*train), valid[0])[0].abs().mean()
    elif method == "LIME (XGBoost)":
        values = explain.lime_importance(models.XGBCox().fit(*train), train[0], valid[0])
    elif method == "Gradients (DeepSurv)":
        values = explain.gradient_importance(neural.DeepSurv().fit(*train), valid[0])
    else:
        values = explain.ExplainableBoosting().fit(*train).importance()
    # Scrambling a useless feature can look slightly helpful by luck, so negatives count as zero.
    values = values.reindex(train[0].columns).fillna(0).clip(lower=0)
    return values / values.sum()


def top_k_score(job):
    """Pick features with SHAP on the training fold only, then score a fresh model that sees nothing else."""
    kind, k, fold = job
    train, valid = fold_data(fold)
    if kind == "SHAP":
        ranked = explain.shap_values(models.XGBCox().fit(*train), train[0])[0].abs().mean().sort_values(ascending=False)
        columns = list(ranked.index[:k])
    elif kind == "random":
        columns = list(np.random.default_rng(100 * k + fold).choice(train[0].columns, k, replace=False))
    else:
        columns = list(train[0].columns)
    model = models.cox_xgb_blend().fit(train[0][columns], *train[1:])
    return cindex(valid[1], valid[2], model.predict(valid[0][columns]))


def main():
    jobs = [(method, fold) for method in METHODS for fold in range(5)]
    subset_jobs = [(kind, k, fold) for kind in ("SHAP", "random") for k in TOP_K for fold in range(15)]
    subset_jobs += [("all", 0, fold) for fold in range(15)]
    with ProcessPoolExecutor(WORKERS) as pool:
        shares = list(pool.map(importance, jobs))
        scores = list(pool.map(top_k_score, subset_jobs))

    by_fold = pd.DataFrame(shares, index=pd.MultiIndex.from_tuples(jobs))
    table = by_fold.groupby(level=0).mean().T[METHODS]
    table = table.loc[table.mean(axis=1).sort_values(ascending=False).index]
    stability = {m: by_fold.loc[m].T.corr("spearman").to_numpy()[np.triu_indices(5, 1)].mean() for m in METHODS}
    agreement = table.corr("spearman")
    agreement["same method, other folds"] = pd.Series(stability)
    subsets = pd.DataFrame(subset_jobs, columns=["features", "k", "fold"]).assign(cv=scores)
    subsets = subsets.pivot_table(index="k", columns="features", values="cv")

    table.round(4).to_csv(REPORTS / "explain_importance.csv")
    agreement.round(3).to_csv(REPORTS / "explain_agreement.csv")
    subsets.round(4).to_csv(REPORTS / "explain_top_k.csv")
    print((100 * table.head(14)).round(1).to_string(), agreement.round(2).to_string(), subsets.round(4).to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
