"""Save what blending needs: for every split, each model's scores on the held-out patients (fold -1) and, from
5 inner folds, on its own training patients (folds 0-4).

Usage: python scripts/cache_inner.py {cpu,gpu}. "gpu" is TabPFN only. Output stays in data/ (git-ignored): it is per patient.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from run_experiments import MODELS, ROOT, WORKERS, dataset

from novartis.features import feature_sets
from novartis.validation import folds

FOLDER = ROOT / "data/cache/inner"
GROUPS = {"cpu": ["cox", "xgb", "martingale_trees", "xgb_aft", "pairwise"], "gpu": ["tabpfn_martingale"]}


def run(job):
    model, split = job
    X, time, event, splits = dataset()
    X, time, event = X[feature_sets(X.columns)["history+ecog"]], time.to_numpy(float), event.to_numpy()
    train, valid = splits[split]
    parts = [(-1, train, valid)]
    parts += [(k, train[a], train[b]) for k, (a, b) in enumerate(folds(time[train], event[train], n_repeats=1, seed=7))]
    out = []
    for fold, fit, score in parts:
        fitted = MODELS[model]().fit(X.iloc[fit], time[fit], event[fit])
        risk = np.asarray(fitted.predict(X.iloc[score]), float)
        out.append(pd.DataFrame({"model": model, "split": split, "fold": fold, "row": score, "risk": risk}))
    return pd.concat(out)


def load():
    """One row per (split, fold, patient), one column per model, as percentiles within each scored group."""
    parts = pd.concat(pd.read_csv(FOLDER / f"{group}.csv") for group in GROUPS)
    wide = parts.pivot(index=["split", "fold", "row"], columns="model", values="risk")[sum(GROUPS.values(), [])]
    return wide.groupby(level=["split", "fold"]).rank(pct=True)


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s) for m in GROUPS[sys.argv[1]] for s in dataset()[3]]
    with ProcessPoolExecutor(WORKERS) as pool:
        pd.concat(pool.map(run, jobs)).to_csv(FOLDER / f"{sys.argv[1]}.csv", index=False)
