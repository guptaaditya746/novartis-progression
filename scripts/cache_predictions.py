"""Save held-out predictions of every single model on every split, so later analyses take seconds.

Usage: python scripts/cache_predictions.py {quick,pretrained}. Output stays in data/ (git-ignored): it is per patient.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from run_experiments import MODELS, PRETRAINED, ROOT, WORKERS, dataset

from novartis.features import feature_sets

CACHE = ROOT / "data/cache"
BLENDS = ("cox+xgb", "family_blend", "kaggle_blend", "family_blend+survivalpfn", "kaggle_blend+tabpfn")
GROUPS = {"quick": [m for m in MODELS if m not in PRETRAINED and m not in BLENDS],
          "pretrained": ["tabpfn_martingale", "survivalpfn"]}


def run(job):
    model, split = job
    X, time, event, splits = dataset()
    X = X[feature_sets(X.columns)["history+ecog"]]
    train, valid = splits[split]
    fitted = MODELS[model]().fit(X.iloc[train], time.to_numpy(float)[train], event.to_numpy()[train])
    return pd.DataFrame({"model": model, "split": split, "row": valid, "risk": np.asarray(fitted.predict(X.iloc[valid]), float)})


def load():
    """Wide table: one row per (split, patient), one column per model."""
    parts = [pd.read_csv(path) for path in sorted(CACHE.glob("*.csv"))]
    return pd.concat(parts).pivot(index=["split", "row"], columns="model", values="risk")


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s) for m in GROUPS[sys.argv[1]] for s in dataset()[3]]
    with ProcessPoolExecutor(WORKERS) as pool:
        pd.concat(pool.map(run, jobs)).to_csv(CACHE / f"{sys.argv[1]}.csv", index=False)
