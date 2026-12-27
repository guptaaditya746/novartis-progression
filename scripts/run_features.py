"""Which feature groups earn their place? Drop each current group, then add each new one.

Usage: python scripts/run_features.py
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from run_experiments import ROOT, WORKERS, dataset

from novartis.data import load_split
from novartis.evaluation import bootstrap_scores, compare
from novartis.features import BASE_GROUPS, candidate_features, feature_sets
from novartis.models import cox_xgb_blend


@lru_cache
def tables():
    X, time, event, splits = dataset()
    base = X[feature_sets(X.columns)["history+ecog"]]
    extra, groups = candidate_features(*load_split(ROOT / "data/raw", "train"))
    return base, extra, groups, time.to_numpy(float), event.to_numpy(), splits


def variants():
    base, _, groups, *_ = tables()
    assert sorted(sum(BASE_GROUPS.values(), [])) == sorted(base.columns)
    yield "current features", list(base.columns), []
    for name, columns in BASE_GROUPS.items():
        yield f"without {name}", [c for c in base if c not in columns], []
    for name, columns in groups.items():
        yield f"plus {name}", list(base.columns), columns


def run(job):
    (name, keep, add), split = job
    base, extra, _, time, event, splits = tables()
    X = pd.concat([base[keep], extra[add]], axis=1)
    train, valid = splits[split]
    risk = cox_xgb_blend().fit(X.iloc[train], time[train], event[train]).predict(X.iloc[valid])
    return pd.DataFrame({"variant": name, "split": split, "row": valid, "risk": np.asarray(risk, float)})


def main():
    *_, time, event, splits = tables()
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(run, [(v, s) for v in variants() for s in splits]))
    wide = pd.concat(parts).pivot(index=["split", "row"], columns="variant", values="risk")
    wide = wide[[v[0] for v in variants()]]
    is_shift = wide.index.get_level_values(0).str.startswith("test on")
    out = {}
    for test, rows in (("cv", ~is_shift), ("shift", is_shift)):
        table = compare(bootstrap_scores(wide[rows], time, event, draws=1000), "current features")
        out |= {f"{test}_{c}": table[c] for c in ("score", "gain", "low", "high", "all_low", "all_high")}
    result = pd.DataFrame(out)
    result.round(5).to_csv(ROOT / "reports/feature_groups.csv")
    print(result.round(4).to_string())


if __name__ == "__main__":
    main()
