"""An honest estimate of "add the best new feature group": the choice is made inside each training fold.

The patients that score a choice never took part in making it. It still says nothing certain about trial patients.
Usage: python scripts/nested_features.py
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from run_experiments import ROOT, WORKERS
from run_features import tables

from novartis.evaluation import bootstrap_scores, compare
from novartis.metric import cindex
from novartis.models import cox_xgb_blend
from novartis.validation import folds


def score(X, train, valid):
    _, _, _, time, event, _ = tables()
    return np.asarray(cox_xgb_blend().fit(X.iloc[train], time[train], event[train]).predict(X.iloc[valid]), float)


def splits():
    *_, time, event, original = tables()
    fresh = {f"fold {i:02d}": s for i, s in enumerate(folds(time, event, n_repeats=2, seed=2027))}
    return {**fresh, **{k: v for k, v in original.items() if k.startswith("test on")}}


def run(split):
    base, extra, groups, time, event, _ = tables()
    train, valid = splits()[split]
    options = {"none": base, **{name: pd.concat([base, extra[columns]], axis=1) for name, columns in groups.items()}}
    inner = list(folds(time[train], event[train], n_repeats=1, seed=7))
    means = {}
    for name, X in options.items():
        means[name] = np.mean([cindex(time[train[b]], event[train[b]], score(X, train[a], train[b])) for a, b in inner])
    chosen = max(means, key=means.get)
    table = pd.DataFrame({"split": split, "row": valid, "current features": score(base, train, valid),
                          "nested choice": score(options[chosen], train, valid),
                          "always timing": score(options["timing"], train, valid)})
    return chosen, table


def main():
    *_, time, event, _ = tables()
    with ProcessPoolExecutor(WORKERS) as pool:
        chosen, parts = zip(*pool.map(run, splits()), strict=True)
    wide = pd.concat(parts).set_index(["split", "row"])
    is_shift = wide.index.get_level_values(0).str.startswith("test on")
    result = pd.concat({name: compare(bootstrap_scores(wide[rows], time, event), "current features")
                        for name, rows in (("cv", ~is_shift), ("shift", is_shift))})
    result.round(5).to_csv(ROOT / "reports/feature_nested.csv")
    print(result.round(4).to_string())
    picks = pd.Series(chosen, index=list(splits()), name="chosen")
    picks.to_csv(ROOT / "reports/feature_nested_choices.csv")
    print(picks.value_counts().to_string())


if __name__ == "__main__":
    main()
