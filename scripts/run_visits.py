"""Do visit patterns or signs of decline help? The inner folds choose, unseen patients judge, the gate decides.

Usage: python scripts/run_visits.py
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from run_experiments import ROOT, WORKERS, dataset

from novartis.data import load_split
from novartis.evaluation import bootstrap_scores, compare
from novartis.features import feature_sets, visit_path_features
from novartis.metric import cindex
from novartis.models import kaggle_blend
from novartis.tracking import log_run
from novartis.tuning import gate
from novartis.validation import folds


@lru_cache
def data():
    X, time, event, splits = dataset()
    X = X[feature_sets(X.columns)["history+ecog"]]
    extra, groups = visit_path_features(*load_split(ROOT / "data/raw", "train"))
    both = pd.concat([X, extra], axis=1)
    options = {"current": list(X), **{f"+ {name}": [*X, *columns] for name, columns in groups.items()}, "+ both": list(both),
               "visit pattern alone": groups["visit pattern"]}
    return both, options, time.to_numpy(float), event.to_numpy(), splits


def run(split):
    X, options, time, event, splits = data()
    train, valid = splits[split]
    inner = folds(time[train], event[train], n_repeats=2, seed=7)

    def score(columns, a, b):
        return kaggle_blend().fit(X.iloc[a][columns], time[a], event[a]).predict(X.iloc[b][columns])

    choices = [name for name in options if name != "visit pattern alone"]
    means = {name: np.mean([cindex(time[train[b]], event[train[b]], score(options[name], train[a], train[b])) for a, b in inner])
             for name in choices}
    chosen = max(means, key=means.get)
    risks = {name: score(columns, train, valid) for name, columns in options.items()}
    return ({"split": split, "chosen": chosen, "promised": means[chosen] - means["current"]},
            pd.DataFrame({"split": split, "row": valid} | risks | {"chosen by inner folds": risks[chosen]}))


def main():
    _, _, time, event, splits = data()
    with ProcessPoolExecutor(WORKERS) as pool:
        info, parts = zip(*pool.map(run, splits), strict=True)
    info, wide = pd.DataFrame(info).set_index("split"), pd.concat(parts).set_index(["split", "row"])
    is_shift = wide.index.get_level_values(0).str.startswith("test on")
    results = {test: compare(bootstrap_scores(wide[rows], time, event, draws=1000), "current")
               for test, rows in (("cv", ~is_shift), ("shift", is_shift))}
    table = pd.concat(results, names=["test", "model"])
    table.round(5).to_csv(ROOT / "reports/visits.csv")
    info.round(5).to_csv(ROOT / "reports/visits_choices.csv")
    print(table.round(4).to_string())
    print(info["chosen"].value_counts().to_string(), "\npromised", round(info["promised"].mean(), 4))
    nested = {test: result.loc["chosen by inner folds"] for test, result in results.items()}
    passed, checks = gate(nested["cv"], nested["shift"])
    print("gate:", "PASS" if passed else "KEEP THE CURRENT MODEL", checks)
    log_run("features: visit patterns and decline", {"options": len(data()[1])},
            {f"{t}_{k}": r[k] for t, r in nested.items() for k in ("score", "gain", "low", "high")}
            | {"promised": info["promised"].mean()}, {"gate": "pass" if passed else "keep current"})


if __name__ == "__main__":
    main()
