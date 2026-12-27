"""Does tuning help, honestly? Settings are chosen by inner folds, then scored on patients that took no part in the choice.

Usage: python scripts/run_tuning.py [--configs 40] [--splits 21]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from run_experiments import ROOT, WORKERS, dataset

from novartis.evaluation import bootstrap_scores, compare
from novartis.features import feature_sets
from novartis.metric import cindex
from novartis.models import RankBlend, RidgeCox, XGBCox
from novartis.validation import folds

COX = [{}, *({"l2": v} for v in (0.003, 0.01, 0.03, 0.1, 1.0, 3.0, 10.0, 30.0))]  # {} = the settings we use now


def xgb_settings(n, seed=0):
    rng = np.random.default_rng(seed)
    yield {}
    for _ in range(n - 1):
        yield {"rounds": int(rng.choice([100, 200, 300, 500, 800])), "eta": float(rng.choice([0.01, 0.02, 0.03, 0.05])),
               "max_depth": int(rng.choice([1, 2, 3, 4])), "min_child_weight": int(rng.choice([1, 5, 10, 20, 40])),
               "subsample": float(rng.choice([0.5, 0.7, 0.9])), "colsample_bytree": float(rng.choice([0.2, 0.4, 0.7, 1.0])),
               "lambda": float(rng.choice([1, 5, 10, 30, 100]))}


@lru_cache
def data():
    X, time, event, splits = dataset()
    return X[feature_sets(X.columns)["history+ecog"]], time.to_numpy(float), event.to_numpy(), splits


def inner_score(job):
    split, family, params = job
    X, time, event, splits = data()
    train = splits[split][0]
    X, time, event = X.iloc[train], time[train], event[train]
    model = {"cox": RidgeCox, "xgb": XGBCox}[family]
    return np.mean([cindex(time[b], event[b], model(**params).fit(X.iloc[a], time[a], event[a]).predict(X.iloc[b]))
                    for a, b in folds(time, event, n_repeats=1, seed=7)])


def outer(job):
    split, cox, xgb = job
    X, time, event, splits = data()
    train, valid = splits[split]
    models = {"cox": RidgeCox(), "cox tuned": RidgeCox(**cox), "xgb": XGBCox(), "xgb tuned": XGBCox(**xgb),
              "cox+xgb": RankBlend(RidgeCox(), XGBCox()), "cox+xgb tuned": RankBlend(RidgeCox(**cox), XGBCox(**xgb))}
    for name, model in models.items():
        models[name] = np.asarray(model.fit(X.iloc[train], time[train], event[train]).predict(X.iloc[valid]), float)
    return pd.DataFrame({"split": split, "row": valid} | models)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=int, default=40)
    parser.add_argument("--splits", type=int, default=21)
    args = parser.parse_args()
    _, time, event, splits = data()
    names = list(splits)[-args.splits:]  # the shift tests come last
    options = {"cox": COX, "xgb": list(xgb_settings(args.configs))}
    jobs = [(s, family, p) for s in names for family in options for p in options[family]]
    with ProcessPoolExecutor(WORKERS) as pool:
        table = pd.DataFrame({"split": [j[0] for j in jobs], "family": [j[1] for j in jobs], "params": [j[2] for j in jobs],
                              "inner": list(pool.map(inner_score, jobs, chunksize=4))})
        best = table.loc[table.groupby(["split", "family"])["inner"].idxmax()].set_index(["split", "family"])
        chosen = [(s, best.loc[(s, "cox"), "params"], best.loc[(s, "xgb"), "params"]) for s in names]
        wide = pd.concat(pool.map(outer, chosen))
    wide = wide.set_index(["split", "row"])
    is_shift = wide.index.get_level_values(0).str.startswith("test on")
    out = {}
    for test, rows in (("cv", ~is_shift), ("shift", is_shift)):
        if not rows.any():
            continue
        scores = bootstrap_scores(wide[rows], time, event, draws=1000)
        for family in ("cox", "xgb", "cox+xgb"):
            out[(test, family)] = compare(scores[[family, f"{family} tuned"]], family).loc[f"{family} tuned"]
    result = pd.DataFrame(out).T[["score", "gain", "low", "high"]]
    result.round(5).to_csv(ROOT / "reports/tuning.csv")
    best["inner_default"] = table.groupby(["split", "family"])["inner"].first()  # the first setting is the current one
    best.round(5).to_csv(ROOT / "reports/tuning_choices.csv")
    print(result.astype(float).round(4).to_string())
    promised = (best["inner"] - best["inner_default"]).groupby("family").mean()
    print("gain promised by the inner folds:", promised.round(4).to_dict())


if __name__ == "__main__":
    main()
