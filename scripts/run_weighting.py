"""Does it help to give more weight to training patients who look like the target group?

Usage: python scripts/run_weighting.py

The target group's features are used, never its outcomes. All versions are fixed in advance and all are reported.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from run_experiments import ROOT, WORKERS, dataset

from novartis.adaptation import chance_of_target, effective_size, similarity_weights
from novartis.evaluation import bootstrap_scores, compare
from novartis.features import feature_sets
from novartis.models import RidgeCox, XGBCox

POWERS = {"gentle": 0.5, "full": 1.0}
# The feature that defines a shift group separates the two sides perfectly. No weighting can bridge that, so it is left out.
# For ECOG that means all three columns, because baseline + change gives the last value back.
DEFINES = {"age": ["AGEGROUP"], "de novo": ["de_novo", "STAGEINIT"], "recurrent": ["de_novo", "STAGEINIT"],
           "ECOG": ["ecog_base", "ecog_last", "ecog_change"]}


def run(split):
    X, time, event, splits = dataset()
    X, time, event = X[feature_sets(X.columns)["history+ecog"]], time.to_numpy(float), event.to_numpy()
    train, valid = splits[split]
    hidden = next((c for key, c in DEFINES.items() if split.startswith(f"test on {key}")), [])
    chance, auc = chance_of_target(X.iloc[train].drop(columns=hidden), X.iloc[valid].drop(columns=hidden))
    weights = {"unweighted": None, **{name: similarity_weights(chance, power) for name, power in POWERS.items()}}
    out = {}
    for name, weight in weights.items():
        risks = {}
        for family, model in (("cox", RidgeCox()), ("xgb", XGBCox())):
            fitted = model.fit(X.iloc[train], time[train], event[train], weight)
            risks[family] = np.asarray(fitted.predict(X.iloc[valid]), float)
        ranks = pd.DataFrame(risks).rank(pct=True)
        out |= {f"cox {name}": risks["cox"], f"xgb {name}": risks["xgb"], f"cox+xgb {name}": ranks.mean(axis=1).to_numpy()}
    info = {"split": split, "n_train": len(train), "domain_auc": auc,
            **{f"size_{name}": effective_size(weights[name]) for name in POWERS}}
    return info, pd.DataFrame({"split": split, "row": valid} | out)


def main():
    _, time, event, splits = dataset()
    with ProcessPoolExecutor(WORKERS) as pool:
        info, parts = zip(*pool.map(run, splits), strict=True)
    wide = pd.concat(parts).set_index(["split", "row"])
    is_shift = wide.index.get_level_values(0).str.startswith("test on")
    results = {}
    for test, part in (("cv", wide[~is_shift]), ("shift", wide[is_shift])):
        scores = bootstrap_scores(part, time, event, draws=1000)
        for family in ("cox", "xgb", "cox+xgb"):
            names = [f"{family} {n}" for n in ("unweighted", *POWERS)]
            results[test, family] = compare(scores[names], names[0]).iloc[1:]
    results = pd.concat(results, names=["test", "family", "model"]).droplevel("family")
    results.round(5).to_csv(ROOT / "reports/weighting.csv")
    info = pd.DataFrame(info).set_index("split")
    info.round(3).to_csv(ROOT / "reports/weighting_groups.csv")
    print(results.drop(columns="p_better").round(4).to_string())
    print(info.round(3).to_string())


if __name__ == "__main__":
    main()
