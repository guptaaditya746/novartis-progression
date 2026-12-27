"""Do bigger neural ensembles help? Settings are fixed in advance and every version is reported.

Usage: python scripts/run_neural_ideas.py (run cache_inner.py cpu and gpu first)
"""
import numpy as np
import pandas as pd
from cache_inner import load
from run_experiments import ROOT, dataset

from novartis.ensemble import NeuralEnsemble, ParallelAdditive
from novartis.evaluation import bootstrap_scores, compare
from novartis.features import feature_sets

MODELS = {"deepsurv, 3 networks": lambda: NeuralEnsemble(networks=3), "deepsurv, 64 networks": NeuralEnsemble,
          "additive, 64 networks": lambda: NeuralEnsemble(ParallelAdditive)}


def main():
    X, time, event, splits = dataset()
    X, time, event = X[feature_sets(X.columns)["history+ecog"]], time.to_numpy(float), event.to_numpy()
    parts = []
    for split, (train, valid) in splits.items():
        risks = {name: make().fit(X.iloc[train], time[train], event[train]).predict(X.iloc[valid])
                 for name, make in MODELS.items()}
        parts.append(pd.DataFrame({"split": split, "row": valid} | risks))
    wide = pd.concat(parts).set_index(["split", "row"])
    ranks = wide.groupby(level="split").rank(pct=True)
    members = load().xs(-1, level="fold").reindex(wide.index)
    wide["cox"], wide["blend"] = members["cox"], members.mean(axis=1)
    for name in ("deepsurv, 64 networks", "additive, 64 networks"):
        wide[f"blend + {name.split(',')[0]}"] = (members.sum(axis=1) + ranks[name]) / (members.shape[1] + 1)
    is_shift = wide.index.get_level_values(0).str.startswith("test on")
    blends = [c for c in wide if c.startswith("blend")]
    out = {}
    for test, rows in (("cv", ~is_shift), ("shift", is_shift)):
        scores = bootstrap_scores(wide[rows], time, event, draws=1000)
        out[test] = pd.concat([compare(scores[["cox", *MODELS]], "cox").iloc[1:],
                               compare(scores[blends], "blend").iloc[1:]])
    result = pd.concat(out, names=["test", "model"])
    result.round(5).to_csv(ROOT / "reports/neural_ideas.csv")
    print(result.round(4).to_string())
    print("rank correlation of 64-network DeepSurv with Cox:",
          round(float(np.mean([g["deepsurv, 64 networks"].corr(g["cox"], "spearman") for _, g in wide.groupby(level=0)])), 3))


if __name__ == "__main__":
    main()
