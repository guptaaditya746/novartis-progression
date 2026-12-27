"""Compare models on identical folds. Usage: python scripts/run_experiments.py {baseline,models}"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from novartis import models as m
from novartis.data import load_split
from novartis.features import build_features, feature_sets
from novartis.validation import fold_scores, folds

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "cox": m.RidgeCox,
    "xgb": m.XGBCox,
    "cox+xgb": lambda: m.RankBlend(m.RidgeCox(), m.XGBCox()),
    "catboost_cox": m.CatBoostCox,
    "xgb_aft": m.XGBAFT,
    "survival_forest": m.SurvivalForest,
    "martingale_trees": m.MartingaleTrees,
    "pairwise": lambda: m.PairwiseRidge(l2=0.1),
}
REFERENCE = ("cox", "history+ecog")
STAGES = {
    "baseline": [("cox", "ecog"), ("cox", "history"), REFERENCE, ("cox", "all"), ("xgb", "history+ecog"),
                 ("xgb", "all"), ("cox+xgb", "history+ecog"), ("cox+xgb", "all")],
    "models": [(name, "history+ecog") for name in MODELS],
}


def run(job):
    model, features = job
    patients, tables = load_split(ROOT / "data/raw", "train")
    X = build_features(patients, tables)
    y = patients["PROGRESSDAY"], patients["PROGRESS"]
    return " | ".join(job), fold_scores(MODELS[model], X[feature_sets(X.columns)[features]], *y, folds(*y))


def main(stage):
    with ProcessPoolExecutor(4) as pool:
        scores = pd.DataFrame(dict(pool.map(run, STAGES[stage])))
    diff = scores.sub(scores[" | ".join(REFERENCE)], axis=0)
    table = pd.DataFrame({"cv_cindex": scores.mean(), "fold_std": scores.std(),
                          "vs_reference": diff.mean(), "folds_won": (diff > 0).sum()})
    print(f"{len(scores)} folds, reference = {' | '.join(REFERENCE)}")
    print(table.round(4).to_string())
    table.round(5).to_csv(ROOT / f"reports/{stage}_cv.csv")


if __name__ == "__main__":
    main(sys.argv[1])
