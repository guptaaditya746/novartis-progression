"""Compare baselines on identical folds. Usage: python scripts/run_baseline.py [data_dir]"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from novartis.data import load_split
from novartis.features import build_features, feature_sets
from novartis.models import RankBlend, RidgeCox, XGBCox
from novartis.validation import fold_scores, folds

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"cox": RidgeCox, "xgb": XGBCox, "cox+xgb": lambda: RankBlend(RidgeCox(), XGBCox())}
EXPERIMENTS = [("cox", "ecog"), ("cox", "history"), ("cox", "history+ecog"), ("cox", "all"),
               ("xgb", "history+ecog"), ("xgb", "all"), ("cox+xgb", "history+ecog"), ("cox+xgb", "all")]
REFERENCE = "cox | history+ecog"


def run(job):
    model, features, data = job
    patients, tables = load_split(data, "train")
    X = build_features(patients, tables)
    y = patients["PROGRESSDAY"], patients["PROGRESS"]
    return f"{model} | {features}", fold_scores(MODELS[model], X[feature_sets(X.columns)[features]], *y, folds(*y))


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/raw"
    with ProcessPoolExecutor(4) as pool:
        scores = pd.DataFrame(dict(pool.map(run, [(m, f, data) for m, f in EXPERIMENTS])))
    diff = scores.sub(scores[REFERENCE], axis=0)
    table = pd.DataFrame({"cv_cindex": scores.mean(), "fold_std": scores.std(),
                          "vs_reference": diff.mean(), "folds_won": (diff > 0).sum()})
    print(f"{len(scores)} folds, reference = {REFERENCE}")
    print(table.round(4).to_string())
    table.round(5).to_csv(ROOT / "reports/baseline_cv.csv")


if __name__ == "__main__":
    main()
