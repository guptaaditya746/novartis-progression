"""Compare models on identical splits. Usage: python scripts/run_experiments.py {baseline,models,pretrained,candidates}

Every model is scored two ways:
  cv     15 random folds (new patients of the same kind)
  shift  6 tests that train on one kind of patient and score another
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import pandas as pd

from novartis import foundation, models, neural
from novartis.data import load_split
from novartis.features import build_features, feature_sets
from novartis.tracking import log_stage
from novartis.validation import fold_scores, folds, group_splits

ROOT = Path(__file__).resolve().parents[1]
WORKERS = int(os.environ.get("NOVARTIS_WORKERS", 4))


def family_blend(*extra):
    """One model per family with equal weights, fixed before looking at any score."""
    return models.RankBlend(models.RidgeCox(), models.XGBCox(), models.SurvivalForest(), models.XGBAFT(),
                            models.PairwiseRidge(l2=0.1), *extra)


MODELS = {
    "cox": models.RidgeCox,
    "xgb": models.XGBCox,
    "cox+xgb": models.cox_xgb_blend,
    "catboost_cox": models.CatBoostCox,
    "xgb_aft": models.XGBAFT,
    "survival_forest": models.SurvivalForest,
    "martingale_trees": models.MartingaleTrees,
    "pairwise": lambda: models.PairwiseRidge(l2=0.1),
    "horizon_classifiers": models.HorizonClassifiers,
    "discrete_hazard": models.DiscreteHazard,
    "deepsurv": neural.DeepSurv,
    "deephit": neural.DeepHit,
    "family_blend": family_blend,
    "kaggle_blend": models.kaggle_blend,
    "survivalpfn": foundation.SurvivalPFN,
    "tabpfn_martingale": foundation.TabPFNMartingale,
    "family_blend+survivalpfn": lambda: family_blend(foundation.SurvivalPFN()),
    "kaggle_blend+tabpfn": foundation.tabpfn_blend,
}
PRETRAINED = ["survivalpfn", "tabpfn_martingale", "family_blend+survivalpfn"]
CANDIDATES = ["cox+xgb", "kaggle_blend", "kaggle_blend+tabpfn"]
REFERENCE = ("cox", "history+ecog")
STAGES = {
    "baseline": [("cox", "ecog"), ("cox", "history"), REFERENCE, ("cox", "all"), ("xgb", "history+ecog"),
                 ("xgb", "all"), ("cox+xgb", "history+ecog"), ("cox+xgb", "all")],
    "models": [(name, "history+ecog") for name in MODELS if name not in PRETRAINED + CANDIDATES[1:]],
    "pretrained": [REFERENCE] + [(name, "history+ecog") for name in PRETRAINED],
    "candidates": [REFERENCE] + [(name, "history+ecog") for name in CANDIDATES],
}


@lru_cache
def dataset():
    patients, tables = load_split(ROOT / "data/raw", "train")
    X = build_features(patients, tables)
    time, event = patients["PROGRESSDAY"], patients["PROGRESS"]
    splits = {f"fold {i:02d}": split for i, split in enumerate(folds(time, event))}
    return X, time, event, {**splits, **group_splits(X)}


def run(job):
    model, features, split = job
    X, time, event, splits = dataset()
    columns = feature_sets(X.columns)[features]
    return fold_scores(MODELS[model], X[columns], time, event, [splits[split]])[0]


def summarise(scores):
    is_shift = scores.index.str.startswith("test on")
    cv, shift = scores[~is_shift], scores[is_shift]
    reference = " | ".join(REFERENCE)
    return pd.DataFrame({
        "cv": cv.mean(), "cv_std": cv.std(), "cv_vs_ref": cv.sub(cv[reference], axis=0).mean(),
        "cv_won": cv.gt(cv[reference], axis=0).sum(),
        "shift": shift.mean(), "shift_vs_ref": shift.sub(shift[reference], axis=0).mean(),
        "shift_won": shift.gt(shift[reference], axis=0).sum(),
    })


def main(stage):
    jobs = [(m, f, split) for m, f in STAGES[stage] for split in dataset()[3]]
    with ProcessPoolExecutor(WORKERS) as pool:
        values = list(pool.map(run, jobs))
    scores = pd.Series(values, index=pd.MultiIndex.from_tuples([(s, f"{m} | {f}") for m, f, s in jobs]))
    scores = scores.unstack()[[f"{m} | {f}" for m, f in STAGES[stage]]]
    table = summarise(scores)
    print(f"reference = {' | '.join(REFERENCE)}, 15 cv folds, 6 shift tests")
    print(table.round(4).to_string())
    table.round(5).to_csv(ROOT / f"reports/{stage}_summary.csv")
    scores.round(5).to_csv(ROOT / f"reports/{stage}_scores.csv")
    log_stage(stage)


if __name__ == "__main__":
    main(sys.argv[1])
