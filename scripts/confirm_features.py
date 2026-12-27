"""Re-test the winning feature group with the five-family blend on folds that were not used to find it."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from run_experiments import ROOT, WORKERS
from run_features import tables

from novartis.evaluation import bootstrap_scores, compare
from novartis.features import BASE_GROUPS
from novartis.models import kaggle_blend
from novartis.validation import folds

LEAN_DROPS = ("current therapy", "dose action", "prior surgery and radiation")


def variants():
    base, _, groups, *_ = tables()
    dropped = {c for name in LEAN_DROPS for c in BASE_GROUPS[name]}
    lean = [c for c in base if c not in dropped]
    yield "current features", list(base.columns), []
    yield "plus timing", list(base.columns), groups["timing"]
    for column in groups["timing"]:
        yield f"plus {column}", list(base.columns), [column]
    yield "lean", lean, []
    yield "lean plus timing", lean, groups["timing"]


def splits():
    *_, time, event, original = tables()
    fresh = {f"fresh {i:02d}": s for i, s in enumerate(folds(time, event, n_repeats=4, seed=2027))}
    return {**fresh, **{k: v for k, v in original.items() if k.startswith("test on")}}


def run(job):
    (name, keep, add), split = job
    base, extra, _, time, event, _ = tables()
    X = pd.concat([base[keep], extra[add]], axis=1)
    train, valid = splits()[split]
    risk = kaggle_blend().fit(X.iloc[train], time[train], event[train]).predict(X.iloc[valid])
    return pd.DataFrame({"variant": name, "split": split, "row": valid, "risk": np.asarray(risk, float)})


def main():
    *_, time, event, _ = tables()
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(run, [(v, s) for v in variants() for s in splits()]))
    wide = pd.concat(parts).pivot(index=["split", "row"], columns="variant", values="risk")[[v[0] for v in variants()]]
    is_shift = wide.index.get_level_values(0).str.startswith("test on")
    out = {}
    for test, rows in (("fresh_cv", ~is_shift), ("shift", is_shift)):
        table = compare(bootstrap_scores(wide[rows], time, event), "current features")
        out |= {f"{test}_{c}": table[c] for c in ("score", "gain", "low", "high")}
    result = pd.DataFrame(out)
    result.round(5).to_csv(ROOT / "reports/feature_confirmation.csv")
    print(result.round(4).to_string())


if __name__ == "__main__":
    main()
