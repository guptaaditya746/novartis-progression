"""Which gains over Cox are beyond luck? Paired bootstrap on cached predictions (run cache_predictions.py quick first).

Usage: python scripts/run_significance.py
"""
import pandas as pd
from cache_predictions import CACHE
from run_experiments import ROOT, dataset

from novartis.evaluation import bootstrap_scores, compare

BLENDS = {"cox+xgb": ["cox", "xgb"], "kaggle_blend": ["cox", "xgb", "martingale_trees", "xgb_aft", "pairwise"]}


def main():
    _, time, event, _ = dataset()
    wide = pd.read_csv(CACHE / "quick.csv").pivot(index=["split", "row"], columns="model", values="risk")
    ranks = wide.groupby(level="split").rank(pct=True)
    for name, members in BLENDS.items():
        wide[name] = ranks[members].mean(axis=1)
    is_shift = wide.index.get_level_values(0).str.startswith("test on")
    out = {}
    for test, rows in (("cv", ~is_shift), ("shift", is_shift)):
        table = compare(bootstrap_scores(wide[rows], time, event, draws=1000), "cox")
        out |= {f"{test}_{c}": table[c] for c in ("score", "gain", "low", "high", "all_low", "all_high")}
    result = pd.DataFrame(out).sort_values("cv_score", ascending=False)
    result.round(5).to_csv(ROOT / "reports/significance.csv")
    print(result.round(4).to_string())


if __name__ == "__main__":
    main()
