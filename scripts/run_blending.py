"""Equal blend weights against learned ones. Weights are learned on inner folds, then scored on other patients.

Usage: python scripts/run_blending.py (run cache_inner.py cpu and gpu first)
"""
import numpy as np
import pandas as pd
from cache_inner import load
from run_experiments import ROOT, dataset
from scipy.optimize import minimize

from novartis.evaluation import bootstrap_scores, compare
from novartis.metric import cindex
from novartis.models import cox_loss


def learned_weights(scores, time, event, l2=0.01):
    """Cox model on the members' scores, with no negative weights. The weights are scaled to sum to 1."""
    order = np.argsort(-time, kind="stable")
    Z = ((scores - scores.mean()) / scores.std()).to_numpy()[order]
    start = np.full(Z.shape[1], 1 / Z.shape[1])
    fit = minimize(cox_loss, start, args=(Z, time[order], event[order], l2), jac=True, method="L-BFGS-B",
                   bounds=[(0, None)] * Z.shape[1])
    return fit.x / fit.x.sum()


def main():
    _, time, event, splits = dataset()
    time, event = time.to_numpy(float), event.to_numpy()
    table, weights = load(), {}
    members = list(table)
    equal = np.full(len(members), 1 / len(members))
    out = []
    for split in splits:
        inner, valid = table.loc[split].query("fold >= 0"), table.loc[(split, -1)]
        rows = inner.index.get_level_values("row").to_numpy()
        weights[split] = learned = learned_weights(inner, time[rows], event[rows])
        inner_score = [np.mean([cindex(time[f.index.get_level_values("row")], event[f.index.get_level_values("row")], f[m])
                                for _, f in inner.groupby(level="fold")]) for m in members]
        out.append(pd.DataFrame({
            "equal weights": valid @ equal,
            "learned weights": valid @ learned,
            "halfway": valid @ ((equal + learned) / 2),
            "best single model": valid[members[int(np.argmax(inner_score))]],
            "equal, no TabPFN": valid[members[:-1]].mean(axis=1),
        }).assign(split=split))
    wide = pd.concat(out).set_index("split", append=True).swaplevel()
    is_shift = wide.index.get_level_values(0).str.startswith("test on")
    held_out = table.xs(-1, level="fold")
    against_cox = held_out[["cox", members[-1]]].assign(
        five_family_blend=held_out[members[:-1]].mean(axis=1), blend_with_tabpfn=held_out.mean(axis=1))
    results, vs_cox = {}, {}
    for test, part in (("cv", wide[~is_shift]), ("shift", wide[is_shift])):
        result = compare(bootstrap_scores(part, time, event, draws=1000), "equal weights")
        results |= {f"{test}_{c}": result[c] for c in ("score", "gain", "low", "high", "all_low", "all_high")}
        rows = against_cox[is_shift if test == "shift" else ~is_shift]
        vs_cox[test] = compare(bootstrap_scores(rows, time, event, draws=1000), "cox").drop(index="cox")
    pd.concat(vs_cox, names=["test", "model"]).round(5).to_csv(ROOT / "reports/blending_vs_cox.csv")
    results = pd.DataFrame(results)
    results.round(5).to_csv(ROOT / "reports/blending.csv")
    weights = pd.DataFrame(weights, index=members).T
    weights.round(4).to_csv(ROOT / "reports/blending_weights.csv")
    print(results.round(4).to_string())
    print(weights.describe().loc[["mean", "std", "min", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
