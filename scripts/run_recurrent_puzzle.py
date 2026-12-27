"""Why do trees fail when trained on de novo patients and scored on recurrent ones? A diagnosis, not a way to pick a model.

Usage: python scripts/run_recurrent_puzzle.py

  freeze   keep the trained model, but give every scored patient the training median for one group of features
  remove   train again without that group
If a group misleads the model, both should raise the score. If freezing changes nothing at all, the model never used it.
  small leaves   let trees split off groups of a few patients (normally at least 10-15)
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from run_experiments import MODELS, ROOT, WORKERS, dataset

from novartis.evaluation import bootstrap_scores, compare
from novartis.features import BASE_GROUPS, feature_sets
from novartis.metric import cindex
from novartis.validation import folds

NAMES = ["cox", "pairwise", "xgb", "xgb_aft", "martingale_trees"]


def data():
    X, time, event, splits = dataset()
    return X[feature_sets(X.columns)["history+ecog"]], time.to_numpy(float), event.to_numpy(), *splits["test on recurrent"]


def run(job):
    name, test, group = job
    X, time, event, train, valid = data()
    fit, score = X.iloc[train], X.iloc[valid]
    if test == "trained on recurrent":  # inner folds of the recurrent patients, cut to the size of the de novo group
        risk = np.zeros(len(valid))
        for a, b in folds(time[valid], event[valid], n_repeats=1):
            a = np.random.default_rng(0).choice(a, min(len(a), len(train)), replace=False)
            fitted = MODELS[name]().fit(score.iloc[a], time[valid][a], event[valid][a])
            risk[b] = pd.Series(np.asarray(fitted.predict(score.iloc[b]), float)).rank(pct=True)
        return risk
    model = MODELS[name]()
    if test == "small leaves":
        model.params |= {"min_samples_leaf": 3} if name == "martingale_trees" else {"min_child_weight": 1}
    if test == "remove":
        fit, score = fit.drop(columns=BASE_GROUPS[group]), score.drop(columns=BASE_GROUPS[group])
    if test == "freeze" or group.endswith("frozen"):
        score = score.assign(**{c: fit[c].median() for c in BASE_GROUPS[group.removesuffix(" frozen")]})
    return np.asarray(model.fit(fit, time[train], event[train]).predict(score), float)


def leave_one_out():
    """How much does Cox depend on the few de novo patients who had prior drugs? Leave them out one at a time, then all."""
    X, time, event, train, valid = data()
    few = train[X["n_prior_med"].iloc[train].to_numpy() > 0]
    rng = np.random.default_rng(0)
    others = rng.choice(np.setdiff1d(train, few), 50, replace=False)

    def score(left_out):
        keep = np.setdiff1d(train, left_out)
        fitted = MODELS["cox"]().fit(X.iloc[keep], time[keep], event[keep])
        return cindex(time[valid], event[valid], fitted.predict(X.iloc[valid]))

    one, other = [score([i]) for i in few], [score([i]) for i in others]
    return pd.Series({"patients with prior drugs": len(few), "all patients in": score([]), "without all of them": score(few),
                      "without one of them, lowest": min(one), "without one of them, highest": max(one),
                      "without one other patient, lowest": min(other), "without one other patient, highest": max(other)})


def main():
    X, time, event, train, valid = data()
    jobs = [(n, "as is", "") for n in NAMES] + [(n, "trained on recurrent", "") for n in NAMES]
    jobs += [(n, test, g) for n in NAMES for test in ("freeze", "remove") for g in BASE_GROUPS]
    jobs += [(n, "small leaves", g) for n in NAMES[2:] for g in ("", "prior drugs frozen")]
    with ProcessPoolExecutor(WORKERS) as pool:
        risks = list(pool.map(run, jobs))
    index = pd.MultiIndex.from_product([["recurrent"], valid])
    out = {}
    for name in NAMES:
        table = pd.DataFrame({f"{j[1]}|{j[2]}": r for j, r in zip(jobs, risks, strict=True) if j[0] == name}, index=index)
        out[name] = compare(bootstrap_scores(table, time, event, draws=1000), "as is|")
    result = pd.concat(out, names=["model", "test"])
    result.round(5).to_csv(ROOT / "reports/recurrent_puzzle.csv")
    print(result["score"].unstack(0)[NAMES].round(3).to_string())
    print(result["all_low"].unstack(0)[NAMES].round(3).to_string())
    few = leave_one_out()
    few.round(4).to_csv(ROOT / "reports/recurrent_leave_one_out.csv", header=["value"])
    shift = pd.DataFrame({"missing_de_novo": X.iloc[train].isna().mean(), "missing_recurrent": X.iloc[valid].isna().mean(),
                          "constant_in_de_novo": X.iloc[train].nunique() <= 1,
                          "gap_in_sd": (X.iloc[valid].mean() - X.iloc[train].mean()) / X.std()})
    shift["share_nonzero_de_novo"] = (X.iloc[train].fillna(0) != 0).mean()
    shift["share_nonzero_recurrent"] = (X.iloc[valid].fillna(0) != 0).mean()
    shift.round(3).to_csv(ROOT / "reports/recurrent_shift.csv")
    print(shift.reindex(shift["gap_in_sd"].abs().sort_values(ascending=False).index).head(12).round(2).to_string())
    print(shift.loc[BASE_GROUPS["prior drugs"]].round(3).to_string())
    print(result.query("test in ['freeze|prior drugs', 'small leaves|', 'small leaves|prior drugs frozen']").round(3).to_string())

    print(few.round(3).to_string())

if __name__ == "__main__":
    main()
