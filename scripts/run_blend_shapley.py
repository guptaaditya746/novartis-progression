"""Explain the submitted model: which feature groups does the six-model blend use, and which earn its score?

Usage: python scripts/run_blend_shapley.py {cpu,gpu,summary} (run cache_inner.py cpu and gpu first)

All 1,024 combinations of 10 feature groups are tried on held-out patients (5 folds, every patient once).
A hidden group is replaced by the values of 8 real training patients, and the 8 scores are averaged.
cpu and gpu save scores per patient in data/ (git-ignored). summary writes only totals and averages.
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from cache_inner import FOLDER, GROUPS
from run_experiments import MODELS, ROOT, WORKERS, dataset

from novartis.evaluation import bootstrap_weights, kaplan_meier_at, pair_tables
from novartis.explain import exact_shapley
from novartis.features import BASE_GROUPS, feature_sets

OUT = ROOT / "data/cache/shapley"
NAMES = list(BASE_GROUPS)
MASKS = np.arange(2 ** len(NAMES))
BACKGROUND, BATCH = 8, 16
SPLITS = [f"fold {i:02d}" for i in range(5)]


def run(job):
    kind, split = job
    X, time, event, splits = dataset()
    X, time, event = X[feature_sets(X.columns)["history+ecog"]], time.to_numpy(float), event.to_numpy()
    train, valid = splits[split]
    player = np.array([next(i for i, g in enumerate(NAMES) if c in BASE_GROUPS[g]) for c in X])
    seen_scores = pd.read_csv(FOLDER / f"{kind}.csv").query("split == @split and fold >= 0")
    real = X.iloc[valid].to_numpy(float)
    others = X.iloc[np.random.default_rng(SPLITS.index(split)).choice(train, BACKGROUND, replace=False)].to_numpy(float)
    result = {}
    for name in GROUPS[kind]:
        model = MODELS[name]()
        if name == "tabpfn_martingale":
            model.fit_mode = "fit_with_cache"
        model.fit(X.iloc[train], time[train], event[train])
        if name in ("xgb", "xgb_aft"):
            model.model.set_param({"nthread": 6})
        elif name == "martingale_trees":
            model.model.n_jobs = 6
        # Percentile among scores of training patients the model had not seen, as in the API, so patients stay independent.
        reference = np.sort(seen_scores.loc[seen_scores["model"] == name, "risk"].to_numpy())
        value = np.empty((len(MASKS), len(valid)), np.float32)
        for start in range(0, len(MASKS), BATCH):
            known = ((MASKS[start:start + BATCH, None] >> player) & 1).astype(bool)  # (combinations, features)
            rows = np.where(known[:, None, None, :], real[None, None], others[None, :, None])
            risk = np.asarray(model.predict(pd.DataFrame(rows.reshape(-1, X.shape[1]), columns=X.columns)), float)
            percentile = np.searchsorted(reference, risk, side="right") / len(reference)
            value[start:start + BATCH] = percentile.reshape(len(known), BACKGROUND, -1).mean(1)
        result[name] = value
    np.savez_compressed(OUT / f"{kind}-{split.replace(' ', '')}.npz", row=valid, **result)
    print("done", kind, split, flush=True)


def load(split):
    parts = [np.load(OUT / f"{kind}-{split.replace(' ', '')}.npz") for kind in GROUPS]
    return parts[0]["row"], {name: part[name].astype(float) for part in parts for name in part.files if name != "row"}


def cindex_of_masks(job):
    """C-index of the blend for every combination and bootstrap draw."""
    split, time, event, weights = job
    rows, values = load(split)
    blend = np.mean(list(values.values()), axis=0)
    w, w_event = weights[:, rows], weights[:, rows[event[rows]]]
    usable = pair_tables(time[rows], event[rows], blend[0])[1]
    total = ((w_event @ usable) * w).sum(1)
    return np.array([((w_event @ pair_tables(time[rows], event[rows], risk)[0]) * w).sum(1) / total for risk in blend])


def summary():
    X, time, event, _ = dataset()
    time, event = time.to_numpy(float), event.to_numpy().astype(bool)
    weights = bootstrap_weights(len(time), 300)
    with ProcessPoolExecutor(min(WORKERS, len(SPLITS))) as pool:
        scores = np.mean(list(pool.map(cindex_of_masks, [(s, time, event, weights) for s in SPLITS])), axis=0)
    share = exact_shapley(scores)
    everyone = len(MASKS) - 1
    unique = np.array([scores[everyone] - scores[everyone ^ (1 << j)] for j in range(len(NAMES))])
    points = pd.DataFrame({"group": NAMES})
    for label, table in (("share", share), ("unique", unique)):
        points[label] = table[:, 0]
        points[f"{label}_low"], points[f"{label}_high"] = np.quantile(table[:, 1:], [0.025, 0.975], axis=1)
    points = points.set_index("group").sort_values("share", ascending=False)
    points.round(5).to_csv(ROOT / "reports/blend_shapley.csv")
    print(f"C-index with everything {scores[everyone, 0]:.4f}, with nothing {scores[0, 0]:.4f}")
    print((100 * points).round(2).to_string())

    effects, use, order = [], {}, []
    for split in SPLITS:
        rows, values = load(split)
        blend = np.mean(list(values.values()), axis=0)
        effects.append(exact_shapley(blend).T)
        for name, value in values.items():
            use.setdefault(name, []).append(np.abs(exact_shapley(value)).mean(1))
        order.append(pd.DataFrame({"row": rows, "score": blend[everyone]}).assign(
            place=lambda d: d["score"].rank(pct=True), start=blend[0]))
    use = pd.DataFrame({n: np.mean(v, axis=0) for n, v in use.items()}, index=NAMES)
    use = (use / use.sum()).loc[points.index]
    use.round(4).to_csv(ROOT / "reports/blend_use_by_model.csv")
    print((100 * use).round(0).to_string())

    # Typical cases: averages over real patients with similar predicted risk, never one person.
    order, effects = pd.concat(order).reset_index(drop=True), pd.DataFrame(np.concatenate(effects), columns=NAMES)
    cases, curves = [], []
    days = np.arange(100, 1501, 10)
    for case, (low, high) in {"Low risk": (0, 0.1), "Middle": (0.45, 0.55), "High risk": (0.9, 1)}.items():
        chosen = (order["place"] > low) & (order["place"] <= high)
        rows = order.loc[chosen, "row"].to_numpy()
        x, t, e = X.iloc[rows], time[rows], event[rows]
        assert len(rows) >= 100
        profile = {"patients": len(rows), "score": order.loc[chosen, "score"].mean(), "start": order.loc[chosen, "start"].mean(),
                   "aged 70+": (x["AGEGROUP"] >= 4).mean(), "de novo": x["de_novo"].mean(),
                   "ECOG 1+": (x["ecog_last"] >= 1).mean(), "grade 3": (x["grade"] == 3).sum() / x["grade"].notna().sum(),
                   "3+ metastasis sites": (x["n_meta_sites"] >= 3).mean(), "code METALOC4": (x["METALOC4"] > 0).mean(),
                   "had prior drugs": (x["n_prior_med"] > 0).mean(),
                   **{f"progression-free {d} days": kaplan_meier_at(t, e, d) for d in (365, 730, 1095)}}
        cases.append(pd.Series(profile | {f"effect: {g}": v for g, v in effects.loc[chosen].mean().items()}, name=case))
        draws = [kaplan_meier_curve(t, e, days, i) for i in range(301)]
        curves.append(pd.DataFrame({"case": case, "day": days, "free": draws[0], "low": np.quantile(draws[1:], 0.025, axis=0),
                                    "high": np.quantile(draws[1:], 0.975, axis=0)}))
    cases = pd.DataFrame(cases).T
    cases.round(4).to_csv(ROOT / "reports/typical_cases.csv")
    pd.concat(curves).round(4).to_csv(ROOT / "reports/typical_cases_curves.csv", index=False)
    print(cases.round(3).to_string())


def kaplan_meier_curve(time, event, days, seed):
    """Seed 0 is the real group, the others are bootstrap samples of it."""
    pick = np.arange(len(time)) if seed == 0 else np.random.default_rng(seed).integers(0, len(time), len(time))
    return [kaplan_meier_at(time[pick], event[pick], d) for d in days]


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "summary":
        summary()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(1 if sys.argv[1] == "gpu" else len(SPLITS)) as pool:
            list(pool.map(run, [(sys.argv[1], s) for s in SPLITS]))
