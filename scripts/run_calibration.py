"""Are the predicted chances right, not just the order? Brier score, AUC over time and calibration at 1, 2 and 3 years.

Usage: python scripts/run_calibration.py

"raw" uses the risks of a model on its own training patients to turn scores into chances. "calibrated" uses its
scores on training patients it had not seen (inner folds). The scored patients take no part in either.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from run_experiments import ROOT, WORKERS, dataset

from novartis.evaluation import (
    auc_draws,
    bootstrap_weights,
    breslow_survival,
    brier_terms,
    calibration_table,
    compare,
    kaplan_meier_at,
)
from novartis.features import feature_sets
from novartis.models import RidgeCox, censoring_survival, kaggle_blend
from novartis.validation import folds

HORIZONS = {"1y": 365, "2y": 730, "3y": 1095}
BASELINE = "same chance for all"


def percentile(reference, scores):
    return np.searchsorted(np.sort(reference), scores, side="right") / len(reference)


def calibrated(held_out, time, event, new):
    """One-feature Cox model on held-out scores: it learns how much a score difference is really worth."""
    held_out, new = pd.DataFrame({"score": held_out}), pd.DataFrame({"score": new})
    model = RidgeCox(l2=0.0).fit(held_out, time, event)
    return breslow_survival(model.predict(held_out), time, event, model.predict(new), HORIZONS.values())


def predict(split):
    X, time, event, splits = dataset()
    X, time, event = X[feature_sets(X.columns)["history+ecog"]], time.to_numpy(float), event.to_numpy()
    train, valid = splits[split]
    X_train, t, e, X_valid = X.iloc[train], time[train], event[train], X.iloc[valid]
    members = kaggle_blend().fit(X_train, t, e).members  # the first two are Cox and XGBoost Cox
    new = [m.predict(X_valid) for m in members]
    held_out = np.zeros((len(members), len(train)))
    for a, b in folds(t, e, n_repeats=1, seed=7):
        fold = kaggle_blend().fit(X_train.iloc[a], t[a], e[a])
        held_out[:, b] = [m.predict(X_train.iloc[b]) for m in fold.members]
    # The blend averages percentiles within the training population, as the API does.
    blend_held_out = np.mean([percentile(h, h) for h in held_out], axis=0)
    blend_new = np.mean([percentile(h, n) for h, n in zip(held_out, new, strict=True)], axis=0)
    chances = {BASELINE: np.tile([kaplan_meier_at(t, e, h) for h in HORIZONS.values()], (len(valid), 1)),
               "cox raw": breslow_survival(members[0].predict(X_train), t, e, new[0], HORIZONS.values()),
               "xgb raw": breslow_survival(members[1].predict(X_train), t, e, new[1], HORIZONS.values()),
               "cox calibrated": calibrated(held_out[0], t, e, new[0]),
               "xgb calibrated": calibrated(held_out[1], t, e, new[1]),
               "blend calibrated": calibrated(blend_held_out, t, e, blend_new)}
    return split, chances


def main():
    _, time, event, splits = dataset()
    time, event = time.to_numpy(float), event.to_numpy()
    with ProcessPoolExecutor(WORKERS) as pool:
        results = dict(pool.map(predict, splits))
    names = list(next(iter(results.values())))
    weights = bootstrap_weights(len(time), 1000)
    scores, tables = [], []
    for test, is_shift in (("cv", False), ("shift", True)):
        chosen = [s for s in splits if s.startswith("test on") == is_shift]
        for label, h in HORIZONS.items():
            total = {metric: pd.DataFrame(0.0, index=range(len(weights)), columns=names) for metric in ("brier", "auc")}
            for split in chosen:
                rows = splits[split][1]
                w, censoring = weights[:, rows], censoring_survival(time[rows], event[rows])
                for name in names:
                    chance = results[split][name][:, list(HORIZONS).index(label)]
                    terms = brier_terms(time[rows], event[rows], chance, h, censoring)
                    total["brier"][name] += (w @ terms) / w.sum(1) / len(chosen)
                    total["auc"][name] += auc_draws(time[rows], event[rows], -chance, h, censoring, w) / len(chosen)
                    if is_shift:
                        tables.append(calibration_table(time[rows], event[rows], chance, h)
                                      .assign(test=split, horizon=label, model=name))
            for metric, table in total.items():
                result = compare(table, BASELINE)[["score", "gain", "low", "high"]]
                scores.append(result.rename_axis("model").assign(test=test, horizon=label, metric=metric))
            if not is_shift:  # single folds are small, so the groups are formed over all of them
                rows = np.concatenate([splits[s][1] for s in chosen])
                for name in names:
                    chance = np.concatenate([results[s][name][:, list(HORIZONS).index(label)] for s in chosen])
                    tables.append(calibration_table(time[rows], event[rows], chance, h)
                                  .assign(test="cv", horizon=label, model=name))
    scores = pd.concat(scores).set_index(["test", "metric", "horizon"], append=True).reorder_levels([1, 2, 3, 0])
    scores.round(5).to_csv(ROOT / "reports/beyond_cindex.csv")
    groups = pd.concat(tables).reset_index().set_index(["test", "horizon", "model", "group"])
    groups.round(5).to_csv(ROOT / "reports/calibration_groups.csv")
    gap = groups["predicted"] - groups["observed"]
    summary = pd.DataFrame({"bias": gap, "typical_error": gap.abs()}).groupby(level=[0, 1, 2], sort=False).mean()
    summary.round(5).to_csv(ROOT / "reports/calibration_summary.csv")
    print(scores.round(4).to_string())
    print(summary.round(3).unstack("horizon").to_string())


if __name__ == "__main__":
    main()
