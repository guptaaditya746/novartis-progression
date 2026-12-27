"""The whole path from data to a model that is allowed to go live.

  check data -> tune with Optuna -> honest test -> gate -> train and register (only if the gate says yes)

Usage: python scripts/run_pipeline.py [--trials 40] [--splits 21] [--synthetic]
Tuning is nested: each outer split runs its own search on its training patients only.
"""
import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import joblib
import pandas as pd
from run_experiments import ROOT, WORKERS

from novartis.data import load_split
from novartis.evaluation import bootstrap_scores, compare
from novartis.features import build_features, feature_sets
from novartis.models import kaggle_blend
from novartis.synthetic import write_split
from novartis.tracking import log_run
from novartis.tuning import build, gate, tune
from novartis.validation import folds, group_splits


@lru_cache
def data(folder):
    patients, tables = load_split(folder, "train")  # stops on duplicate patients, orphan rows or records after day 99
    X = build_features(patients, tables)
    time, event = patients["PROGRESSDAY"].to_numpy(float), patients["PROGRESS"].to_numpy()
    splits = {f"fold {i:02d}": s for i, s in enumerate(folds(time, event))} | group_splits(X)
    return X[feature_sets(X.columns)["history+ecog"]], time, event, splits


def run(job):
    folder, split, trials = job
    X, time, event, splits = data(folder)
    train, valid = splits[split]
    study = tune(X.iloc[train], time[train], event[train], trials)
    models = {"current": kaggle_blend(), "tuned": build(study.best_params)}
    risks = {name: m.fit(X.iloc[train], time[train], event[train]).predict(X.iloc[valid]) for name, m in models.items()}
    info = {"split": split, "promised": study.best_value - study.trials[0].value, "best_trial": study.best_trial.number,
            "pruned": sum(t.state.name == "PRUNED" for t in study.trials), **study.best_params}
    return info, pd.DataFrame({"split": split, "row": valid} | risks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--splits", type=int, default=21)
    parser.add_argument("--synthetic", action="store_true", help="made-up patients: tests the pipeline, not the model")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as made_up:
        if args.synthetic:
            write_split(made_up)
        folder = made_up if args.synthetic else str(ROOT / "data/raw")
        X, time, event, splits = data(folder)
        print(f"1. data checked: {len(X)} patients, {X.shape[1]} features")
        names = list(splits)[-args.splits:]  # the shift tests come last
        with ProcessPoolExecutor(WORKERS) as pool:
            info, parts = zip(*pool.map(run, [(folder, s, args.trials) for s in names]), strict=True)
        info = pd.DataFrame(info).set_index("split")
        print(f"2. tuned: {args.trials} trials per split, {info['pruned'].mean():.0f} stopped early, "
              f"promised gain {info['promised'].mean():+.4f}")
        wide = pd.concat(parts).set_index(["split", "row"])
        is_shift = wide.index.get_level_values(0).str.startswith("test on")
        tests = {}
        for test, rows in (("cv", ~is_shift), ("shift", is_shift)):
            if rows.any():
                tests[test] = compare(bootstrap_scores(wide[rows], time, event, draws=1000), "current").loc["tuned"]
        result = pd.DataFrame(tests).T[["score", "gain", "low", "high"]]
        print("3. tuned against current, on patients the search never saw:\n" + result.astype(float).round(4).to_string())
        passed, checks = gate(tests["cv"], tests["shift"]) if len(tests) == 2 else (False, {"both tests were run": False})
        print("4. gate:", "PASS" if passed else "KEEP THE CURRENT MODEL")
        for check, ok in checks.items():
            print("   ok " if ok else "   NO ", check)
        prefix = "synthetic" if args.synthetic else "pipeline"
        metrics = {f"{t}_{k}": v for t, row in result.iterrows() for k, v in row.items()} | {"promised": info["promised"].mean()}
        log_run(f"{prefix}: Optuna blend", {"trials": args.trials, "splits": len(names)}, metrics,
                {"gate": "pass" if passed else "keep current"})
        if not args.synthetic:
            result.astype(float).round(5).to_csv(ROOT / "reports/pipeline.csv")
            info.round(5).to_csv(ROOT / "reports/pipeline_choices.csv")
        if passed:
            settings = tune(X, time, event, args.trials).best_params
            (ROOT / "artifacts").mkdir(exist_ok=True)
            joblib.dump(build(settings).fit(X, time, event), ROOT / "artifacts/challenger.joblib")
            print("5. trained on all patients and saved as artifacts/challenger.joblib", settings)
        else:
            print("5. nothing to register")


if __name__ == "__main__":
    main()
