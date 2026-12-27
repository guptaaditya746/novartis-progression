"""Optuna search for the settings of the five-family blend. Only ever call this with training patients."""
import numpy as np

from .metric import cindex
from .models import XGBAFT, MartingaleTrees, PairwiseRidge, RankBlend, RidgeCox, XGBCox
from .validation import folds

# What we use now. It is always the first trial, so the search starts from it.
CURRENT = {"cox_l2": 0.3, "pair_l2": 0.1, "leaf": 15, "tree_features": 0.3,
           **{f"{m}_{k}": v for m, rounds in (("xgb", 250), ("aft", 300)) for k, v in
              {"rounds": rounds, "depth": 2, "child": 10, "lambda": 10.0, "columns": 0.4}.items()}}


def suggest(trial):
    """The search space. Log scale where a factor of 2 matters more than a step of 2."""
    settings = {"cox_l2": trial.suggest_float("cox_l2", 0.01, 10, log=True),
                "pair_l2": trial.suggest_float("pair_l2", 0.01, 10, log=True),
                "leaf": trial.suggest_int("leaf", 5, 60, log=True),
                "tree_features": trial.suggest_float("tree_features", 0.1, 0.8)}
    for model in ("xgb", "aft"):
        settings |= {f"{model}_rounds": trial.suggest_int(f"{model}_rounds", 50, 600, step=50),
                     f"{model}_depth": trial.suggest_int(f"{model}_depth", 1, 4),
                     f"{model}_child": trial.suggest_int(f"{model}_child", 1, 50, log=True),
                     f"{model}_lambda": trial.suggest_float(f"{model}_lambda", 1, 100, log=True),
                     f"{model}_columns": trial.suggest_float(f"{model}_columns", 0.2, 1.0)}
    return settings


def build(settings):
    def boosted(model, name):
        return model(rounds=settings[f"{name}_rounds"], max_depth=settings[f"{name}_depth"],
                     min_child_weight=settings[f"{name}_child"], colsample_bytree=settings[f"{name}_columns"],
                     **{"lambda": settings[f"{name}_lambda"]})

    trees = MartingaleTrees(trees=200)  # fewer trees than the final model, for speed
    trees.params |= {"min_samples_leaf": settings["leaf"], "max_features": settings["tree_features"]}
    return RankBlend(RidgeCox(settings["cox_l2"]), boosted(XGBCox, "xgb"), trees, boosted(XGBAFT, "aft"),
                     PairwiseRidge(l2=settings["pair_l2"]))


def tune(X, time, event, trials=40, repeats=2, seed=0):
    """Best settings by the average C-index over inner folds. Trials that start badly are stopped early (pruned)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    time, event = np.asarray(time, float), np.asarray(event, int)
    inner = folds(time, event, n_repeats=repeats, seed=7)

    def objective(trial):
        settings, scores = suggest(trial), []
        for step, (a, b) in enumerate(inner):
            risk = build(settings).fit(X.iloc[a], time[a], event[a]).predict(X.iloc[b])
            scores.append(cindex(time[b], event[b], risk))
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=4))
    study.enqueue_trial(CURRENT)
    study.optimize(objective, n_trials=trials)
    return study


def gate(cv, shift, needed=0.005):
    """May a challenger replace the current model? Each argument has gain, low and high from evaluation.compare."""
    checks = {f"random patients: gain of at least {needed}": cv["gain"] >= needed,
              "random patients: beyond luck": cv["low"] > 0,
              "new patient types: beyond luck": shift["low"] > 0}
    return all(checks.values()), {name: bool(ok) for name, ok in checks.items()}
