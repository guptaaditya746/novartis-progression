"""Captum in depth: explain the 64-network DeepSurv in six ways, then test whether the explanations are true.

Usage: python scripts/run_captum.py. Everything is measured on held-out patients (5 folds) and only averages are saved.
"""
import numpy as np
import pandas as pd
import torch
from captum.attr import DeepLift, FeatureAblation, GradientShap, InputXGradient, IntegratedGradients, ShapleyValueSampling
from run_experiments import ROOT, dataset

from novartis.ensemble import NeuralEnsemble, ParallelAdditive
from novartis.features import feature_sets
from novartis.metric import cindex

STEPS = [1, 3, 5, 10, 20]


def attributions(net, Z, Z_train):
    """One number per patient and feature. The reference is the average patient (all zeros after scaling)."""
    zero = torch.zeros_like(Z)
    return {
        "Shapley sampling": ShapleyValueSampling(net).attribute(Z, zero, n_samples=100),
        "Integrated gradients": IntegratedGradients(net).attribute(Z, zero, n_steps=50),
        "DeepLift": DeepLift(net).attribute(Z, zero),
        "Gradient x input": InputXGradient(net).attribute(Z),
        "Feature ablation": FeatureAblation(net).attribute(Z, zero),
        "GradientSHAP (real patients)": GradientShap(net).attribute(Z, Z_train, n_samples=200),
    }


def importance(values):
    return values.detach().abs().mean(0).cpu().numpy()


def rank_agreement(a, b):
    return pd.Series(np.asarray(a)).corr(pd.Series(np.asarray(b)), "spearman")


def integrated(function, Z, baseline=None):
    return IntegratedGradients(function).attribute(Z, torch.zeros_like(Z) if baseline is None else baseline, n_steps=50)


def explain_fold(fold):
    X, time, event, splits = dataset()
    X, time, event = X[feature_sets(X.columns)["history+ecog"]], time.to_numpy(float), event.to_numpy()
    train, valid = splits[f"fold {fold:02d}"]
    t, e = time[valid], event[valid]
    model = NeuralEnsemble().fit(X.iloc[train], time[train], event[train])
    net, columns = model.net, model.scaler.columns
    Z_train, Z = model.tensor(X.iloc[train]), model.tensor(X.iloc[valid]).requires_grad_()
    found = attributions(net, Z, Z_train)
    truth = found["Shapley sampling"].detach()
    with torch.no_grad():
        moved = net(Z) - net(torch.zeros_like(Z))
        moved_real = net(Z) - net(Z_train).mean()

    checks, removal = [], []
    rng = np.random.default_rng(fold)
    # The order for the removal test comes from training patients, so held-out patients only judge it.
    orders = {name: np.argsort(-importance(v)) for name, v in
              attributions(net, Z_train.clone().requires_grad_(), Z_train).items()}
    for name, values in found.items():
        target = moved_real if "SHAP" in name else moved
        checks.append({"fold": fold, "method": name,
                       "adds_up_error": float((values.sum(1) - target).abs().mean() / target.abs().mean()),
                       "same_ranking_as_shapley": rank_agreement(importance(values), importance(truth)),
                       "error_per_patient": float((values - truth).abs().mean() / truth.abs().mean())})
    orders |= {f"random {i}": rng.permutation(len(columns)) for i in range(20)}
    for name, order in orders.items():
        for k in [0, *STEPS]:
            changed = Z.detach().clone()
            changed[:, order[:k].copy()] = 0  # set to the average patient
            with torch.no_grad():
                removal.append({"fold": fold, "order": name.split(" ")[0] if name.startswith("random") else name, "removed": k,
                                "cindex": cindex(t, e, net(changed).cpu().numpy())})

    real = importance(found["Integrated gradients"])
    # Sanity checks: a real explanation must change when the model has learned nothing, or learned from shuffled outcomes.
    order = rng.permutation(len(train))
    shuffled = NeuralEnsemble().fit(X.iloc[train], time[train][order], event[train][order]).net
    untrained = NeuralEnsemble(epochs=0).fit(X.iloc[train], time[train], event[train]).net
    halves = [integrated(lambda z, s=s: net.each(z)[:, s].mean(1), Z) for s in (slice(0, 32), slice(32, 64))]
    threes = [integrated(lambda z, i=i: net.each(z)[:, i:i + 3].mean(1), Z) for i in range(0, 30, 3)]
    singles = [integrated(lambda z, i=i: net.each(z)[:, i], Z) for i in range(10)]

    def between(parts):
        return np.mean([rank_agreement(importance(a), importance(b)) for i, a in enumerate(parts) for b in parts[:i]])

    risk = net(Z_train).detach()
    low = Z_train[risk <= risk.quantile(0.1)].mean(0, keepdim=True).expand_as(Z)
    A = np.column_stack([Z.detach().cpu().numpy(), np.ones(len(Z))])
    output = net(Z).detach().cpu().numpy()
    line = A @ np.linalg.lstsq(A, output, rcond=None)[0]
    tests = {"untrained network": rank_agreement(real, importance(integrated(untrained, Z))),
             "trained on shuffled outcomes": rank_agreement(real, importance(integrated(shuffled, Z))),
             "low-risk patient as reference": rank_agreement(real, importance(integrated(net, Z, low))),
             "1 network against another": between(singles), "3 networks against 3 others": between(threes),
             "32 networks against 32 others": between(halves),
             "share of the output a straight line explains": 1 - np.var(output - line) / np.var(output)}
    value, ig = Z.detach().cpu().numpy(), found["Integrated gradients"].detach().cpu().numpy()
    slope = (value * ig).sum(0) / np.maximum((value**2).sum(0), 1e-9)
    top = pd.DataFrame({"fold": fold, "feature": columns, "importance": real / real.sum(), "per_sd": slope})
    return pd.DataFrame(checks), pd.DataFrame(removal), pd.Series(tests, name=fold), top


def additive_curves(features):
    """The additive model's curves on all patients: the average and the spread between networks."""
    X, time, event, _ = dataset()
    X = X[feature_sets(X.columns)["history+ecog"]]
    model = NeuralEnsemble(ParallelAdditive).fit(X, time, event)
    scaler, rows = model.scaler, []
    for feature in features:
        j = scaler.columns.index(feature)
        grid = np.linspace(scaler.low[feature], scaler.high[feature], 40)
        z = torch.zeros(40, len(scaler.columns), device=model.device)
        z[:, j] = torch.tensor((grid - scaler.mean[feature]) / scaler.std[feature])
        with torch.no_grad():
            curve = model.net.curves(z)[:, :, j].cpu().numpy()
        rows.append(pd.DataFrame({"feature": feature, "value": grid, "risk": curve.mean(1),
                                  "low": np.quantile(curve, 0.1, axis=1), "high": np.quantile(curve, 0.9, axis=1)}))
    return pd.concat(rows)


def main():
    checks, removal, tests, top = zip(*map(explain_fold, range(5)), strict=True)
    checks = pd.concat(checks).groupby("method", sort=False).mean().drop(columns="fold")
    removal = pd.concat(removal).groupby(["order", "removed"], sort=False)["cindex"].mean().unstack()
    tests = pd.concat(tests, axis=1).T.agg(["mean", "min", "max"]).T
    top = pd.concat(top).groupby("feature")[["importance", "per_sd"]].agg(["mean", "min", "max"])
    top.columns = ["_".join(c) for c in top.columns]
    top = top.sort_values("importance_mean", ascending=False)
    curves = additive_curves(["log_days_since_med_end", "log_days_since_dx", "AGEGROUP", "ecog_last", "grade", "log_CMCOUNT"])
    for name, table in (("checks", checks), ("removal", removal), ("tests", tests), ("direction", top)):
        table.round(4).to_csv(ROOT / f"reports/captum_{name}.csv")
        print(table.head(14).round(3).to_string(), "\n")
    curves.round(4).to_csv(ROOT / "reports/additive_curves.csv", index=False)


if __name__ == "__main__":
    main()
