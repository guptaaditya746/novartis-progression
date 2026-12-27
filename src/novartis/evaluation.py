"""Is a difference real, and are the predicted probabilities right? The C-index alone answers neither."""
import numpy as np
import pandas as pd

from .models import kaplan_meier


def pair_tables(time, event, risk):
    """(wins, usable) for each event patient against everyone. Summed, they give the C-index."""
    time, event, risk = np.asarray(time, float), np.asarray(event, bool), np.asarray(risk, float)
    t, r = time[event][:, None], risk[event][:, None]
    usable = ((t < time) | ((t == time) & ~event)).astype(float)
    return ((r > risk) + 0.5 * (r == risk)) * usable, usable


def bootstrap_weights(n, draws, seed=0):
    """How often each patient is drawn in each bootstrap sample. Row 0 is the real sample."""
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    return np.vstack([np.ones(n), weights])


def bootstrap_scores(predictions, time, event, draws=2000, seed=0):
    """Mean C-index over splits for each bootstrap draw and model.

    predictions: table indexed by (split, row) with one column per model. Each draw resamples
    patients once and uses the same draw for every model and split, so differences are paired.
    Models are not refitted, so this covers luck in who gets tested, not in who gets trained on.
    """
    time, event = np.asarray(time, float), np.asarray(event, bool)
    weights = bootstrap_weights(len(time), draws, seed)
    total = pd.DataFrame(0.0, index=range(draws + 1), columns=predictions.columns)
    splits = predictions.index.get_level_values(0).unique()
    for split in splits:
        part = predictions.loc[split]
        rows = part.index.to_numpy()
        w, w_event = weights[:, rows], weights[:, rows[event[rows]]]
        for model in predictions:
            wins, usable = pair_tables(time[rows], event[rows], part[model])
            total[model] += ((w_event @ wins) * w).sum(1) / ((w_event @ usable) * w).sum(1)
    return total / len(splits)


def compare(scores, reference):
    """Gain over the reference with 95% intervals, from bootstrap_scores output.

    low/high suit one comparison planned in advance. all_low/all_high hold for every row at once
    (max-statistic), so use those after looking for the best of many. Neither covers luck in
    training patients or model seeds, and neither says how trial patients would differ.
    """
    gain = scores.sub(scores[reference], axis=0)
    low, high = gain.iloc[1:].quantile(0.025), gain.iloc[1:].quantile(0.975)
    spread = gain.iloc[1:].std()
    worst = ((gain.iloc[1:] - gain.iloc[0]).abs() / spread.where(spread > 0)).max(axis=1).quantile(0.95)
    return pd.DataFrame({"score": scores.iloc[0], "gain": gain.iloc[0], "low": low, "high": high,
                         "all_low": gain.iloc[0] - worst * spread, "all_high": gain.iloc[0] + worst * spread,
                         "p_better": (gain.iloc[1:] > 0).mean()})


def breslow_survival(risk_train, time, event, risk_new, horizons):
    """Turn Cox log-risks into the chance of still being progression-free at each horizon."""
    time, event = np.asarray(time, float), np.asarray(event, float)
    shift = np.max(risk_train)
    order = np.argsort(-time, kind="stable")
    sorted_time = time[order]
    at_risk = np.cumsum(np.exp(np.asarray(risk_train)[order] - shift))
    at_risk = at_risk[np.searchsorted(-sorted_time, -sorted_time, side="right") - 1]
    steps = event[order] / at_risk
    baseline = np.array([steps[sorted_time <= h].sum() for h in horizons])
    return np.exp(-np.exp(np.asarray(risk_new) - shift)[:, None] * baseline)


def ipcw(time, event, horizon, censoring):
    """Weights for 'event by the horizon' and 'event-free after it', given a censoring curve G(t-)."""
    time, event = np.asarray(time, float), np.asarray(event, int)
    had_event = (time <= horizon) & (event == 1)
    free = time > horizon
    # Everyone still followed just after the horizon stands in for those lost before it.
    after = censoring(np.nextafter(horizon, np.inf))
    return had_event / np.maximum(censoring(time), 1e-3), free / np.maximum(after, 1e-3)


def brier_terms(time, event, survival, horizon, censoring):
    """Each patient's squared error. Their mean is the Brier score."""
    event_weight, free_weight = ipcw(time, event, horizon, censoring)
    survival = np.asarray(survival, float)
    return event_weight * survival**2 + free_weight * (1 - survival) ** 2


def brier(time, event, survival, horizon, censoring):
    """Mean squared error of the predicted chance of being progression-free. 0.25 is a coin flip."""
    return float(brier_terms(time, event, survival, horizon, censoring).mean())


def auc_draws(time, event, risk, horizon, censoring, weights):
    """AUC at the horizon for each row of patient weights, such as bootstrap draws."""
    event_weight, free_weight = ipcw(time, event, horizon, censoring)
    risk = np.asarray(risk, float)
    cases, controls = event_weight > 0, free_weight > 0
    wins = (risk[cases][:, None] > risk[controls]) + 0.5 * (risk[cases][:, None] == risk[controls])
    w_cases, w_controls = weights[:, cases] * event_weight[cases], weights[:, controls]
    return ((w_cases @ wins) * w_controls).sum(1) / (w_cases.sum(1) * w_controls.sum(1))


def auc_at(time, event, risk, horizon, censoring):
    """Chance that a patient who progressed by the horizon was ranked above one who had not."""
    return float(auc_draws(time, event, risk, horizon, censoring, np.ones((1, len(time))))[0])


def kaplan_meier_at(time, event, horizon):
    """Observed share still progression-free at the horizon, allowing for censoring."""
    return float(kaplan_meier(time, event)(np.nextafter(horizon, np.inf)))


def calibration_table(time, event, survival, horizon, groups=5):
    """Predicted and observed share still progression-free, from the highest-risk group to the lowest."""
    time, event, survival = np.asarray(time, float), np.asarray(event, int), np.asarray(survival, float)
    group = pd.Series(survival).rank(method="first", pct=True).mul(groups).apply(np.ceil).astype(int).to_numpy()
    rows = [(g, survival[group == g].mean(), kaplan_meier_at(time[group == g], event[group == g], horizon))
            for g in range(1, groups + 1)]
    return pd.DataFrame(rows, columns=["group", "predicted", "observed"]).set_index("group")
