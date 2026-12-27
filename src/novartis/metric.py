"""Harrell's C-index: of all pairs we can order, how many did we order correctly?"""
import numpy as np


def cindex(time, event, risk):
    time, event, risk = np.asarray(time, float), np.asarray(event, bool), np.asarray(risk, float)
    if not np.isfinite(risk).all():
        raise ValueError("risk must be finite")
    t, r = time[event][:, None], risk[event][:, None]
    # A pair counts only if the patient who progressed did so before the other left observation.
    usable = (t < time) | ((t == time) & ~event)
    if not usable.any():
        raise ValueError("no comparable pairs")
    return float((((r > risk) + 0.5 * (r == risk)) * usable).sum() / usable.sum())


def competition_score(time, event, risk, study):
    """Mean of the C-index inside each study. Pairs across studies never count."""
    time, event, risk, study = map(np.asarray, (time, event, risk, study))
    return float(np.mean([cindex(time[study == s], event[study == s], risk[study == s]) for s in np.unique(study)]))
