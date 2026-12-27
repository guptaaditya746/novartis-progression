"""Do new patients look like the training patients? Population Stability Index (PSI) per feature.

Rule of thumb: below 0.1 is stable, 0.1-0.25 deserves a look, above 0.25 is a real change.
PSI needs no outcomes, which matters here: progression is only known months later.
"""
import numpy as np
import pandas as pd

WATCH, ALERT = 0.1, 0.25
MIN_PATIENTS = 100  # below this, PSI is mostly sampling noise


def bin_shares(values, edges):
    """Share of patients in each bin. Missing is its own bin: a field nobody records any more is drift too."""
    values = np.asarray(values, float)
    missing = np.isnan(values)
    counts = np.bincount(np.searchsorted(edges, values[~missing], side="left"), minlength=len(edges) + 1)
    return np.append(counts, missing.sum()) / len(values)


def psi(expected, actual, floor=0.005):
    expected, actual = np.maximum(expected, floor), np.maximum(actual, floor)
    return float(((actual - expected) * np.log(actual / expected)).sum())


class DriftReference:
    """Stores bin edges and shares only, never patient rows."""

    def fit(self, X, bins=5):
        self.edges = {c: np.unique(X[c].dropna().quantile(np.linspace(0, 1, bins + 1)[1:-1])) for c in X}
        self.shares = {c: bin_shares(X[c], self.edges[c]) for c in X}
        return self

    def report(self, X):
        if len(X) < MIN_PATIENTS:
            raise ValueError(f"need at least {MIN_PATIENTS} patients to measure drift, got {len(X)}")
        scores = pd.Series({c: psi(self.shares[c], bin_shares(X[c], self.edges[c])) for c in self.edges})
        status = np.select([scores >= ALERT, scores >= WATCH], ["alert", "watch"], "stable")
        return pd.DataFrame({"psi": scores, "status": status}).sort_values("psi", ascending=False)
