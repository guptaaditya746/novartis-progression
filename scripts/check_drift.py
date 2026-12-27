"""Does the drift alarm work? Compare patient groups we know differ with random halves that do not."""
from pathlib import Path

import numpy as np
import pandas as pd
from run_experiments import dataset

from novartis.drift import DriftReference
from novartis.features import feature_sets


def main():
    X, _, _, splits = dataset()
    X = X[feature_sets(X.columns)["history+ecog"]]
    rows = []
    for name, (old, new) in splits.items():
        if name.startswith("test on"):
            report = DriftReference().fit(X.iloc[old]).report(X.iloc[new])
            rows.append((name, (report["status"] == "alert").sum(), (report["status"] == "watch").sum(), report["psi"].max()))
    rng = np.random.default_rng(0)
    random = []
    for _ in range(200):
        order = rng.permutation(len(X))
        report = DriftReference().fit(X.iloc[order[:-400]]).report(X.iloc[order[-400:]])
        random.append(((report["status"] == "alert").sum(), (report["status"] == "watch").sum(), report["psi"].max()))
    rows.append(("random 400 patients (mean of 200)", *np.mean(random, axis=0)))
    table = pd.DataFrame(rows, columns=["new patients", "alert", "watch", "largest_psi"]).round(3)
    table.to_csv(Path(__file__).resolve().parents[1] / "reports/drift_check.csv", index=False)
    print(table.to_string(index=False))
    print("random draws with any alert:", np.mean([r[0] > 0 for r in random]))


if __name__ == "__main__":
    main()
