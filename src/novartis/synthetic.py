"""Made-up patients with the real column names. Used by CI, the Docker check and the API demo.

Only the schema and value ranges follow the public data description. No real record is used.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DAY_COLUMNS, ID

VISIT_COLUMNS = {
    "VS": ["WEIGHT", "HRTRATE", "SYSBP"], "ECG": ["QTCFTIME"], "ECOG": ["ECOG"],
    "QS1": ["SCORE1", "SCORE2", "SCORE3"], "QS2": ["SCORE4", "SCORE5"],
}


def make_split(n=300, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"synthetic-{seed}-{i:05d}" for i in range(n)]
    p = pd.DataFrame({ID: ids, "STUDYTYPE": 2, "AGEGROUP": rng.integers(1, 6, n), "MENOSTAT": rng.integers(1, 3, n),
                      "STAGEINIT": rng.integers(1, 9, n), "STAGEINITDAY": -rng.integers(0, 5000, n),
                      "HISTGRAD": rng.choice([1, 2, 3, 99], n), "AEACNRIB": rng.choice([1, 2, np.nan], n),
                      "META": rng.integers(0, 2, n), "LOC": rng.integers(0, 2, n)})
    for i in range(1, 7):
        p[f"METALOC{i}"] = rng.integers(0, 2, n)
    for i in range(1, 4):
        p[f"RECSTATUS{i}"] = rng.choice([0, 1, np.nan], n, p=[0.45, 0.45, 0.1])
    for i in range(1, 6):
        p[f"THERAPY{i}"] = rng.integers(0, 2, n)
    for column in ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]:
        p[column] = rng.poisson(2, n)

    tables = {}
    for name, values in VISIT_COLUMNS.items():
        rows = pd.DataFrame({ID: np.repeat(ids, 3), DAY_COLUMNS[name][0]: np.tile([0, 30, 60], n)})
        for column in values:
            rows[column] = rng.integers(0, 3, len(rows)) if column == "ECOG" else rng.normal(70, 10, len(rows))
        tables[name] = rows
    some = rng.choice(ids, n)  # some patients have several prior treatments, some none
    end = -rng.integers(1, 1000, n)
    tables["PriorMED"] = pd.DataFrame({ID: some, "PTMEDNAM": rng.integers(1, 7, n), "PTMEDSTARTDAY": end - 200,
                                       "PTMEDENDDAY": end, "PTMEDSET": rng.integers(1, 4, n), "PTMEDREAS": rng.integers(1, 3, n),
                                       "PTMEDBRESP": rng.integers(1, 6, n)})
    tables["PriorRAD"] = pd.DataFrame({ID: some, "RADIOSTARTDAY": end - 30, "RADIOENDDAY": end})
    tables["PriorSUR"] = pd.DataFrame({ID: some, "SURGERYDAY": end})

    # A known signal, so tests can check that the pipeline learns something.
    risk = 0.8 * p["METALOC1"] + 0.3 * p["AGEGROUP"]
    days = 100 + rng.exponential(900 * np.exp(-(risk - risk.mean())))
    lost = 100 + rng.exponential(1500, n)
    p["PROGRESS"] = (days <= lost).astype(int)
    p["PROGRESSDAY"] = np.ceil(np.minimum(days, lost))
    return p, tables


def write_split(root, n=300, seed=0):
    patients, tables = make_split(n, seed)
    root = Path(root)
    (root / "train").mkdir(parents=True, exist_ok=True)
    patients.to_csv(root / "train.csv", index=False)
    for name, table in tables.items():
        table.to_csv(root / "train" / f"{name}.csv", index=False)
