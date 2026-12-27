"""Load the competition tables and fail loudly if an assumption is broken."""
from pathlib import Path

import pandas as pd

ID = "USUBJID"
LANDMARK = 99  # features may only use days <= 99
DAY_COLUMNS = {
    "VS": ["VSTESTDAY"],
    "ECOG": ["ECOGDAY"],
    "ECG": ["ECGDAY"],
    "QS1": ["QSDAY"],
    "QS2": ["QSDAY"],
    "PriorMED": ["PTMEDSTARTDAY", "PTMEDENDDAY"],
    "PriorRAD": ["RADIOSTARTDAY", "RADIOENDDAY"],
    "PriorSUR": ["SURGERYDAY"],
}


def load_split(root, split, drop_invalid=False):
    """Return (patients, tables) for split 'train' or 'test'.

    Training stops on any broken assumption. Scoring uses drop_invalid=True, so an
    unexpected row in the hidden data is ignored (never used) instead of crashing the run.
    """
    root = Path(root)
    patients = pd.read_csv(root / f"{split}.csv")
    tables = {name: pd.read_csv(root / split / f"{name}.csv") for name in DAY_COLUMNS}
    if drop_invalid:
        tables = {name: drop_invalid_rows(name, table, patients) for name, table in tables.items()}
    validate(patients, tables)
    return patients, tables


def drop_invalid_rows(name, table, patients):
    keep = table[ID].isin(patients[ID]) & ~(table[DAY_COLUMNS[name]] > LANDMARK).any(axis=1)
    if not keep.all():
        print(f"{name}: ignored {(~keep).sum()} rows after day {LANDMARK} or without a patient")
    return table[keep]


def validate(patients, tables, partial=False):
    """Raise on broken keys or records after day 99. partial=True allows tables without every day column (the API)."""
    if patients[ID].duplicated().any():
        raise ValueError("patient table must have one row per patient")
    for name, table in tables.items():
        orphans = ~table[ID].isin(patients[ID])
        if orphans.any():
            raise ValueError(f"{name}: {orphans.sum()} rows have no matching patient")
        for column in DAY_COLUMNS[name]:
            if partial and column not in table:
                continue
            late = table[column] > LANDMARK
            if late.any():
                raise ValueError(f"{name}.{column}: {late.sum()} rows after day {LANDMARK} (leakage)")
