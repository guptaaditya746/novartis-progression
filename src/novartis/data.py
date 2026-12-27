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


def load_split(root, split):
    """Return (patients, tables) for split 'train' or 'test'."""
    root = Path(root)
    patients = pd.read_csv(root / f"{split}.csv")
    tables = {name: pd.read_csv(root / split / f"{name}.csv") for name in DAY_COLUMNS}
    validate(patients, tables)
    return patients, tables


def validate(patients, tables):
    if patients[ID].duplicated().any():
        raise ValueError("patient table must have one row per patient")
    for name, table in tables.items():
        orphans = ~table[ID].isin(patients[ID])
        if orphans.any():
            raise ValueError(f"{name}: {orphans.sum()} rows have no matching patient")
        for column in DAY_COLUMNS[name]:
            late = table[column] > LANDMARK
            if late.any():
                raise ValueError(f"{name}.{column}: {late.sum()} rows after day {LANDMARK} (leakage)")
