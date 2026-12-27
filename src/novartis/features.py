"""One row per patient, built only from that patient's own records up to day 99.

Nothing here is learned from the data (no means, no imputation), so building
features before the cross-validation split cannot leak. Anything that must be
learned lives in models.py and is fitted inside each fold.
"""
import numpy as np
import pandas as pd

from .data import ID

UNKNOWN_GRADE = 99


def baseline_last_change(table, day, value, name):
    """Baseline = last value up to day 0 (else the first one). Change = last - baseline.

    Change stays missing when there is no second visit: 'not measured again'
    is different from 'did not change'.
    """
    rows = table[[ID, day, value]].dropna().groupby([ID, day], as_index=False)[value].median()
    rows = rows.sort_values([ID, day])
    first = rows.drop_duplicates(ID).set_index(ID)
    before = rows[rows[day] <= 0].drop_duplicates(ID, keep="last").set_index(ID)
    last = rows.drop_duplicates(ID, keep="last").set_index(ID)
    base = before.reindex(first.index).combine_first(first)
    change = (last[value] - base[value]).where(last[day] > base[day])
    return pd.DataFrame({f"{name}_base": base[value], f"{name}_last": last[value], f"{name}_change": change})


def static_features(patients):
    p = patients.set_index(ID)
    sites = [f"METALOC{i}" for i in range(1, 7)]
    out = p[["AGEGROUP", "STAGEINIT", "META", "LOC", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", *sites]].copy()
    out["postmenopausal"] = p["MENOSTAT"].map({1: 0.0, 2: 1.0})
    out["grade"] = p["HISTGRAD"].where(p["HISTGRAD"] != UNKNOWN_GRADE)
    out["n_meta_sites"] = p[sites].sum(axis=1)
    out["de_novo"] = (p["STAGEINIT"] == 8).astype(float)
    out["log_days_since_dx"] = np.log1p((-p["STAGEINITDAY"]).clip(lower=0))
    out["dose_action_1"] = (p["AEACNRIB"] == 1).astype(float)
    out["dose_action_2"] = (p["AEACNRIB"] == 2).astype(float)
    # THERAPY5 is all zero in train, so no model can learn from it.
    out = out.join(p[[f"THERAPY{i}" for i in range(1, 5)]])
    for column in ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]:
        out[f"log_{column}"] = np.log1p(p[column])
    return out.astype(float)


def prior_treatment_features(index, tables):
    med, rad, sur = tables["PriorMED"], tables["PriorRAD"], tables["PriorSUR"]
    out = pd.DataFrame(index=index)
    out["n_prior_med"] = med.groupby(ID).size()
    out["n_prior_med_classes"] = med.groupby(ID)["PTMEDNAM"].nunique()
    # Setting 3 ("other") = not adjuvant or neoadjuvant, i.e. likely for advanced disease.
    out["prior_med_other_setting"] = (med["PTMEDSET"] == 3).groupby(med[ID]).max()
    out["prior_med_progressed"] = (med["PTMEDREAS"] == 1).groupby(med[ID]).max()
    out["n_prior_rad"] = rad.groupby(ID).size()
    out["n_prior_surgery"] = sur.groupby(ID).size()
    # No rows means no confirmed prior treatment, so 0 is the right value here.
    out = out.astype(float).fillna(0.0)
    out["log_days_since_med_end"] = np.log1p((-med.groupby(ID)["PTMEDENDDAY"].max()).clip(lower=0))
    return out


def longitudinal_features(tables):
    parts = [baseline_last_change(tables["ECOG"], "ECOGDAY", "ECOG", "ecog")]
    parts += [baseline_last_change(tables["QS1"], "QSDAY", f"SCORE{i}", f"qol{i}") for i in (1, 2, 3)]
    parts += [baseline_last_change(tables["QS2"], "QSDAY", f"SCORE{i}", f"qol{i}") for i in (4, 5)]
    parts += [
        baseline_last_change(tables["VS"], "VSTESTDAY", column, name)
        for column, name in [("WEIGHT", "weight"), ("HRTRATE", "pulse"), ("SYSBP", "sysbp")]
    ]
    parts += [baseline_last_change(tables["ECG"], "ECGDAY", "QTCFTIME", "qtcf")]
    out = pd.concat(parts, axis=1)
    out["weight_pct_change"] = out["weight_change"] / out["weight_base"]
    return out.drop(columns="weight_change")


def build_features(patients, tables):
    static = static_features(patients)
    prior = prior_treatment_features(static.index, tables)
    visits = longitudinal_features(tables).reindex(static.index)
    return pd.concat([static, prior, visits], axis=1)


def feature_sets(columns):
    """Named groups for ablations."""
    visits = [c for c in columns if c.endswith(("_base", "_last", "_change"))]
    ecog = [c for c in visits if c.startswith("ecog")]
    history = [c for c in columns if c not in visits]
    return {"ecog": ecog, "history": history, "history+ecog": history + ecog, "all": list(columns)}
