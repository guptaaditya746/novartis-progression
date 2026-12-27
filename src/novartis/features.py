"""One row per patient, built only from that patient's own records up to day 99.

Nothing here is learned from the data (no means, no imputation), so building
features before the cross-validation split cannot leak. Anything that must be
learned lives in models.py and is fitted inside each fold.
"""
import numpy as np
import pandas as pd

from .data import ID, LANDMARK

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


def candidate_features(patients, tables):
    """Extra ideas, grouped for ablation. Returns (table, {group: columns}). None is used unless it earns its place."""
    p = patients.set_index(ID)
    visits = longitudinal_features(tables).reindex(p.index)
    groups = {
        "quality of life, last": visits[[f"qol{i}_last" for i in range(1, 6)]],
        "quality of life, change": visits[[f"qol{i}_change" for i in range(1, 6)]],
        "weight": visits[["weight_last", "weight_pct_change"]],
        "pulse and blood pressure": visits[["pulse_last", "pulse_change", "sysbp_last", "sysbp_change"]],
        "ECG QTcF": visits[["qtcf_last", "qtcf_change"]],
    }

    ecog = tables["ECOG"].groupby(ID)["ECOG"]
    groups["ECOG detail"] = pd.DataFrame({"ecog_max": ecog.max(), "ecog_mean": ecog.mean(),
                                          "ecog_spread": ecog.max() - ecog.min()})

    med = tables["PriorMED"]
    by_patient = med[ID]
    length = (med["PTMEDENDDAY"] - med["PTMEDSTARTDAY"]).clip(lower=0)
    groups["prior drug detail"] = pd.DataFrame({
        "longest_prior_drug": np.log1p(length.groupby(by_patient).max()),
        "n_prior_progressed": (med["PTMEDREAS"] == 1).groupby(by_patient).sum(),
        "worst_prior_response": med.groupby(ID)["PTMEDBRESP"].max(),
        "n_adjuvant": (med["PTMEDSET"] == 1).groupby(by_patient).sum(),
    }).reindex(p.index)
    counts = ["n_prior_progressed", "n_adjuvant"]
    groups["prior drug detail"][counts] = groups["prior drug detail"][counts].fillna(0)
    first_start = med.groupby(ID)["PTMEDSTARTDAY"].min()
    groups["timing"] = pd.DataFrame({
        "log_days_since_first_drug": np.log1p((-first_start).clip(lower=0)),
        "log_days_since_surgery": np.log1p((-tables["PriorSUR"].groupby(ID)["SURGERYDAY"].max()).clip(lower=0)),
        "early_stage_dx_within_2y": ((p["STAGEINITDAY"] > -730) & (p["STAGEINIT"] < 8)).astype(float)
        .where(p["STAGEINIT"].notna() & p["STAGEINITDAY"].notna()),
    })

    # How many different masked codes appear. Every code is treated alike; none is singled out or interpreted.
    breadth = {name: (p.filter(regex=f"^{prefix}_") > 0).sum(axis=1).astype(float)
               for name, prefix in [("sae_kinds", "SAESOC"), ("ctc_kinds", "CTCSOC"),
                                    ("mh_kinds", "MHSOC"), ("cm_kinds", "CMATC")]}
    groups["breadth of codes"] = pd.DataFrame(breadth)

    table = pd.concat([g.reindex(p.index) for g in groups.values()], axis=1).astype(float)
    return table, {name: list(g.columns) for name, g in groups.items()}


BASE_GROUPS = {
    "metastasis sites": ["META", "LOC", "n_meta_sites", *[f"METALOC{i}" for i in range(1, 7)]],
    "receptors and grade": ["RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "grade"],
    "diagnosis": ["STAGEINIT", "de_novo", "log_days_since_dx"],
    "age and menopause": ["AGEGROUP", "postmenopausal"],
    "current therapy": [f"THERAPY{i}" for i in range(1, 5)],
    "dose action": ["dose_action_1", "dose_action_2"],
    "event and drug counts": ["log_SAECOUNT", "log_CTCCOUNT", "log_MHCOUNT", "log_CMCOUNT"],
    "prior drugs": ["n_prior_med", "n_prior_med_classes", "prior_med_other_setting", "prior_med_progressed",
                    "log_days_since_med_end"],
    "prior surgery and radiation": ["n_prior_rad", "n_prior_surgery"],
    "ECOG": ["ecog_base", "ecog_last", "ecog_change"],
}


def visit_path_features(patients, tables):
    """When was the patient seen, and are they getting worse? Returns (table, {group: columns}). Days 0 to 99 only."""
    index = patients.set_index(ID).index
    days = pd.concat([tables[name][[ID, column]].set_axis([ID, "day"], axis=1) for name, column in
                      [("VS", "VSTESTDAY"), ("ECOG", "ECOGDAY"), ("ECG", "ECGDAY"), ("QS1", "QSDAY"), ("QS2", "QSDAY")]])
    days = days[days["day"].between(0, LANDMARK)].drop_duplicates().sort_values([ID, "day"])
    by_patient = days.groupby(ID)["day"]
    gaps = by_patient.diff()
    pattern = pd.DataFrame({
        "n_visit_days": by_patient.size(),
        "last_visit_day": by_patient.max(),
        "longest_gap": gaps.groupby(days[ID]).max(),
        "visits_last_30_days": (days["day"] > LANDMARK - 30).groupby(days[ID]).sum(),
        "n_ecg_days": tables["ECG"].query("ECGDAY >= 0").groupby(ID)["ECGDAY"].nunique(),
        "n_ecog_days": tables["ECOG"].query("ECOGDAY >= 0").groupby(ID)["ECOGDAY"].nunique(),
    }).reindex(index)
    # No visit at all is a real 0 for counts. The last day and the longest gap stay missing.
    counts = ["n_visit_days", "visits_last_30_days", "n_ecg_days", "n_ecog_days"]
    pattern[counts] = pattern[counts].fillna(0)

    def slope(table, day, value):
        """Change per 30 days by a straight line through all visits. Missing with fewer than two days."""
        rows = table[[ID, day, value]].dropna().groupby([ID, day], as_index=False)[value].median()
        x = rows[day] - rows.groupby(ID)[day].transform("mean")
        y = rows[value] - rows.groupby(ID)[value].transform("mean")
        spread = (x**2).groupby(rows[ID]).sum()
        return 30 * (x * y).groupby(rows[ID]).sum() / spread.where(spread > 0)

    visits = longitudinal_features(tables).reindex(index)
    worse = pd.DataFrame({
        "weight_slope": slope(tables["VS"], "VSTESTDAY", "WEIGHT") / visits["weight_base"],
        "ecog_slope": slope(tables["ECOG"], "ECOGDAY", "ECOG"),
        "pulse_slope": slope(tables["VS"], "VSTESTDAY", "HRTRATE"),
        "sysbp_slope": slope(tables["VS"], "VSTESTDAY", "SYSBP"),
    }).reindex(index)
    # Signs of decline whose direction is known. Missing counts as "not seen", so the number of signs is a lower bound.
    worse["signs_of_decline"] = ((visits["ecog_change"] > 0).astype(float) + (visits["weight_pct_change"] < -0.03)
                                 + (visits["pulse_change"] > 10) + (visits["sysbp_change"] < -15))
    table = pd.concat([pattern, worse], axis=1).astype(float)
    return table, {"visit pattern": list(pattern), "getting worse": list(worse)}
