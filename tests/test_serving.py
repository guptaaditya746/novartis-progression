import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from novartis.api import Patient, app, to_tables
from novartis.data import ID, load_split
from novartis.drift import DriftReference
from novartis.metric import cindex
from novartis.serving import RiskService
from novartis.synthetic import make_split, write_split
from novartis.tracking import log_stage

PATIENT = {"age_group": 3, "stage_initial": 4, "stage_initial_day": -900, "menopausal_status": 2, "grade": 2,
           "metastatic": 1, "locally_advanced": 0, "metaloc": [1, 0, 0, 1, 0, 0], "recstatus": [1, None, 0],
           "therapy": [0, 1, 0, 0, 0], "ecog_visits": [{"day": 0, "ecog": 0}, {"day": 60, "ecog": 1}],
           "prior_drugs": [{"drug_class": 2, "start_day": -800, "end_day": -300, "setting": 1, "stop_reason": 1}],
           "prior_surgeries": 1}


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    write_split(folder)
    return RiskService("test").fit(*load_split(folder, "train"))


@pytest.fixture(scope="module")
def client(service, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(service, path)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NOVARTIS_MODEL", str(path))
        with TestClient(app) as running:
            yield running


def test_pipeline_learns_the_synthetic_signal(service):
    patients, tables = make_split(seed=1)
    assert cindex(patients["PROGRESSDAY"], patients["PROGRESS"], service.predict(patients, tables)) > 0.6


def test_prediction_does_not_depend_on_other_patients(service):
    patients, tables = make_split(n=20, seed=2)
    together = service.predict(patients, tables)
    first = patients.iloc[[0]]
    alone = service.predict(first, {k: t[t[ID] == first[ID].iloc[0]] for k, t in tables.items()})
    assert alone[0] == pytest.approx(together[0], abs=1e-6)


def test_request_becomes_the_expected_features(service):
    row = service.features(*to_tables([Patient(**PATIENT)])).iloc[0]
    assert (row["ecog_base"], row["ecog_last"], row["ecog_change"]) == (0, 1, 1)
    assert (row["n_meta_sites"], row["n_prior_med"], row["n_prior_surgery"], row["n_prior_rad"]) == (2, 1, 1, 0)
    assert row["prior_med_progressed"] == 1 and np.isnan(row["RECSTATUS2"])
    assert row["log_days_since_med_end"] == pytest.approx(np.log1p(300))


def test_predict_endpoint(client):
    bare = {k: v for k, v in PATIENT.items() if k not in ("ecog_visits", "prior_drugs", "prior_surgeries")}
    response = client.post("/predict", json={"patients": [PATIENT, bare]})
    assert response.status_code == 200
    assert all(0 <= r <= 1 for r in response.json()["risk"])
    assert client.get("/health").json()["trained_on"] == 300


@pytest.mark.parametrize("change", [
    {"ecog_visits": [{"day": 100, "ecog": 1}]},  # information from the future
    {"age_group": 9},
    {"metaloc": [1, 0]},
    {"age": 60},  # unknown field
])
def test_bad_requests_are_rejected(client, change):
    assert client.post("/predict", json={"patients": [{**PATIENT, **change}]}).status_code == 422


def test_drift_endpoint(client):
    assert client.post("/drift", json={"patients": [PATIENT]}).status_code == 422  # too few to judge
    result = client.post("/drift", json={"patients": [PATIENT] * 150}).json()
    assert result["drifted"] and "AGEGROUP" in result["features"]


def test_drift_flags_changes_but_not_similar_patients():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=1000), "b": rng.normal(size=1000)})
    new = pd.DataFrame({"a": rng.normal(size=1000), "b": np.where(rng.random(1000) < 0.4, np.nan, rng.normal(size=1000))})
    status = DriftReference().fit(X).report(new)["status"]
    assert status["a"] == "stable" and status["b"] == "alert"


def test_tracking_logs_one_run_per_model(tmp_path):
    from mlflow import MlflowClient

    pd.DataFrame({"cv": [0.6, 0.7]}, index=["cox | all", "xgb | all"]).to_csv(tmp_path / "demo_summary.csv")
    pd.DataFrame({"cox | all": [0.6], "xgb | all": [0.7]}, index=["fold 00"]).to_csv(tmp_path / "demo_scores.csv")
    uri = f"sqlite:///{tmp_path / 'test.db'}"
    assert log_stage("demo", tmp_path, uri) == 2
    client = MlflowClient(uri)
    runs = client.search_runs([client.get_experiment_by_name("novartis-progression").experiment_id])
    assert {r.data.params["model"]: r.data.metrics["cv"] for r in runs} == {"cox": 0.6, "xgb": 0.7}


def test_service_refuses_late_records_and_candidate_features_run():
    from novartis.features import candidate_features
    from novartis.synthetic import make_split

    patients, tables = make_split(120, seed=5)
    table, groups = candidate_features(patients, tables)
    assert len(table) == 120 and set(sum(groups.values(), [])) == set(table.columns)
    service = RiskService("test").fit(patients, tables)
    tables["ECOG"].iloc[0, tables["ECOG"].columns.get_loc("ECOGDAY")] = 400
    with pytest.raises(ValueError, match="leakage"):
        service.predict(patients, tables)
