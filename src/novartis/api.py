"""HTTP API. Run: NOVARTIS_MODEL=artifacts/model.joblib uvicorn novartis.api:app

Research demo only, not a medical device.
"""
import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .data import DAY_COLUMNS, ID, LANDMARK
from .synthetic import VISIT_COLUMNS

Day = Annotated[int, Field(le=LANDMARK, description="Days from treatment start. Later than day 99 is rejected.")]
Flag = Literal[0, 1]
Count = Annotated[int, Field(ge=0)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt field is an error, not a silent missing value


class EcogVisit(Strict):
    day: Day
    ecog: Annotated[int, Field(ge=0, le=4)]


class PriorDrug(Strict):
    drug_class: Annotated[int, Field(ge=1, le=6)]
    start_day: Day | None = None
    end_day: Day | None = None
    setting: Literal[1, 2, 3] | None = None
    stop_reason: Literal[1, 2] | None = None


class Patient(Strict):
    """Field meanings follow the competition's data description. Masked columns stay masked."""

    age_group: Annotated[int, Field(ge=1, le=5)]
    stage_initial: Annotated[int, Field(ge=0, le=8)] | None = None
    stage_initial_day: Annotated[int, Field(le=0)]
    menopausal_status: Literal[1, 2] | None = None
    grade: Literal[1, 2, 3, 4, 99] | None = None
    metastatic: Flag | None = None
    locally_advanced: Flag | None = None
    metaloc: Annotated[list[Flag], Field(min_length=6, max_length=6)]
    recstatus: Annotated[list[Flag | None], Field(min_length=3, max_length=3)]
    therapy: Annotated[list[Flag], Field(min_length=5, max_length=5)]
    dose_action: Literal[1, 2] | None = None
    serious_adverse_events: Count = 0
    severe_adverse_events: Count = 0
    medical_history_items: Count = 0
    other_medications: Count = 0
    ecog_visits: list[EcogVisit] = []
    prior_drugs: list[PriorDrug] = []
    prior_radiotherapies: Annotated[int, Field(ge=0, le=100)] = 0
    prior_surgeries: Annotated[int, Field(ge=0, le=100)] = 0


class PredictRequest(Strict):
    patients: Annotated[list[Patient], Field(min_length=1, max_length=1000)]


def to_tables(patients):
    """Rebuild the training tables, so requests pass through the same feature code."""
    ids = [str(i) for i in range(len(patients))]
    static = pd.DataFrame([{
        ID: i, "AGEGROUP": p.age_group, "STAGEINIT": p.stage_initial, "STAGEINITDAY": p.stage_initial_day,
        "MENOSTAT": p.menopausal_status, "HISTGRAD": p.grade, "META": p.metastatic, "LOC": p.locally_advanced,
        "AEACNRIB": p.dose_action, "SAECOUNT": p.serious_adverse_events, "CTCCOUNT": p.severe_adverse_events,
        "MHCOUNT": p.medical_history_items, "CMCOUNT": p.other_medications,
        **{f"METALOC{k}": v for k, v in enumerate(p.metaloc, 1)},
        **{f"RECSTATUS{k}": v for k, v in enumerate(p.recstatus, 1)},
        **{f"THERAPY{k}": v for k, v in enumerate(p.therapy, 1)},
    } for i, p in zip(ids, patients, strict=True)])
    numeric = static.columns.drop(ID)
    static[numeric] = static[numeric].astype(float)

    def table(columns, rows=()):
        frame = pd.DataFrame(list(rows), columns=[ID, *columns])
        return frame.astype({ID: str, **{c: float for c in columns}})

    pairs = list(zip(ids, patients, strict=True))
    tables = {name: table([*DAY_COLUMNS[name], *values]) for name, values in VISIT_COLUMNS.items()}
    tables["ECOG"] = table(["ECOGDAY", "ECOG"], [(i, v.day, v.ecog) for i, p in pairs for v in p.ecog_visits])
    tables["PriorMED"] = table(
        ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDREAS"],
        [(i, d.drug_class, d.start_day, d.end_day, d.setting, d.stop_reason) for i, p in pairs for d in p.prior_drugs])
    tables["PriorRAD"] = table(["RADIOSTARTDAY"], [(i, None) for i, p in pairs for _ in range(p.prior_radiotherapies)])
    tables["PriorSUR"] = table(["SURGERYDAY"], [(i, None) for i, p in pairs for _ in range(p.prior_surgeries)])
    return static, tables


@asynccontextmanager
async def lifespan(app):
    # joblib files can run code when loaded, so only ever point this at a model you trained yourself.
    app.state.service = joblib.load(os.environ.get("NOVARTIS_MODEL", "artifacts/model.joblib"))
    yield


app = FastAPI(title="Progression risk (research demo)", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    service = request.app.state.service
    return {"status": "ok", "model_version": service.version, "trained_on": service.n_train}


@app.post("/predict")
def predict(body: PredictRequest, request: Request):
    service = request.app.state.service
    risk = service.predict(*to_tables(body.patients))
    return {"model_version": service.version, "risk": [round(float(r), 4) for r in risk],
            "meaning": "0-1, higher = earlier progression than more of the training patients. Not a probability."}


@app.post("/drift")
def drift(body: PredictRequest, request: Request):
    service = request.app.state.service
    try:
        report = service.drift.report(service.features(*to_tables(body.patients)))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    changed = report[report["status"] != "stable"]
    return {"drifted": bool((report["status"] == "alert").any()),
            "features": {name: {"psi": round(row.psi, 3), "status": row.status} for name, row in changed.iterrows()}}
