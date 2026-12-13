"""Read-only API on the same files as the dashboard.

Run from the project root:  python -m uvicorn api.main:app --port 8000
Documentation to try it out:  http://localhost:8000/docs
Keys and the rate limit: see api/security.py.
"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from api.schemas import Alert, AlertDetail, AlertPage, Complaint, Health, Issue, Status
from api.security import Guard

ARTIFACTS = Path(__file__).resolve().parents[1] / "data" / "artifacts"
YEAR_BIN = 4
DISCLAIMER = ("Learning and portfolio project. Alerts are statistical signals from public complaints and are not safety findings "
              "or legal advice.")

app = FastAPI(title="RecallRadar API", version="1.1.0", description=DISCLAIMER)
app.add_middleware(Guard)


@lru_cache
def table(name: str) -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS / f"{name}.parquet")


@lru_cache
def meta() -> dict:
    return json.loads((ARTIFACTS / "meta.json").read_text(encoding="utf-8"))


def to_alert(r) -> dict:
    known_years = r.year_group > 0
    return {"alert_id": r.alert_id, "make": r.make, "model": r.model, "year_from": r.year_group if known_years else None,
            "year_to": r.year_group + YEAR_BIN - 1 if known_years else None, "component": r.component_group, "issue_id": r.issue_id,
            "keywords": r.keywords.split(", "), "raised": r.alert_date.date(), "status": r.status, "reason": r.reason,
            "earlier_official_step": None if pd.isna(r.earlier_step) else r.earlier_step.date(), "complaints_3m": r.complaints_3m,
            "complaints_12m": r.complaints_12m, "severe_12m": r.severe_12m, "severity_score": round(r.severity_score, 1)}


@app.get("/health")
def health() -> Health:
    m = meta()
    return Health(status="ok", data_downloaded=m["data_downloaded"], last_complaint=m["last_complaint"],
                  alerts=len(table("alerts")), issues=len(table("issues")))


@app.get("/alerts")
def list_alerts(
    status: Status | None = None, make: str | None = None, model: str | None = None, component: str | None = None,
    only_new: Annotated[bool, Query(description="Leave out alerts that followed a recall or investigation")] = False,
    limit: Annotated[int, Query(ge=1, le=200)] = 20, offset: Annotated[int, Query(ge=0)] = 0,
) -> AlertPage:
    """Alerts, newest first, then most severe. Text filters ignore upper and lower case."""
    a = table("alerts")
    for column, value in (("status", status), ("make", make), ("model", model), ("component_group", component)):
        if value is not None:
            a = a[a[column].str.lower() == value.strip().lower()]
    if only_new:
        a = a[a["earlier_step"].isna()]
    a = a.sort_values(["alert_date", "severity_score", "alert_id"], ascending=[False, False, True])
    items = [Alert(**to_alert(r)) for r in a.iloc[offset:offset + limit].itertuples()]
    return AlertPage(total=len(a), items=items, disclaimer=DISCLAIMER)


@app.get("/alerts/{alert_id}", responses={404: {"description": "Unknown alert"}})
def get_alert(alert_id: str) -> AlertDetail:
    """One alert with up to three complaints received before it was raised."""
    a = table("alerts")
    a = a[a["alert_id"] == alert_id]
    if a.empty:
        raise HTTPException(404, f"No alert {alert_id}")
    ex = table("examples")
    ex = ex[ex["alert_id"] == alert_id].sort_values("received_date", ascending=False)
    evidence = [Complaint(nhtsa_id=r.odi_no, received=r.received_date.date(), extract=r.snippet) for r in ex.itertuples()]
    return AlertDetail(**to_alert(next(a.itertuples())), evidence=evidence, disclaimer=DISCLAIMER)


@app.get("/issues/{issue_id}", responses={404: {"description": "Unknown issue"}})
def get_issue(issue_id: str) -> Issue:
    """One group of similar complaints and every alert it raised."""
    i = table("issues")
    i = i[i["issue_id"] == issue_id]
    if i.empty:
        raise HTTPException(404, f"No issue {issue_id}")
    row, a = i.iloc[0], table("alerts")
    a = a[a["issue_id"] == issue_id].sort_values("alert_date", ascending=False)
    return Issue(issue_id=issue_id, component=row["component_group"], keywords=row["keywords"].split(", "), complaints=row["size"],
                 alerts=[Alert(**to_alert(r)) for r in a.itertuples()], disclaimer=DISCLAIMER)
