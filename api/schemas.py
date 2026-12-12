"""Response models of the API. FastAPI builds the documentation at /docs from them."""
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["open", "confirmed", "not confirmed"]


class Health(BaseModel):
    status: str
    data_downloaded: date
    last_complaint: date
    alerts: int
    issues: int


class Alert(BaseModel):
    alert_id: str
    make: str
    model: str
    year_from: int | None = Field(description="First model year of the group; null when unknown")
    year_to: int | None
    component: str
    issue_id: str
    keywords: list[str] = Field(description="Typical words in the complaints")
    raised: date
    status: Status = Field(description="open: raised in the last 12 months, outcome unknown")
    reason: Literal["ranking", "fast growth"] = Field(description="Why it was raised: rank by the learned model, or one of the fastest growing problems")
    earlier_official_step: date | None = Field(
        description="Latest recall or investigation on the same vehicle and component in the year before. "
                    "If set, the warning may repeat a known problem.")
    complaints_3m: int
    complaints_12m: int
    severe_12m: int = Field(description="Complaints with a crash, fire, injury or death")
    severity_score: float = Field(ge=0, le=100)


class AlertPage(BaseModel):
    total: int = Field(description="Number of alerts that match the filters")
    items: list[Alert]
    disclaimer: str


class Complaint(BaseModel):
    nhtsa_id: str
    received: date
    extract: str


class AlertDetail(Alert):
    evidence: list[Complaint]
    disclaimer: str


class Issue(BaseModel):
    issue_id: str
    component: str
    keywords: list[str]
    complaints: int = Field(description="Complaints assigned to this issue, all vehicles")
    alerts: list[Alert] = Field(description="Newest first")
    disclaimer: str
