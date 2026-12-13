"""Rules for the three master tables, written as Pandera schemas and checked after every ingestion.

A broken rule stops the pipeline with a list of every rule that failed and a few bad values. Dates and texts are checked
with plain checks instead of Pandera dtypes, because pandas 3 stores them as microseconds and as its own string type.
"""
import pandas as pd
import pandera.pandas as pa

from recallradar.utils.config import load_config

PERSONAL = {"vin", "city", "state", "dealer_name", "dealer_tel", "operator", "owner"}
_SPEC = load_config("config/components.yaml")
GROUP_SET = {g["name"] for g in _SPEC["groups"]} | {_SPEC["other"]}


def _text(nullable: bool = False, empty: bool = False, pattern: str | None = None, **kw) -> pa.Column:
    checks = [pa.Check(lambda s: s.map(lambda v: isinstance(v, str)), element_wise=False, name="is text")]
    if not empty:
        checks.append(pa.Check(lambda s: s.str.len() > 0, name="not empty"))
    if pattern:
        checks.append(pa.Check.str_matches(pattern))
    return pa.Column(None, checks=checks, nullable=nullable, **kw)


def _date(start: str, end: str, nullable: bool = False) -> pa.Column:
    return pa.Column(None, nullable=nullable, checks=[
        pa.Check(lambda s: pd.api.types.is_datetime64_any_dtype(s), element_wise=False, name="is a date"),
        pa.Check(lambda s: s.between(pd.Timestamp(start), pd.Timestamp(end)), name=f"between {start} and {end}")])


def _groups(column: str) -> pa.Check:
    return pa.Check(lambda s: s.str.split("|").map(lambda parts: set(parts) <= GROUP_SET), name=f"{column}: known component groups")


def _years(nullable: bool) -> pa.Column:
    return pa.Column("Int64", nullable=nullable, checks=pa.Check.in_range(1950, 2035))


def complaint_schema(cfg: dict) -> pa.DataFrameSchema:
    s = cfg["scope"]
    flags = {c: pa.Column(bool) for c in ("crash", "fire", "is_short", "is_english", "is_recall_notice", "mentions_campaign", "is_duplicate")}
    return pa.DataFrameSchema({
        "complaint_id": _text(), "odi_no": _text(pattern=r"^\d+$", unique=True),
        "received_date": _date(s["received_from"], s["received_to"]),
        "incident_date": _date("1950-01-01", s["received_to"], nullable=True),
        "make": _text(), "model": _text(), "model_year": _years(nullable=True),
        "component_raw": _text(empty=True), "component_group": pa.Column(None, checks=pa.Check.isin(sorted(GROUP_SET))),
        "component_groups": pa.Column(None, checks=_groups("component_groups")), "text": _text(empty=True),
        "injured": pa.Column("int16", checks=pa.Check.in_range(0, 999)), "deaths": pa.Column("int16", checks=pa.Check.in_range(0, 999)), **flags},
        checks=[pa.Check(lambda d: (d["incident_date"].isna() | (d["incident_date"] <= d["received_date"])).all(),
                         name="no incident after its complaint"),
                pa.Check(lambda d: (d["model_year"].isna() | (d["model_year"] <= d["received_date"].dt.year + 2)).all(),
                         name="model year at most two years after the complaint")],
        strict=True, name="complaints")


def recall_schema(cfg: dict) -> pa.DataFrameSchema:
    return pa.DataFrameSchema({
        "campaign_no": _text(pattern=r"^\d{2}[A-Z][0-9A-Z]{6}$"), "make": _text(), "model": _text(),
        "year_from": _years(nullable=True), "year_to": _years(nullable=True),
        "component_groups": pa.Column(None, checks=_groups("component_groups")),
        "recall_date": _date(cfg["scope"]["received_from"], "2100-01-01"), "component_raw": _text(empty=True),
        "influenced_by": _text(empty=True), "units_affected": pa.Column("int64", checks=pa.Check.ge(0)), "defect_text": _text(empty=True)},
        checks=[pa.Check(lambda d: ~d.duplicated(["campaign_no", "make", "model"]), name="one row per campaign, make and model"),
                pa.Check(lambda d: (d["year_from"] <= d["year_to"]).fillna(True), name="year ranges are ordered")],
        strict=True, name="recalls")


def investigation_schema(cfg: dict) -> pa.DataFrameSchema:
    return pa.DataFrameSchema({
        "investigation_id": _text(pattern=r"^[A-Z]{2}\d{5}$"), "make": _text(), "model": _text(),
        "year_from": _years(nullable=True), "year_to": _years(nullable=True),
        "component_groups": pa.Column(None, checks=_groups("component_groups")),
        "open_date": _date(cfg["scope"]["received_from"], "2100-01-01"), "component_raw": _text(empty=True),
        "campaign_no": _text(empty=True), "subject": _text()},
        checks=[pa.Check(lambda d: ~d.duplicated(["investigation_id", "make", "model"]), name="one row per investigation, make and model")],
        strict=True, name="investigations")


def problems(df: pd.DataFrame, schema: pa.DataFrameSchema) -> list[str]:
    """Every rule the table breaks, as short lines; empty when the table is fine."""
    try:
        schema.validate(df, lazy=True)
        return []
    except pa.errors.SchemaErrors as err:
        cases = err.failure_cases
        out = []
        for (column, check), part in cases.groupby(["column", "check"], dropna=False, sort=False):
            examples = ", ".join(map(str, part["failure_case"].dropna().astype(str).unique()[:3]))
            out.append(f"{schema.name}.{column if pd.notna(column) else '(table)'}: {check} ({len(part):,} rows; e.g. {examples})")
        return out


def check_master(complaints: pd.DataFrame, recalls: pd.DataFrame, investigations: pd.DataFrame, cfg: dict) -> int:
    """Raise ValueError listing every broken rule. Returns the number of rules that were checked."""
    found = [f"personal column {c}" for t in (complaints, recalls, investigations) for c in t if c.lower() in PERSONAL]
    pairs = ((complaints, complaint_schema(cfg)), (recalls, recall_schema(cfg)), (investigations, investigation_schema(cfg)))
    for df, schema in pairs:
        found += problems(df, schema)
    if found:
        raise ValueError("Master tables break these rules:\n  " + "\n  ".join(found))
    return sum(len(s.columns) + len(s.checks) for _, s in pairs)
