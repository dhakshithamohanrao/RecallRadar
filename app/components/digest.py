"""Pro phase 6: the monthly digest and the counts of the Monitoring page."""
import pandas as pd
import plotly.graph_objects as go

from app.components.charts import BLUE, GREY, _style

COLUMNS = {"vehicle": "Vehicle", "component_group": "Component", "issue": "Typical words", "complaints_3m": "Complaints before",
           "now_3m": "Complaints now", "severity_score": "Severity"}


def digest(a: pd.DataFrame, newest: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """a: warnings with stage. New ones of the newest month, the rising and the calmer open ones."""
    month = pd.to_datetime(a["alert_month"].astype(str))
    parts = {"New this month": a[month >= newest], "Rising": a[a["stage"] == "Rising"], "Calmer": a[a["stage"] == "Calmer"]}
    return {name: d.sort_values("severity_score", ascending=False)[list(COLUMNS)].rename(columns=COLUMNS) for name, d in parts.items()}


def digest_markdown(parts: dict[str, pd.DataFrame], newest: pd.Timestamp, disclaimer: str) -> str:
    lines = [f"# RecallRadar digest, {newest:%B %Y}", ""]
    for name, d in parts.items():
        lines += [f"## {name} ({len(d)})", ""]
        lines += [f"- {r.Vehicle}, {r.Component}: {r._3} ({r._4} complaints before, {r._5} now)" for r in d.itertuples()] or ["- none"]
        lines.append("")
    return "\n".join([*lines, f"_{disclaimer}_", ""])


def warnings_per_month(a: pd.DataFrame) -> go.Figure:
    d = a.assign(month=pd.to_datetime(a["alert_month"].astype(str)))
    d = d[d["month"] >= d["month"].max() - pd.DateOffset(months=35)]
    counts = d.groupby(["month", "reason"]).size().unstack(fill_value=0)
    fig = go.Figure()
    for reason, color in (("ranking", BLUE), ("fast growth", GREY)):
        if reason in counts:
            fig.add_bar(x=counts.index, y=counts[reason], name=f"Raised by {reason}", marker_color=color, hovertemplate="%{y}")
    fig.update_layout(barmode="stack", hovermode="x unified")
    return _style(fig, 300, "warnings")
