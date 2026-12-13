"""Pro phase 4 in the dashboard: the chance of each warning, its reasons and related warnings on sister models."""
import pandas as pd
import plotly.graph_objects as go

from app.components.charts import BLUE, GREY, _style
from app.components.data_access import table, title_case, year_label

ORANGE = "#d9822b"
SCORES = {"risk": ("Learned ranking", BLUE, "solid"), "rule": ("Simple 0-100 score", ORANGE, "solid"), "random": ("Random", GREY, "dot")}


def chances() -> pd.DataFrame:
    """alert_id, chance, range_low, range_high and up to three reasons."""
    return table("rank_alerts")


def chance_of(alert_id: str) -> pd.Series | None:
    c = chances()
    c = c[c["alert_id"] == alert_id]
    return None if c.empty else c.iloc[0]


def chance_text(row: pd.Series) -> str:
    return f"{row['chance']:.0%} ({row['range_low']:.0%} to {row['range_high']:.0%})"


def reasons(row: pd.Series) -> list[str]:
    return [row[c] for c in ("why_1", "why_2", "why_3") if isinstance(row.get(c), str)]


def related(alert_id: str) -> pd.DataFrame:
    """Warnings about the same issue on models that earlier recalls named together, at most 6 months apart."""
    r = table("rank_related")
    r = r[r["alert_id"] == alert_id].sort_values("alert_month")
    if r.empty:
        return r.assign(vehicle=pd.Series(dtype=str), month=pd.Series(dtype=str))
    return r.assign(vehicle=r["make"].map(title_case) + " " + r["model"].map(title_case) + " " + r["year_group"].map(year_label),
                    month=pd.to_datetime(r["alert_month"]).dt.strftime("%b %Y"))


def headline() -> dict:
    s = table("rank_rank_summary")
    get = {(p, n): v for p, n, v in zip(s["period"], s["score"], s["precision_at_20"])}
    c = table("rank_calibration").set_index(["method", "period"])["ece"]
    k = table("rank_conformal_check")
    return {"risk_test": get["test", "risk"], "rule_test": get["test", "rule"], "risk_dev": get["dev", "risk"], "rule_dev": get["dev", "rule"],
            "random_test": get["test", "random"], "ece_raw": c["raw", "test"], "ece": c["isotonic", "test"], "inside": k["groups_inside"].mean(),
            "width": k["width"].iloc[-1], "overlap": table("rank_agreement")["same_top_20"].iat[0]}


def by_year() -> go.Figure:
    d = table("rank_by_year")
    fig = go.Figure()
    for score, (label, color, dash) in SCORES.items():
        x = d[d["score"] == score]
        fig.add_scatter(x=x["year"], y=100 * x["precision"], name=label, mode="lines+markers", line={"color": color, "width": 3 if score == "risk" else 2, "dash": dash},
                        marker={"size": 8}, hovertemplate="%{y:.0f}%")
    fig = _style(fig, 380, "right among the top 20")
    fig.update_layout(hovermode="x unified", margin_t=70, legend={"y": 1.03, "yanchor": "bottom"})
    fig.update_yaxes(ticksuffix="%", rangemode="tozero")
    fig.update_xaxes(dtick=1)
    return fig


def calibration_chart() -> go.Figure:
    d = table("rank_reliability")
    d = d[d["period"] == "test"]
    fig = go.Figure()
    fig.add_scatter(x=[0, 30], y=[0, 30], mode="lines", line={"color": GREY, "dash": "dot", "width": 1}, name="Perfect", hoverinfo="skip")
    for method, label, color in (("raw", "Before correction", ORANGE), ("isotonic", "After correction", BLUE)):
        x = d[d["method"] == method]
        fig.add_scatter(x=100 * x["stated"], y=100 * x["observed"], name=label, mode="lines+markers", line={"color": color, "width": 2}, marker={"size": 8},
                        hovertemplate="stated %{x:.0f}%, happened %{y:.0f}%")
    fig = _style(fig, 380, "share that happened")
    fig.update_layout(margin_t=70, legend={"y": 1.03, "yanchor": "bottom"})
    fig.update_xaxes(title="stated chance", ticksuffix="%", range=[0, 30], showgrid=True, gridcolor="rgba(133,147,163,0.25)")
    fig.update_yaxes(ticksuffix="%", range=[0, 30])
    return fig
