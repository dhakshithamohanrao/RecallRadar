"""Results and charts of version 2 (skips known problems, keeps places for fast growth)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components.charts import BLUE, GREY, _style
from app.components.data_access import alerts, meta, table

CURRENT, VERSION_1, SIMPLE = "Version 2 (current)", "Version 1", "Poisson test"
ORDER = ["Random", SIMPLE, VERSION_1, "Version 1, known problems skipped", CURRENT, "Official component, same ranking"]


def test_results() -> pd.DataFrame:
    """2022-2025, every method on equal terms: only warnings about problems without an official step count."""
    r = table("smarter_results")
    r = r[r["period"] == "test"].set_index("method").loc[ORDER].reset_index()
    for old, new in (("new_caught", "coverage"), ("new_right", "precision")):
        for end in ("", "_low", "_high"):
            r[new + end] = r[old + end]
    return r


@st.cache_data
def hit_rates() -> dict[str, float]:
    """Share of warnings of the test period that proved right, by the reason they were raised for."""
    start, end = meta()["test_period"]
    t = alerts()
    t = t[t["alert_date"].between(start, end)]
    return t["status"].eq("confirmed").groupby(t["reason"]).mean().to_dict()


def publicity(data: pd.DataFrame) -> go.Figure:
    """Complaints around a recall, relative to the months long before it."""
    fig = go.Figure()
    fig.add_scatter(x=data["month"], y=100 * data["high"] - 100, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=data["month"], y=100 * data["low"] - 100, mode="lines", line={"width": 0}, fill="tonexty", fillcolor="rgba(42,120,214,0.18)",
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=data["month"], y=100 * data["relative"] - 100, mode="lines+markers", line={"color": BLUE, "width": 2}, marker={"size": 8}, showlegend=False,
                    hovertemplate="month %{x}: %{y:+.0f}%<extra></extra>")
    fig.add_vline(x=0, line={"color": GREY, "width": 2, "dash": "dot"}, annotation_text="Recall", annotation_position="top left")
    _style(fig, 340, "complaints compared with before")
    fig.update_yaxes(ticksuffix="%")
    fig.update_xaxes(title="months before and after the recall", dtick=3)
    return fig
