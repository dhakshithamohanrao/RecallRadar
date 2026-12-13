"""Pro phase 6: complaints per US state (2026 on; NHTSA fills the state of the incident since then)."""
import pandas as pd
import plotly.graph_objects as go

from app.components.charts import _style

MEASURES = {"Complaints": "complaints", "Share with crash, fire, injury or death": "severe_share"}


def state_table(states: pd.DataFrame, component: str) -> pd.DataFrame:
    s = states[states["component_group"] == component].groupby("state", as_index=False)[["complaints", "severe"]].sum()
    return s.assign(severe_share=100 * s["severe"] / s["complaints"])


def state_map(s: pd.DataFrame, measure: str) -> go.Figure:
    column = MEASURES[measure]
    share = column == "severe_share"
    fig = go.Figure(go.Choropleth(
        locations=s["state"], z=s[column], locationmode="USA-states", colorscale="Blues", marker_line_color="white", marker_line_width=0.6,
        colorbar={"title": "%" if share else "", "thickness": 12, "ticksuffix": "%" if share else ""},
        customdata=s[["complaints", "severe_share"]],
        hovertemplate="%{location}: %{customdata[0]:,} complaints, %{customdata[1]:.0f}% severe<extra></extra>"))
    fig.update_geos(scope="usa", bgcolor="rgba(0,0,0,0)", showlakes=False)
    _style(fig, 420)
    fig.update_layout(margin={"l": 0, "r": 0, "t": 10, "b": 0}, dragmode=False)
    return fig
