"""Plotly charts with one look: blue bars, few lines, no decoration."""
import pandas as pd
import plotly.graph_objects as go

BLUE, RED, AMBER, GREY = "#2a78d6", "#c8372d", "#b7791f", "#8593a3"
GRID = "rgba(133,147,163,0.25)"


def _style(fig: go.Figure, height: int, ytitle: str | None = None) -> go.Figure:
    fig.update_layout(height=height, margin={"l": 10, "r": 10, "t": 40, "b": 10}, plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", legend={"orientation": "h", "y": 1.14, "x": 0}, bargap=0.15)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID, title=ytitle)
    return fig


def _horizontal(fig: go.Figure, height: int) -> go.Figure:
    _style(fig, height)
    fig.update_yaxes(showgrid=False, automargin=True)
    fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor=GRID, rangemode="tozero")
    return fig


def trend(data: pd.DataFrame, alert_date: pd.Timestamp, events: pd.DataFrame, start: pd.Timestamp) -> go.Figure:
    """Complaints per month; severe ones in red; dashed line = average of the 12 months before."""
    d = data[data["month"] >= start]
    fig = go.Figure()
    fig.add_bar(x=d["month"], y=d["count"] - d["severe_count"], name="Other complaints", marker_color=BLUE, hovertemplate="%{y}")
    fig.add_bar(x=d["month"], y=d["severe_count"], name="With crash, fire, injury or death", marker_color=RED, hovertemplate="%{y}")
    fig.add_scatter(x=d["month"], y=d["expected"], name="Average of the 12 months before", mode="lines",
                    line={"color": GREY, "dash": "dash", "width": 2}, hovertemplate="%{y:.1f}")
    last = d["month"].max() + pd.DateOffset(months=1)
    marks = [(alert_date, "Warning", AMBER, "solid")]
    for r in events[events["event_date"].between(start, last)].drop_duplicates("event_id").itertuples():
        marks.append((r.event_date, r.kind.capitalize(), RED if r.kind == "recall" else GREY, "dot"))
    for i, (when, label, color, dash) in enumerate(sorted(marks, key=lambda m: m[0])):
        fig.add_vline(x=when, line={"color": color, "width": 2, "dash": dash})
        fig.add_annotation(x=when, y=1 - 0.09 * (i % 4), yref="paper", text=label, showarrow=False, xanchor="left", xshift=4,
                           font={"color": color, "size": 12})
    fig.update_layout(barmode="stack", hovermode="x unified")
    return _style(fig, 380, "complaints per month")


def compare(series: dict[str, pd.DataFrame]) -> go.Figure:
    fig = go.Figure()
    for (name, d), color in zip(series.items(), (BLUE, "#d9822b", "#2e8b6f", "#8a5bb5")):
        y = d.set_index("month")["count"].rolling(3).sum()
        fig.add_scatter(x=y.index, y=y, name=name, mode="lines", line={"color": color, "width": 2}, hovertemplate="%{y:.0f}")
    fig.update_layout(hovermode="x unified", showlegend=True)
    return _style(fig, 380, "complaints in the last 3 months")


def methods(results: pd.DataFrame, value: str, main: str) -> go.Figure:
    d = results.iloc[::-1]
    errors = {"type": "data", "symmetric": False, "array": 100 * (d[f"{value}_high"] - d[value]),
              "arrayminus": 100 * (d[value] - d[f"{value}_low"]), "thickness": 1.2, "width": 3}
    fig = go.Figure(go.Bar(x=100 * d[value], y=d["method"], orientation="h", error_x=errors, hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
                           marker_color=[BLUE if m == main else GREY for m in d["method"]]))
    return _horizontal(fig, 60 + 34 * len(d))


def by_component(share: pd.Series) -> go.Figure:
    fig = go.Figure(go.Bar(x=100 * share, y=share.index, orientation="h", marker_color=BLUE, hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
    return _horizontal(fig, 460)


def lead_histogram(weeks: pd.Series) -> go.Figure:
    fig = go.Figure(go.Histogram(x=weeks, xbins={"start": 0, "end": 56, "size": 4}, marker_color=BLUE,
                                 hovertemplate="%{x} weeks: %{y} recalls<extra></extra>"))
    fig.update_xaxes(title="weeks between the first warning and the recall")
    return _style(fig, 300, "recalls")
