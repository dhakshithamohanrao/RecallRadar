"""Charts of the Trust Checks page."""
import pandas as pd
import plotly.graph_objects as go

from app.components.charts import BLUE, GREY, _horizontal, _style

# One colour per method on every chart of the page, and the name used in the legend.
COMPARED = {"Main method": ("Main method", BLUE, 3), "Issues + growth": ("Plain growth test on issues", "#2e8b6f", 2),
            "Official component + learned ranking": ("Official component, same ranking", "#8a5bb5", 2),
            "Poisson test": ("Poisson test", "#d9822b", 2), "Random": ("Random", GREY, 2)}


def _lines(data: pd.DataFrame, x: str, value: str, names: list[str]) -> go.Figure:
    fig = go.Figure()
    for name in names:
        d, (label, color, width) = data[data["method"] == name], COMPARED[name]
        fig.add_scatter(x=d[x], y=100 * d[value], name=label, mode="lines+markers", line={"color": color, "width": width, "dash": "dot" if name == "Random" else "solid"},
                        marker={"size": 8}, hovertemplate="%{y:.0f}%")
    fig.update_layout(hovermode="x unified")
    return fig


def years(data: pd.DataFrame) -> go.Figure:
    fig = _style(_lines(data, "year", "caught", ["Main method", "Official component + learned ranking", "Poisson test", "Random"]), 380, "recalls caught")
    fig.update_layout(margin_t=95, legend={"y": 1.03, "yanchor": "bottom"})
    fig.update_yaxes(ticksuffix="%", rangemode="tozero")
    fig.update_xaxes(dtick=1)
    return fig


def planted(data: pd.DataFrame) -> go.Figure:
    fig = _style(_lines(data, "extra_per_month", "found", ["Main method", "Issues + growth", "Poisson test", "Random"]), 460, "defects found")
    fig.update_layout(margin_t=95, legend={"y": 1.03, "yanchor": "bottom"})
    fig.update_yaxes(ticksuffix="%", range=[0, 104])
    fig.update_xaxes(title="extra complaints per month", type="category")
    return fig


def leads(data: pd.DataFrame) -> go.Figure:
    d = data.iloc[::-1]
    label = (d["setting"].str.capitalize() + ": " + d["value"]).str.removesuffix(": -")
    fig = go.Figure(go.Scatter(x=100 * d["lead"], y=label, mode="markers", marker={"size": 9, "color": BLUE}, hovertemplate="%{y}: %{x:+.1f} points<extra></extra>",
                               error_x={"type": "data", "symmetric": False, "array": 100 * (d["lead_high"] - d["lead"]),
                                        "arrayminus": 100 * (d["lead"] - d["lead_low"]), "thickness": 1.5, "width": 0, "color": BLUE}))
    _horizontal(fig, 460)
    fig.add_vline(x=0, line={"color": GREY, "width": 1.5})
    fig.update_xaxes(ticksuffix="", title="points", rangemode="normal", zeroline=False)
    return fig
