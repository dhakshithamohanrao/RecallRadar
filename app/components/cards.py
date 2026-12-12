"""Shared page parts: setup, disclaimer, metric cards and status labels."""
import streamlit as st

from app.components.data_access import reload_if_changed

DISCLAIMER = ("RecallRadar is a learning and portfolio project. Alerts are statistical signals from public complaints and are not safety "
              "findings or legal advice. The project does not judge or rank car manufacturers.")
STATUS = {"open": ("Open", "blue", ":material/schedule:"), "confirmed": ("Confirmed", "green", ":material/check_circle:"),
          "not confirmed": ("Not confirmed", "gray", ":material/remove_circle:")}
CARD_WIDTH = 190
NO_BAR = {"displayModeBar": False}


def page(title: str, icon: str) -> None:
    st.set_page_config(page_title=f"{title} · RecallRadar", page_icon=f":material/{icon}:", layout="wide")
    reload_if_changed()


def footer() -> None:
    st.divider()
    st.caption(f":material/info: {DISCLAIMER}")


def metrics(items: list[tuple[str, str, str]]) -> None:
    """(label, value, help text) per card. Cards move to a second row when the window is narrow."""
    with st.container(horizontal=True):
        for label, value, note in items:
            with st.container(width=CARD_WIDTH):
                st.metric(label, value, help=note, border=True)


def status_badge(status: str) -> None:
    label, color, icon = STATUS[status]
    st.badge(label, color=color, icon=icon)
