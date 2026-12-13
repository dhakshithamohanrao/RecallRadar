"""Pro phase 5: when the data was last refreshed, and what the checks of the new files found."""
import json

import pandas as pd
import streamlit as st

from app.components.data_access import ARTIFACTS

NAMES = {"volume": "Number of complaints in the newest month", "text_length": "Length of the complaint texts",
         "short_texts": "Share of texts too short to use", "component_mix": "Mix of car parts named",
         "history_kept": "Older complaints still in the file", "new complaints": "New complaints since the last update",
         "recalls kept": "Older recalls still in the file", "investigations kept": "Older investigations still in the file"}
RESULT = {"ok": "✅ fine", "warn": "⚠️ look at it", "fail": "❌ stopped the update"}


def refresh_info() -> dict | None:
    path = ARTIFACTS / "refresh.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def checks() -> pd.DataFrame:
    path = ARTIFACTS / "drift.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["Check", "Result", "Details"])
    d = pd.read_parquet(path)
    name = d["check"].map(lambda c: NAMES.get(c, c.replace("fields in", "Columns in the file").replace("columns of", "Columns of the table")))
    return pd.DataFrame({"Check": name, "Result": d["status"].map(RESULT), "Details": d["detail"]})


def refresh_text(info: dict | None) -> str:
    if not info:
        return "The monthly update has not run yet; the data was prepared on the project's computer."
    new = info["new_complaints"]["complaints_read"]
    return (f"Last update on {info['finished'][:10]} ({info['where']}): complaints up to {info['last_complaint']}, "
            f"{new:,} new complaints read, {info['total_minutes']:.0f} minutes.")


def data_checks() -> None:
    st.markdown("### Data checks")
    st.markdown(refresh_text(refresh_info()) + " The data is updated every month on the 15th. Before new data is shown, it is "
                "checked: if a check fails, the update stops and the dashboard keeps the last good data.")
    c = checks()
    if len(c):
        st.dataframe(c, hide_index=True, width="stretch")
