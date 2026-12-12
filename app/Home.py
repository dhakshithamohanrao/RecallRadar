"""RecallRadar dashboard. Run from the project root:  streamlit run app/Home.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from app.components.cards import NO_BAR, footer, metrics, page
from app.components.charts import methods
from app.components.data_access import alerts, meta, table
from app.components.upgrade import CURRENT, SIMPLE, VERSION_1, test_results

page("Home", "radar")
info, test = meta(), test_results()
main, base, rand, first = (test.set_index("method").loc[m] for m in (CURRENT, SIMPLE, "Random", VERSION_1))
found = table("smarter_planted_test").set_index("mix")["planted_found"]

st.title("RecallRadar")
st.markdown("Car defects are often noticed late, because each owner's complaint looks like a single case. RecallRadar groups public US "
            "complaints that describe the same failure, raises 20 ranked warnings a month, and **measures how often a recall really followed**.")
metrics([
    ("Complaints", f"{info['complaints']:,}", f"Received by the US regulator NHTSA from 2013 to {info['last_complaint']}, 25 most reported makes"),
    ("Open warnings", f"{(alerts()['status'] == 'open').sum()}", "Raised in the last 12 months. Nobody knows yet whether a recall follows."),
    ("Proved right", f"{main.precision:.0%}",
     f"2022-2025: a recall or investigation on the same vehicle and component within 12 months. Random warnings: {rand.precision:.0%}."),
    ("Recalls caught", f"{main.coverage:.1%}",
     f"2022-2025, same vehicle and component. Best simple method: {base.coverage:.1%}, random: {rand.coverage:.1%}.")])

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Does it beat simple methods?")
    st.plotly_chart(methods(test, "coverage", CURRENT), width="stretch", config=NO_BAR)
    st.caption("Share of 1,420 recalls (2022-2025) with a warning in the 12 months before. Only warnings about problems that were not yet "
               "officially known count. Thin lines show the 95% range.")
with right:
    st.subheader("Read this first")
    st.markdown(f"- **Version 2 no longer repeats known problems** and keeps 5 of 20 places for fast-growing ones. It catches {main.coverage:.1%} "
                f"of recalls instead of {first.coverage:.1%}, and {found[CURRENT]:.0%} of planted test defects instead of {found[VERSION_1]:.0%}.\n"
                "- **It is modest.** Most recalls start from manufacturer data and leave little trace in complaints. The lead over the best "
                "simple method may be chance.\n"
                "- **\"Caught\" means same car and component.** Of 50 caught recalls of version 1 read one by one, 38% of the warnings were about the "
                "very failure that was recalled.\n- **A warning is a hint to look closer,** not proof of a defect.")
    st.page_link("pages/1_Warnings.py", label="See the current warnings", icon=":material/warning:")
    st.page_link("pages/4_Backtest_Results.py", label="See the proof and the misses", icon=":material/fact_check:")
footer()
