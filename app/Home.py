"""RecallRadar dashboard. Run from the project root:  streamlit run app/Home.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from app.components.cards import NO_BAR, footer, metrics, page
from app.components.charts import methods
from app.components.data_access import alerts, meta, table

MAIN, BEST = "Issues + learned ranking (main method)", "Baseline A2: Poisson test"

page("Home", "radar")
info, results = meta(), table("results")
test = results[results["period"] == "test"].set_index("method")
main, base, rand = test.loc[MAIN], test.loc[BEST], test.loc["Random: issues"]

st.title("RecallRadar")
st.markdown("Car defects are often noticed late, because each owner's complaint looks like a single case. RecallRadar groups public US "
            "complaints that describe the same failure, raises 20 ranked warnings a month, and **measures how often a recall really followed**.")
metrics([
    ("Complaints analysed", f"{info['complaints']:,}", f"Received by the US regulator NHTSA from 2013 to {info['last_complaint']}, 25 most reported makes"),
    ("Open warnings", f"{(alerts()['status'] == 'open').sum()}", "Raised in the last 12 months. Nobody knows yet whether a recall follows."),
    ("Proved right", f"{main.precision:.0%}",
     (f"2022-2025: a recall or investigation on the same vehicle and component within 12 months. Random warnings: {rand.precision:.0%}. "
     f"Counting only new warnings: {main.new_precision:.0%}, random {rand.new_precision:.0%}.")),
    ("Recalls caught", f"{main.coverage:.1%}",
     (f"2022-2025, same vehicle and component. Best simple method: {base.coverage:.1%}, random: {rand.coverage:.1%}. "
     f"By new warnings only: {main.new_coverage:.1%}, random {rand.new_coverage:.1%}."))])

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Does it beat simple methods?")
    keep = ["Random: issues", "Baseline A: count vs average", BEST, "Baseline B: keywords + Poisson test", MAIN]
    st.plotly_chart(methods(test.loc[keep].reset_index(), "coverage", MAIN), width="stretch", config=NO_BAR)
    st.caption(f"Share of {int(main.recalls):,} recalls (2022-2025) with a warning in the 12 months before. Thin lines show the 95% range.")
with right:
    st.subheader("Read this first")
    st.markdown(f"- **A third of the warnings repeat known problems.** A recall or investigation already existed. Counting only new "
                f"warnings, {main.new_precision:.0%} proved right and {main.new_coverage:.1%} of recalls were caught.\n"
                "- **It is modest.** Most recalls start from manufacturer data and leave little trace in complaints.\n"
                "- **\"Caught\" means same car and component.** Of 50 caught recalls read one by one, 38% of the warnings were about the "
                "very failure that was recalled.\n- **A warning is a hint to look closer,** not proof of a defect.")
    st.page_link("pages/1_Warnings.py", label="See the current warnings", icon=":material/warning:")
    st.page_link("pages/4_Backtest_Results.py", label="See the proof and the misses", icon=":material/fact_check:")
footer()
