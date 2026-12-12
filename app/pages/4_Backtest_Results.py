"""Proof page: how often warnings were right, how many recalls were missed, and why."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.components.cards import NO_BAR, footer, metrics, page
from app.components.charts import by_component, lead_histogram, methods
from app.components.data_access import meta, table, title_case
from app.components.upgrade import CURRENT, test_results

STARTED_BY = {"MFR": "Manufacturer", "ODI": "Regulator, defects office", "OVSC": "Regulator, standards office"}

page("Backtest", "fact_check")
start, end = meta()["test_period"]
r = test_results()
b = table("backtest")
b = b[b["recall_date"].between(start, end)].copy()
main = r.set_index("method").loc[CURRENT]

st.title("Backtest results")
st.markdown("The system was replayed month by month over 2022-2025 and only ever saw what was known at the time. Every method raised the "
            "same 20 warnings a month. All settings were fixed on 2017-2021 beforehand.")
metrics([("Recalls tested", f"{len(b):,}", "Vehicle recalls of the 25 makes, dated 2022-2025"),
         ("Caught early", f"{(b['outcome'] == 'early').sum()}", "A warning on the same vehicle and component in the 12 months before"),
         ("Missed", f"{(b['outcome'] == 'missed').sum():,}", "No warning at all"),
         ("False alarms", f"{1 - main.precision:.0%}", "Warnings without a recall or investigation within 12 months")])

st.subheader("Compared with other methods")
tab1, tab2, tab3 = st.tabs(["Recalls caught", "Warnings that proved right", "Table"])
tab1.plotly_chart(methods(r, "coverage", CURRENT), width="stretch", config=NO_BAR)
tab2.plotly_chart(methods(r, "precision", CURRENT), width="stretch", config=NO_BAR)
with tab3:
    st.dataframe((100 * r[["precision", "coverage"]]).assign(method=r["method"], warnings=r["new_warnings"], lead=r["lead_weeks"])[["method", "warnings", "precision", "coverage", "lead"]],
                 hide_index=True, width="stretch",
                 column_config={"method": st.column_config.TextColumn("Method", width="large"), "warnings": st.column_config.NumberColumn("New warnings", format="%.0f"),
                                "precision": st.column_config.NumberColumn("Proved right", format="%.1f%%"),
                                "coverage": st.column_config.NumberColumn("Recalls caught", format="%.1f%%"),
                                "lead": st.column_config.NumberColumn("Median lead, weeks", format="%.0f")})
st.caption("Only warnings about problems without a recall or investigation in the year before count. Version 1 spent a third of its places on "
           "problems that were already known.")
st.markdown("- Version 2 is clearly better than version 1 and than random warnings.\n- Its lead over the simple Poisson test may be chance.\n"
            "- **Grouping complaints by meaning does not catch more recalls.** The official component labels with the same ranking catch more. The groups "
            "are kept because they say what is wrong, not only which part.")
old = table("results")
old = old[old["period"] == "test"]
with st.expander("All methods of version 1, known problems included"):
    st.dataframe((100 * old[["precision", "coverage", "new_precision", "new_coverage"]]).assign(method=old["method"])[
        ["method", "precision", "coverage", "new_precision", "new_coverage"]], hide_index=True, width="stretch",
        column_config={"method": st.column_config.TextColumn("Method", width="large"),
                       **{k: st.column_config.NumberColumn(v, format="%.1f%%") for k, v in
                          (("precision", "Proved right"), ("coverage", "Recalls caught"), ("new_precision", "New: proved right"), ("new_coverage", "New: recalls caught"))}})
st.warning("**Same component is not same failure.** 50 recalls caught by version 1 were read one by one: 38% of the warnings were about the recalled "
           "failure, 14% were related and 48% were about something else. "
           "The reading was done by an AI assistant.", icon=":material/rule:")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Where it works")
    g = b.assign(c=b["component_groups"].str.split("|")).explode("c")
    g = g.groupby("c")["outcome"].agg(n="size", share=lambda s: s.eq("early").mean())
    st.plotly_chart(by_component(g[g["n"] >= 20]["share"].sort_values()), width="stretch", config=NO_BAR)
    st.caption("Recalls caught per component. Strong where drivers notice the failure, blind where they cannot.")
with right:
    st.subheader("How early")
    st.plotly_chart(lead_histogram(b.loc[b["outcome"] == "early", "lead_weeks"]), width="stretch", config=NO_BAR)
    st.caption("Lead time is capped at 12 months. Random warnings have a similar median, so read it together with the share caught.")
    who = b.groupby(b["influenced_by"].map(STARTED_BY))["outcome"].agg(recalls="size", caught=lambda s: 100 * s.eq("early").mean())
    st.dataframe(who.reset_index(), hide_index=True, width="stretch",
                 column_config={"influenced_by": "Recall started by", "recalls": "Recalls",
                                "caught": st.column_config.NumberColumn("Caught", format="%.0f%%")})

st.subheader("Every recall, including the misses")
f1, f2 = st.columns([2, 3])
outcome = f1.segmented_control("Outcome", ["missed", "early"], default="missed", format_func=str.capitalize) or "missed"
query = f2.text_input("Search in the recall text", placeholder="for example: steering")
v = b[b["outcome"] == outcome]
v = v[v["defect_text"].str.contains(query, case=False, regex=False)] if query else v
v = v.sort_values("units_affected", ascending=False)
st.caption(f"{len(v):,} recalls, largest first.")
st.dataframe(
    pd.DataFrame({"campaign": v["campaign_no"], "date": v["recall_date"], "vehicle": v["vehicles"].map(title_case),
                  "units": v["units_affected"], "lead": v["lead_weeks"], "text": v["defect_text"]}).dropna(axis=1, how="all"),
    hide_index=True, width="stretch", height=380,
    column_config={"campaign": "Recall", "date": st.column_config.DateColumn("Date", format="D MMM YYYY"),
                   "vehicle": st.column_config.TextColumn("Vehicles", width="medium"),
                   "units": st.column_config.NumberColumn("Cars affected", format="localized"),
                   "lead": st.column_config.NumberColumn("Lead, weeks", format="%.0f"),
                   "text": st.column_config.TextColumn("Defect", width="large")})
footer()
