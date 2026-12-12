"""Proof page: how often warnings were right, how many recalls were missed, and why."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.components.cards import NO_BAR, footer, metrics, page
from app.components.charts import by_component, lead_histogram, methods
from app.components.data_access import meta, table, title_case

MAIN = "Issues + learned ranking (main method)"
STARTED_BY = {"MFR": "Manufacturer", "ODI": "Regulator, defects office", "OVSC": "Regulator, standards office"}

page("Backtest", "fact_check")
start, end = meta()["test_period"]
r = table("results")
r = r[r["period"] == "test"].reset_index(drop=True)
b = table("backtest")
b = b[b["recall_date"].between(start, end)].copy()
main = r.set_index("method").loc[MAIN]

st.title("Backtest results")
st.markdown("The system was replayed month by month over 2022-2025 and only ever saw what was known at the time. Every method raised the "
            "same 20 warnings a month. All settings were fixed on 2017-2021 beforehand.")
metrics([("Recalls tested", f"{len(b):,}", "Vehicle recalls of the 25 makes, dated 2022-2025"),
         ("Caught early", f"{(b['outcome'] == 'early').sum()}", "A warning on the same vehicle and component in the 12 months before"),
         ("Warned too late", f"{(b['outcome'] == 'late').sum()}", "The first warning came after the recall"),
         ("Missed", f"{(b['outcome'] == 'missed').sum():,}", "No warning at all"),
         ("False alarms", f"{1 - main.precision:.0%}", "Warnings without a recall or investigation within 12 months")])

st.subheader("Compared with simpler methods")
only_new = st.toggle("Count only new warnings", help="Leaves out warnings where a recall or investigation on the same vehicle and component "
                                                   "already existed in the year before.")
pre = "new_" if only_new else ""
tab1, tab2, tab3 = st.tabs(["Recalls caught", "Warnings that proved right", "Table"])
tab1.plotly_chart(methods(r, f"{pre}coverage", MAIN), width="stretch", config=NO_BAR)
tab2.plotly_chart(methods(r, f"{pre}precision", MAIN), width="stretch", config=NO_BAR)
with tab3:
    shares = ["precision", "coverage", "coverage_detectable", "new_precision", "new_coverage"]
    t = (100 * r[shares]).assign(method=r["method"], lead=r["median_lead_weeks"])
    labels = dict(zip(shares, ("Proved right", "Recalls caught", "Detectable recalls caught", "New: proved right", "New: recalls caught")))
    st.dataframe(t[["method", *shares, "lead"]], hide_index=True, width="stretch",
                 column_config={"method": st.column_config.TextColumn("Method", width="large"),
                                **{k: st.column_config.NumberColumn(v, format="%.1f%%") for k, v in labels.items()},
                                "lead": st.column_config.NumberColumn("Median lead, weeks", format="%.0f")})
    st.caption("Detectable recalls had at least 5 complaints on the same vehicle and component in the year before.")
st.markdown("The learned ranking beats every simple method. Grouping complaints by meaning does **not** catch more recalls: the official "
            "component labels with the same ranking do as well.")
known = 1 - main.new_alerts / main.alerts
st.warning(f"**Not every warning is news.** {known:.0%} of the warnings came when a recall or investigation on the same vehicle and component "
           f"already existed. Counting only new warnings, {main.new_precision:.0%} proved right and {main.new_coverage:.1%} of recalls were caught. "
           "The lead over the best simple method shrinks to about 1.5 points and may be chance. More tests: see Trust Checks.", icon=":material/history:")
st.warning("**Same component is not same failure.** 50 caught recalls were read one by one: 38% of the warnings were about the recalled "
           "failure, 14% were related and 48% were about something else. For the same failure, about 5 to 8% of recalls were caught. "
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
outcome = f1.segmented_control("Outcome", ["missed", "late", "early"], default="missed", format_func=str.capitalize) or "missed"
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
                   "lead": st.column_config.NumberColumn("Lead, weeks", format="%.0f", help="Negative: the warning came after the recall"),
                   "text": st.column_config.TextColumn("Defect", width="large")})
footer()
