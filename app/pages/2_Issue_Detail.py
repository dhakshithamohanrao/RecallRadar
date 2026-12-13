"""One warning: trend, evidence and what happened afterwards."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.components.cards import NO_BAR, footer, metrics, page, status_badge
from app.components.charts import trend
from app.components.data_access import alerts, monthly, table, vehicle_events
from app.components.language import brief_lines, quotes
from app.components.upgrade import hit_rates

page("Issue", "query_stats")
a = alerts().sort_values("alert_date", ascending=False).set_index("alert_id")
wanted = st.session_state.get("alert_id") or st.query_params.get("alert")
if wanted not in a.index:
    wanted = a[(a["status"] == "open") & ~a["known"]]["severity_score"].idxmax()
names = a["vehicle"] + " · " + a["component_group"] + " · " + a["issue"] + " · " + a["alert_date"].dt.strftime("%b %Y")
chosen = st.selectbox("Warning", a.index.tolist(), index=a.index.get_loc(wanted), format_func=names.get, help="Type a make or model to search")
st.session_state["alert_id"] = chosen
w = a.loc[chosen]

st.title(w["vehicle"])
with st.container(horizontal=True):
    st.badge(w["component_group"], icon=":material/build:", color="gray")
    status_badge(w["status"])
st.markdown(f"**Typical words in these complaints:** {w['keywords']}")

metrics([("Last 3 months", f"{w['complaints_3m']}", "Complaints on the day the warning was raised"),
         ("Last 12 months", f"{w['complaints_12m']}", "Complaints on the day the warning was raised"),
         ("Severe ones", f"{w['severe_12m']}", "Complaints in those 12 months with a crash, fire, injury or death"),
         ("Severity score", f"{w['severity_score']:.0f} / 100", "Share of severe complaints (40%), volume (30%) and growth (30%)")])

events = vehicle_events(w["make"], w["model"], w["year_group"], w["component_group"])
history = monthly(w["make"], w["model"], w["year_group"], w["issue_id"])
st.plotly_chart(trend(history, w["alert_date"], events, w["alert_date"] - pd.DateOffset(years=3)), width="stretch", config=NO_BAR)

left, right = st.columns([3, 2], gap="large")
with left:
    if lines := brief_lines(chosen):
        st.subheader("In short")
        st.markdown("\n".join(f"- {line}" for line in lines))
    st.subheader("What owners wrote")
    typical, ex = quotes(chosen), table("examples")
    for r in typical.itertuples():
        with st.container(border=True):
            st.text(r.quote)
            st.caption(f"NHTSA complaint {r.odi_no}")
    ex = ex[ex["alert_id"] == chosen].sort_values("received_date", ascending=False)
    if ex.empty and typical.empty:
        st.caption("No complaint of this issue is long enough to show.")
    if not ex.empty:
        with st.expander("The newest complaints before the warning", expanded=typical.empty):
            for r in ex.itertuples():
                st.text(r.snippet)
                st.caption(f"Received {r.received_date:%d %b %Y} · NHTSA complaint {r.odi_no}")
    st.caption("Counted and quoted from the complaints of the 12 months before the warning, nothing is made up by a computer. They are "
               "unverified statements by the public.")
with right:
    before = events[events["event_date"].between(w["alert_date"] - pd.DateOffset(months=12), w["alert_date"], inclusive="left")]
    before = before.drop_duplicates("event_id").tail(3)
    if not before.empty:
        st.subheader("Already known before")
        for r in before.itertuples():
            st.markdown(f"**{r.kind.capitalize()} {r.event_id}**, {r.event_date:%d %b %Y}")
            st.caption(r.text)
        st.info("An official step came before this warning, so the warning may not be news.", icon=":material/history:")
    st.subheader("What happened next")
    after = events[events["event_date"] >= w["alert_date"]].drop_duplicates("event_id").head(5)
    if after.empty:
        st.markdown("No recall or investigation on this vehicle and component since then.")
    for r in after.itertuples():
        weeks = (r.event_date - w["alert_date"]).days // 7
        st.markdown(f"**{r.kind.capitalize()} {r.event_id}**, {r.event_date:%d %b %Y}, {weeks} weeks after the warning")
        st.caption(r.text)
    if not after.empty:
        st.info("Same car and component, but it may concern another failure. Compare the texts.", icon=":material/compare_arrows:")
    st.subheader("Signals behind this warning")
    st.markdown(f"- {w['complaints_3m']} similar complaints in three months\n"
                f"- This failure's share of complaints is **{w['lift_vs_other_vehicles']:.1f} times** that of other cars\n"
                f"- It shows up on **{int(w['vehicles_with_issue'])}** monitored vehicle groups at the same time\n"
                f"- In 2022-2025, **{hit_rates()[w['reason']]:.0%}** of such warnings were followed by a recall or investigation within 12 months")
    st.caption("Raised by the ranking, which relies mostly on the component, the age of the car and its total number of complaints." if w["reason"] == "ranking"
               else "Raised because it was one of the five fastest growing problems of the month. Such warnings find new problems, but fewer prove right.")
footer()
