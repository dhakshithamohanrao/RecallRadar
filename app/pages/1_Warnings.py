"""Ranked list of warnings with filters. Selecting a row opens the issue."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.components.cards import footer, page
from app.components.confidence import chances
from app.components.data_access import alerts, table, title_case
from app.components.feedback import read, watched
from app.components.lifecycle import STAGES, with_stage
from app.components.upgrade import hit_rates

page("Warnings", "warning")
a, rates = alerts(), hit_rates()
a = a.merge(chances()[["alert_id", "chance"]].assign(chance=lambda d: 100 * d["chance"]), on="alert_id", how="left")
a = with_stage(a, read("reviews"))
st.title("Warnings")

show = st.segmented_control(
    "Show", ["Open", "Confirmed", "Not confirmed", "All"], default="Open",
    help="Open: raised in the last 12 months, outcome unknown. Confirmed: a recall or investigation on the same vehicle and component "
         "followed within 12 months.") or "All"
with st.container(horizontal=True, vertical_alignment="bottom"):
    stages = st.pills("Now", STAGES[:-1], selection_mode="multi", help="New: raised in the newest month. Rising or Calmer: more or fewer "
                      "complaints in the newest 3 months than before the warning. Reviewed and Dismissed: set by you on a warning's page.")
    mine = st.toggle("Only my watchlist", help="Makes, models and components you watch (Watchlist page)")
c = st.columns(4)
make = c[0].selectbox("Make", ["All", *sorted(a["make"].unique())], format_func=title_case)
pool = a if make == "All" else a[a["make"] == make]
model = c[1].selectbox("Model", ["All", *sorted(pool["model"].unique())], format_func=title_case, disabled=make == "All")
years = c[2].selectbox("Model years", ["All", *sorted(pool["years"].unique(), reverse=True)])
component = c[3].selectbox("Component", ["All", *sorted(a["component_group"].unique())])

view = a if show == "All" else a[a["status"] == show.lower()]
for column, value in (("make", make), ("model", model), ("years", years), ("component_group", component)):
    view = view if value == "All" else view[view[column] == value]
view = view[view["stage"].isin(stages)] if stages else view
view = view[watched(view)] if mine else view
view = view.sort_values(["severity_score", "alert_date"], ascending=False).reset_index(drop=True)

if view.empty:
    st.info("No warning fits these filters. Try another make, or show all warnings.", icon=":material/search_off:")
else:
    st.caption(f"{len(view):,} warnings, most severe first. Tick a row to see the evidence. No warning is raised when a recall or investigation on the "
               f"same vehicle and component was announced in the year before. In 2022-2025 an official step followed {rates['ranking']:.0%} of the "
               f"warnings from the ranking and {rates['fast growth']:.0%} of those for fast growth.")
    columns = ["vehicle", "component_group", "stage", "severity_score", "chance", "issue", "alert_date", "complaints_3m", "severe_12m", "reason"]
    columns += ["status"] if show == "All" else []
    event = st.dataframe(
        view[columns],
        hide_index=True, width="stretch", height=460, on_select="rerun", selection_mode="single-row",
        key=f"list-{show}-{make}-{model}-{years}-{component}-{stages}-{mine}",
        column_config={
            "vehicle": st.column_config.TextColumn("Vehicle", width="medium"),
            "component_group": "Component",
            "stage": st.column_config.TextColumn("Now", help="Where the warning stands now"),
            "issue": st.column_config.TextColumn("Typical words", width="medium"),
            "alert_date": st.column_config.DateColumn("Raised", format="MMM YYYY"),
            "complaints_3m": st.column_config.NumberColumn("Complaints", help="In the 3 months before the warning"),
            "severe_12m": st.column_config.NumberColumn("Severe", help="With a crash, fire, injury or death, in the 12 months before"),
            "severity_score": st.column_config.ProgressColumn(
                "Severity", min_value=0, max_value=100, format="%.0f",
                help="0-100 from the share of severe complaints, volume and growth. It says how serious, not how likely a recall is."),
            "chance": st.column_config.NumberColumn("Chance", format="%.0f%%", help="Chance that a recall or investigation on this car and component follows within "
                                                    "12 months. Most warnings lie between 10% and 20%: the method can hardly tell them apart."),
            "reason": st.column_config.TextColumn("Raised by", help="Ranking: this kind of signal was often followed by a recall. Fast growth: one of the "
                                                                    "5 fastest growing problems of the month."),
            "status": "Status"})
    if event.selection.rows:
        st.session_state["alert_id"] = view.loc[event.selection.rows[0], "alert_id"]
        st.switch_page("pages/2_Issue_Detail.py")

with st.expander("Problems that fit no known issue", icon=":material/help:"):
    st.markdown("Complaints that match none of the known issues are watched per make and component. These warnings are coarse, but they "
                "can catch something new. The 40 latest:")
    p = table("pool_alerts").sort_values("alert_date", ascending=False).head(40)
    st.dataframe(p.assign(make=p["make"].map(title_case))[["make", "component_group", "alert_date", "complaints_3m"]], hide_index=True,
                 width="stretch", column_config={"make": "Make", "component_group": "Component",
                                                 "alert_date": st.column_config.DateColumn("Raised", format="MMM YYYY"),
                                                 "complaints_3m": "Complaints, 3 months"})
footer()
