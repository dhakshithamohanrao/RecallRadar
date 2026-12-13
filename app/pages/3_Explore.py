"""Free search: any vehicle and its issues, two vehicles side by side, and complaints per state."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.components.cards import NO_BAR, footer, page
from app.components.charts import compare
from app.components.data_access import clean_keywords, monthly, table, title_case, year_label
from app.components.state_map import MEASURES, state_map, state_table
from app.components.two_cars import car_months, pick_car

MAX_LINES = 4

page("Explore", "search")
st.title("Explore")
s, issues = table("series"), table("issues").set_index("issue_id")
s = s[s["year_group"] > 0]
one, two, states = st.tabs(["One vehicle", "Two vehicles", "By state"])
with one:
    c = st.columns(3)
    makes = sorted(s["make"].unique())
    make = c[0].selectbox("Make", makes, index=makes.index("FORD"), format_func=title_case)
    by_model = s[s["make"] == make].groupby("model")["count"].sum().sort_values(ascending=False)
    model = c[1].selectbox("Model", by_model.index.tolist(), format_func=title_case, help="Most reported first")
    car = s[(s["make"] == make) & (s["model"] == model)]
    groups = car.groupby("year_group")["count"].sum().sort_values(ascending=False)
    year = c[2].selectbox("Model years", groups.index.tolist(), format_func=year_label, help="Most reported first")

    car = car[car["year_group"] == year]
    t = car.groupby("issue_id").agg(complaints=("count", "sum"), severe=("severe_count", "sum"), last=("month", "max"))
    t = t.join(issues[["component_group", "keywords"]]).sort_values("complaints", ascending=False).reset_index()
    t["keywords"] = t["keywords"].map(clean_keywords)
    component = st.multiselect("Component", sorted(t["component_group"].unique()), placeholder="All components")
    if component:
        t = t[t["component_group"].isin(component)].reset_index(drop=True)

    st.caption(f"{len(t)} issues since 2013. Tick up to four to compare them. Popular cars get more complaints, so compare the issues of one car "
               "rather than cars with each other.")
    picked = st.dataframe(
        t[["component_group", "keywords", "complaints", "severe", "last"]], hide_index=True, width="stretch", height=320, on_select="rerun",
        selection_mode="multi-row", key=f"explore-{make}-{model}-{year}-{component}",
        column_config={"component_group": "Component", "keywords": st.column_config.TextColumn("Typical words", width="large"),
                       "complaints": "Complaints", "severe": st.column_config.NumberColumn("Severe", help="With a crash, fire, injury or death"),
                       "last": st.column_config.DateColumn("Last complaint", format="MMM YYYY")}).selection.rows
    if len(picked) > MAX_LINES:
        st.warning("Only the first four are drawn.")
    rows = t.iloc[picked[:MAX_LINES]] if picked else t.head(3)
    lines = {f"{r.component_group}: {', '.join(r.keywords.split(', ')[:3])}": monthly(make, model, year, r.issue_id) for r in rows.itertuples()}
    st.plotly_chart(compare(lines), width="stretch", config=NO_BAR)
with two:
    st.caption("Pick two vehicles and a component. The lines sum all its issues per vehicle. Popular cars get more complaints, so "
               "look at the shape of the lines more than at their height.")
    left, right = st.columns(2)
    cars = [pick_car(s, left, "car1", ("FORD", "F-150")), pick_car(s, right, "car2", ("CHEVROLET", "SILVERADO"))]
    parts = sorted(issues["component_group"].unique())
    component = st.selectbox("Component", ["All components", *parts], key="two-component")
    lines = {f"{title_case(m)} {title_case(o)} {year_label(y)}": car_months(m, o, y, component) for m, o, y in cars}
    if len(lines) < 2:
        st.info("Pick two different vehicles.", icon=":material/compare_arrows:")
    st.plotly_chart(compare(lines), width="stretch", config=NO_BAR, key="two-chart")
    totals = {name: (d["count"].sum(), d["severe_count"].sum()) for name, d in lines.items()}
    st.dataframe({"Vehicle": list(totals), "Complaints since 2013": [t[0] for t in totals.values()],
                  "Severe": [t[1] for t in totals.values()]}, hide_index=True, width="stretch")
with states:
    st.caption("Complaints of 2026 per US state of the incident. NHTSA records the state only since 2026, and only totals per state are "
               "kept here; states with fewer than 10 complaints are left out. Big states have more cars, so more complaints.")
    st_table = table("states")
    c = st.columns(2)
    part = c[0].selectbox("Component", st_table["component_group"].value_counts().index.tolist(), key="state-component")
    measure = c[1].segmented_control("Show", list(MEASURES), default="Complaints", key="state-measure") or "Complaints"
    per_state = state_table(st_table, part)
    st.plotly_chart(state_map(per_state, measure), width="stretch", config=NO_BAR, key="state-map")
    with st.expander("As a table"):
        st.dataframe(per_state.sort_values("complaints", ascending=False), hide_index=True, width="stretch",
                     column_config={"state": "State", "complaints": "Complaints", "severe": "Severe",
                                    "severe_share": st.column_config.NumberColumn("Severe share", format="%.0f%%")})
footer()
