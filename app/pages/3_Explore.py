"""Free search: any vehicle, its issues, and up to four of them compared."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.components.cards import NO_BAR, footer, page
from app.components.charts import compare
from app.components.data_access import clean_keywords, monthly, table, title_case, year_label

MAX_LINES = 4

page("Explore", "search")
st.title("Explore a vehicle")
s, issues = table("series"), table("issues").set_index("issue_id")
s = s[s["year_group"] > 0]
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
footer()
