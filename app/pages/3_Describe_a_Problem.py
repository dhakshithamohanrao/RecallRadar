"""Search by meaning: describe a problem in your own words and see which known issues are close to it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.components.cards import footer, page
from app.components.data_access import alerts, table
from app.components.language import find_issues, quotes, state_badge

EXAMPLES = ["Car brakes by itself on the highway", "Engine dies while driving and will not restart", "Steering wheel gets stiff in a turn",
            "Back window exploded for no reason"]

page("Describe a problem", "chat")
st.title("Describe a problem")
st.markdown("Write in your own words what a car does. The search looks for the same **meaning**, not only the same words.")
if picked := st.pills("Examples", EXAMPLES, label_visibility="collapsed"):
    st.session_state.setdefault("last_example", None)
    if st.session_state["last_example"] != picked:
        st.session_state["last_example"], st.session_state["problem"] = picked, picked
text = st.text_input("Your description", key="problem", max_chars=400, placeholder="For example: the car rolls away although it is in park")
if not text.strip():
    st.info("Type a description or choose an example.", icon=":material/edit:")
else:
    found = find_issues(text)
    if found.empty:
        st.info("None of these words occur in the complaints. Try simple English words for the part and for what happens.", icon=":material/search_off:")
    a = alerts().sort_values("alert_date", ascending=False)
    for i, r in enumerate(found.head(5).itertuples()):
        with st.container(border=True):
            with st.container(horizontal=True):
                st.badge(r.component_group, icon=":material/build:", color="gray")
                state_badge(r.state)
            st.markdown(f"**{r.keywords}**")
            mine = a[a["issue_id"] == r.issue_id]
            st.caption(f"{r.size:,} complaints since 2013, {int(r.last_12m)} in the last 12 months, {len(mine)} warnings")
            if not mine.empty:
                w = mine.iloc[0]
                quote = quotes(w["alert_id"])
                if not quote.empty:
                    st.text(f"An owner wrote: {quote['quote'].iat[0]}")
                if st.button(f"Newest warning: {w['vehicle']}, {w['alert_date']:%b %Y}", key=f"go-{i}", icon=":material/query_stats:"):
                    st.session_state["alert_id"] = w["alert_id"]
                    st.switch_page("pages/2_Issue_Detail.py")
    if len(found) > 5:
        with st.expander("Five more"):
            st.dataframe(found.iloc[5:][["component_group", "keywords", "size", "state"]], hide_index=True, width="stretch",
                         column_config={"component_group": "Component", "keywords": st.column_config.TextColumn("Typical words", width="large"),
                                        "size": "Complaints", "state": "State"})
    check = table("ai_light")
    check = check[(check["question"] == "one sentence of a complaint") & (check["method"] == "Small search of the dashboard")].iloc[0]
    st.caption(f"Tested with {int(check['asked']):,} sentences from complaints after 2021: in {check['in_first_10']:.0%} the right issue was among the first ten. "
               "The search does not know every problem, and your text is not stored.")
footer()
