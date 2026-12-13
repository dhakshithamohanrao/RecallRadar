"""Pro phase 6: the makes, models and components you want to keep an eye on."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.components import feedback
from app.components.cards import footer, page
from app.components.data_access import alerts, title_case
from app.components.lifecycle import with_stage

page("Watchlist", "visibility")
a = with_stage(alerts(), feedback.read("reviews"))
st.title("Watchlist")
st.markdown("Pick what you care about. The Warnings page can then show only these, and the list below shows their open warnings.")

with st.form("add", border=True):
    c = st.columns(3, vertical_alignment="bottom")
    make = c[0].selectbox("Make", sorted(a["make"].unique()), format_func=title_case)
    model = c[1].text_input("Model (optional)", placeholder="Any model", help="Exactly as on the Warnings page, for example Model 3")
    component = c[2].selectbox("Component (optional)", ["", *sorted(a["component_group"].unique())], format_func=lambda x: x or "Any component")
    if st.form_submit_button("Add to my watchlist", icon=":material/add:"):
        names = {title_case(m): m for m in a.loc[a["make"] == make, "model"].unique()}
        if model and model.strip().title() not in {n.title() for n in names}:
            st.warning(f"No warning ever named a {title_case(make)} {model}. Added anyway; check the spelling.")
        feedback.watch(make, next((m for n, m in names.items() if n.title() == model.strip().title()), model.strip().upper()), component)

w = feedback.read("watchlist")
if w.empty:
    st.info("Your watchlist is empty.", icon=":material/visibility_off:")
else:
    st.subheader("You watch")
    for r in w.itertuples():
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{title_case(r.make)}** {title_case(r.model) if r.model else 'any model'} · {r.component or 'any component'}")
            if st.button("Remove", key=f"rm-{r.make}-{r.model}-{r.component}", icon=":material/delete:"):
                feedback.unwatch(r.make, r.model, r.component)
                st.rerun()
    mine = a[feedback.watched(a) & (a["status"] == "open")].sort_values("severity_score", ascending=False)
    st.subheader(f"Their open warnings ({len(mine)})")
    st.dataframe(mine[["vehicle", "component_group", "stage", "issue", "alert_date", "severity_score"]], hide_index=True, width="stretch",
                 column_config={"vehicle": "Vehicle", "component_group": "Component", "stage": "Now", "issue": "Typical words",
                                "alert_date": st.column_config.DateColumn("Raised", format="MMM YYYY"),
                                "severity_score": st.column_config.ProgressColumn("Severity", min_value=0, max_value=100, format="%.0f")})
st.caption("No e-mail or chat messages are sent: that would need an account and a password for a mail service. Look at the Digest "
           "page once a month instead.")
footer()
