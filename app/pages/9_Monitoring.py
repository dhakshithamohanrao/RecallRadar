"""Pro phase 6: is the dashboard healthy? Data age, warnings, data checks and your feedback."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.components import feedback
from app.components.cards import NO_BAR, footer, metrics, page
from app.components.data_access import alerts, meta
from app.components.digest import warnings_per_month
from app.components.monitoring import checks, data_checks, refresh_info

page("Monitoring", "monitor_heart")
st.title("Monitoring")
info, refresh, a = meta(), refresh_info(), alerts()
age = (pd.Timestamp.today().normalize() - pd.Timestamp(info["last_complaint"])).days
votes, reviews, watch = feedback.read("votes"), feedback.read("reviews"), feedback.read("watchlist")
useful = (votes["verdict"] == "useful").sum()
c = checks()
metrics([("Newest complaint", f"{pd.Timestamp(info['last_complaint']):%b %d}", (f"{info['last_complaint']}, {age} days ago. NHTSA publishes "
          "with a delay of some days.")),
         ("Last update", f"{pd.Timestamp(refresh['finished']):%b %d}" if refresh else "not yet",
          f"{refresh['finished'][:10] if refresh else 'Never'}. The data is updated every month on the 15th."),
         ("Data checks fine", f"{(c['Result'] == '✅ fine').sum()} / {len(c)}" if len(c) else "none", "Details at the bottom of the page"),
         ("Open warnings", f"{(a['status'] == 'open').sum()}", "Raised in the last 12 months")])

st.subheader("Warnings per month")
st.plotly_chart(warnings_per_month(a), width="stretch", config=NO_BAR)
st.caption("20 a month by design: 15 from the ranking and 5 for the fastest growth. Fewer means some places stayed empty.")

st.subheader("Your feedback")
metrics([("Votes", f"{len(votes)}", "Thumbs on a warning's page"),
         ("Useful", f"{useful / len(votes):.0%}" if len(votes) else "-", f"{useful} useful, {len(votes) - useful} false alarm"),
         ("Reviewed or dismissed", f"{len(reviews)}", f"{(reviews['state'] == 'dismissed').sum()} dismissed"),
         ("Watchlist", f"{len(watch)}", "Lines on your watchlist")])
if len(votes):
    shown = votes.merge(a[["alert_id", "vehicle", "component_group"]], on="alert_id", how="left").sort_values("at", ascending=False)
    st.dataframe(shown, hide_index=True, width="stretch", height=min(38 + 35 * len(shown), 300),
                 column_config={"alert_id": "Warning", "verdict": "Your vote", "at": "When (UTC)", "vehicle": "Vehicle",
                                "component_group": "Component"})
with st.expander("Move your feedback to another computer", icon=":material/sync_alt:"):
    st.markdown("Your clicks are kept in `data/feedback/feedback.db` on this computer and are not sent to GitHub. Download them here and "
                "upload the file on the other computer. On the free online app they are lost when the app restarts, so download them there too.")
    st.download_button("Download my feedback", feedback.export_csv(), file_name="recallradar-feedback.csv", mime="text/csv",
                       icon=":material/download:", on_click="ignore")
    upload = st.file_uploader("Upload a feedback file", type="csv", max_upload_size=2)
    if upload is not None and st.button("Add these clicks", icon=":material/upload:"):
        try:
            added = feedback.import_csv(upload.getvalue())
            st.success(f"Added {added['votes']} votes, {added['reviews']} reviews and {added['watchlist']} watchlist lines.")
        except (ValueError, KeyError) as error:
            st.error(f"This file could not be read: {error}")
data_checks()
footer()
