"""Pro phase 6: what is new, rising and calmer this month, as a page and a file to keep."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.components.cards import DISCLAIMER, footer, page
from app.components.data_access import alerts
from app.components.digest import digest, digest_markdown
from app.components.feedback import read
from app.components.lifecycle import last_month, with_stage

page("Digest", "summarize")
newest = last_month()
parts = digest(with_stage(alerts(), read("reviews")), newest)
st.title(f"Digest of {newest:%B %Y}")
st.markdown("The month in short. **New**: raised this month. **Rising**: open warnings with at least 3 more complaints in the newest "
            "3 months than in the 3 months before the warning. **Calmer**: half as many or fewer.")
st.download_button("Download the digest", digest_markdown(parts, newest, DISCLAIMER), file_name=f"recallradar-digest-{newest:%Y-%m}.md",
                   mime="text/markdown", icon=":material/download:", on_click="ignore")
config = {"Severity": st.column_config.ProgressColumn("Severity", min_value=0, max_value=100, format="%.0f"),
          "Typical words": st.column_config.TextColumn("Typical words", width="medium")}
for name, d in parts.items():
    st.subheader(f"{name} ({len(d)})")
    if d.empty:
        st.caption("None this month.")
    else:
        st.dataframe(d, hide_index=True, width="stretch", height=min(38 + 35 * len(d), 320), column_config=config)
st.caption("Rising does not mean a recall is coming: popular cars get more complaints, and some months bring more than others.")
footer()
