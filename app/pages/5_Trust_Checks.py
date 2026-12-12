"""Is the result luck? Years, other settings, a second answer key, planted defects and blind spots."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.components.cards import NO_BAR, footer, metrics, page
from app.components.data_access import table
from app.components.trust_charts import leads, planted, years

MAIN = "Main method"
page("Trust checks", "verified")
y, s, p, inv, vol, ab, lab = (table(f"trust_{n}") for n in ("by_year", "sensitivity", "planted", "investigations", "bias_volume", "ablation", "labels"))

st.title("Can you trust the results?")
st.markdown("One good test can be luck. So the system was tested again in several other ways. Nothing in the method was changed afterwards.")
five = p[p["extra_per_month"] == 5].set_index("method")["found"]
a = inv[inv["warnings"] == "all"].set_index("method")["caught"]
few = vol[vol["complaints_before"].isin(["0", "1-2"])]
metrics([("Settings where it leads", f"{(s['lead'] > 0).sum()} of {len(s)}", "Ahead of the best simple method in recalls caught early"),
         ("Investigations caught", f"{a[MAIN]:.0%}", f"Random warnings on the same issues: {a['Random: issues']:.0%}"),
         ("Planted defects found", f"{five[MAIN]:.0%}", f"Artificial defects with 5 extra complaints a month. A plain growth test finds {five['Issues + growth']:.0%}"),
         ("Caught, few complaints", f"{(few['caught'] * few['recalls']).sum():.0f} of {few['recalls'].sum()}", "Recalls with fewer than 3 complaints in the year before")])
st.markdown(f"""
- :material/check_circle: **Not just luck:** it beats random warnings in every year and in every setting.
- :material/help: **The lead over simple methods is small.** It disappears in some settings, and for new warnings alone it may be chance.
- :material/cancel: **It has a real weakness:** it overlooks clear new problems. A plain growth test finds
  {five['Issues + growth']:.0%} of the planted defects, the main method only {five[MAIN]:.0%}.
""")

st.subheader("Year by year")
only_new = st.toggle("Count only new warnings", help="Leaves out warnings where a recall or investigation on the same vehicle and component "
                                                   "already existed in the year before.")
st.plotly_chart(years(y[y["warnings"] == ("new" if only_new else "all")]), width="stretch", config=NO_BAR)
st.caption("Share of each year's recalls that had a warning before. Every year is scored by a model that only knew earlier years. 2026 is not complete.")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Planted defects")
    st.plotly_chart(planted(p), width="stretch", config=NO_BAR)
    st.caption("216 artificial defects were added to quiet issues, each lasting 6 months. Shown is the share found within a year. The main method "
               "has learned which cars and parts usually get recalled, so a new problem on an unusual part ranks low.")
with right:
    st.subheader("Other settings")
    st.plotly_chart(leads(s), width="stretch", config=NO_BAR)
    st.caption("Lead over the best simple method, in points of recalls caught, with 95% ranges. Right of the line: the main method is better.")

st.subheader("Blind without complaints")
st.dataframe(vol.assign(caught=100 * vol["caught"])[["complaints_before", "recalls", "caught"]], hide_index=True, width="stretch",
             column_config={"complaints_before": "Complaints in the year before the recall", "recalls": "Recalls",
                            "caught": st.column_config.ProgressColumn("Caught early", format="%.0f%%", min_value=0, max_value=100)})
st.markdown("Makes with many complaints also get more warnings, almost in proportion. **The number of warnings shows how much people complain, "
            "not how good a car is.**")

with st.expander("What happens when one part is removed?"):
    st.dataframe((ab.assign(caught=100 * ab["caught"], change=100 * ab["change"]))[["method", "without", "caught", "change"]], hide_index=True, width="stretch",
                 column_config={"method": st.column_config.TextColumn("Method", width="medium"), "without": st.column_config.TextColumn("Without", width="large"),
                                "caught": st.column_config.NumberColumn("Recalls caught", format="%.1f%%"),
                                "change": st.column_config.NumberColumn("Change, points", format="%+.1f")})
    st.caption("Vehicle age, total complaints and the component matter most. Growth and severity hardly matter.")
with st.expander("How good are the component labels?"):
    ai = lab[lab["reader"] == "ai_assistant"]
    st.dataframe(ai.assign(right=100 * ai["right"])[["compared_with_reader", "right"]], hide_index=True, width="stretch",
                 column_config={"compared_with_reader": "Compared with the reader", "right": st.column_config.NumberColumn("Same component", format="%.0f%%")})
    st.caption(f"{ai['complaints'].iloc[0]} random complaints from 2022-2025, read without seeing the official component. The reader was an AI assistant, "
               "so this still needs a check by people.")
st.markdown("More detail: [model card](https://github.com/dhakshithamohanrao/RecallRadar/blob/main/docs/model_card.md) and "
            "[data sheet](https://github.com/dhakshithamohanrao/RecallRadar/blob/main/docs/data_sheet.md).")
footer()
