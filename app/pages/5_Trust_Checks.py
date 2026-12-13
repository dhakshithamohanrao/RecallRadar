"""Is the result luck? What version 2 improved, years, other settings, a second answer key, planted defects and blind spots."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.components.cards import NO_BAR, footer, metrics, page
from app.components.confidence import by_year, calibration_chart, headline
from app.components.data_access import clean_keywords, table
from app.components.language import comparison
from app.components.trust_charts import leads, planted, years
from app.components.upgrade import CURRENT, VERSION_1, publicity, test_results

MAIN = "Main method"
page("Trust checks", "verified")
y, s, p, inv, vol, ab, lab = (table(f"trust_{n}") for n in ("by_year", "sensitivity", "planted", "investigations", "bias_volume", "ablation", "labels"))

st.title("Can you trust the results?")
st.markdown("One good test can be luck. So the system was tested again in several other ways. These tests showed a weakness, and version 2 repairs it.")
new, found, equal = test_results().set_index("method"), table("smarter_planted_test").set_index("mix")["planted_found"], table("smarter_equal_coverage").set_index("method")
a = inv[inv["warnings"] == "all"].set_index("method")["caught"]
few = vol[vol["complaints_before"].isin(["0", "1-2"])]
metrics([("Settings where it leads", f"{(s['lead'] > 0).sum()} of {len(s)}", "Ahead of the best simple method in recalls caught early"),
         ("Investigations caught", f"{a[MAIN]:.0%}", f"Random warnings on the same issues: {a['Random: issues']:.0%}"),
         ("Planted defects found", f"{found[CURRENT]:.0%}", f"Artificial defects with 5 extra complaints a month. Version 1 found {found[VERSION_1]:.0%}."),
         ("Without complaints", f"{(few['caught'] * few['recalls']).sum():.0f} of {few['recalls'].sum()}", "Caught recalls among those with fewer than 3 complaints in the year before")])
st.markdown(f"""
- :material/check_circle: **Not just luck:** it beats random warnings in every year and in every setting.
- :material/help: **The lead over simple methods is small.** It disappears in some settings, and for new warnings alone it may be chance.
- :material/build: **Repaired in version 2:** version 1 overlooked clear new problems. It found only {found[VERSION_1]:.0%} of the planted
  defects, version 2 finds {found[CURRENT]:.0%}.
- :material/cancel: **Still a weakness:** where nobody complains, no warning is possible.
""")

st.subheader("What version 2 improved")
st.dataframe({"What": ["Recalls caught by new warnings", "Planted defects found", "Warnings a month needed to catch the same recalls", "False alarms a month at that level"],
              "Version 1": [f"{new.loc[VERSION_1, 'coverage']:.1%}", f"{found[VERSION_1]:.0%}", f"{equal.loc[VERSION_1, 'warnings_per_month']:.0f}",
                            f"{equal.loc[VERSION_1, 'false_alarms_per_month']:.0f}"],
              "Version 2": [f"{new.loc[CURRENT, 'coverage']:.1%}", f"{found[CURRENT]:.0%}", f"{equal.loc[CURRENT, 'warnings_per_month']:.0f}",
                            f"{equal.loc[CURRENT, 'false_alarms_per_month']:.0f}"]}, hide_index=True, width="stretch")
st.markdown("Version 2 raises no warning where a recall or investigation was announced in the year before, and keeps 5 of the 20 monthly places for the fastest "
            "growing problems. The number of places was chosen on 2017-2021. The idea came from the tests below, which had already used the later years, so this test is "
            "a little less strict than the first one. **The share of warnings that prove right did not improve:** about five in six are still false alarms. The 5 places "
            "for fast growth find planted defects, but with real recalls they prove right no more often than random warnings.")

fresh, refit = table("smarter_new_issues"), table("smarter_refit").set_index("method")
once, often = refit.iloc[0], refit.iloc[1]
st.subheader("Does it help to group the complaints again every quarter?")
st.markdown(f"**It finds new kinds of failures, but not more recalls.** Every quarter the complaints of the four years before were grouped again. {len(fresh)} new kinds "
            f"of failures appeared, and in 2024 only {often['no_issue_2024']:.0%} of the complaints fitted no group instead of {once['no_issue_2024']:.0%}. The share of "
            f"recalls caught stayed the same ({often['new_caught']:.1%} against {once['new_caught']:.1%}), so the warnings still use the groups of 2014-2021.")
with st.expander("The 30 largest new kinds of failures"):
    st.dataframe(fresh.head(30).assign(born=pd.to_datetime(fresh["born"]), keywords=fresh["keywords"].map(clean_keywords)), hide_index=True, width="stretch",
                 column_config={"born": st.column_config.DateColumn("First found", format="MMM YYYY"), "component_group": "Component",
                                "seed_size": st.column_config.NumberColumn("Complaints", help="In the group on the day it was found"),
                                "keywords": st.column_config.TextColumn("Typical words", width="large")})

st.subheader("Do the language tools help?")
st.markdown("Each tool was compared with a simple method on cases it had not seen. **Most help, one does not:** the small reader model is no better at matching recalls to "
            "issues, so it is not used for that. Everything ran on one computer with two small models, without a paid service.")
st.dataframe(comparison(), hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(c, format="%.0f") for c in ("Simple", "Tool")})
st.caption("In points of 100, higher is better. The hand labels for part and symptom were made by an AI assistant. The summaries of the warnings contain only counts and "
           f"quotes: an automatic check of all {table('ai_briefs_check')['briefs'].iat[0]:,} found {table('ai_briefs_check')['briefs_with_a_wrong_fact'].iat[0]} with a wrong fact.")

st.subheader("Does the learned ranking beat the simple score?")
h = headline()
st.markdown(f"Each month the {20} possible warnings with the highest score were compared with what followed. **It depends on the years.** In 2022-2025 the learned "
            f"ranking was right {h['risk_test']:.0%} of the time and the simple 0-100 score {h['rule_test']:.0%} (random: {h['random_test']:.0%}). In 2017-2020 the simple score "
            f"was better: {h['rule_dev']:.0%} against {h['risk_dev']:.0%}. The learned ranking leans on the component and the age of the car, and the components that get recalled "
            f"change over the years. The two scores pick only {h['overlap']:.0%} of the same top 20.")
left, right = st.columns(2, gap="large")
with left:
    st.plotly_chart(by_year(), width="stretch", config=NO_BAR)
    st.caption("2021 is left out: its outcomes fall into the test years.")
with right:
    st.plotly_chart(calibration_chart(), width="stretch", config=NO_BAR)
    st.caption(f"2022-2025. After the correction a stated chance is off by {100 * h['ece']:.1f} points on average, before by {100 * h['ece_raw']:.1f}. The range on every "
               f"warning (about ±{100 * h['width']:.0f} points) held in {h['inside']:.0%} of the groups of later years.")
st.markdown("- **Cost-based limits do not beat 20 warnings a month.** Almost no chance passes 20%, so warning only pays when a missed recall costs more than about five false alarms.\n"
            "- **Weighting the rare positive months did not help** (one point, within chance), and neither did blends of both scores.\n"
            "- **A warning on a sister model** does not make a warning more likely to be right, so it is shown, not counted.")

st.header("The tests of version 1")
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
               "had learned which cars and parts usually get recalled, so a new problem on an unusual part ranked low. The comparison with version 2 above used "
               "another random draw of defects.")
with right:
    st.subheader("Other settings")
    st.plotly_chart(leads(s), width="stretch", config=NO_BAR)
    st.caption("Lead over the best simple method, in points of recalls caught, with 95% ranges. Right of the line: the main method is better.")

st.subheader("Do recalls cause complaints?")
pub = table("smarter_publicity")
st.plotly_chart(publicity(pub), width="stretch", config=NO_BAR)
after = pub[pub["month"].between(0, 4)]["relative"].mean() - 1
st.caption(f"Complaints about the recalled car and component, compared with 4 to 12 months before, for {pub['recalls'].iloc[0]:,} recalls. Complaints that mention "
           f"a recall letter are left out. They rise by about {pub[pub['month'].between(-3, -1)]['relative'].mean() - 1:.0%} in the three months before the announcement and by "
           f"{after:.0%} just after it. So part of the complaints after a recall is an echo of the news, one more reason not to warn about known problems.")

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
