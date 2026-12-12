"""Label the 200 test complaints yourself. Runs only on your computer, not in the live app.

From the project root:  streamlit run tools/label_complaints.py
Every answer is saved at once in data/labelled/labels_<reader>.csv, so you can stop at any time.
"""
import re
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data" / "labelled"
GROUPS = re.findall(r"\{name: ([^,]+),", (ROOT / "config" / "components.yaml").read_text(encoding="utf-8"))     # no extra package needed
NAMES = [*sorted(set(GROUPS) - {"Child seats"}), "No component named"]
READERS = {"Project owner": "owner", "Second person": "second_person"}

st.set_page_config("Label complaints", ":material/edit_note:", layout="centered")
st.title("Label complaints")
who = READERS[st.segmented_control("Who is labelling?", list(READERS), default="Project owner", required=True)]
path = FOLDER / f"labels_{who}.csv"
todo = pd.read_csv(FOLDER / "test_set.csv", dtype={"odi_no": str})
done = pd.read_csv(path, dtype={"odi_no": str}) if path.exists() else pd.DataFrame(columns=["nr", "odi_no", "component", "failure"])
left = todo[~todo["odi_no"].isin(done["odi_no"])]
st.progress(len(done) / len(todo), f"{len(done)} of {len(todo)} done. The first 50 are the most important.")
if left.empty:
    st.success("All done, thank you!")
    st.stop()

with st.expander("Rules"):
    st.markdown("- Choose the part that **failed first or mainly**, not everything that is mentioned.\n"
                "- Warning lights only: choose the system they belong to. Anti-lock brakes (ABS) count as brakes.\n"
                "- Braking without a reason, cameras and lane keeping: driver assistance.\n"
                "- Tailgate and hood locks: doors and latches. Stuck door: doors and latches.\n"
                "- Hybrid battery, screen, starting problems without a cause: electrical system.\n"
                "- Do not ask each other, and do not look at other label files. Guessing is fine.")
row = left.iloc[0]
with st.container(border=True):
    st.caption(f"Complaint {row['nr']}")
    st.text(row["text"])
with st.form(f"form_{who}_{row['odi_no']}", border=False):
    component = st.pills("Which part failed?", NAMES)
    failure = st.segmented_control("Does the text describe a failure of the car?", ["yes", "no"], default="yes",
                                   help="No: only a recall letter, waiting for parts, or something that is not a defect")
    if st.form_submit_button("Save and next", type="primary"):
        if component is None or failure is None:
            st.error("Please answer both questions.")
        else:
            new = pd.DataFrame([{"nr": row["nr"], "odi_no": row["odi_no"], "component": component, "failure": failure}])
            new.to_csv(path, mode="a", header=not path.exists(), index=False, lineterminator="\n")
            st.rerun()
if len(done) and st.button("Undo the last answer", icon=":material/undo:"):
    done.iloc[:-1].to_csv(path, index=False, lineterminator="\n")
    st.rerun()
