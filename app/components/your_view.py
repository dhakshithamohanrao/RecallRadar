"""Pro phase 6: the panel on a warning's page where you vote, mark it reviewed, watch the car and take a PDF along."""
import pandas as pd
import streamlit as st

from app.components import feedback
from app.components.lifecycle import with_stage
from app.components.report import alert_pdf

REVIEW_LABELS = {"Active": None, "Reviewed": "reviewed", "Dismissed": "dismissed"}


def _vote(alert_id: str) -> None:
    value = st.session_state[f"vote-{alert_id}"]
    feedback.vote(alert_id, None if value is None else ("useful" if value == 1 else "false alarm"))


def _review(alert_id: str) -> None:
    feedback.review(alert_id, REVIEW_LABELS[st.session_state[f"review-{alert_id}"] or "Active"])


def stage_now(a: pd.DataFrame, alert_id: str) -> str:
    return with_stage(a.reset_index(), feedback.read("reviews")).set_index("alert_id").at[alert_id, "stage"]


def panel(a: pd.DataFrame, w: pd.Series, chance: str | None, reasons: list[str], brief: list[str], quotes: pd.DataFrame,
          after: pd.DataFrame) -> None:
    """a: all warnings indexed by alert_id; w: the chosen one."""
    alert_id, stage = w.name, stage_now(a, w.name)
    with st.container(border=True):
        st.markdown(f"**Your view** · now: **{stage}**", help="New, Rising, Steady or Calmer compare the newest 3 months with the 3 months "
                    "before the warning. Reviewed and Dismissed are set by you. Closed: raised over a year ago.")
        with st.container(horizontal=True, vertical_alignment="center"):
            verdict = feedback.verdict_of(alert_id)
            st.caption("Useful or false alarm?")
            st.feedback("thumbs", key=f"vote-{alert_id}", on_change=_vote, args=(alert_id,),
                        default=None if verdict is None else int(verdict == "useful"))
            current = {v: k for k, v in REVIEW_LABELS.items()}[feedback.review_of(alert_id)]
            st.segmented_control("Mark as", list(REVIEW_LABELS), default=current, key=f"review-{alert_id}", on_change=_review,
                                 args=(alert_id,), label_visibility="collapsed")
            on_list = bool(feedback.watched(a.loc[[alert_id]]).iat[0])
            if st.button("Watching this car" if on_list else "Watch this car", icon=":material/visibility:", disabled=on_list,
                         help="Adds make and model to your watchlist"):
                feedback.watch(w["make"], w["model"])
                st.rerun()
            pdf = alert_pdf(w, chance, reasons, brief, [(q.quote, q.odi_no) for q in quotes.itertuples()],
                            [f"{r.kind.capitalize()} {r.event_id}, {r.event_date:%d %b %Y}: {r.text[:200]}" for r in after.itertuples()], stage)
            st.download_button("PDF report", pdf, file_name=f"recallradar-{alert_id}.pdf", mime="application/pdf", icon=":material/download:",
                               on_click="ignore")
        st.caption("Your clicks are kept in a small file on the computer that runs the dashboard (see Monitoring).")
