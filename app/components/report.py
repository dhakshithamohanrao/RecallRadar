"""Pro phase 6: one warning as a one-page PDF, built in memory for the download button."""
from datetime import date

import pandas as pd
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from app.components.cards import DISCLAIMER

BLUE = (42, 120, 214)
GREY = (90, 100, 112)


def plain(text: str) -> str:
    """The built-in PDF fonts only know Latin-1: turn typographic signs into plain ones and drop the rest."""
    swap = {"–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"', "…": "...", "·": "-",
            "−": "-", " ": " "}
    text = "".join(swap.get(ch, ch) for ch in str(text))
    return text.encode("latin-1", "ignore").decode("latin-1")


class _Pdf(FPDF):
    def footer(self) -> None:
        self.set_y(-18)
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(*GREY)
        self.multi_cell(0, 3.5, plain(f"RecallRadar - {DISCLAIMER} Page {self.page_no()}."), align="C")


def _heading(pdf: FPDF, text: str) -> None:
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(*BLUE)
    pdf.cell(0, 7, plain(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 9.5)


def _lines(pdf: FPDF, items: list[str]) -> None:
    for item in items:
        pdf.multi_cell(0, 5, plain(f"-  {item}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def alert_pdf(w: pd.Series, chance: str | None, reasons: list[str], brief: list[str], quotes: list[tuple[str, str]],
              after: list[str], stage: str) -> bytes:
    """w: one row of the warnings table. quotes: (text, NHTSA number). after: what happened next, one line each."""
    pdf = _Pdf(format="A4")
    pdf.set_margins(16, 16, 16)
    pdf.set_auto_page_break(True, margin=24)
    pdf.set_title(plain(f"RecallRadar warning {w.name}"))
    pdf.set_author("RecallRadar")
    pdf.add_page()
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(*GREY)
    pdf.cell(0, 5, plain(f"RecallRadar warning {w.name} - report of {date.today():%d %b %Y}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "B", 17)
    pdf.set_text_color(0, 0, 0)
    pdf.multi_cell(0, 8, plain(w["vehicle"]), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10.5)
    pdf.multi_cell(0, 5.5, plain(f"{w['component_group']} - typical words: {w['keywords']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    _heading(pdf, "The warning")
    why = "because it grew fast" if w["reason"] == "fast growth" else "by the learned ranking"
    _lines(pdf, [f"Raised in {w['alert_date']:%B %Y} {why}; status: {w['status']}; now: {stage}",
                 (f"{w['complaints_3m']} complaints in the 3 months before, {w['complaints_12m']} in the 12 months before, "
                 f"{w['severe_12m']} of them with a crash, fire, injury or death"),
                 f"Severity score {w['severity_score']:.0f} of 100",
                 *([f"Chance of a recall or investigation within 12 months: {chance}"] if chance else [])])
    if reasons:
        _heading(pdf, "What moves the chance most")
        _lines(pdf, reasons)
    if brief:
        _heading(pdf, "In short")
        _lines(pdf, brief)
    if quotes:
        _heading(pdf, "What owners wrote (unverified)")
        for text, odi in quotes:
            pdf.multi_cell(0, 5, plain(f'"{text}"'), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_text_color(*GREY)
            pdf.cell(0, 5, plain(f"NHTSA complaint {odi}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_text_color(0, 0, 0)
            pdf.ln(1)
    _heading(pdf, "What happened next")
    _lines(pdf, after or ["No recall or investigation on this vehicle and component since then."])
    return bytes(pdf.output())
