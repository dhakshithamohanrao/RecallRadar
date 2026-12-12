"""The part of a complaint that describes the failure.

Hotline operators type complaints into a template, and owners name their car. Without this step
the clusters follow the template and the brand instead of the defect.
"""
import re

import pandas as pd

_TEMPLATE = [
    r"\bthe contact (?:also )?(?:owns?|owned|leases?|leased|rented|rents) an? [^.]*\.",
    r"\bthe (?:manufacturer|local dealer|dealer|dealership)s? (?:was|were|had been|had not been)(?: not| also)? (?:notified|contacted|made aware|informed)[^.]*\.",
    r"\bthe vehicle (?:was|had)(?: not)?(?: yet)?(?: been)? (?:repaired|diagnosed|taken to|inspected)[^.]*\.",
    r"\bthe (?:approximate )?failure mileage (?:was|is)[^.]*\.", r"\bthe (?:current|approximate)[^.]{0,30}mileage[^.]*\.",
    r"\bthe VIN (?:was|is)[^.]*\.", r"\bno further assistance[^.]*\.", r"\ba dealer was not contacted[^.]*\.",
    r"\bthe cause of the failure was not[^.]*\.", r"\bsee attached[^.]*\.?", r"\bupdated \d[\d/]*\b"]
_SENTENCES = re.compile("|".join(_TEMPLATE), re.IGNORECASE)
_PHRASES = re.compile(r"\b(?:the )?consumer (?:writes|wrote|stated|states)(?: in)?(?: regards?| regarding)?(?: to| that)?\b|\bthe contact (?:also |further )?(?:stated|indicated|mentioned|noticed|reported|became aware)(?: that)?\b"
                      r"|\[(?:phone|email|vin)\]|\bNHTSA (?:campaign|recall) (?:number|no|id)\b[^.]{0,60}|\b(?:19|20)\d\d\b", re.IGNORECASE)


def readable_text(text: str) -> str:
    """For people: without the template sentences, but with the name and year of the car."""
    t = re.sub(r"\s+", " ", _SENTENCES.sub(" ", text or "")).strip()
    return t if len(t) >= 20 else (text or "").strip()


def issue_text(text: str, make: str = "", model: str = "") -> str:
    t = _PHRASES.sub(" ", _SENTENCES.sub(" ", text or ""))
    for name in {make, make.replace("-", " "), model, *make.split("-")} - {""}:
        t = re.sub(rf"\b{re.escape(name)}s?\b", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+([.,;])", r"\1", re.sub(r"\s+", " ", t)).strip(" .,;")
    return t if len(t) >= 20 else (text or "").strip()


def issue_texts(df: pd.DataFrame) -> list[str]:
    return [issue_text(t, mk, md) for t, mk, md in zip(df["text"], df["make"], df["model"])]
