"""Clean complaint text, remove personal data and flag texts that must not raise an alert.

Complaint text is untrusted data written by the public. It is cleaned, never interpreted.
"""
import re

_BOILERPLATE = [
    r"INFORMATION REDACTED PURSUANT TO THE FREEDOM OF INFORMATION ACT(?: \(FOIA\))?,? ?5 ?U\.?S\.?C\.? ?552\(B\)\(6\)",
    r"\[?\bX{3,}\b\]?",                                  # redaction markers XXX, [XXX]
    r"^\s*TL[*-]\s*",                                      # hotline prefix
    r"\*[A-Z]{2,3}\b\.?",                                # operator initials such as *TR, *DT
    r"What component or system failed or malfunctioned,? and is it available for inspection upon request\?",
    r"How was your safety or the safety of others put at risk\?",
    r"Has the problem been reproduced or confirmed by a dealer or independent service center\?",
    r"Has the vehicle or component been inspected by the manufacturer, police, insurance representatives or others\?",
    r"Were there any warning lamps, messages or other symptoms of the problem prior to the failure,? and when did they first appear\?",
]
_PERSONAL = [
    (r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", "[email]"),
    (r"(?<!\d)(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}(?!\d)", "[phone]"),
    (r"\b(?=[A-HJ-NPR-Z0-9]*\d)(?=[A-HJ-NPR-Z0-9]*[A-HJ-NPR-Z])[A-HJ-NPR-Z0-9]{17}\b", "[vin]"),
]
_BOILER_RE = re.compile("|".join(f"(?:{p})" for p in _BOILERPLATE), re.IGNORECASE)
_PERSONAL_RE = [(re.compile(p, re.IGNORECASE), r) for p, r in _PERSONAL]

# A recall that already exists: the owner got the notice, or the repair parts are missing.
# A campaign number alone is not enough: operators also note "the VIN was not included in
# NHTSA campaign number ..." under a genuine new failure.
_RECALL_NOTICE = re.compile(
    r"REC(?:EI|I|IE)VED (?:AN? |THE |THIS |ORIGINAL |MULTIPLE |SEVERAL |MY )*(?:SAFETY )?(?:RECALL )?(?:NOTICES?|NOTIFICATIONS?|LETTERS?)\b[^.]{0,60}(?:RECALL|CAMPAIGN)"
    r"|REC(?:EI|I|IE)VED (?:AN? |THE |THIS |ORIGINAL |MULTIPLE |SEVERAL |MY )*(?:SAFETY )?RECALL (?:NOTICES?|NOTIFICATIONS?|LETTERS?)"
    r"|RECALL (?:NOTICE|NOTIFICATION|LETTER)[^.]{0,80}\bRECEIVED"
    r"|RECALL(?:ED)?\b[^.]{0,120}\bPARTS?\b[^.]{0,60}(?:UNAVAILABLE|NOT (?:YET )?(?:BEEN )?(?:AVAILABLE|READY|IN))"
    r"|PARTS?\b[^.]{0,60}(?:UNAVAILABLE|NOT (?:YET )?(?:AVAILABLE|READY))[^.]{0,120}\bRECALL"
    r"|PART (?:TO DO|NEEDED)[^.]{0,60}(?:UNAVAILABLE|NOT (?:YET )?AVAILABLE)", re.IGNORECASE)
_CAMPAIGN = re.compile(r"NHTSA (?:CAMPAIGN|RECALL) (?:NUMBER|NO|ID)|\b\d{2}[VE]-?\d{3}(?:000)?\b", re.IGNORECASE)
_SPANISH = re.compile(r"\b(?:el|la|los|que|de|en|una?|por|con|mi|carro|vehiculo|cuando)\b", re.IGNORECASE)
_ENGLISH = re.compile(r"\b(?:the|and|to|my|was|is|it|of|in|on|while|when|car|vehicle)\b", re.IGNORECASE)


def clean_text(text: str) -> str:
    t = _BOILER_RE.sub(" ", text or "")
    for pattern, repl in _PERSONAL_RE:
        t = pattern.sub(repl, t)
    return re.sub(r"\s+", " ", t).strip()


def is_recall_notice(text: str) -> bool:
    """True when the complaint follows an existing recall, so it cannot be an early signal."""
    return bool(_RECALL_NOTICE.search(text or ""))


def mentions_campaign(text: str) -> bool:
    """True when an existing NHTSA campaign is named: possible publicity effect, kept as a signal."""
    return bool(_CAMPAIGN.search(text or ""))


def is_english(text: str) -> bool:
    """Rough check that is good enough to spot the few Spanish complaints."""
    return len(_ENGLISH.findall(text or "")) >= len(_SPANISH.findall(text or ""))


def text_key(text: str) -> str:
    """Letters and digits only, lower case, first 600 characters: equal for copied texts."""
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())[:600]
