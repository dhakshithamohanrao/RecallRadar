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


# Names of people: after a title, after "my name is", after a job at the dealer, after "spoke with", in a signature.
_FIRST = ("James|John|Robert|Michael|Mike|William|Bill|David|Dave|Richard|Rick|Joseph|Joe|Thomas|Tom|Charles|Christopher|Chris|Daniel|Dan|Matthew|Matt|Anthony|Tony|Mark|Donald|Don"
          "|Steven|Steve|Paul|Andrew|Andy|Joshua|Josh|Kenneth|Ken|Kevin|Brian|Bryan|George|Timothy|Tim|Ronald|Ron|Edward|Ed|Jason|Jeffrey|Jeff|Ryan|Jacob|Jake|Gary|Nicholas|Nick|Eric"
          "|Jonathan|Stephen|Larry|Justin|Scott|Brandon|Benjamin|Ben|Samuel|Sam|Gregory|Greg|Frank|Alexander|Alex|Raymond|Ray|Patrick|Jack|Dennis|Jerry|Tyler|Aaron|Jose|Carlos|Juan|Luis"
          "|Mary|Patricia|Jennifer|Jen|Linda|Elizabeth|Barbara|Susan|Jessica|Sarah|Karen|Lisa|Nancy|Betty|Sandra|Margaret|Ashley|Kimberly|Kim|Emily|Donna|Michelle|Carol|Amanda|Melissa"
          "|Deborah|Debbie|Stephanie|Rebecca|Laura|Sharon|Cynthia|Kathleen|Kathy|Amy|Angela|Shirley|Anna|Brenda|Pamela|Emma|Nicole|Helen|Samantha|Katherine|Christine|Christina|Maria|Heather|Diane")
_JOB = r"(?:service|general|sales|shop|case|customer service)? ?(?:manager|advisor|adviser|writer|representative|rep|agent|adjuster|technician|officer|deputy|trooper|supervisor)"
_NAMES = [(re.compile(r"\b(?:Mr|Mrs|Ms|Dr)\. [A-Z][A-Za-z'-]+|\b(?:Mr|Mrs) [A-Z][A-Za-z'-]+|\b(?:MR|MRS)\.? [A-Z][A-Z'-]+"), "[name]"),
          (re.compile(r"\b((?i:my name is|sincerely,|regards,|signed,?)) (?!(?i:to|and|the|is|i|in|on|not|owner|just|concerned)\b)[A-Z][A-Za-z'-]+(?: [A-Z][A-Za-z'-]+)?"), r"\1 [name]"),
          (re.compile(rf"\b({_JOB},?(?: named| called)?) (?:{_FIRST})\b(?: (?!at|from|and|who|told|said|that|with|to|in|on|is|was|he|she|has|had|of|the)[A-Z][a-z'-]+)?", re.IGNORECASE), r"\1 [name]"),
          (re.compile(rf"\b((?:spoke|talked|speaking|dealt|met) (?:to|with)|named|called|contacted|per|thanks|thank you),? (?:{_FIRST})\b(?! (?:MOTOR|FORD|CHEV|HONDA|TOYOTA|DODGE|auto))", re.IGNORECASE), r"\1 [name]"),
          (re.compile(rf"\b(?:{_FIRST}) (?!Deere|Hancock|Motor|Ford|Chev|Honda|Toyota|Dodge|Nissan|Kia|Hyundai|Auto|Cars?|Light|Cooper)[A-Z][a-z]{{2,}}\b(?! (?:Ford|Chev|Honda|Toyota|Dodge|Nissan|Kia|Hyundai|Jeep|Auto|Motor|Chrysler|GMC|Buick))"), "[name]")]


def remove_names(text: str) -> str:
    """Hide names of people. Used on every text that is published; company names such as a dealer may stay."""
    for pattern, repl in _NAMES:
        text = pattern.sub(repl, text)
    return text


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
