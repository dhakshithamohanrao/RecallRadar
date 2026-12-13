"""Structured facts from one complaint: part, symptom, speed, conditions and consequence.

No language model. Word rules with closed word lists, so nothing can be invented and no text can change the output
format. When the rules find no part or symptom, the nearest description by meaning can fill the gap (`fill_by_meaning`).
"""
import re
from dataclasses import asdict, dataclass, field

import numpy as np

NONE = "none"
# value -> (pattern, weight). A specific word counts more than a general one.
PARTS = {
    "engine": (r"engines?|motor (?:mount|oil)?|camshafts?|lifters?|pistons?|timing (?:chain|belt)|crankshaft|cylinders?|head gasket|valves?|turbo(?:charger)?|misfir\w+|connecting rods?|spark plugs?|cam phasers?", 1.0),
    "cooling system": (r"coolant|antifreeze|radiator|water pump|thermostat|cooling fan|overheat\w*", 1.3),
    "oil system": (r"(?:engine |motor )?oil (?!change|and tire|field)|quarts? of oil|oil$", 1.2),
    "fuel system": (r"fuel (?!economy|mileage)|gas(?:oline)? (?:tank|smell|odor|leak\w*|fumes|pump)|injectors?|evap\b|canister|purge valve", 1.4),
    "transmission": (r"transmission|gears?\b(?! box)|gearbox|clutch|torque converter|shifter|shift(?:s|ing|ed)?\b|cvt|drive ?shaft|axles?|differential|transfer case", 1.4),
    "brakes": (r"brakes?\b(?! light)|brake (?:pedal|line|booster|fluid|caliper)s?|abs\b|rotors?|calipers?|master cylinder|parking brake|emergency brake(?! assist)", 1.1),
    "driver assistance": (r"collision (?:warning|avoidance|mitigation|assist)|(?:automatic )?emergency braking|lane (?:keep\w*|departure|assist\w*)|auto-?pilot|adaptive cruise|cruise control|blind spot|phantom brak\w+|full self.driving|radar sensor|eyesight", 1.6),
    "steering": (r"(?:power )?steering(?! wheel controls)|steer\b|rack and pinion|tie rods?|steering (?:wheel|column|rack|gear|coupling)", 1.5),
    "suspension": (r"suspension|control arms?|struts?|shocks?\b|sway bars?|ball joints?|coil springs?|leaf springs?|death wobble", 1.7),
    "wheels and tires": (r"tires?\b(?! rotation)|rims?\b|lug nuts?|wheel (?:bearing|hub|studs?)s?|tread|tpms|blow ?outs?|side ?wall", 1.3),
    "air bag": (r"air ?bags?|takata|srs|clock ?spring|occupant (?:sensor|classification)|inflators?", 1.4),
    "seat belt": (r"seat ?belts?|buckles?|retractors?", 1.8),
    "seat": (r"seats?\b(?! ?belts?)|head ?rests?|seat heaters?", 0.8),
    "battery and charging": (r"batter(?:y|ies)|alternators?|charging (?:system|port|unit)|iccu|charger", 1.5),
    "starting system": (r"ignition(?! coils?)|starters?\b|key ?fobs?|push.(?:button|start)|start button|auto.?start", 1.5),
    "electrical system": (r"electrical|wiring|wires?\b|fuses?|short circuit|control module|harness|computer", 1.0),
    "display and camera": (r"(?:back.?up|rear.?view|rear|reverse) camera|touch ?screen|infotainment|screens?|instrument (?:cluster|panel)|speedometer|display|radio", 1.5),
    "lights": (r"head ?lights?|head ?lamps?|tail ?lights?|brake lights?|turn signals?|low beams?|high beams?|blinkers?|daytime running", 1.6),
    "glass": (r"windshields?(?! wipers?)|windows?\b|sun ?roofs?|moon ?roofs?|glass|rear window|mirrors?|wipers?|defrost\w*", 1.4),
    "doors and latches": (r"doors?\b(?! panel)|lift ?gates?|tail ?gates?|hatch|latch\w*|trunk|door (?:lock|handle|actuator)s?|hood (?:latch|flew|came)", 1.3),
    "body and frame": (r"sub ?frames?|frames?\b|rust\w*|corro\w+|paint|bumpers?|chassis|roof rail", 1.3),
    "accelerator": (r"accelerator|gas pedal|throttle|unintended acceleration|sudden(?:ly)? accelerat\w+|accelerated (?:on its own|by itself|uncontrol\w+|independently|suddenly)|surg(?:e|ed|ing)", 1.3),
}
# Checked from top to bottom among the symptoms that occur first or most often; specific ones first.
SYMPTOMS = {
    "does not deploy": (r"(?:air ?bags?|none)[^.]{0,40}(?:not|never|fail\w*|n't)[^.]{0,12}deploy\w*|fail\w* to deploy", 2.5),
    "brakes by itself": (r"phantom brak\w+|(?:slam\w*|appl\w+|hit)(?: on)? (?:the |its )?brakes? (?:on its own|by itself|for no|when|hard|suddenly|unexpect\w+)|brak\w+ (?:by itself|on its own|for no)|(?:car|vehicle|it) (?:suddenly |abruptly |randomly )?(?:brak(?:es|ed)|breaks) (?:hard|by|on its|for no|unexpect\w+|suddenly)|start\w* to brake|repeatedly appl\w+ the brakes", 2.5),
    "accelerates by itself": (r"unintended acceleration|accelerat\w+ (?:on its own|by itself|independently|uncontrol\w+|suddenly|without)|suddenly accelerat\w+|sudden acceleration|uncontrollably accel\w+|lurch(?:ed|es) forward|took off on its own|surged forward|unexpectedly accelerat\w+|accelerated (?:at|with)", 2.2),
    "rolls away": (r"roll(?:s|ed|ing)? (?:back\w*|away|forward|down)|roll ?away|still rolls", 2.0),
    "fire or smoke": (r"(?:caught|on|engine|vehicle|electrical|car) fire|flames?|smok(?:e|ing|ed)\b|burst into|burned to", 1.8),
    "overheats": (r"over ?heat\w*|running hot|temperature gauge|steam", 1.8),
    "burns oil": (r"oil consumption|consum\w+ (?:\w+ ){0,3}oil|burn\w* (?:\w+ ){0,3}oil|guzzl\w+ oil|low (?:engine )?oil|oil level|quarts? of (?:\w+ ){0,3}oil", 1.8),
    "leaks": (r"leak\w*|fumes|(?:gas|fuel|gasoline) (?:smell|odor)|smell of (?:gas|fuel)|water intrusion|condensation|pour\w* out", 1.4),
    "brakes fail": (r"brakes? (?:pedal )?(?:\w+ ){0,3}(?:fail\w*|to the floor|did not|didn't|not (?:work|stop|respond)\w*|went out|unresponsive|gave out|lost|became hard|got hard|stiff)|(?:loss of|lost|no|hard) brak\w*|fail\w* to stop|would(?:n't| not) stop|pedal (?:went|pushed|depressed)?[^.]{0,20}to the floor|braking system failed", 2.0),
    "steering fails": (r"(?:power )?steering (?:\w+ ){0,4}(?:fail\w*|lock\w*|lost|stiff|stick\w*|stuck|notchy|hard|out|loss|malfunction\w*|difficult|not work\w*)|(?:loss of|lost) (?:power )?steering|(?:hard|difficult|unable|cannot|can't|could not) (?:to )?(?:steer|turn the (?:steering )?wheel)|steering wheel[^.]{0,40}(?:lock|stick|stuck|seiz)\w*|sticky steering", 2.2),
    "does not start": (r"(?:not|n't|fail\w*|refus\w+|unable|hard) (?:to )?(?:re)?start(?!ed)|no.start|would(?:n't| not) turn (?:on|over)|dead battery|battery (?:dies|died|dead)|issue is in starting|start normally", 1.7),
    "loses power or stalls": (r"stall\w*|lost (?:\w+ )?(?:power|propulsion)|loss of (?:\w+ )?(?:power|propulsion|acceleration)|los(?:e|es|ing) (?:\w+ )?power|shut(?:s|ting)? (?:\w+ )?(?:off|down)|died|cut off|engine (?:seiz\w+|fail\w*|quit)|limp mode|reduced (?:engine )?power|reduced speed|stopped dead|inoperable", 1.7),
    "shifts wrongly": (r"(?:hard|rough|harsh|erratic|late|delayed) (?:\w+ )?(?:up and down )?shift\w*|shift\w* (?:hard|rough|harsh|errat)\w*|slipp?(?:s|ed|ing)|(?:into|in|out of) (?:gear|reverse|park|drive|neutral|3rd|2nd)\b|inadvertently shift\w*|gear(?:s)? (?:grind|stuck)", 1.4),
    "jerks or hesitates": (r"jerk\w*|hesitat\w*|stutter\w*|buck(?:s|ed|ing)\b|lurch\w*|surg(?:es|ing)\b|lag\b|misfir\w+", 1.5),
    "shakes": (r"shak(?:e|es|ing|y)\b|shudder\w*|vibrat\w*|wobbl\w*|trembl\w*", 1.5),
    "display fails": (r"(?:screen|display|camera|cluster|radio)[^.]{0,50}(?:blank|black|froze\w*|goes? (?:out|dark)|went (?:out|dark|black|blank)|not work\w*|fail\w*|loop|flicker\w*|off\b)|(?:blank|black) screen|failed to be displayed", 2.0),
    "does not open or close": (r"(?:doors?|lift ?gate|tail ?gate|hatch|trunk|latch|lock|window|hood)[^.]{0,60}(?:not|n't|fail\w*|unable|inadvertently|randomly|stuck|jam\w*)[^.]{0,25}(?:open|clos|latch|lock|shut|unlock)\w*|doors? (?:\w+ ){0,3}(?:opened|opens|flew open)|(?:gate|hood)[^.]{0,20}(?:dropped|opens|flew)", 2.0),
    "breaks or cracks": (r"crack\w*|shatter\w*|broke\b|broken|explod\w*|burst|blow ?out|ruptur\w*|fell off|detach\w*|separat\w*|came (?:off|loose)|snapped|peel\w*|bulg\w+", 1.3),
    "rust": (r"rust\w*|corro\w*", 1.5),
    "noise": (r"nois\w*|grind\w*|clunk\w*|rattl\w*|squeal\w*|whin(?:e|ing)\b|whistl\w*|knock\w*|clank\w*|clicking|loud bang|humming|popping", 1.1),
    "warning light": (r"(?:warning|indicator|engine|air ?bag|abs|service|dash(?:board)?|brake|tpms|oil|seat ?belt)(?: \w+){0,3} (?:light|lights|lamp|message|illuminat\w*)\b|lights? (?:came|come|coming|stay\w*|is|was|are|were|keeps?) on|blinking|error message|illuminated", 0.8),
    "does not work": (r"(?:not|n't|stopped|quit|never) (?:\w+ )?(?:work\w*|function\w*|operat\w*|activate)|inoperative|malfunction\w*|non.?functional|fail(?:ed|s|ure|ing)?\b", 0.6),
}
CONDITIONS = {
    "highway": r"highway|freeway|interstate|expressway|motorway|turnpike",
    "turning": r"(?:while|when|making|made|was) (?:\w+ ){0,3}(?:turning(?! (?:on|off|over|the key|key))|(?:left|right|u).turn)|turning (?:left|right|into)|(?:left|right) turn",
    "braking": r"(?:while|when|upon) (?:\w+ ){0,4}brak(?:e|ing)\b|braking caused|(?:appl|press|depress)\w* (?:on )?(?:the |my )?brake|coming to a stop|slowing down",
    "accelerating": r"(?:while|when|attempt\w*|trying|upon) (?:to |\w+ ){0,3}(?:accelerat\w+|pressing on gas|press\w* (?:on )?the gas)|merging|speeding up|depress\w* the accelerator|tak(?:e|ing) off from",
    "reversing": r"revers(?:ing|ed)(?! camera)|in(?:to)? reverse|back(?:ing|ed) (?:up|out|into)",
    "parked": r"(?:was|while|were|is|when|been|sitting) (?:\w+ )?(?:parked|stationary)|parked (?:in|at|on|overnight)|put it in park|placed in park",
    "stopped": r"(?:stopped|sitting|waiting|stop) (?:\w+ )?at (?:a |the )?(?:\w+ )?(?:light|sign|intersection|stop)|at a (?:red|stop) ?(?:light|sign)|idling|come to a stop",
    "starting": r"(?:after|when|while|upon) (?:\w+ ){0,2}start(?:ing|s)\b(?! to)|start(?:s|ed)? in the morning|attempt\w* to (?:re)?start|start (?:the|my) (?:car|vehicle|engine)|push the start",
    "rain or snow": r"rain\w*|snow\w*|\bice\b|icy|sleet|wet (?:road|weather|pavement)",
    "cold": r"cold (?:weather|day|temp\w*|morning|start\w*|outside)|below (?:zero|freezing)|freezing",
    "hot": r"hot (?:weather|day|outside|temp\w*)|in the heat|summer heat",
    "night": r"at night|dark(?:ness)? (?:road|out)|night ?time",
}
CONSEQUENCES = {                                                   # the most serious one counts
    "injury": r"(?:sustain|suffer|receiv)\w* (?:\w+ ){0,4}(?:injur\w*|bruis\w*|concussion|whiplash|burns|fractur\w*)|was (?:injured|killed|hospitali\w+)|were (?:injured|killed)|(?:broke|fractured) (?:my|his|her) |taken to (?:the |a )?(?:hospital|er\b|emergency)|fatal\w*|passed away",
    "fire": r"caught (?:on )?fire|burst into flames|engulfed|flames? (?:under|from|coming)|(?:vehicle|car|engine) (?:was |is )?on fire|fire department",
    "crash": r"(?:was |were )?involved in (?:a |an )?(?:\w+ )?(?:accident|collision|crash)|crash(?:ed|ing) into|(?:car|vehicle|truck|and|i|it) (?:\w+ )?(?:struck|hit|rear.ended|collided)|caus(?:ed|ing) (?:me |us |him |her |the vehicle )?to (?:hit|crash|strike)|total(?:ed|led)|police report was filed|t.boned|ran into",
    "near crash": r"(?:almost|nearly|near) (?:\w+ ){0,5}(?:accident|collision|crash\w*|hit|rear.ended|killed|struck)|near.miss|narrowly",
    "stranded": r"tow(?:ed|ing|.truck)\b|strand\w+|stuck on the (?:side|road)|side of the (?:road|highway)|flatbed",
}
_NEGATED = re.compile(r"(?:there (?:was|were) )?\b(?:no|not|without|never|any|did not have) (?:\w+ ){0,2}(?:warning|indicator|check engine|injur\w*|accident|fire|crash|prior|recall)(?:[^.,;]{0,25}(?:illuminated|lights?|lamps?|signs?|messages?|indicators?|symptoms?|sustained|reported))?"
                      r"|could have (?:\w+ ){0,12}(?:accident|crash\w*|injur\w*|killed|collision|fire)|risk of (?:\w+ ){0,5}(?:crash|fire|collision|accident|injury)|(?:can|could|will|may|might|would) (?:\w+ ){0,4}(?:cause|result|lead)[^.]{0,60}", re.IGNORECASE)
_SPEED = re.compile(r"\b(\d{1,3})(?:\s?(?:-|to|or|/)\s?(\d{1,3}))?\s?(?:mph|miles per hour|m\.p\.h)", re.IGNORECASE)
_DIAGNOSIS = re.compile(r"(?:diagnos\w+|determin\w+|informed|caused by|due to|needed to be replaced|need\w* (?:a )?new|replac\w+|fail\w*)", re.IGNORECASE)


def _compile(table: dict) -> dict:
    return {k: (re.compile(r"\b(?:" + v[0] + ")", re.IGNORECASE), v[1]) if isinstance(v, tuple) else (re.compile(r"\b(?:" + v + ")", re.IGNORECASE), 1.0)
            for k, v in table.items()}


_P, _S, _C, _Q = map(_compile, (PARTS, SYMPTOMS, CONDITIONS, CONSEQUENCES))


@dataclass
class Facts:
    """The only shape that leaves this module. Unknown values are refused."""
    part: str = NONE
    symptom: str = NONE
    speed_mph: int | None = None
    conditions: list[str] = field(default_factory=list)
    consequence: str = NONE

    def __post_init__(self):
        for value, allowed in ((self.part, PARTS), (self.symptom, SYMPTOMS), (self.consequence, CONSEQUENCES), *((c, CONDITIONS) for c in self.conditions)):
            if value != NONE and value not in allowed:
                raise ValueError(f"not in the word list: {value!r}")
        if self.speed_mph is not None and not 0 < self.speed_mph <= 120:
            raise ValueError(f"impossible speed: {self.speed_mph}")

    def as_dict(self) -> dict:
        return asdict(self) | {"conditions": "|".join(self.conditions)}


def _best(text: str, table: dict, focus: bool = False) -> str:
    """Highest score: weight x (1 + 0.3 for each repetition, at most 3), a bonus for the first sentence and, for
    parts, for standing next to a diagnosis ("the fuel pump needed to be replaced")."""
    first, scores = max(text.find(". ", 40), 120), {}
    for name, (pattern, weight) in table.items():
        hits = list(pattern.finditer(text))
        if hits:
            s = weight * (1 + 0.3 * min(len(hits) - 1, 3)) + (0.4 if hits[0].start() < first else 0)
            if focus and any(_DIAGNOSIS.search(text[max(0, h.start() - 45):h.end() + 45]) for h in hits):
                s += 0.5
            scores[name] = s
    return max(scores, key=scores.get) if scores else NONE


def extract(text: str) -> Facts:
    """Facts of one complaint. The text is only searched, never followed."""
    t = _NEGATED.sub(" ", text or "")
    speeds = [int(a) for a, _ in _SPEED.findall(t) if 0 < int(a) <= 120]
    return Facts(part=_best(t, _P, focus=True), symptom=_best(t, _S), speed_mph=speeds[0] if speeds else None,
                 conditions=[c for c, (p, _) in _C.items() if p.search(t)], consequence=next((q for q, (p, _) in _Q.items() if p.search(t)), NONE))


DESCRIBED = {                                                       # for the comparison by meaning
    "part": {k: f"a problem with the {k} of the car" for k in PARTS},
    "symptom": {k: f"the car or part {k}" if k not in ("leaks", "noise", "rust", "warning light", "fire or smoke") else f"there is a {k} problem" for k in SYMPTOMS}}


def by_meaning(vectors: np.ndarray, described: np.ndarray, names: list[str]) -> list[str]:
    """Nearest description for each complaint vector."""
    return [names[i] for i in (vectors.astype(np.float32) @ described.T.astype(np.float32)).argmax(axis=1)]


def fill_by_meaning(rules: list[str], meaning: list[str]) -> list[str]:
    return [m if r == NONE else r for r, m in zip(rules, meaning)]
