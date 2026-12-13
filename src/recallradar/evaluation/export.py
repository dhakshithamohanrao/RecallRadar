"""The small files the dashboard reads (data/artifacts). No personal columns, only short snippets."""
import re

import numpy as np
import pandas as pd

from recallradar.nlp.issue_text import readable_text
from recallradar.preprocessing.clean_text import remove_names
from recallradar.timeseries.detectors import trailing_mean
from recallradar.utils.paths import resolve

SNIPPET = 220
INTRO = re.compile(r"^.*?\brecalling\b.*?\.\s+(?=[A-Z])", flags=re.DOTALL)

# Street addresses and "MI 49437". Distances such as "60 MILES ON THE ROAD" must survive.
_NO_STREET = (r"(?!(?:MPH|MILES?|MI|KM|MONTHS?|DAYS?|YEARS?|WEEKS?|HOURS?|MINUTES?|MINS?|SECONDS?|TIMES?|FEET|FT|YARDS?"
              r"|ON|IN|THE|DOWN|AND|TO|A|LANE|PEOPLE|CARS?|[AP]M)\b)")
_SUFFIX = (r"(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|Pkwy|Parkway|Ct|Court|Pl|Place"
           r"|ST|STREET|AVE|AVENUE|RD|ROAD|BLVD|DRIVE|LN|PKWY|CT)")
ADDRESS = re.compile(rf"\b(?!(?:19|20)\d\d (?i:ford|edge|explorer|focus|fiesta))\d{{1,6}} (?:[NSEW]\.? )?(?:{_NO_STREET}[A-Z][\w'.]* ){{1,3}}{_SUFFIX}\b")
_STATES = ("AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA"
           "|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC|PR")
ZIP_CODE = re.compile(rf"\b(?:{_STATES}),? \d{{5}}(?:-\d{{4}})?\b(?! ?(?:miles|mi\b|MILES|MILEAGE|km))")

# Web addresses: an owner's own page can carry a name.
WEB = re.compile(r"(?:https?:\s?//|www\.)\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org)\b(?:/\S*)?", re.IGNORECASE)
_WEB_WORDS = {"http", "https", "www", "com", "net", "org"}


def defect(text: str, size: int) -> str:
    """Drop the standard first sentence ("X is recalling certain 2020-2022 ..."), which hides the failure."""
    short = INTRO.sub("", text, count=1).strip()
    return (short if len(short) >= 20 else text)[:size]


def publishable(text: str) -> str:
    """Without the hotline template, names of people, web addresses, street addresses and ZIP codes."""
    return ZIP_CODE.sub("[place]", ADDRESS.sub("[address]", WEB.sub("[link]", remove_names(readable_text(text)))))


def typical_words(keywords: str) -> str:
    """The typical words of an issue without pieces of web addresses ("miller com", "https")."""
    return ", ".join(k for k in keywords.split(", ") if not _WEB_WORDS & set(k.lower().split()))


def snippet(text: str) -> str:
    t = publishable(text)
    t = t.capitalize() if re.sub(r"\[\w+\]", "", t).isupper() else t
    return t if len(t) <= SNIPPET else t[:SNIPPET].rsplit(" ", 1)[0] + " ..."


def alert_evidence(alerts: pd.DataFrame, complaints: pd.DataFrame, size: int, n: int = 3) -> pd.DataFrame:
    """The newest complaints behind each alert, all received before the alert date."""
    c = complaints[~complaints["is_short"] & complaints["text"].str.len().ge(60)]
    c = c.assign(year_group=(c["model_year"] // size * size).fillna(-1).astype(int))
    keys = ["issue_id", "make", "model", "year_group"]
    j = alerts[["alert_id", "alert_date", *keys]].merge(c[[*keys, "odi_no", "received_date", "text"]], on=keys)
    j = j[(j["received_date"] < j["alert_date"]) & (j["received_date"] >= j["alert_date"] - pd.DateOffset(months=12))]
    j = j.sort_values(["alert_id", "received_date"]).groupby("alert_id").tail(n)
    j["snippet"] = [snippet(t) for t in j["text"]]
    return j[["alert_id", "issue_id", "odi_no", "received_date", "snippet"]].reset_index(drop=True)


def series_table(series) -> pd.DataFrame:
    """Long table of the months with complaints; the app fills the empty months with zero."""
    s, t = np.nonzero(series.counts)
    expected = trailing_mean(series.counts, 12, 0.0)
    out = series.keys.iloc[s][["issue_id", "make", "model", "year_group"]].reset_index(drop=True)
    out["month"] = series.months[t].to_timestamp()
    out["count"], out["severe_count"] = series.counts[s, t].astype("int16"), series.severe[s, t].astype("int16")
    out["expected"] = np.round(expected[s, t], 2).astype("float32")
    return out


def backtest_table(alerts: pd.DataFrame, recall_pairs: pd.DataFrame, outcomes: pd.DataFrame, recalls: pd.DataFrame) -> pd.DataFrame:
    """One row per recall with the alert that came first, if any."""
    first = recall_pairs.merge(alerts[["series_id", "alert_id", "issue_id", "alert_date"]], on="series_id")
    first = first.merge(outcomes[["campaign_no", "first_alert", "late_alert"]], left_on="event_id", right_on="campaign_no")
    first = first[first["alert_date"] == first["first_alert"].fillna(first["late_alert"])].drop_duplicates("event_id")
    recalls = recalls.assign(vehicle=recalls["make"] + " " + recalls["model"])
    info = recalls.groupby("campaign_no").agg(make=("make", "first"), vehicles=("vehicle", lambda s: ", ".join(sorted(set(s))[:6])),
                                              component_groups=("component_groups", "first"), influenced_by=("influenced_by", "first"),
                                              units_affected=("units_affected", "first"), defect_text=("defect_text", "first")).reset_index()
    info["defect_text"] = [defect(t, 400) for t in info["defect_text"]]
    out = outcomes.drop(columns=["matched"]).merge(info, on="campaign_no")
    return out.merge(first[["event_id", "alert_id", "issue_id"]], left_on="campaign_no", right_on="event_id", how="left").drop(columns="event_id")


def events_table(recalls: pd.DataFrame, investigations: pd.DataFrame) -> pd.DataFrame:
    """Recalls and investigations per vehicle, for the markers in the charts."""
    cols = ["event_id", "event_date", "make", "model", "year_from", "year_to", "component_groups", "text"]
    r = recalls.rename(columns={"campaign_no": "event_id", "recall_date": "event_date"})
    r = r.assign(text=[defect(t, 300) for t in r["defect_text"]])[cols].assign(kind="recall")
    i = investigations.rename(columns={"investigation_id": "event_id", "open_date": "event_date", "subject": "text"})
    return pd.concat([r, i[cols].assign(kind="investigation")], ignore_index=True)


def save(tables: dict[str, pd.DataFrame], cfg: dict) -> dict[str, float]:
    folder, sizes = resolve(cfg["paths"]["artifacts"]), {}
    for name, df in tables.items():
        if "keywords" in df:
            df = df.assign(keywords=df["keywords"].map(typical_words))
        df.to_parquet(folder / f"{name}.parquet", index=False, compression="zstd")
        sizes[name] = (folder / f"{name}.parquet").stat().st_size / 1e6
    return sizes
