"""Drift checks for a new download: did the files change shape, size or content in a way that would make the warnings wrong?

Each check returns ok, warn or fail. A fail stops the monthly refresh before anything is published. The limits were set on
the 155 months from 2014 to 2026, in which no month would have failed (see docs/progress_log.md, Pro phase 5):

    complaints in the newest month / median of the 12 months before   0.46 (April 2020) to 1.57
    median text length, same comparison                               0.90 to 1.21
    component mix of the newest month against the year before (PSI)    at most 0.30
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recallradar.ingestion import load_complaints, load_investigations, load_recalls

LIMITS = {  # (warn below, warn above), (fail below, fail above)
    "volume": ((0.6, 1.6), (0.33, 3.0)),
    "text_length": ((0.85, 1.25), (0.7, 1.4)),
    "component_mix": ((None, 0.25), (None, 0.5)),
    "short_texts": ((None, 0.03), (None, 0.10)),
    "history_kept": ((0.995, None), (0.98, None)),
}
RAW = {"FLAT_CMPL.txt": load_complaints.N_FIELDS, "FLAT_RCL_POST_2010.txt": load_recalls.N_FIELDS, "FLAT_INV.txt": load_investigations.N_FIELDS}


def level(name: str, value: float) -> str:
    (wl, wh), (fl, fh) = LIMITS[name]
    if (fl is not None and value < fl) or (fh is not None and value > fh):
        return "fail"
    if (wl is not None and value < wl) or (wh is not None and value > wh):
        return "warn"
    return "ok"


def _row(check: str, value, status: str, detail: str) -> dict:
    return {"check": check, "status": status, "value": value, "detail": detail}


def raw_fields(path: Path, lines: int = 5000) -> int:
    """The usual number of tab-separated fields in the first lines of a flat file."""
    counts: dict[int, int] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= lines:
                break
            n = line.rstrip("\r\n").count("\t") + 1
            counts[n] = counts.get(n, 0) + 1
    return max(counts, key=counts.__getitem__) if counts else 0


def schema(tables: dict[str, pd.DataFrame]) -> dict[str, dict[str, str]]:
    return {name: {c: str(t) for c, t in df.dtypes.items()} for name, df in tables.items()}


def monthly(complaints: pd.DataFrame, last_month: str) -> pd.DataFrame:
    c = complaints[complaints["received_date"].dt.to_period("M") <= pd.Period(last_month, "M")]
    m = c["received_date"].dt.to_period("M")
    g = c.assign(m=m, length=c["text"].str.len()).groupby("m").agg(n=("length", "size"), length=("length", "median"),
                                                                    short=("is_short", "mean"))
    return g


def psi(new: pd.Series, old: pd.Series) -> float:
    """Population stability index of two sets of shares (0 = the same mix)."""
    groups = new.index.union(old.index)
    p, q = new.reindex(groups, fill_value=0).clip(lower=1e-4), old.reindex(groups, fill_value=0).clip(lower=1e-4)
    return float(((p - q) * np.log(p / q)).sum())


def month_checks(complaints: pd.DataFrame, month: str) -> list[dict]:
    """The newest complete month against the 12 months before it."""
    g = monthly(complaints, month)
    m = pd.Period(month, "M")
    if m not in g.index or len(g.loc[:m - 1]) < 12:
        return [_row("volume", None, "fail", f"no complaints for {month} or under a year of history")]
    now, before = g.loc[m], g.loc[m - 12:m - 1]
    vol, length = now["n"] / before["n"].median(), now["length"] / before["length"].median()
    short = now["short"] - before["short"].median()
    mon = complaints["received_date"].dt.to_period("M")
    mix = psi(complaints.loc[mon == m, "component_group"].value_counts(normalize=True),
              complaints.loc[mon.between(m - 12, m - 1), "component_group"].value_counts(normalize=True))
    return [_row("volume", round(vol, 3), level("volume", vol), f"{int(now['n']):,} complaints in {month}, usually {before['n'].median():,.0f}"),
            _row("text_length", round(length, 3), level("text_length", length),
                 f"median text {now['length']:.0f} characters, usually {before['length'].median():.0f}"),
            _row("short_texts", round(short, 4), level("short_texts", short), f"{now['short']:.1%} texts too short to use"),
            _row("component_mix", round(mix, 3), level("component_mix", mix), "change in the mix of components (PSI)")]


def check(tables: dict[str, pd.DataFrame], last_month: str, raw: Path | None = None, reference: dict | None = None) -> pd.DataFrame:
    """All drift checks of a new download. `reference` is the profile of the last published data."""
    rows = []
    if raw is not None:
        for name, expected in RAW.items():
            n = raw_fields(raw / name) if (raw / name).exists() else 0
            rows.append(_row(f"fields in {name}", n, "ok" if n == expected else "fail", f"expected {expected}"))
    if reference:
        now = schema(tables)
        for name, columns in reference["schema"].items():
            same = now.get(name) == columns
            rows.append(_row(f"columns of {name}", len(now.get(name, {})), "ok" if same else "fail",
                             "same names and types as last time" if same else f"changed: {sorted(set(now.get(name, {}).items()) ^ set(columns.items()))[:4]}"))
        c, last = tables["complaints"], pd.Timestamp(reference["last_complaint"])
        kept = int((c["received_date"] <= last).sum()) / reference["rows"]["complaints"]
        rows.append(_row("history_kept", round(kept, 4), level("history_kept", kept), f"complaints up to {last.date()} still in the file"))
        for name in ("recalls", "investigations"):
            share = len(tables[name]) / reference["rows"][name]
            rows.append(_row(f"{name} kept", round(share, 4), level("history_kept", share), f"{len(tables[name]):,} rows, last time {reference['rows'][name]:,}"))
        newer = c["received_date"].max() > last
        rows.append(_row("new complaints", int((c["received_date"] > last).sum()), "ok" if newer else "warn",
                         "the file has complaints after the last refresh" if newer else "nothing new since the last refresh"))
    rows += month_checks(tables["complaints"], last_month)
    return pd.DataFrame(rows)


def profile(tables: dict[str, pd.DataFrame], downloaded: str) -> dict:
    """What the next refresh is compared with."""
    c = tables["complaints"]
    return {"downloaded": downloaded, "last_complaint": str(c["received_date"].max().date()), "schema": schema(tables),
            "rows": {name: len(df) for name, df in tables.items()}}


def save_profile(p: dict, path: Path) -> None:
    path.write_text(json.dumps(p, indent=2), encoding="utf-8")
