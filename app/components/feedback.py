"""Pro phase 6: the one place where the dashboard writes. Votes, reviews and the watchlist go into a small SQLite file.

The file is data/feedback/feedback.db, kept out of git: clicks are your own notes, not part of the code. Move them between
computers with the download and upload buttons of the Monitoring page. On the free hosted app the file starts empty again
whenever the host restarts the app. Set RECALLRADAR_FEEDBACK_DB to keep it somewhere else.
"""
import io
import os
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from app.components.data_access import ROOT

VERDICTS = ("useful", "false alarm")
REVIEWS = ("reviewed", "dismissed")
ALERT_ID = re.compile(r"^A\d{5}$")
SCHEMA = """
CREATE TABLE IF NOT EXISTS votes (alert_id TEXT PRIMARY KEY, verdict TEXT NOT NULL CHECK (verdict IN ('useful', 'false alarm')), at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reviews (alert_id TEXT PRIMARY KEY, state TEXT NOT NULL CHECK (state IN ('reviewed', 'dismissed')), at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS watchlist (make TEXT NOT NULL, model TEXT NOT NULL DEFAULT '', component TEXT NOT NULL DEFAULT '', at TEXT NOT NULL,
                                      PRIMARY KEY (make, model, component));
"""
TABLES = {"votes": ["alert_id", "verdict", "at"], "reviews": ["alert_id", "state", "at"], "watchlist": ["make", "model", "component", "at"]}


def path() -> Path:
    return Path(os.environ.get("RECALLRADAR_FEEDBACK_DB", ROOT / "data" / "feedback" / "feedback.db"))


def _db() -> sqlite3.Connection:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p, timeout=10)
    con.executescript(SCHEMA)
    return con


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _check(alert_id: str) -> None:
    if not ALERT_ID.match(alert_id or ""):
        raise ValueError(f"Not a warning number: {alert_id!r}")


def _write(sql: str, args: tuple) -> None:
    with closing(_db()) as con, con:
        con.execute(sql, args)


def read(name: str) -> pd.DataFrame:
    if name not in TABLES:
        raise ValueError(name)
    with closing(_db()) as con:
        return pd.read_sql_query(f"SELECT {', '.join(TABLES[name])} FROM {name} ORDER BY at", con)  # nosec B608 - fixed names


def vote(alert_id: str, verdict: str | None) -> None:
    """Useful or false alarm; None takes the vote back."""
    _check(alert_id)
    if verdict is None:
        _write("DELETE FROM votes WHERE alert_id = ?", (alert_id,))
    elif verdict in VERDICTS:
        _write("INSERT OR REPLACE INTO votes VALUES (?, ?, ?)", (alert_id, verdict, _now()))
    else:
        raise ValueError(verdict)


def review(alert_id: str, state: str | None) -> None:
    """Reviewed or dismissed; None makes the warning active again."""
    _check(alert_id)
    if state is None:
        _write("DELETE FROM reviews WHERE alert_id = ?", (alert_id,))
    elif state in REVIEWS:
        _write("INSERT OR REPLACE INTO reviews VALUES (?, ?, ?)", (alert_id, state, _now()))
    else:
        raise ValueError(state)


def watch(make: str, model: str = "", component: str = "") -> None:
    if not make:
        raise ValueError("A make is needed")
    _write("INSERT OR REPLACE INTO watchlist VALUES (?, ?, ?, ?)", (make, model or "", component or "", _now()))


def unwatch(make: str, model: str = "", component: str = "") -> None:
    _write("DELETE FROM watchlist WHERE make = ? AND model = ? AND component = ?", (make, model or "", component or ""))


def verdict_of(alert_id: str) -> str | None:
    v = read("votes").set_index("alert_id")["verdict"]
    return v.get(alert_id)


def review_of(alert_id: str) -> str | None:
    r = read("reviews").set_index("alert_id")["state"]
    return r.get(alert_id)


def watched(alerts: pd.DataFrame) -> pd.Series:
    """True for warnings that match a line of the watchlist (empty model or component = any)."""
    hit = pd.Series(False, index=alerts.index)
    for w in read("watchlist").itertuples():
        hit |= ((alerts["make"] == w.make) & ((w.model == "") | (alerts["model"] == w.model))
                & ((w.component == "") | (alerts["component_group"] == w.component)))
    return hit


def export_csv() -> bytes:
    """All three tables in one CSV file, to move them to another computer."""
    parts = [read(name).assign(table=name) for name in TABLES]
    return pd.concat(parts, ignore_index=True).to_csv(index=False).encode("utf-8")


def import_csv(data: bytes) -> dict[str, int]:
    """Add the rows of an exported file; newer clicks of the same warning win. Returns rows added per table."""
    d = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    if "table" not in d or not set(d["table"]) <= set(TABLES):
        raise ValueError("This is not a RecallRadar feedback file")
    added = {}
    with closing(_db()) as con, con:
        for name, cols in TABLES.items():
            rows = d.loc[d["table"] == name, cols]
            if name != "watchlist":
                rows = rows[rows["alert_id"].str.match(ALERT_ID.pattern) & rows.iloc[:, 1].isin(VERDICTS if name == "votes" else REVIEWS)]
            con.executemany(f"INSERT OR REPLACE INTO {name} VALUES ({', '.join('?' * len(cols))})",  # nosec B608 - fixed names
                            rows.itertuples(index=False, name=None))
            added[name] = len(rows)
    return added
