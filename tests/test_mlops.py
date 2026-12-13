"""Pro phase 5: table rules, drift checks, logs, downloads, settings and the step that adds new complaints."""
import io
import json
import logging
import zipfile

import numpy as np
import pandas as pd
import pytest

from recallradar.ingestion import drift
from recallradar.ingestion.download import BASE, fetch, unzip_one
from recallradar.ingestion.validate import check_master, problems, recall_schema
from recallradar.refresh import assign_new, dates
from recallradar.utils.logger import JsonFormatter, hide_secrets

CFG = {"scope": {"received_from": "2013-01-01", "received_to": "2026-12-10"}}


def master(n: int = 3):
    c = pd.DataFrame({
        "complaint_id": [f"c{i}" for i in range(n)], "odi_no": [str(1000 + i) for i in range(n)],
        "received_date": pd.to_datetime(["2020-01-05"] * n).astype("datetime64[us]"),
        "incident_date": pd.to_datetime(["2020-01-01"] * n).astype("datetime64[us]"),
        "make": "FORD", "model": "ESCAPE", "model_year": pd.array([2018] * n, dtype="Int64"), "component_raw": "BRAKES",
        "component_group": "Brakes", "component_groups": "Brakes", "text": "THE BRAKES FAILED", "crash": False, "fire": False,
        "injured": np.zeros(n, dtype="int16"), "deaths": np.zeros(n, dtype="int16"), "is_short": False, "is_english": True,
        "is_recall_notice": False, "mentions_campaign": False, "is_duplicate": False})
    r = pd.DataFrame({"campaign_no": ["20V123000", "21V00A000"], "make": "FORD", "model": "ESCAPE",
                      "year_from": pd.array([2018, 2019], dtype="Int64"), "year_to": pd.array([2019, 2020], dtype="Int64"),
                      "component_groups": "Brakes", "recall_date": pd.to_datetime(["2020-03-01", "2021-01-01"]).astype("datetime64[us]"),
                      "component_raw": "BRAKES", "influenced_by": "MFR", "units_affected": [100, 5], "defect_text": "brakes"})
    i = pd.DataFrame({"investigation_id": ["PE20001"], "make": "FORD", "model": "ESCAPE", "year_from": pd.array([2018], dtype="Int64"),
                      "year_to": pd.array([2019], dtype="Int64"), "component_groups": "Brakes",
                      "open_date": pd.to_datetime(["2020-02-01"]).astype("datetime64[us]"), "component_raw": "BRAKES", "campaign_no": "", "subject": "brakes"})
    return c, r, i


def test_good_tables_pass_every_rule():
    assert check_master(*master(), CFG) > 40


@pytest.mark.parametrize("breakage, rule", [
    (lambda c: c.assign(odi_no="1"), "odi_no"),
    (lambda c: c.assign(component_group="Wings"), "component_group"),
    (lambda c: c.assign(received_date=pd.Timestamp("2030-01-01")), "received_date"),
    (lambda c: c.assign(incident_date=pd.Timestamp("2020-02-01")), "no incident after its complaint"),
    (lambda c: c.assign(model_year=pd.array([2030] * len(c), dtype="Int64")), "two years after"),
    (lambda c: c.assign(vin="1FA..."), "vin"),
    (lambda c: c.drop(columns="text"), "text"),
])
def test_each_broken_rule_is_named(breakage, rule):
    c, r, i = master()
    with pytest.raises(ValueError, match=rule):
        check_master(breakage(c), r, i, CFG)


def test_recall_numbers_with_letters_are_real_numbers():
    _, r, _ = master()
    assert problems(r, recall_schema(CFG)) == []
    assert problems(r.assign(campaign_no="X1"), recall_schema(CFG))


def months(n_per_month: int = 100, text: str = "x" * 400, short: float = 0.0, group: str = "Brakes", last: str = "2026-11") -> pd.DataFrame:
    rows = []
    for m in pd.period_range("2025-01", last, freq="M"):
        k = n_per_month
        rows.append(pd.DataFrame({"received_date": [m.to_timestamp() + pd.Timedelta(days=d % 27) for d in range(k)], "text": text,
                                  "is_short": np.arange(k) < short * k, "component_group": np.where(np.arange(k) % 2, group, "Steering")}))
    return pd.concat(rows, ignore_index=True)


def status(c: pd.DataFrame, month: str = "2026-11") -> dict:
    return {r["check"]: r["status"] for r in drift.month_checks(c, month)}


def test_a_normal_month_passes():
    assert set(status(months()).values()) == {"ok"}


def test_drift_in_the_newest_month_fails():
    base = months()
    newest = base["received_date"].dt.to_period("M") == pd.Period("2026-11", "M")
    assert status(pd.concat([base[~newest], base[newest].head(20)]))["volume"] == "fail"          # a fifth of the usual
    assert status(base.assign(text=np.where(newest, "x" * 150, base["text"])))["text_length"] == "fail"
    assert status(base.assign(is_short=newest & (np.arange(len(base)) % 4 == 0)))["short_texts"] == "fail"
    assert status(base.assign(component_group=np.where(newest, "Other", base["component_group"])))["component_mix"] == "fail"


def test_limits_are_inclusive_and_ordered():
    assert drift.level("volume", 1.0) == "ok" and drift.level("volume", 0.5) == "warn" and drift.level("volume", 0.2) == "fail"
    assert drift.level("history_kept", 0.99) == "warn" and drift.level("history_kept", 0.9) == "fail"


def test_changes_since_the_last_refresh_are_found(tmp_path):
    c, r, i = master()
    tables = {"complaints": c, "recalls": r, "investigations": i}
    ref = drift.profile(tables, "2020-01-06")
    report = drift.check(tables, "2020-01", None, ref).set_index("check")["status"]
    assert report["columns of complaints"] == "ok" and report["new complaints"] == "warn"
    changed = {**tables, "recalls": r.astype({"units_affected": "float64"})}
    assert drift.check(changed, "2020-01", None, ref).set_index("check").loc["columns of recalls", "status"] == "fail"
    fewer = {**tables, "complaints": c.head(1)}
    assert drift.check(fewer, "2020-01", None, ref).set_index("check").loc["history_kept", "status"] == "fail"


def test_raw_files_with_a_new_field_are_caught(tmp_path):
    (tmp_path / "a.txt").write_text("\n".join("\t".join(["x"] * 52) for _ in range(10)), encoding="utf-8")
    assert drift.raw_fields(tmp_path / "a.txt") == 52


def test_dates_follow_the_data():
    end_of_month = pd.DataFrame({"received_date": pd.to_datetime(["2026-11-30"])})
    mid_month = pd.DataFrame({"received_date": pd.to_datetime(["2026-12-10"])})
    assert dates(end_of_month) == {"scope.received_to": "2026-11-30", "series.last_month": "2026-11"}
    assert dates(mid_month)["series.last_month"] == "2026-11"


def test_only_new_complaints_are_read(tmp_path):
    state, processed = tmp_path / "state", tmp_path / "processed"
    state.mkdir()
    processed.mkdir()
    issues = pd.DataFrame({"issue_id": ["I1", "I2"], "component_group": ["Brakes", "Steering"]})
    issues.to_parquet(state / "issues.parquet")
    np.save(state / "issue_centroids.npy", np.eye(2, dtype=np.float32))
    pd.DataFrame({"odi_no": ["1", "2"], "issue_id": ["I1", "unassigned"]}).to_parquet(state / "complaint_issue.parquet")
    c = pd.DataFrame({"odi_no": ["1", "2", "3", "4"], "text": "t", "make": "FORD", "model": "ESCAPE", "component_groups": ["Brakes", "Brakes", "Steering", "Brakes"],
                      "is_recall_notice": False, "is_duplicate": [False, False, False, True], "is_short": False})
    read = []

    def encode(texts):
        read.extend(texts)
        return np.array([[0.0, 1.0]] * len(texts), dtype=np.float32)

    cfg = {"paths": {"raw": "r", "interim": "i", "processed": str(processed), "state": str(state)}, "clustering": {"assign_min_similarity": 0.5}}
    found = assign_new(cfg, c, encode)
    out = pd.read_parquet(processed / "complaint_issue.parquet").set_index("odi_no")["issue_id"]
    assert len(read) == 1 and found["complaints_read"] == 1                       # 1 and 2 were known, 4 is a copy
    assert out.to_dict() == {"1": "I1", "2": "unassigned", "3": "I2"}


def test_secrets_never_reach_the_logs():
    for secret in ("ghp_" + "a" * 36, "sk-" + "b" * 40, "hf_" + "c" * 30, "api_key=abc123", "password: hunter2"):
        assert "[hidden]" in hide_secrets(f"value {secret} end") and secret not in hide_secrets(f"value {secret} end")
    assert hide_secrets("5,942 complaints in 2026-11") == "5,942 complaints in 2026-11"


def test_json_log_lines_carry_the_run_and_extra_fields():
    record = logging.makeLogRecord({"name": "stage", "levelname": "INFO", "msg": "saved %s rows", "args": (12,), "rows": 12})
    line = json.loads(JsonFormatter().format(record))
    assert line["message"] == "saved 12 rows" and line["rows"] == 12 and line["stage"] == "stage" and line["run"]


def test_downloads_only_from_nhtsa(tmp_path):
    with pytest.raises(ValueError):
        fetch("https://example.com/FLAT_CMPL.zip", tmp_path / "x.zip")


def test_a_failed_download_is_tried_again(tmp_path, monkeypatch):
    monkeypatch.setattr("recallradar.ingestion.download.time.sleep", lambda s: None)
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        if len(calls) < 3:
            raise OSError("connection reset")
        return io.BytesIO(b"data")

    assert fetch(BASE + "cmpl/FLAT_CMPL.zip", tmp_path / "x.zip", opener=opener) == 4 and len(calls) == 3


def test_unzip_takes_only_the_expected_file(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../../evil.txt", "no")
        z.writestr("folder/FLAT_INV.txt", "ok")
    assert unzip_one(archive, "FLAT_INV.txt", tmp_path).read_text() == "ok"
    assert not (tmp_path.parent.parent / "evil.txt").exists()
    with pytest.raises(ValueError):
        unzip_one(archive, "FLAT_CMPL.txt", tmp_path)


def test_settings_can_be_changed_for_one_run(monkeypatch):
    from recallradar.utils import config
    config.load_config.cache_clear()
    monkeypatch.setenv(config.OVERRIDES, "series.last_month=2027-01 paths.logs=.cache/test_logs")
    try:
        assert config.load_config()["series"]["last_month"] == "2027-01"
        assert "groups" in config.load_config("config/components.yaml")           # other files are not changed
    finally:
        monkeypatch.undo()
        config.load_config.cache_clear()
    assert config.load_config()["series"]["last_month"] != "2027-01"


def test_published_warnings_never_change(tmp_path):
    import pickle
    from types import SimpleNamespace

    from recallradar.refresh import keep_published
    processed, art = tmp_path / "processed", tmp_path / "artifacts"
    processed.mkdir()
    art.mkdir()
    keys = pd.DataFrame({"issue_id": ["I1", "I2", "I3"], "make": "FORD", "model": ["A", "B", "C"], "year_group": [2016, 2016, 2016]})
    with open(processed / "monitor.pkl", "wb") as f:
        pickle.dump({"series": SimpleNamespace(keys=keys, group=np.array([0, 1, 2]))}, f)
    pd.DataFrame({"issue_id": ["I1", "I2", "I3"], "keywords": ["brake", "light", "seat"]}).to_parquet(processed / "monitored_issues.parquet")

    def alerts(ids, series, months, risk):
        k = keys.iloc[series].reset_index(drop=True)
        return k.assign(alert_id=ids, series_id=series, alert_month=months, alert_date=pd.to_datetime(months), risk=risk,
                        keywords=k["issue_id"].map({"I1": "brake", "I2": "light", "I3": "seat"}))[
            ["alert_id", "series_id", "make", "model", "year_group", "issue_id", "alert_month", "alert_date", "risk", "keywords"]]

    alerts(["A00001", "A00002"], [0, 1], ["2026-05", "2026-10"], [0.5, 0.4]).drop(columns="series_id").to_parquet(art / "alerts.parquet")
    # the new run moved an old score, replaced an old warning, and found two new ones in November
    alerts(["A00001", "A00002", "A00003", "A00004"], [0, 2, 1, 2], ["2026-05", "2026-10", "2026-11", "2026-11"], [0.6, 0.5, 0.9, 0.3]).to_parquet(
        processed / "alerts.parquet")
    cfg = {"paths": {"raw": "r", "interim": "i", "processed": str(processed), "state": "s", "artifacts": str(art)},
           "detection": {"cooldown_months": 12}}
    found = keep_published(cfg)
    out = pd.read_parquet(processed / "alerts.parquet")
    assert out["alert_id"].tolist() == ["A00001", "A00002", "A00003"]
    assert out.loc[0, "risk"] == 0.5 and out.loc[1, "issue_id"] == "I2"           # exactly as published
    assert out.loc[2, "issue_id"] == "I3"                                           # I2 is quiet: it was warned in October
    assert found == {"kept": 2, "new": 1, "left_out_quiet": 1, "lost_series": 0, "last_published": "2026-10"}
