from fastapi.testclient import TestClient

from api.main import app, table, to_alert

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["alerts"] > 0


def test_filters_ignore_case_and_count_every_match():
    r = client.get("/alerts", params={"make": "ford", "status": "open", "limit": 2}).json()
    a = table("alerts")
    assert r["total"] == ((a["make"] == "FORD") & (a["status"] == "open")).sum()
    assert len(r["items"]) <= 2 and all(x["make"] == "FORD" for x in r["items"])


def test_only_new_leaves_out_known_problems():
    items = client.get("/alerts", params={"only_new": True, "limit": 200}).json()["items"]
    assert items and all(x["earlier_official_step"] is None for x in items)


def test_pages_do_not_overlap():
    first, second = (client.get("/alerts", params={"limit": 10, "offset": o}).json()["items"] for o in (0, 10))
    assert not {x["alert_id"] for x in first} & {x["alert_id"] for x in second}


def test_every_alert_fits_the_schema():
    total = client.get("/alerts").json()["total"]
    for offset in range(0, total, 200):
        assert client.get("/alerts", params={"limit": 200, "offset": offset}).status_code == 200
    assert to_alert(next(table("alerts").itertuples()))["alert_id"]


def test_alert_and_issue_lead_to_each_other():
    alert = client.get("/alerts", params={"limit": 1}).json()["items"][0]
    detail = client.get(f"/alerts/{alert['alert_id']}").json()
    assert all(c["received"] < detail["raised"] for c in detail["evidence"]) and "not safety findings" in detail["disclaimer"]
    issue = client.get(f"/issues/{alert['issue_id']}").json()
    assert alert["alert_id"] in [a["alert_id"] for a in issue["alerts"]]


def test_unknown_ids_and_bad_values_are_refused():
    assert client.get("/alerts/nope").status_code == 404
    assert client.get("/issues/nope").status_code == 404
    assert client.get("/alerts", params={"limit": 0}).status_code == 422
    assert client.get("/alerts", params={"status": "maybe"}).status_code == 422
