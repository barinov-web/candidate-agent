import time

from conftest import ADMIN_KEY, EXAMPLE_CARD, auth
from candidate_agent.db import Database
from candidate_agent.profile import build_summary


def test_request_logged_with_hashed_ip(client, code, provider):
    client.post("/v1/ask", json={"question": "Where is he based?"}, headers={**auth(code), "X-Channel": "web"})
    db = client.app.state.assistant.db
    row = db._q("SELECT * FROM requests ORDER BY id DESC LIMIT 1")[0]
    assert row["question"] == "Where is he based?" and row["channel"] == "web" and row["status"] == "ok"
    assert row["model"] == "fake-model" and row["answer_chars"] == len(provider.answer) and row["llm"] == 1
    assert row["ip_hash"] and "testclient" not in row["ip_hash"] and len(row["ip_hash"]) == 24


def test_channel_defaults_to_rest(client, code):
    client.post("/v1/ask", json={"question": "Hi?"}, headers=auth(code))
    db = client.app.state.assistant.db
    assert db._q("SELECT channel FROM requests")[0]["channel"] == "rest"


def test_purge_removes_old_rows_only(tmp_path):
    db = Database(str(tmp_path / "p.db"))
    for age_days in (40, 1):
        db._x(
            "INSERT INTO requests(ts,status,question) VALUES(?,?,?)",
            (time.time() - age_days * 86400, "ok", f"{age_days}d"),
        )
    assert db.purge(30)["requests_removed"] == 1
    assert [r["question"] for r in db._q("SELECT question FROM requests")] == ["1d"]


def test_purge_runs_at_startup(tmp_path, make_client):
    c = make_client()
    db = c.app.state.assistant.db
    db._x("INSERT INTO requests(ts,status,question) VALUES(?,?,?)", (time.time() - 99 * 86400, "ok", "ancient"))
    db.purge(c.app.state.settings.log_retention_days)
    assert db._q("SELECT * FROM requests WHERE question='ancient'") == []


def test_salt_is_stable_across_restarts(tmp_path):
    p = str(tmp_path / "s.db")
    a = Database(p)
    h = a.ip_hash("203.0.113.5")
    a.close()
    assert Database(p).ip_hash("203.0.113.5") == h


def test_summary_from_example_card_has_no_phone():
    s = build_summary(EXAMPLE_CARD.read_text(encoding="utf-8"))
    assert s["contact"]["phone"] is None and s["contact"]["email"] == "barinov.web@gmail.com"
    assert "+48" not in str(s)
