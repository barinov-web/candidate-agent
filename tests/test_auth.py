import time

from conftest import auth, new_code

from candidate_agent.service import client_ip

UNAUTH = {"error": "unauthorized", "message": "Missing or invalid access code. See /docs."}


def test_missing_code_401(client):
    r = client.post("/v1/ask", json={"question": "hi"})
    assert r.status_code == 401
    assert r.json() == UNAUTH


def test_invalid_code_401(client):
    r = client.post("/v1/ask", json={"question": "hi"}, headers=auth("rk_nope"))
    assert r.status_code == 401 and r.json() == UNAUTH


def test_profile_requires_code(client, code):
    assert client.get("/v1/profile").status_code == 401
    assert client.get("/v1/profile", headers=auth(code)).status_code == 200


def test_valid_code_ok(client, code):
    r = client.post("/v1/ask", json={"question": "Where is Dmytro based?"}, headers=auth(code))
    assert r.status_code == 200


def test_code_format_and_only_hash_stored(client, settings):
    plain = new_code(client)
    assert plain.startswith("rk_") and len(plain) > 30
    db = client.app.state.assistant.db
    dump = " ".join(str(tuple(r)) for r in db._q("SELECT * FROM codes"))
    assert plain not in dump


def test_expired_code_401(client):
    plain = new_code(client)
    db = client.app.state.assistant.db
    db._x("UPDATE codes SET expires_at=?", (time.time() - 1,))
    assert client.get("/v1/profile", headers=auth(plain)).status_code == 401


def test_revoked_code_401(client):
    plain = new_code(client)
    code_id = client.app.state.assistant.db.list_codes()[0]["code_id"]
    from conftest import ADMIN_KEY

    assert client.post(f"/admin/codes/{code_id}/revoke", headers={"X-Admin-Key": ADMIN_KEY}).status_code == 200
    assert client.get("/v1/profile", headers=auth(plain)).status_code == 401


def test_bruteforce_limit_per_ip(client):
    plain = new_code(client)
    for _ in range(20):
        assert client.get("/v1/profile", headers=auth("rk_wrong")).status_code == 401
    r = client.get("/v1/profile", headers=auth("rk_wrong"))
    assert r.status_code == 429 and "Retry-After" in r.headers
    # even the right code is refused from a blocked IP until the window passes
    assert client.get("/v1/profile", headers=auth(plain)).status_code == 429


def test_forwarded_for_only_from_trusted_proxy():
    trusted = ("127.0.0.1", "172.16.0.0/12")
    assert client_ip("127.0.0.1", "203.0.113.9, 10.0.0.1", trusted) == "203.0.113.9"
    assert client_ip("172.18.0.1", "203.0.113.9", trusted) == "203.0.113.9"
    assert client_ip("198.51.100.5", "203.0.113.9", trusted) == "198.51.100.5"  # spoof attempt ignored
    assert client_ip("127.0.0.1", "not-an-ip", trusted) == "127.0.0.1"
    assert client_ip("127.0.0.1", None, trusted) == "127.0.0.1"
