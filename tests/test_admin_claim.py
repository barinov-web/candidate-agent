import time

from conftest import ADMIN_KEY, auth

H = {"X-Admin-Key": ADMIN_KEY}


def test_admin_requires_key(client):
    for method, path in [("get", "/admin/codes"), ("get", "/admin/usage"), ("post", "/admin/codes/x/revoke")]:
        assert getattr(client, method)(path).status_code == 401
        assert getattr(client, method)(path, headers={"X-Admin-Key": "wrong"}).status_code == 401
    assert client.post("/admin/codes", json={"label": "x"}, headers={"X-Admin-Key": "wrong"}).status_code == 401


def test_admin_disabled_without_key(make_client):
    c = make_client(admin_key="")
    assert c.get("/admin/codes", headers={"X-Admin-Key": ""}).status_code == 401
    assert c.get("/admin/codes", headers={"X-Admin-Key": "anything"}).status_code == 401


def test_admin_flow(client):
    r = client.post("/admin/codes", json={"label": "Acme", "per_day": 5, "per_min": 2}, headers=H)
    body = r.json()
    assert body["code"].startswith("rk_") and "claim_url" not in body
    listing = client.get("/admin/codes", headers=H).json()["codes"]
    assert listing[0]["label"] == "Acme" and listing[0]["per_day"] == 5
    assert "code" not in listing[0] and "code_hash" not in listing[0]
    usage = client.get("/admin/usage", headers=H).json()
    assert usage["global_daily_cap"] == 600 and "model_ratelimit_remaining" in usage


def _claim(client):
    r = client.post("/admin/codes", json={"label": "Claimed", "with_claim_link": True}, headers=H)
    body = r.json()
    token = body["claim_url"].rsplit("/", 1)[1]
    assert body["claim_url"].startswith("https://agent.example.org/claim/")
    return body["code"], token


def test_claim_get_does_not_consume_post_reveals_once(client):
    plain, token = _claim(client)
    for _ in range(3):  # mail scanners prefetching the link
        g = client.get(f"/claim/{token}")
        assert g.status_code == 200 and "Show my access code" in g.text and plain not in g.text
    p = client.post(f"/claim/{token}")
    assert p.status_code == 200 and plain in p.text
    assert p.headers["cache-control"] == "no-store"
    again = client.post(f"/claim/{token}")
    assert again.status_code == 410 and plain not in again.text and "barinov.web@gmail.com" in again.text
    assert client.get(f"/claim/{token}").status_code == 410
    # plain code wiped from the database
    db = client.app.state.assistant.db
    assert all(r["plain_code"] is None for r in db._q("SELECT plain_code FROM claims"))
    assert client.get("/v1/profile", headers=auth(plain)).status_code == 200


def test_claim_expiry(client):
    plain, token = _claim(client)
    db = client.app.state.assistant.db
    db._x("UPDATE claims SET expires_at=?", (time.time() - 1,))
    assert client.get(f"/claim/{token}").status_code == 410
    assert client.post(f"/claim/{token}").status_code == 410


def test_claim_unknown_token(client):
    assert client.get("/claim/doesnotexist").status_code == 410
    assert client.post("/claim/doesnotexist").status_code == 410


def test_claim_post_rejects_cross_site_origin(client):
    plain, token = _claim(client)
    r = client.post(f"/claim/{token}", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403 and plain not in r.text
    assert client.post(f"/claim/{token}", headers={"Origin": "https://agent.example.org"}).status_code == 200


def test_claim_link_for_existing_code_rotates(client):
    old = client.post("/admin/codes", json={"label": "Lost", "per_day": 7}, headers=H).json()
    r = client.post(f"/admin/codes/{old['code_id']}/claim-link", headers=H)
    assert r.status_code == 200 and "claim_url" in r.json() and "code" not in r.json()
    assert client.get("/v1/profile", headers=auth(old["code"])).status_code == 401  # old code revoked
    token = r.json()["claim_url"].rsplit("/", 1)[1]
    new_plain = client.post(f"/claim/{token}").text.split('class="code">')[1].split("<")[0]
    assert client.get("/v1/profile", headers=auth(new_plain)).status_code == 200
    assert client.post("/admin/codes/nope/claim-link", headers=H).status_code == 404


def test_claim_post_from_real_browser_form(client):
    # Browsers send "Origin: null" when the page was served with Referrer-Policy: no-referrer.
    plain, token = _claim(client)
    page = client.get(f"/claim/{token}")
    assert page.headers["referrer-policy"] == "same-origin"
    r = client.post(f"/claim/{token}", headers={"Origin": "null", "Sec-Fetch-Site": "same-origin"})
    assert r.status_code == 200 and plain in r.text
    assert r.headers["referrer-policy"] == "same-origin"


def test_claim_post_rejects_cross_site_fetch_metadata(client):
    plain, token = _claim(client)
    for site in ("cross-site", "same-site", "none"):
        r = client.post(f"/claim/{token}", headers={"Origin": "null", "Sec-Fetch-Site": site})
        assert r.status_code == 403 and plain not in r.text
    # Origin "null" without fetch metadata is not proof of anything
    assert client.post(f"/claim/{token}", headers={"Origin": "null"}).status_code == 403
    # link is still unused after all the rejected attempts
    assert client.post(f"/claim/{token}", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200


def test_claim_link_lasts_30_days_and_survives_purge(client):
    _plain, _token = _claim(client)
    db = client.app.state.assistant.db
    row = db._q("SELECT created_at, expires_at FROM claims")[0]
    assert abs((row["expires_at"] - row["created_at"]) - 30 * 86400) < 5
    # An open link that is older than the log retention period is not purged.
    db._x("UPDATE claims SET created_at=created_at-31*86400")
    db.purge(30)
    assert len(db._q("SELECT * FROM claims")) == 1
    # A link a week past expiry is removed.
    db._x("UPDATE claims SET expires_at=?", (time.time() - 8 * 86400,))
    db.purge(30)
    assert db._q("SELECT * FROM claims") == []


def test_claim_link_never_outlives_code(client):
    r = client.post("/admin/codes", json={"label": "Short", "days_valid": 5, "with_claim_link": True}, headers=H)
    assert r.status_code == 200, r.text
    db = client.app.state.assistant.db
    row = db._q("SELECT created_at, expires_at FROM claims")[0]
    assert abs((row["expires_at"] - row["created_at"]) - 5 * 86400) < 5
