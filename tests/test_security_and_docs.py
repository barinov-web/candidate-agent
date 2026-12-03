from conftest import auth

from candidate_agent.config import APP_TITLE

REQUIRED = {
    "content-security-policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
}


def test_security_headers_on_every_kind_of_response(client, code):
    responses = [
        client.get("/"), client.get("/healthz"), client.get("/docs"), client.get("/docs.md"),
        client.get("/llms.txt"), client.get("/openapi.json"), client.get("/static/app.js"),
        client.get("/static/style.css"), client.get("/v1/profile"),  # 401
        client.get("/nope"),  # 404
        client.get("/v1/profile", headers=auth(code)),
        client.post("/v1/ask", json={"question": "hi", "stream": True}, headers=auth(code)),
    ]
    for r in responses:
        for k, v in REQUIRED.items():
            assert r.headers.get(k) == v, (r.request.url, k)


def test_no_cors(client):
    r = client.get("/healthz", headers={"Origin": "https://evil.example"})
    assert not any(h.lower().startswith("access-control-") for h in r.headers)
    r = client.options("/v1/ask", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers


def test_body_limit(client, code):
    big = {"question": "a" * 9000}
    r = client.post("/v1/ask", json=big, headers=auth(code))
    assert r.status_code == 413
    r = client.post("/v1/ask", content=b"x" * 9000, headers={**auth(code), "Content-Type": "application/json"})
    assert r.status_code == 413


def test_openapi_public_routes_only(client):
    spec = client.get("/openapi.json").json()
    assert spec["info"]["title"] == APP_TITLE
    paths = set(spec["paths"])
    assert paths == {"/healthz", "/v1/ask", "/v1/profile", "/v1/limits"}
    assert not any(p.startswith(("/admin", "/claim", "/mcp")) for p in paths)
    assert "bearer" in str(spec["components"]["securitySchemes"]).lower()


def test_fastapi_default_docs_disabled_and_own_docs_served(client):
    assert client.get("/redoc").status_code == 404
    r = client.get("/docs")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "swagger" not in r.text.lower()


def test_chat_page_title_and_no_external_resources(client):
    r = client.get("/")
    assert f"<title>{APP_TITLE}</title>" in r.text
    assert "http://" not in r.text and "https://" not in r.text  # no CDN, no external assets
    assert "{{TITLE}}" not in r.text
    js = client.get("/static/app.js").text
    assert "innerHTML" not in js and "textContent" in js and "sessionStorage" in js


def test_docs_content(client):
    md = client.get("/docs.md")
    assert md.headers["content-type"].startswith("text/markdown")
    text = md.text
    base = "https://agent.example.org"
    assert f"claude mcp add --transport http dmytro {base}/mcp --header \"Authorization: Bearer YOUR_CODE\"" in text
    for needle in ["Groq", "30 days", "600", "100", "401", "429", "503", "Out of scope", "/v1/ask", "/v1/profile", "mcpServers"]:
        assert needle in text, needle
    assert "30 days" in text
    html = client.get("/docs").text
    assert "<h2>" in html and "<pre><code>" in html
    assert f"<title>{APP_TITLE}</title>" in html
    llms = client.get("/llms.txt").text
    assert f"{base}/docs.md" in llms and f"{base}/mcp" in llms


def test_mcp_requires_auth(client):
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert r.status_code == 401 and r.json()["error"] == "unauthorized"
    assert r.headers["www-authenticate"].startswith("Bearer")
    r = client.post("/mcp", json={}, headers=auth("rk_bad"))
    assert r.status_code == 401


def test_claim_pages_use_same_origin_referrer_policy(client):
    r = client.get("/claim/xyz")
    assert r.headers["referrer-policy"] == "same-origin"
    assert r.headers["content-security-policy"] == REQUIRED["content-security-policy"]


def test_errors_are_json(client, code):
    for r, status, err in [
        (client.get("/nope"), 404, "not_found"),
        (client.get("/.well-known/oauth-protected-resource"), 404, "not_found"),
        (client.get("/.well-known/oauth-authorization-server"), 404, "not_found"),
        (client.get("/v1/ask", headers=auth(code)), 405, "method_not_allowed"),
        (client.get("/static/missing.css"), 404, "not_found"),
        (client.post("/v1/ask", json={"nope": 1}, headers=auth(code)), 422, "invalid_request"),
        (client.post("/v1/ask", content=b"{not json", headers={**auth(code), "Content-Type": "application/json"}), 422, "invalid_request"),
        (client.post("/v1/ask", json={"question": "hi"}), 401, "unauthorized"),
    ]:
        assert r.status_code == status, r.request.url
        assert r.headers["content-type"].startswith("application/json")
        body = r.json()
        assert body["error"] == err and isinstance(body["message"], str)


def test_chunked_oversized_body_is_413_json(client, code):
    def chunks():
        for _ in range(10):
            yield b"x" * 1500

    r = client.post("/v1/ask", content=chunks(), headers={**auth(code), "Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["error"] == "payload_too_large"


def test_oversized_body_on_mcp_is_413_json(client, code):
    r = client.post("/mcp", content=b"x" * 9000, headers={**auth(code), "Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["error"] == "payload_too_large"

    def chunks():
        for _ in range(10):
            yield b"x" * 1500

    r = client.post("/mcp", content=chunks(), headers={**auth(code), "Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["error"] == "payload_too_large"


def test_docs_describe_static_bearer_for_mcp(client):
    text = client.get("/docs.md").text
    assert 'claude mcp add --transport http' in text and '--header "Authorization: Bearer' in text
    assert "OAuth" in text


def test_head_requests_supported(client):
    for path in ("/", "/healthz"):
        assert client.head(path).status_code == 200


def test_assets_are_versioned_and_revalidated(client):
    page = client.get("/")
    assert page.headers["cache-control"] == "no-cache"
    assert '/static/app.js?v=' in page.text and '/static/style.css?v=' in page.text
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"
