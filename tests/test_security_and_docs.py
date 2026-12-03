from conftest import auth, new_code
from candidate_agent.config import APP_TITLE, MCP_SERVER_NAME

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
        client.get("/claim/xyz"), client.get("/v1/profile", headers=auth(code)),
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
    assert paths == {"/healthz", "/v1/ask", "/v1/profile"}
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
