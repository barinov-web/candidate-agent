"""API contract, claim links, MCP GET, streaming timeout/abort, provider auth errors, deploy files."""

import asyncio
import json
import logging
import re
from collections import Counter
from pathlib import Path

import httpx
import pytest
from conftest import ADMIN_KEY, EXAMPLE_CARD, auth, make_settings
from fastapi.testclient import TestClient
from test_ask import parse_sse

from candidate_agent import providers
from candidate_agent.factory import create_app
from candidate_agent.profile import build_summary
from candidate_agent.providers import (
    GroqProvider,
    ProviderAuthError,
    ProviderUnavailable,
    StreamInterrupted,
)

ROOT = Path(__file__).resolve().parent.parent
H = {"X-Admin-Key": ADMIN_KEY}
MSGS = [{"role": "user", "content": "Q"}]


# ---- item 8: claim links of dead codes -------------------------------------------------------------
def _claim(client, **body):
    r = client.post("/admin/codes", json={"label": "C", "with_claim_link": True, **body}, headers=H).json()
    return r["code_id"], r["code"], r["claim_url"].rsplit("/", 1)[1]


def test_claim_link_of_revoked_code_is_gone(client):
    code_id, plain, token = _claim(client)
    assert client.post(f"/admin/codes/{code_id}/revoke", headers=H).status_code == 200
    assert client.get(f"/claim/{token}").status_code == 410
    r = client.post(f"/claim/{token}")
    assert r.status_code == 410 and plain not in r.text
    db = client.app.state.assistant.db
    assert db._q("SELECT plain_code FROM claims")[0]["plain_code"] is None  # wiped on revoke


def test_old_claim_link_dies_when_code_is_rotated(client):
    code_id, plain, old_token = _claim(client)
    new = client.post(f"/admin/codes/{code_id}/claim-link", headers=H).json()
    assert client.get(f"/claim/{old_token}").status_code == 410
    assert client.post(f"/claim/{old_token}").status_code == 410
    new_token = new["claim_url"].rsplit("/", 1)[1]
    assert client.post(f"/claim/{new_token}").status_code == 200


def test_claim_link_of_expired_code_is_gone(client):
    code_id, plain, token = _claim(client)
    db = client.app.state.assistant.db
    db._x("UPDATE codes SET expires_at=1 WHERE id=?", (code_id,))  # claim link itself still "open"
    assert db.claim_status(token) == "used"
    assert client.get(f"/claim/{token}").status_code == 410
    r = client.post(f"/claim/{token}")
    assert r.status_code == 410 and plain not in r.text


# ---- item 13: OpenAPI ------------------------------------------------------------------------------
def test_openapi_error_schema_and_unique_operation_ids(client):
    spec = client.get("/openapi.json").json()
    assert spec["components"]["schemas"]["Error"]["required"] == ["error", "message"]
    ask = spec["paths"]["/v1/ask"]["post"]["responses"]
    for status in ("401", "413", "422", "429", "502", "503"):
        assert ask[status]["content"]["application/json"]["schema"] == {"$ref": "#/components/schemas/Error"}, status
    prof = spec["paths"]["/v1/profile"]["get"]["responses"]
    assert {"401", "413", "429"} <= set(prof)
    assert "HTTPValidationError" not in spec["components"]["schemas"]
    ids = [op["operationId"] for ops in spec["paths"].values() for op in ops.values()]
    assert len(ids) == len(set(ids))
    assert set(spec["paths"]["/healthz"]) == {"get"}
    assert client.head("/healthz").status_code == 200 and client.head("/").status_code == 200


# ---- item 14: GET /mcp -----------------------------------------------------------------------------
def test_mcp_get_is_405_json(client, code):
    for headers in ({}, auth(code)):
        r = client.get("/mcp", headers=headers)
        assert r.status_code == 405 and r.json()["error"] == "method_not_allowed"
        assert r.headers["allow"] == "POST" and r.headers["content-type"] == "application/json"
    assert client.delete("/mcp", headers=auth(code)).status_code == 405
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert r.status_code == 401  # POST without a code is still 401


# ---- item 16: provider auth errors -----------------------------------------------------------------
def test_provider_auth_error_is_502_not_over_capacity(client, code, provider):
    provider.auth_fail = True
    for stream in (False, True):
        r = client.post("/v1/ask", json={"question": "Where?", "stream": stream}, headers=auth(code))
        assert r.status_code == 502, stream
        assert r.json() == {
            "error": "upstream_error",
            "message": "The assistant's model provider is unavailable. Please try again later.",
        }
    rows = client.app.state.assistant.db._q("SELECT status, llm FROM requests")
    assert [(r["status"], r["llm"]) for r in rows] == [("upstream_error", 0)] * 2


@pytest.mark.parametrize("status", [401, 403])
async def test_groq_rejecting_the_key_stops_the_chain_and_logs_error(tmp_path, caplog, status):
    calls = []

    def handler(req):
        calls.append(json.loads(req.content)["model"])
        return httpx.Response(status, json={"error": {"message": "Invalid API Key"}})

    p = GroqProvider(make_settings(tmp_path), httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with caplog.at_level(logging.ERROR, logger="candidate_agent.providers"):
        with pytest.raises(ProviderAuthError):
            await p.complete(MSGS, max_tokens=10)
        with pytest.raises(ProviderAuthError):
            _ = [x async for x in p.stream(MSGS, max_tokens=10)]
    assert len(calls) == 2  # one per call: no pointless fallback through the chain
    assert sum(r.levelno == logging.ERROR and "API key" in r.getMessage() for r in caplog.records) == 2


async def test_all_429_is_still_over_capacity(tmp_path):
    p = GroqProvider(make_settings(tmp_path), httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(429))))
    with pytest.raises(ProviderUnavailable):
        await p.complete(MSGS, max_tokens=10)


# ---- item 11: streaming timeout and client disconnect ----------------------------------------------
def _slow_transport(first: str = "Hello"):
    """Groq-like SSE that sends one content chunk and then stalls."""

    async def body():
        yield ("data: " + json.dumps({"choices": [{"delta": {"content": first}}]}) + "\n\n").encode()
        await asyncio.sleep(5)
        yield b"data: [DONE]\n\n"

    def handler(req):
        if json.loads(req.content)["model"].startswith("meta-llama/"):
            return httpx.Response(200, json={"choices": [{"message": {"content": "0.0"}}]})
        return httpx.Response(200, content=body(), headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(handler)


async def test_stream_timeout_never_cancels_the_consumer(tmp_path, monkeypatch):
    monkeypatch.setattr(providers, "STREAM_TIMEOUT", 0.2)
    p = GroqProvider(make_settings(tmp_path, model_chain=("m1",)), httpx.AsyncClient(transport=_slow_transport()))
    gen = p.stream(MSGS, max_tokens=10)
    assert await gen.__anext__() == ("model", "m1")
    assert await gen.__anext__() == ("delta", "Hello")
    await asyncio.sleep(0.4)  # the consumer is busy past the deadline: it must not get a CancelledError
    with pytest.raises(StreamInterrupted):
        await gen.__anext__()


def test_stream_timeout_ends_sse_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(providers, "STREAM_TIMEOUT", 0.3)
    s = make_settings(tmp_path, model_chain=("m1",))
    provider = GroqProvider(s, httpx.AsyncClient(transport=_slow_transport("x" * 200)))
    app = create_app(s, provider, card=EXAMPLE_CARD.read_text(encoding="utf-8"))
    with TestClient(app, base_url="https://agent.example.org") as c:
        plain = c.post("/admin/codes", json={"label": "t"}, headers=H).json()["code"]
        r = c.post("/v1/ask", json={"question": "Where?", "stream": True}, headers=auth(plain))
        events = parse_sse(r.text)
        assert r.status_code == 200 and events[-1] == (
            "error", {"error": "stream_interrupted", "message": "The answer was interrupted. Please retry."})
        assert app.state.assistant.db._q("SELECT status FROM requests")[0]["status"] == "stream_error"


async def test_client_disconnect_closes_the_request_row(client, code, provider):
    assistant = client.app.state.assistant
    provider.chunks = ["x" * 200, "y" * 200, "z" * 200]
    caller = assistant.authenticate(code, "203.0.113.9", "web")
    gen = assistant.stream(await assistant.begin(caller, "Where?"))
    assert (await gen.__anext__())["event"] == "delta"
    await gen.aclose()  # what the server does when the client goes away
    row = assistant.db._q("SELECT status, llm FROM requests")[0]
    assert row["status"] == "aborted" and row["llm"] == 1


async def test_client_disconnect_through_the_asgi_app(client, code, provider):
    """The SSE wrapper closes the assistant's generator when sending to the client fails."""
    provider.chunks = ["x" * 200] * 5
    body = json.dumps({"question": "Where?", "stream": True}).encode()
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
        "method": "POST", "scheme": "https", "path": "/v1/ask", "raw_path": b"/v1/ask", "root_path": "",
        "query_string": b"", "client": ("127.0.0.1", 5000), "server": ("agent.example.org", 443),
        "headers": [(b"host", b"agent.example.org"), (b"content-type", b"application/json"),
                    (b"authorization", f"Bearer {code}".encode()), (b"content-length", str(len(body)).encode())],
    }
    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.sleep(10)
        return {"type": "http.disconnect"}

    chunks = 0

    async def send(message):
        nonlocal chunks
        if message["type"] == "http.response.body" and message.get("body"):
            chunks += 1
            if chunks >= 2:
                raise OSError("client went away")

    with pytest.raises(Exception):
        await client.app(scope, receive, send)
    await asyncio.sleep(0)
    row = client.app.state.assistant.db._q("SELECT status FROM requests")[0]
    assert row["status"] == "aborted"


# ---- item 17: profile summary ----------------------------------------------------------------------
def test_profile_links_are_urls_and_positioning_capitalised(client, code):
    s = client.get("/v1/profile", headers=auth(code)).json()
    assert s["contact"]["links"] == ["https://linkedin.com/in/dmytro-barinov-headpills", "https://dmytro-barinov.pages.dev"]
    assert s["positioning"][0].isupper()
    local = build_summary("- Positioning: builds things.\n- Contact: a@b.co, site example.org, https://x.dev/p.")
    assert local["positioning"] == "Builds things." and local["contact"]["links"] == ["https://example.org", "https://x.dev/p"]


# ---- items 6, 9, 10, 13, 15, 16: static files ------------------------------------------------------
def test_chat_keeps_the_question_while_busy():
    js = (ROOT / "src/candidate_agent/static/app.js").read_text(encoding="utf-8")
    handler = js[js.index('form.addEventListener("submit"'):]
    handler = handler[: handler.index("});")]
    assert handler.index("if (busy) return;") < handler.index('question.value = ""')


def test_nginx_privacy_and_json_413():
    conf = (ROOT / "deploy/nginx.conf").read_text(encoding="utf-8")
    assert Counter(re.findall(r"^\s*access_log off;", conf, re.M))["    access_log off;"] == 2
    assert "error_page 413 @payload_too_large;" in conf and "default_type application/json;" in conf
    assert """return 413 '{"error":"payload_too_large","message":"Request body too large."}';""" in conf


def test_no_access_logs_and_rotated_container_logs():
    assert "--no-access-log" in (ROOT / "Dockerfile").read_text(encoding="utf-8")
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "driver: json-file" in compose and 'max-size: "10m"' in compose and 'max-file: "3"' in compose


def test_setup_sets_host_again_after_relogin():
    setup = (ROOT / "deploy/SETUP.md").read_text(encoding="utf-8")
    step5 = setup[setup.index("## 5."): setup.index("## 6.")]
    assert step5.index("export HOST=") < step5.index("$HOST")


def test_ci_runs_ruff_and_font_license_present():
    assert "uvx ruff check ." in (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "SIL OPEN FONT LICENSE Version 1.1" in (ROOT / "src/candidate_agent/static/fonts/OFL.txt").read_text()
    assert "OFL.txt" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_docs_limits_and_ip_wording(client):
    text = client.get("/docs.md").text
    assert "Every request counts" not in text
    assert "Per IP address: up to 30 questions per minute" in text
    assert "salted hash of your IP address" in text and "raw IP address is not stored by the app" in text
    assert "502 upstream_error" in text and "413 payload_too_large" in text
