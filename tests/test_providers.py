import json

import httpx
import pytest

from conftest import make_settings
from candidate_agent.providers import GroqProvider, ProviderUnavailable, StreamInterrupted, build_payload

MSGS = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q"}]


def ok_response(text="Hello", model="m"):
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": text, "reasoning": "secret thoughts"}}]},
        headers={"x-ratelimit-remaining-requests": "42", "x-ratelimit-remaining-tokens": "1000"},
    )


def provider_with(tmp_path, handler, chain=("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b")):
    s = make_settings(tmp_path, model_chain=chain)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GroqProvider(s, client)


async def test_complete_ok_and_payload(tmp_path):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        assert req.headers["authorization"].startswith("Bearer ")
        return ok_response("The answer")

    p = provider_with(tmp_path, handler)
    comp = await p.complete(MSGS, max_tokens=500)
    assert comp.text == "The answer" and comp.model == "openai/gpt-oss-120b"
    body = seen[0]
    assert body["messages"] == MSGS and body["reasoning_effort"] == "low"
    assert "reasoning" not in comp.text and "secret thoughts" not in comp.text
    assert p.ratelimits()["openai/gpt-oss-120b"]["remaining-requests"] == "42"


@pytest.mark.parametrize("failure", [429, 500, 503, "timeout", "connect"])
async def test_fallback_to_next_model(tmp_path, failure):
    models = []

    def handler(req):
        model = json.loads(req.content)["model"]
        models.append(model)
        if model == "openai/gpt-oss-120b":
            if failure == "timeout":
                raise httpx.ReadTimeout("slow", request=req)
            if failure == "connect":
                raise httpx.ConnectTimeout("no route", request=req)
            return httpx.Response(failure, json={"error": {"message": "x"}})
        return ok_response("from second")

    p = provider_with(tmp_path, handler)
    comp = await p.complete(MSGS, max_tokens=100)
    assert comp.text == "from second" and models == ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]


async def test_all_models_fail(tmp_path):
    p = provider_with(tmp_path, lambda req: httpx.Response(429, json={}))
    with pytest.raises(ProviderUnavailable):
        await p.complete(MSGS, max_tokens=100)


async def test_empty_content_falls_through(tmp_path):
    calls = []

    def handler(req):
        calls.append(1)
        return ok_response("" if len(calls) == 1 else "second")

    p = provider_with(tmp_path, handler)
    assert (await p.complete(MSGS, max_tokens=100)).text == "second"


async def test_think_blocks_stripped(tmp_path):
    p = provider_with(tmp_path, lambda req: ok_response("<think>hmm</think>\nVisible"))
    assert (await p.complete(MSGS, max_tokens=100)).text == "Visible"


def sse_response(chunks, reasoning_first=True):
    lines = []
    if reasoning_first:
        lines.append("data: " + json.dumps({"choices": [{"delta": {"reasoning": "thinking..."}}]}))
    for c in chunks:
        lines.append("data: " + json.dumps({"choices": [{"delta": {"content": c}}]}))
    lines.append("data: [DONE]")
    return httpx.Response(200, content=("\n\n".join(lines) + "\n\n").encode(), headers={"content-type": "text/event-stream"})


async def test_stream_filters_reasoning_and_yields_model(tmp_path):
    p = provider_with(tmp_path, lambda req: sse_response(["Hel", "lo"]))
    out = [x async for x in p.stream(MSGS, max_tokens=100)]
    assert out == [("model", "openai/gpt-oss-120b"), ("delta", "Hel"), ("delta", "lo")]


async def test_stream_fallback_before_first_token(tmp_path):
    def handler(req):
        if json.loads(req.content)["model"] == "openai/gpt-oss-120b":
            return httpx.Response(429, json={})
        return sse_response(["ok"])

    p = provider_with(tmp_path, handler)
    out = [x async for x in p.stream(MSGS, max_tokens=100)]
    assert out[0] == ("model", "qwen/qwen3.8-27b")


async def test_stream_all_fail(tmp_path):
    p = provider_with(tmp_path, lambda req: httpx.Response(503, json={}))
    with pytest.raises(ProviderUnavailable):
        _ = [x async for x in p.stream(MSGS, max_tokens=100)]


async def test_classify_parses_score(tmp_path):
    def handler(req):
        body = json.loads(req.content)
        assert body["model"] == "meta-llama/llama-prompt-guard-2-86m"
        assert body["messages"] == [{"role": "user", "content": "text"}]
        return httpx.Response(200, json={"choices": [{"message": {"content": "0.9995824694633484"}}]})

    p = provider_with(tmp_path, handler)
    assert await p.classify("text") == pytest.approx(0.99958, abs=1e-4)


@pytest.mark.parametrize("resp", [httpx.Response(500), httpx.Response(200, json={"choices": [{"message": {"content": "BENIGN"}}]}), httpx.Response(200, json={})])
async def test_classify_failure_returns_none(tmp_path, resp):
    p = provider_with(tmp_path, lambda req: resp)
    assert await p.classify("x") is None


async def test_classify_disabled(tmp_path):
    s = make_settings(tmp_path, guard_enabled=False)
    p = GroqProvider(s, httpx.AsyncClient(transport=httpx.MockTransport(lambda r: pytest.fail("no call"))))
    assert await p.classify("x") is None


def test_payload_shapes():
    assert build_payload("openai/gpt-oss-20b", MSGS, 500, False)["reasoning_effort"] == "low"
    assert "reasoning_effort" not in build_payload("some/other", MSGS, 500, False)
