import json

import httpx
import pytest
from conftest import make_settings

from candidate_agent.providers import (
    GroqProvider,
    ProviderUnavailable,
    build_payload,
)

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


# ---- free plan: wait once when every model is busy for a few seconds -------------------------------
def busy_then_ok(retry_after):
    calls = []

    def handler(req):
        calls.append(json.loads(req.content)["model"])
        if len(calls) <= 3:
            return httpx.Response(429, json={}, headers={"retry-after": retry_after})
        return ok_response("after the wait")

    return handler, calls


async def test_complete_waits_once_when_all_models_busy_briefly(tmp_path, monkeypatch):
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    monkeypatch.setattr("candidate_agent.providers.asyncio.sleep", fake_sleep)
    handler, calls = busy_then_ok("2")
    comp = await provider_with(tmp_path, handler).complete(MSGS, max_tokens=100)
    assert comp.text == "after the wait" and len(calls) == 4
    assert slept and 2 <= slept[0] < 3


async def test_stream_waits_once_when_all_models_busy_briefly(tmp_path, monkeypatch):
    async def fake_sleep(s):
        pass

    monkeypatch.setattr("candidate_agent.providers.asyncio.sleep", fake_sleep)
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) <= 3:
            return httpx.Response(429, json={}, headers={"retry-after": "1"})
        body = 'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})

    out = [x async for x in provider_with(tmp_path, handler).stream(MSGS, max_tokens=100)]
    assert ("delta", "ok") in out and len(calls) == 4


async def test_no_wait_when_groq_asks_for_a_long_pause(tmp_path, monkeypatch):
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    monkeypatch.setattr("candidate_agent.providers.asyncio.sleep", fake_sleep)
    handler, calls = busy_then_ok("120")
    with pytest.raises(ProviderUnavailable):
        await provider_with(tmp_path, handler).complete(MSGS, max_tokens=100)
    assert slept == [] and len(calls) == 3


# ---- Gemini entries in the chain -------------------------------------------------------------------
GEMINI_CHAIN = ("gemini/gemini-test-flash", "openai/gpt-oss-120b")


async def test_gemini_entry_goes_to_gemini_with_its_key(tmp_path):
    seen = []

    def handler(req):
        seen.append((str(req.url), req.headers["authorization"], json.loads(req.content)))
        return ok_response("from gemini")

    s = make_settings(tmp_path, model_chain=GEMINI_CHAIN, gemini_api_key="AIza_test_gemini_key")
    p = GroqProvider(s, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    comp = await p.complete(MSGS, max_tokens=300)
    url, authz, body = seen[0]
    assert comp.text == "from gemini" and comp.model == "gemini/gemini-test-flash"
    assert url.startswith("https://generativelanguage.googleapis.com/") and authz == "Bearer AIza_test_gemini_key"
    assert body["model"] == "gemini-test-flash" and body["reasoning_effort"] == "low" and body["max_tokens"] > 300


async def test_gemini_entry_is_skipped_without_a_key(tmp_path):
    urls = []

    def handler(req):
        urls.append(str(req.url))
        return ok_response("from groq")

    p = provider_with(tmp_path, handler, chain=GEMINI_CHAIN)
    comp = await p.complete(MSGS, max_tokens=300)
    assert comp.model == "openai/gpt-oss-120b" and all("groq.com" in u for u in urls)


async def test_gemini_busy_falls_back_to_groq(tmp_path):
    def handler(req):
        if "googleapis" in str(req.url):
            return httpx.Response(429, json={"error": {"message": "quota"}})
        body = 'data: {"choices":[{"delta":{"content":"from groq"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})

    s = make_settings(tmp_path, model_chain=GEMINI_CHAIN, gemini_api_key="AIza_test_gemini_key")
    p = GroqProvider(s, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    out = [x async for x in p.stream(MSGS, max_tokens=100)]
    assert ("model", "openai/gpt-oss-120b") in out


def test_gemini_key_counts_as_a_secret():
    from candidate_agent import guard
    assert guard.output_leaks("key AIza_test_gemini_key here", "adm_x_123456", "gsk_y_123456", "AIza_test_gemini_key")


def test_gemini_gets_one_system_message():
    from candidate_agent.providers import build_payload
    msgs = [{"role": "system", "content": "RULES"}, {"role": "system", "content": "LANG"},
            {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
            {"role": "system", "content": "FIX"}]
    out = build_payload("gemini/x", msgs, 100, False)["messages"]
    assert out == [{"role": "system", "content": "RULES\n\nLANG"}, {"role": "user", "content": "Q"},
                   {"role": "assistant", "content": "A"}, {"role": "user", "content": "FIX"}]
    assert build_payload("openai/gpt-oss-120b", msgs, 100, False)["messages"] == msgs


async def test_model_with_used_up_daily_quota_is_skipped_until_reset(tmp_path):
    calls = []

    def handler(req):
        model = json.loads(req.content)["model"]
        calls.append(model)
        if "googleapis" in str(req.url):
            return httpx.Response(429, json=[{"error": {"code": 429, "details": [{"retryDelay": "31480s"}]}}])
        return ok_response("from groq")

    s = make_settings(tmp_path, model_chain=GEMINI_CHAIN, gemini_api_key="AIza_test_gemini_key")
    p = GroqProvider(s, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert (await p.complete(MSGS, max_tokens=100)).model == "openai/gpt-oss-120b"
    assert (await p.complete(MSGS, max_tokens=100)).model == "openai/gpt-oss-120b"
    assert calls.count("gemini-test-flash") == 1  # the second question did not ask Gemini again


async def test_short_429_does_not_park_the_model(tmp_path):
    calls = []

    def handler(req):
        calls.append(str(req.url))
        if "googleapis" in str(req.url):
            return httpx.Response(429, json=[{"error": {"details": [{"retryDelay": "20s"}]}}])
        return ok_response("x")

    s = make_settings(tmp_path, model_chain=GEMINI_CHAIN, gemini_api_key="AIza_test_gemini_key")
    p = GroqProvider(s, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    await p.complete(MSGS, max_tokens=100)
    await p.complete(MSGS, max_tokens=100)
    assert sum("googleapis" in u for u in calls) == 2


async def test_complete_skips_an_answer_cut_at_the_token_limit(tmp_path):
    def handler(req):
        if json.loads(req.content)["model"] == "openai/gpt-oss-120b":
            return httpx.Response(200, json={"choices": [{"message": {"content": "Cut in the mid"}, "finish_reason": "length"}]})
        return ok_response("Whole answer.")

    comp = await provider_with(tmp_path, handler).complete(MSGS, max_tokens=100)
    assert comp.text == "Whole answer." and comp.model == "qwen/qwen3.8-27b"


async def test_stream_cut_at_the_token_limit_is_interrupted(tmp_path):
    from candidate_agent.providers import StreamInterrupted

    def handler(req):
        body = ('data: {"choices":[{"delta":{"content":"Cut in the"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":" mid"},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})

    with pytest.raises(StreamInterrupted):
        [x async for x in provider_with(tmp_path, handler).stream(MSGS, max_tokens=100)]
