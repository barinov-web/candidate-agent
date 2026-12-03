"""LLM providers. The app talks to the `Provider` interface; tests inject a fake."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import AsyncIterator, Protocol

import httpx

from .config import Settings

log = logging.getLogger("candidate_agent.providers")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# Gemini's OpenAI-compatible endpoint; chain entries "gemini/<model id>" go here with GEMINI_API_KEY.
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_PREFIX = "gemini/"
CONNECT_TIMEOUT = 3.0
TOTAL_TIMEOUT = 15.0  # non-streaming answer: per model
GEMINI_TIMEOUT = 20.0  # Gemini thinks before answering (3-10 s measured), so it gets a little longer
STREAM_TIMEOUT = 30.0  # streaming answer: per model, whole stream
# Free plan: each model allows about 8,000 tokens a minute, and one question uses about 3,000. When every model in
# the chain answers 429 and Groq says the minute budget frees up within RATE_WAIT_MAX seconds, wait once and retry,
# so a burst of questions gets slower answers instead of errors.
RATE_WAIT_MAX = 12.0
# gpt-oss models spend completion tokens on hidden reasoning; leave room so the answer is not cut off.
REASONING_HEADROOM = 400
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class ProviderUnavailable(Exception):
    """Every model in the chain failed (rate limit, 5xx, timeout, bad output)."""


class StreamInterrupted(Exception):
    """The model stream broke after output had already started."""


class ProviderAuthError(Exception):
    """The provider rejected our API key (HTTP 401/403): a configuration problem, not a capacity one."""


@dataclass
class Completion:
    text: str
    model: str


class Provider(Protocol):
    async def complete(self, messages: list[dict], *, max_tokens: int) -> Completion: ...

    def stream(self, messages: list[dict], *, max_tokens: int) -> AsyncIterator[tuple[str, str]]:
        """Yields ("model", name) once, then ("delta", text) chunks."""
        ...

    async def classify(self, text: str) -> float | None:
        """Prompt-injection score in [0, 1], or None when unavailable."""
        ...

    def ratelimits(self) -> dict: ...

    async def aclose(self) -> None: ...


def _rate_wait(current: float | None, resp: httpx.Response) -> float | None:
    """The shortest wait Groq asked for among 429 answers (retry-after header, seconds)."""
    if resp.status_code != 429:
        return current
    try:
        wait = float(resp.headers.get("retry-after", "") or RATE_WAIT_MAX + 1)
    except ValueError:
        wait = RATE_WAIT_MAX + 1
    return wait if current is None else min(current, wait)


def _is_gpt_oss(model: str) -> bool:
    return model.startswith("openai/gpt-oss")


def gemini_messages(messages: list[dict]) -> list[dict]:
    """Gemini's OpenAI-compatible endpoint keeps only one system message (a second one replaced the rules and the
    fact card, measured 03.12.2026). Leading system messages are joined into one; a later system note (the rewrite
    request) is sent as a user message."""
    lead = 0
    while lead < len(messages) and messages[lead]["role"] == "system":
        lead += 1
    out: list[dict] = []
    if lead:
        out.append({"role": "system", "content": "\n\n".join(m["content"] for m in messages[:lead])})
    for m in messages[lead:]:
        out.append({"role": "user", "content": m["content"]} if m["role"] == "system" else m)
    return out


def build_payload(model: str, messages: list[dict], max_tokens: int, stream: bool) -> dict:
    if model.startswith(GEMINI_PREFIX):
        # Gemini 3 and 4 always think a little; "low" keeps answers fast. The answer limit covers the thinking too.
        return {
            "model": model.removeprefix(GEMINI_PREFIX),
            "messages": gemini_messages(messages),
            "temperature": 0.3,
            "stream": stream,
            "reasoning_effort": os.environ.get("GEMINI_REASONING", "low"),
            "max_tokens": max_tokens + REASONING_HEADROOM * 2,
        }
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "stream": stream,
    }
    if _is_gpt_oss(model):
        effort = os.environ.get("GPT_OSS_REASONING", "low")
        payload["reasoning_effort"] = effort
        payload["max_completion_tokens"] = max_tokens + REASONING_HEADROOM * (3 if effort != "low" else 1)
    elif model.startswith("qwen/"):
        payload["reasoning_effort"] = "none"
        payload["max_completion_tokens"] = max_tokens + 100
    else:
        payload["max_completion_tokens"] = max_tokens
    return payload


class GroqProvider:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.settings = settings
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(TOTAL_TIMEOUT, connect=CONNECT_TIMEOUT),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=4),
        )
        self._limits: dict[str, dict] = {}

    @property
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.settings.groq_api_key}", "Content-Type": "application/json"}

    def _route(self, model: str) -> tuple[str, dict] | None:
        """URL and headers for a chain entry, or None when its provider has no key (the entry is skipped)."""
        if model.startswith(GEMINI_PREFIX):
            if not self.settings.gemini_api_key:
                return None
            return GEMINI_URL, {
                "Authorization": f"Bearer {self.settings.gemini_api_key}", "Content-Type": "application/json"
            }
        return GROQ_URL, self._headers

    def _record_limits(self, model: str, headers: httpx.Headers) -> None:
        remaining = {
            k.removeprefix("x-ratelimit-"): v for k, v in headers.items() if k.lower().startswith("x-ratelimit-remaining")
        }
        if remaining:
            self._limits[model] = {**remaining, "seen_at": int(time.time())}

    def ratelimits(self) -> dict:
        return dict(self._limits)

    async def aclose(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _retryable(status: int) -> bool:
        # 429 / 5xx per spec; 400/404 mean this particular model rejected the request (e.g. retired),
        # so the next model in the chain gets a chance instead of failing the whole question.
        return status == 429 or status >= 500 or status in (400, 404)

    @staticmethod
    def _auth_failed(status: int) -> ProviderAuthError:
        log.error("model provider rejected the API key (HTTP %s): check GROQ_API_KEY", status)
        return ProviderAuthError(f"HTTP {status}")

    async def complete(self, messages: list[dict], *, max_tokens: int) -> Completion:
        for attempt in range(2):
            wait: float | None = None
            for model in self.settings.model_chain:
                route = self._route(model)
                if route is None:
                    continue
                url, headers = route
                try:
                    async with asyncio.timeout(GEMINI_TIMEOUT if model.startswith(GEMINI_PREFIX) else TOTAL_TIMEOUT):
                        resp = await self._client.post(
                            url, headers=headers, json=build_payload(model, messages, max_tokens, False)
                        )
                except (httpx.TimeoutException, httpx.TransportError, TimeoutError) as exc:
                    log.warning("model %s failed: %s", model, type(exc).__name__)
                    continue
                self._record_limits(model, resp.headers)
                if resp.status_code in (401, 403):
                    raise self._auth_failed(resp.status_code)
                if resp.status_code != 200:
                    log.warning("model %s returned HTTP %s", model, resp.status_code)
                    wait = _rate_wait(wait, resp)
                    if self._retryable(resp.status_code):
                        continue
                    raise ProviderUnavailable(f"HTTP {resp.status_code}")
                try:
                    text = resp.json()["choices"][0]["message"].get("content") or ""
                except (KeyError, IndexError, ValueError):
                    continue
                text = _THINK_RE.sub("", text).strip()
                if not text:
                    log.warning("model %s returned empty content", model)
                    continue
                return Completion(text=text, model=model)
            if attempt == 0 and wait is not None and wait <= RATE_WAIT_MAX:
                log.info("all models busy, retrying in %.1f s", wait)
                await asyncio.sleep(wait + 0.3)
                continue
            break
        raise ProviderUnavailable("all models failed")

    async def stream(self, messages: list[dict], *, max_tokens: int) -> AsyncIterator[tuple[str, str]]:
        """The whole-stream deadline is enforced around each network read, never across a `yield`.

        An `asyncio.timeout` block that contains a `yield` cancels whatever the *consumer* happens to be awaiting
        when it fires; that surfaced as "Exception in ASGI application ... CancelledError" instead of a clean
        error event. Now the deadline raises TimeoutError inside this generator, which becomes StreamInterrupted.
        """
        loop = asyncio.get_running_loop()
        for attempt in range(2):
            wait: float | None = None
            for model in self.settings.model_chain:
                route = self._route(model)
                if route is None:
                    continue
                url, headers = route
                started = False
                deadline = loop.time() + STREAM_TIMEOUT
                try:
                    async with contextlib.AsyncExitStack() as stack:
                        async with asyncio.timeout_at(deadline):
                            resp = await stack.enter_async_context(
                                self._client.stream(
                                    "POST", url, headers=headers,
                                    json=build_payload(model, messages, max_tokens, True),
                                )
                            )
                        self._record_limits(model, resp.headers)
                        if resp.status_code in (401, 403):
                            raise self._auth_failed(resp.status_code)
                        if resp.status_code != 200:
                            log.warning("model %s returned HTTP %s", model, resp.status_code)
                            wait = _rate_wait(wait, resp)
                            if self._retryable(resp.status_code):
                                continue
                            raise ProviderUnavailable(f"HTTP {resp.status_code}")
                        lines = resp.aiter_lines()
                        while True:
                            if loop.time() >= deadline:
                                raise TimeoutError
                            try:
                                async with asyncio.timeout_at(deadline):
                                    line = await anext(lines)
                            except StopAsyncIteration:
                                break
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                break
                            try:
                                delta = json.loads(data)["choices"][0].get("delta", {})
                            except (ValueError, KeyError, IndexError):
                                continue
                            piece = delta.get("content")
                            if not piece:
                                continue  # reasoning tokens (delta.reasoning) are never forwarded
                            if not started:
                                started = True
                                yield ("model", model)
                            yield ("delta", piece)
                    if started:
                        return
                    log.warning("model %s streamed no content", model)
                except (httpx.TimeoutException, httpx.TransportError, TimeoutError) as exc:
                    if started:
                        log.warning("model %s stream interrupted: %s", model, type(exc).__name__)
                        raise StreamInterrupted(type(exc).__name__) from exc
                    log.warning("model %s failed: %s", model, type(exc).__name__)
            if attempt == 0 and wait is not None and wait <= RATE_WAIT_MAX:
                log.info("all models busy, retrying in %.1f s", wait)
                await asyncio.sleep(wait + 0.3)
                continue
            break
        raise ProviderUnavailable("all models failed")

    async def classify(self, text: str) -> float | None:
        """Llama Prompt Guard 2: chat completion whose content is the malicious score, e.g. "0.9995"."""
        if not self.settings.guard_enabled or not self.settings.groq_api_key:
            return None
        try:
            async with asyncio.timeout(5):
                resp = await self._client.post(
                    GROQ_URL,
                    headers=self._headers,
                    json={"model": self.settings.guard_model, "messages": [{"role": "user", "content": text}]},
                )
            self._record_limits(self.settings.guard_model, resp.headers)
            if resp.status_code != 200:
                return None
            score = float(resp.json()["choices"][0]["message"]["content"].strip())
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, IndexError, AttributeError):
            return None
        return score if 0.0 <= score <= 1.0 else None
