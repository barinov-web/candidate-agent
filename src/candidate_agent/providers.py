"""LLM providers. The app talks to the `Provider` interface; tests inject a fake."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import AsyncIterator, Protocol

import httpx

from .config import Settings

log = logging.getLogger("candidate_agent.providers")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
CONNECT_TIMEOUT = 3.0
TOTAL_TIMEOUT = 15.0
# gpt-oss models spend completion tokens on hidden reasoning; leave room so the answer is not cut off.
REASONING_HEADROOM = 400
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class ProviderUnavailable(Exception):
    """Every model in the chain failed (rate limit, 5xx, timeout, bad output)."""


class StreamInterrupted(Exception):
    """The model stream broke after output had already started."""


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


def _is_gpt_oss(model: str) -> bool:
    return model.startswith("openai/gpt-oss")


def build_payload(model: str, messages: list[dict], max_tokens: int, stream: bool) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "stream": stream,
    }
    if _is_gpt_oss(model):
        payload["reasoning_effort"] = "low"
        payload["max_completion_tokens"] = max_tokens + REASONING_HEADROOM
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

    async def complete(self, messages: list[dict], *, max_tokens: int) -> Completion:
        for model in self.settings.model_chain:
            try:
                async with asyncio.timeout(TOTAL_TIMEOUT):
                    resp = await self._client.post(
                        GROQ_URL, headers=self._headers, json=build_payload(model, messages, max_tokens, False)
                    )
            except (httpx.TimeoutException, httpx.TransportError, TimeoutError) as exc:
                log.warning("model %s failed: %s", model, type(exc).__name__)
                continue
            self._record_limits(model, resp.headers)
            if resp.status_code != 200:
                log.warning("model %s returned HTTP %s", model, resp.status_code)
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
        raise ProviderUnavailable("all models failed")

    async def stream(self, messages: list[dict], *, max_tokens: int) -> AsyncIterator[tuple[str, str]]:
        deadline = time.monotonic() + TOTAL_TIMEOUT * 4
        for model in self.settings.model_chain:
            started = False
            try:
                async with self._client.stream(
                    "POST", GROQ_URL, headers=self._headers, json=build_payload(model, messages, max_tokens, True)
                ) as resp:
                    self._record_limits(model, resp.headers)
                    if resp.status_code != 200:
                        log.warning("model %s returned HTTP %s", model, resp.status_code)
                        if self._retryable(resp.status_code):
                            continue
                        raise ProviderUnavailable(f"HTTP {resp.status_code}")
                    async for line in resp.aiter_lines():
                        if time.monotonic() > deadline:
                            raise TimeoutError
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
                    raise StreamInterrupted(type(exc).__name__) from exc
                log.warning("model %s failed: %s", model, type(exc).__name__)
        raise ProviderUnavailable("all models failed")

    async def classify(self, text: str) -> float | None:
        """Prompt-injection score in [0, 1], or None when unavailable."""
        ...

    def ratelimits(self) -> dict: ...

    async def aclose(self) -> None: ...


def _is_gpt_oss(model: str) -> bool:
    return model.startswith("openai/gpt-oss")


def build_payload(model: str, messages: list[dict], max_tokens: int, stream: bool) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "stream": stream,
    }
    if _is_gpt_oss(model):
        payload["reasoning_effort"] = "low"
        payload["max_completion_tokens"] = max_tokens + REASONING_HEADROOM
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

    async def complete(self, messages: list[dict], *, max_tokens: int) -> Completion:
        for model in self.settings.model_chain:
            try:
                async with asyncio.timeout(TOTAL_TIMEOUT):
                    resp = await self._client.post(
                        GROQ_URL, headers=self._headers, json=build_payload(model, messages, max_tokens, False)
                    )
            except (httpx.TimeoutException, httpx.TransportError, TimeoutError) as exc:
                log.warning("model %s failed: %s", model, type(exc).__name__)
                continue
            self._record_limits(model, resp.headers)
            if resp.status_code != 200:
                log.warning("model %s returned HTTP %s", model, resp.status_code)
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
        raise ProviderUnavailable("all models failed")

    async def stream(self, messages: list[dict], *, max_tokens: int) -> AsyncIterator[tuple[str, str]]:
        for model in self.settings.model_chain:
            started = False
            try:
                async with asyncio.timeout(TOTAL_TIMEOUT * 4):
                    async with self._client.stream(
                        "POST", GROQ_URL, headers=self._headers, json=build_payload(model, messages, max_tokens, True)
                    ) as resp:
                        self._record_limits(model, resp.headers)
                        if resp.status_code != 200:
                            log.warning("model %s returned HTTP %s", model, resp.status_code)
                            if self._retryable(resp.status_code):
                                continue
                            raise ProviderUnavailable(f"HTTP {resp.status_code}")
                        async for line in resp.aiter_lines():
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
                    raise StreamInterrupted(type(exc).__name__) from exc
                log.warning("model %s failed: %s", model, type(exc).__name__)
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
