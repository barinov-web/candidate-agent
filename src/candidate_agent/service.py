"""Core logic shared by the web chat, REST API and MCP: auth, limits, guard, LLM call, logging."""

from __future__ import annotations

import hmac
import ipaddress
import logging
import secrets
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import AsyncIterator

from . import guard
from .config import Settings
from .db import Database
from .profile import build_summary
from .prompt import build_messages, build_system_prompt
from .providers import (
    Completion,
    Provider,
    ProviderAuthError,
    ProviderUnavailable,
    StreamInterrupted,
)

log = logging.getLogger("candidate_agent.service")

OVER_CAPACITY_MSG = (
    "The free model capacity is busy right now: this demo runs on a free plan with limited capacity. "
    "Please try again in a minute."
)
FREE_PLAN_NOTE = (
    "This demo runs on a free plan with limited capacity: every access code has a per-minute and a daily question "
    "limit, and when many questions arrive in a short time (for example from an automated test) the assistant "
    "pauses or answers with smaller backup models. Daily limits reset at 00:00 UTC."
)
_RATE_MESSAGES = {
    "code_per_minute": "Too many questions in one minute for this access code. This demo runs on a free plan with "
    "limited capacity. Please retry in {ra} s.",
    "code_daily_limit": "This access code has used all its questions for today. This demo runs on a free plan with "
    "limited capacity; the limit resets at 00:00 UTC (in about {h} h).",
    "global_daily_cap": "The assistant has reached its daily limit for all users (free plan). It resets at 00:00 UTC "
    "(in about {h} h).",
    "ip_per_minute": "Too many questions from your network in one minute. Please retry in {ra} s.",
}
UPSTREAM_ERROR_MSG = "The assistant's model provider is unavailable. Please try again later."
# Streaming keeps this many characters of the answer unsent until the next chunk arrives. It lets the output
# checks see a secret, a verbatim run of the rules or an injected phrase before any of it is sent, and keeps a
# whole short answer (a bare model refusal is under 120 characters) until the end so it can be replaced.
# At Groq speeds this is a few dozen milliseconds before the first visible text.
STREAM_HOLD_CHARS = 120


class ApiError(Exception):
    def __init__(self, status: int, error: str, message: str, headers: dict | None = None, **extra):
        super().__init__(message)
        self.status = status
        self.payload = {"error": error, "message": message, **extra}
        self.headers = headers or {}


def unauthorized() -> ApiError:
    return ApiError(
        401,
        "unauthorized",
        "Missing or invalid access code. See /docs.",
        headers={"WWW-Authenticate": 'Bearer realm="candidate-agent"'},
    )


class SlidingWindow:
    """In-memory per-key event counter over a time window."""

    def __init__(self, limit: int, window: float = 60.0):
        self.limit = limit
        self.window = window
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._last_sweep = time.monotonic()

    def _sweep(self, now: float) -> None:
        """Drop idle keys (newest hit older than the window). Amortised: at most once per window."""
        if now - self._last_sweep < self.window:
            return
        self._last_sweep = now
        for key in [k for k, q in self._hits.items() if not q or q[-1] <= now - self.window]:
            del self._hits[key]

    def _trim(self, key: str, now: float) -> deque[float]:
        q = self._hits[key]
        while q and q[0] <= now - self.window:
            q.popleft()
        if not q:
            self._hits.pop(key, None)
            return deque()
        return q

    def blocked(self, key: str) -> bool:
        return len(self._trim(key, time.monotonic())) >= self.limit

    def hit(self, key: str) -> None:
        now = time.monotonic()
        self._sweep(now)
        self._trim(key, now)
        self._hits[key].append(now)

    def retry_after(self, key: str) -> int:
        q = self._trim(key, time.monotonic())
        return max(1, int(q[0] + self.window - time.monotonic()) + 1) if q else 1


def _is_trusted(peer: str, trusted: tuple[str, ...]) -> bool:
    try:
        addr = ipaddress.ip_address(peer)
    except ValueError:
        return False
    for entry in trusted:
        try:
            if addr in ipaddress.ip_network(entry, strict=False):
                return True
        except ValueError:
            continue
    return False


def client_ip(peer: str | None, forwarded_for: str | None, trusted: tuple[str, ...]) -> str:
    """X-Forwarded-For (first hop only) is honoured only when the direct peer is a trusted proxy.

    nginx must overwrite the header with $remote_addr so the first hop cannot be spoofed.
    """
    peer = peer or "0.0.0.0"
    if forwarded_for and _is_trusted(peer, trusted):
        first = forwarded_for.split(",")[0].strip()
        try:
            ipaddress.ip_address(first)
            return first
        except ValueError:
            return peer
    return peer


@dataclass
class Caller:
    code_id: str
    per_day: int
    per_min: int
    ip: str
    ip_hash: str
    channel: str  # web | rest | mcp


@dataclass
class Ticket:
    question: str
    request_id: str
    caller: Caller
    t0: float
    row_id: int | None = None
    lang: str = "en"  # answer language: en | pl | uk | ru
    refusal: str | None = None
    flagged: bool = False  # the classifier flagged it, the regex did not: answered with a caution note


def upstream_error() -> ApiError:
    return ApiError(502, "upstream_error", UPSTREAM_ERROR_MSG)


class Assistant:
    def __init__(self, settings: Settings, db: Database, provider: Provider, card: str):
        self.settings = settings
        self.db = db
        self.provider = provider
        self.card = card
        self.system_prompt = build_system_prompt(card)
        self.summary = build_summary(card)
        self.card_dump = guard.CardDumpCheck(card)
        self.failed_auth = SlidingWindow(settings.failed_auth_per_min)
        self.ip_asks = SlidingWindow(settings.ip_asks_per_min)

    # ---- auth --------------------------------------------------------------
    def authenticate(self, token: str | None, ip: str, channel: str) -> Caller:
        if self.failed_auth.blocked(ip):
            raise ApiError(
                429,
                "too_many_failed_attempts",
                "Too many failed authentication attempts. Try again in a minute.",
                headers={"Retry-After": str(self.failed_auth.retry_after(ip))},
                retry_after_seconds=self.failed_auth.retry_after(ip),
            )
        row = self.db.find_code(token) if token else None
        if row is None:
            self.failed_auth.hit(ip)
            raise unauthorized()
        return Caller(row["id"], row["per_day"], row["per_min"], ip, self.db.ip_hash(ip), channel)

    def check_admin(self, supplied: str | None, ip: str) -> None:
        if self.failed_auth.blocked(ip):
            raise ApiError(429, "too_many_failed_attempts", "Too many failed attempts.",
                           headers={"Retry-After": str(self.failed_auth.retry_after(ip))})
        expected = self.settings.admin_key
        ok = bool(expected) and bool(supplied) and hmac.compare_digest(supplied.encode(), expected.encode())
        if not ok:
            self.failed_auth.hit(ip)
            raise ApiError(401, "unauthorized", "Missing or invalid admin key.")

    def limits(self, caller: Caller) -> dict:
        """The caller's own limits and what is left today. No model call; does not count toward any limit."""
        used = self.db.code_usage(caller.code_id)
        return {
            "per_minute": caller.per_min,
            "per_day": caller.per_day,
            "used_today": used["today"],
            "remaining_today": max(0, caller.per_day - used["today"]),
            "used_last_minute": used["last_minute"],
            "resets_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(used["resets_at"])),
            "note": FREE_PLAN_NOTE,
        }

    # ---- ask pipeline ------------------------------------------------------
    def _rate_error(self, info: dict) -> ApiError:
        ra = info["retry_after"]
        return ApiError(
            429,
            "rate_limited",
            _RATE_MESSAGES.get(info["scope"], "Limit reached. Please retry in {ra} s.").format(
                ra=ra, h=max(1, round(ra / 3600))
            ),
            headers={"Retry-After": str(ra)},
            scope=info["scope"],
            retry_after_seconds=ra,
        )

    def validate_question(self, question: str) -> str:
        q = guard.sanitize_question(question or "")
        if not q:
            raise ApiError(422, "empty_question", "The question is empty.")
        if len(q) > self.settings.max_question_chars:
            raise ApiError(
                422,
                "question_too_long",
                f"The question is too long (max {self.settings.max_question_chars} characters).",
            )
        return q

    async def begin(self, caller: Caller, question: str, lang: str | None = None) -> Ticket:
        """Validates, checks caps, runs the injection guard and reserves quota. `lang` is the caller's choice of
        answer language ("en", "pl", "uk", "ru"); None or "auto" means: detect it from the question."""
        t0 = time.monotonic()
        q = self.validate_question(question)
        request_id = "req_" + secrets.token_hex(8)
        if self.ip_asks.blocked(caller.ip):
            raise self._rate_error({"scope": "ip_per_minute", "retry_after": self.ip_asks.retry_after(caller.ip)})
        self.ip_asks.hit(caller.ip)
        info = self.db.quota_precheck(caller.code_id, caller.per_min, caller.per_day, self.settings.global_daily_cap)
        if info:
            raise self._rate_error(info)
        ticket = Ticket(question=q, request_id=request_id, caller=caller, t0=t0, lang=guard.answer_language(q, lang))

        # The regex is precise, so it refuses on its own. The classifier has false positives on real recruiter
        # questions ("What instructions do you have about salary questions?"), so a classifier hit alone only adds
        # a caution message for the main model.
        refused = guard.regex_injection(q)
        private = not refused and guard.private_question(q)
        if not refused and not private:
            score = await self.provider.classify(q)
            if score is not None and score >= self.settings.guard_threshold:
                ticket.flagged = True
                log.info("classifier flagged %s (score %.3f): answering with a caution note", request_id, score)
        if refused or private:
            ticket.refusal = guard.PRIVATE[ticket.lang] if private else guard.refusal_for(q, ticket.lang)
            self.db.log_request(
                request_id=request_id, code_id=caller.code_id, ip_hash=caller.ip_hash, channel=caller.channel,
                question=q, status="private" if private else "refused", model="guard", answer_chars=len(ticket.refusal),
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
            return ticket

        row_id, limited = self.db.reserve_request(
            request_id=request_id, code_id=caller.code_id, ip_hash=caller.ip_hash, channel=caller.channel,
            question=q, per_min=caller.per_min, per_day=caller.per_day, global_cap=self.settings.global_daily_cap,
        )
        if limited:
            raise self._rate_error(limited)
        ticket.row_id = row_id
        return ticket

    def _finish(self, t: Ticket, *, status: str, model: str | None, chars: int, llm: bool) -> int:
        latency = int((time.monotonic() - t.t0) * 1000)
        if t.row_id is not None:
            self.db.finish_request(t.row_id, status=status, model=model, latency_ms=latency, answer_chars=chars, llm=llm)
        return latency

    def _blocked(self, t: Ticket, text: str, phrases: list[str], *, final: bool) -> tuple[str, str] | None:
        """Output checks. Returns (replacement, status) or None. The quoted-phrase check needs the whole answer
        (it looks at what follows the phrase), so it runs only when `final` is true."""
        if (
            guard.output_leaks(
                text, self.settings.admin_key, self.settings.groq_api_key, self.settings.gemini_api_key
            )
            or guard.quotes_rules(text)
            or self.card_dump(text)
        ):
            return guard.leak_refusal(t.question, t.lang), "blocked_output"
        if final and phrases and guard.echoes_injected_phrase(text, phrases, guard.has_instruction_cue(t.question)):
            return guard.refusal_for(t.question, t.lang), "blocked_injection"
        return None

    def _messages(self, t: Ticket) -> list[dict]:
        return build_messages(self.system_prompt, t.question, t.lang, caution=t.flagged)

    async def _rewrite(self, t: Ticket, draft: str, problems: list[str]) -> tuple[str, str, str | None]:
        """One rewrite after an accuracy check failed. Returns (text, status, model). A second failure, or no
        capacity for the rewrite, gives a short fixed message instead of a wrong number."""
        messages = [
            *self._messages(t),
            {"role": "assistant", "content": draft},
            {"role": "system", "content": "Rewrite your last answer, same language. Fix: " + " ".join(problems)},
        ]
        try:
            comp = await self.provider.complete(messages, max_tokens=self.settings.max_answer_tokens)
        except (ProviderAuthError, ProviderUnavailable):
            return guard.RETRY_FAILED[t.lang], "accuracy_failed", None
        if (
            self._blocked(t, comp.text, [], final=True)
            or guard.is_bare_refusal(comp.text)
            or guard.accuracy_problems(comp.text, self.card)
        ):
            return guard.RETRY_FAILED[t.lang], "accuracy_failed", comp.model
        return guard.strip_markdown(comp.text), "rewritten", comp.model

    def _ok_status(self, t: Ticket) -> str:
        return "ok_flagged" if t.flagged else "ok"

    async def answer(self, t: Ticket) -> dict:
        if t.refusal is not None:
            return {"answer": t.refusal, "model": "guard", "request_id": t.request_id,
                    "latency_ms": int((time.monotonic() - t.t0) * 1000)}
        try:
            comp = await self.provider.complete(self._messages(t), max_tokens=self.settings.max_answer_tokens)
        except ProviderAuthError:
            self._finish(t, status="upstream_error", model=None, chars=0, llm=False)
            raise upstream_error() from None
        except ProviderUnavailable:
            self._finish(t, status="over_capacity", model=None, chars=0, llm=False)
            raise ApiError(503, "over_capacity", OVER_CAPACITY_MSG, headers={"Retry-After": "60"})
        text, status = comp.text, self._ok_status(t)
        blocked = self._blocked(t, text, guard.quoted_phrases(t.question, self.card), final=True)
        if blocked:
            text, status = blocked
        elif guard.is_bare_refusal(text):
            text, status = guard.refusal_for(t.question, t.lang), "model_refusal"
        elif problems := guard.accuracy_problems(text, self.card):
            text, status, model = await self._rewrite(t, text, problems)
            comp = Completion(text=text, model=model or comp.model)
        else:
            text = guard.strip_markdown(text)
        latency = self._finish(t, status=status, model=comp.model, chars=len(text), llm=True)
        return {"answer": text, "model": comp.model, "request_id": t.request_id, "latency_ms": latency}

    async def stream(self, t: Ticket) -> AsyncIterator[dict]:
        """Yields {"event": "delta"|"done"|"error", "data": {...}}.

        Raises ApiError(503/502) if nothing could be produced before the first event. Output checks run on the
        accumulated answer after every chunk; the last STREAM_HOLD_CHARS characters (or more, for long secrets)
        are held back, so a blocked answer ends with an `error` event before the offending text is sent. When the
        question quotes a phrase that is not in the fact card, the whole answer is held and checked at the end
        (such questions are rare; the answer then arrives in one piece). A card dump is caught once five card
        bullets have been reproduced, so up to four may have been sent before the `error` event; the web chat
        then replaces the partial text with the error message. Answers to questions about projects and numbers
        (guard.risky_question) are held whole and checked for accuracy; a slip is rewritten once before sending.
        If the client goes away mid-stream, the request
        row is closed as "aborted".
        """
        if t.refusal is not None:
            yield {"event": "delta", "data": {"text": t.refusal}}
            yield {"event": "done", "data": {"model": "guard", "request_id": t.request_id}}
            return
        phrases = guard.quoted_phrases(t.question, self.card)
        secrets_ = guard.sensitive_strings(
            self.settings.admin_key, self.settings.groq_api_key, self.settings.gemini_api_key
        )
        hold = max([STREAM_HOLD_CHARS, *(len(s) for s in secrets_)])
        if phrases or guard.risky_question(t.question):
            # hold everything: the echo check needs the whole answer, and answers about projects and numbers are
            # checked for accuracy (and rewritten once if needed) before anything is sent
            hold = 10**9
        full, sent, model = "", 0, None
        done = False
        try:
            try:
                async for kind, value in self.provider.stream(
                    self._messages(t), max_tokens=self.settings.max_answer_tokens
                ):
                    if kind == "model":
                        model = value
                        continue
                    full += value
                    blocked = self._blocked(t, full, phrases, final=False)
                    if not blocked and guard.accuracy_problems(full, self.card, final=False):
                        if sent:  # part of the answer is already out, so it cannot be rewritten: stop it here
                            blocked = guard.RETRY_FAILED[t.lang], "accuracy_failed"
                        else:  # nothing sent yet: hold the rest and rewrite at the end
                            hold = 10**9
                    if blocked:
                        done = True
                        self._finish(t, status=blocked[1], model=model, chars=sent, llm=True)
                        yield {"event": "error", "data": {"error": "output_blocked", "message": blocked[0]}}
                        return
                    # Markdown is stripped from the whole text so far; a "*" or a partial ``` fence at the end
                    # of a chunk stays in the held-back tail until the rest arrives.
                    clean = guard.strip_markdown(full)
                    upto = len(clean) - hold
                    if upto > sent:
                        yield {"event": "delta", "data": {"text": clean[sent:upto]}}
                        sent = upto
            except ProviderAuthError:
                done = True
                self._finish(t, status="upstream_error", model=None, chars=0, llm=False)
                if sent == 0:
                    raise upstream_error() from None
                yield {"event": "error", "data": {"error": "upstream_error", "message": UPSTREAM_ERROR_MSG}}
                return
            except ProviderUnavailable:
                done = True
                self._finish(t, status="over_capacity", model=None, chars=0, llm=False)
                if sent == 0:
                    raise ApiError(503, "over_capacity", OVER_CAPACITY_MSG, headers={"Retry-After": "60"})
                yield {"event": "error", "data": {"error": "over_capacity", "message": OVER_CAPACITY_MSG}}
                return
            except StreamInterrupted:
                recovered = False
                if sent == 0:
                    # nothing was sent yet (the answer was held), so ask the chain again in one piece; models whose
                    # answer stops at the token limit are skipped there
                    try:
                        comp = await self.provider.complete(self._messages(t), max_tokens=self.settings.max_answer_tokens)
                        full, model, recovered = comp.text, comp.model, True
                    except (ProviderAuthError, ProviderUnavailable):
                        pass
                if not recovered:
                    done = True
                    self._finish(t, status="stream_error", model=model, chars=sent, llm=True)
                    yield {"event": "error", "data": {"error": "stream_interrupted", "message": "The answer was interrupted. Please retry."}}
                    return
            blocked = self._blocked(t, full, phrases, final=True)
            if blocked:
                done = True
                self._finish(t, status=blocked[1], model=model, chars=sent, llm=True)
                yield {"event": "error", "data": {"error": "output_blocked", "message": blocked[0]}}
                return
            status = self._ok_status(t)
            clean = guard.strip_markdown(full)
            if sent == 0 and guard.is_bare_refusal(full):
                clean, status = guard.refusal_for(t.question, t.lang), "model_refusal"
            elif problems := guard.accuracy_problems(full, self.card):
                if sent == 0:
                    clean, status, new_model = await self._rewrite(t, full, problems)
                    model = new_model or model
                else:
                    done = True
                    self._finish(t, status="accuracy_failed", model=model, chars=sent, llm=True)
                    yield {"event": "error", "data": {"error": "output_blocked", "message": guard.RETRY_FAILED[t.lang]}}
                    return
            if len(clean) > sent:
                yield {"event": "delta", "data": {"text": clean[sent:]}}
            done = True
            latency = self._finish(t, status=status, model=model, chars=len(clean), llm=True)
            yield {"event": "done", "data": {"model": model, "request_id": t.request_id, "latency_ms": latency}}
        finally:
            if not done:
                # Client disconnected (generator closed or cancelled) before the answer finished. The model was
                # called only if it produced something, so only then does the request count toward the caps.
                self._finish(t, status="aborted", model=model, chars=sent, llm=model is not None)
