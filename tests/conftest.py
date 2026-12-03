from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from candidate_agent.config import Settings
from candidate_agent.factory import create_app
from candidate_agent.providers import (
    Completion,
    ProviderAuthError,
    ProviderUnavailable,
    StreamInterrupted,
)

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CARD = ROOT / "data" / "profile.example.md"
ADMIN_KEY = "adm_test_0123456789abcdef"
GROQ_KEY = "gsk_test_FAKEFAKEFAKEFAKE9999"


class FakeProvider:
    """No network. Records every call so tests can assert on the exact messages."""

    def __init__(self) -> None:
        self.answer = "Dmytro is a Forward Deployed Engineer (AI) based in Wroclaw."
        self.chunks: list[str] | None = None
        self.fail = False
        self.auth_fail = False
        self.interrupt_after: int | None = None
        self.guard_score: float | None = None
        self.complete_calls: list[list[dict]] = []
        self.stream_calls: list[list[dict]] = []
        self.classify_calls: list[str] = []

    async def complete(self, messages, *, max_tokens):
        self.complete_calls.append(messages)
        if self.auth_fail:
            raise ProviderAuthError("HTTP 401")
        if self.fail:
            raise ProviderUnavailable("all models failed")
        return Completion(self.answer, "fake-model")

    async def stream(self, messages, *, max_tokens):
        self.stream_calls.append(messages)
        if self.auth_fail:
            raise ProviderAuthError("HTTP 401")
        if self.fail:
            raise ProviderUnavailable("all models failed")
        yield ("model", "fake-model")
        chunks = self.chunks or [self.answer[i : i + 7] for i in range(0, len(self.answer), 7)]
        for i, c in enumerate(chunks):
            if self.interrupt_after is not None and i >= self.interrupt_after:
                raise StreamInterrupted("ReadTimeout")
            yield ("delta", c)

    async def classify(self, text):
        self.classify_calls.append(text)
        return self.guard_score

    def ratelimits(self):
        return {"fake-model": {"remaining-requests": "99", "seen_at": 1}}

    async def aclose(self):
        pass


def make_settings(tmp_path, **kw) -> Settings:
    base = dict(
        admin_key=ADMIN_KEY,
        groq_api_key=GROQ_KEY,
        db_path=str(tmp_path / "test.db"),
        profile_path=str(EXAMPLE_CARD),
        public_base_url="https://agent.example.org",
        guard_enabled=True,
    )
    base.update(kw)
    return Settings(**base)


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def make_client(tmp_path, provider):
    clients: list[TestClient] = []

    def _make(**overrides) -> TestClient:
        s = make_settings(tmp_path, **overrides)
        app = create_app(s, provider, card=EXAMPLE_CARD.read_text(encoding="utf-8"))
        c = TestClient(app, base_url="https://agent.example.org")
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client) -> TestClient:
    return make_client()


@pytest.fixture
def code(client) -> str:
    return new_code(client)


def new_code(client: TestClient, **body) -> str:
    body.setdefault("label", "test")
    r = client.post("/admin/codes", json=body, headers={"X-Admin-Key": ADMIN_KEY})
    assert r.status_code == 200, r.text
    return r.json()["code"]


def auth(code: str) -> dict:
    return {"Authorization": f"Bearer {code}"}
