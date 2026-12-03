"""Pure-ASGI middleware: security headers, request body limit, and the Bearer gate in front of /mcp."""

from __future__ import annotations

import json

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .mcp_server import current_caller
from .service import ApiError, Assistant, client_ip

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
    "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)
SECURITY_HEADERS = [
    (b"content-security-policy", CSP.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
]


def header(scope: Scope, name: bytes) -> str | None:
    for k, v in scope["headers"]:
        if k == name:
            return v.decode("latin-1")
    return None


async def send_json(send: Send, status: int, payload: dict, headers: dict | None = None) -> None:
    body = json.dumps(payload).encode()
    raw = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    raw += [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    await send({"type": "http.response.start", "status": status, "headers": raw})
    await send({"type": "http.response.body", "body": body})


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                present = {k.lower() for k, _ in message["headers"]}
                extra = [(k, v) for k, v in SECURITY_HEADERS if k not in present]
                # Browsers must re-check the page and its scripts after every deploy (cheap: ETag -> 304).
                if b"cache-control" not in present:
                    extra.append((b"cache-control", b"no-cache"))
                message["headers"] = list(message["headers"]) + extra
            await send(message)

        await self.app(scope, receive, send_wrapper)


class BodyLimitMiddleware:
    """Rejects bodies over the limit with a JSON 413 before the app (REST or MCP) sees them.

    Bodies are tiny (a few KB), so they are buffered here and replayed; this also covers chunked uploads
    that carry no Content-Length.
    """

    def __init__(self, app: ASGIApp, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        too_large = {"error": "payload_too_large", "message": "Request body too large."}
        declared = header(scope, b"content-length")
        if declared and declared.isdigit() and int(declared) > self.max_bytes:
            await send_json(send, 413, too_large)
            return
        chunks: list[bytes] = []
        seen = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                return  # client went away
            chunk = message.get("body", b"")
            seen += len(chunk)
            if seen > self.max_bytes:
                await send_json(send, 413, too_large)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
            return await receive()  # later calls wait for the real disconnect

        await self.app(scope, replay, send)


class McpGateMiddleware:
    """Authenticates /mcp requests with the same access codes as the REST API, then hands them to the MCP app."""

    def __init__(self, app: ASGIApp, *, mcp_app: ASGIApp, assistant: Assistant):
        self.app = app
        self.mcp_app = mcp_app
        self.assistant = assistant

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"].rstrip("/") != "/mcp":
            await self.app(scope, receive, send)
            return
        if scope["method"] != "POST":
            # Stateless server: no sessions to resume or delete, and no server-initiated messages, so a GET
            # would only hold an idle SSE stream open. Checked before auth: it reveals nothing.
            await send_json(
                send, 405,
                {"error": "method_not_allowed", "message": "The MCP endpoint accepts POST only (stateless, JSON responses)."},
                {"Allow": "POST"},
            )
            return
        auth = header(scope, b"authorization") or ""
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else None
        peer = scope["client"][0] if scope.get("client") else None
        ip = client_ip(peer, header(scope, b"x-forwarded-for"), self.assistant.settings.trusted_proxies)
        try:
            caller = self.assistant.authenticate(token, ip, "mcp")
        except ApiError as exc:
            await send_json(send, exc.status, exc.payload, exc.headers)
            return
        scope = dict(scope, path="/mcp")
        reset = current_caller.set(caller)
        try:
            await self.mcp_app(scope, receive, send)
        finally:
            current_caller.reset(reset)
