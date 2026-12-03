"""Application factory: wires settings, database, provider, routes, MCP and middleware."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import html
import json
import logging
from pathlib import Path
from typing import AsyncIterator, Literal

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .codes import issue_code, rotate_with_claim_link
from .config import APP_TITLE, Settings, load_dotenv
from .db import Database
from .docs import docs_markdown, llms_txt, markdown_to_html
from .mcp_server import build_mcp, build_mcp_app
from .middleware import (
    BodyLimitMiddleware,
    McpGateMiddleware,
    SecurityHeadersMiddleware,
)
from .profile import load_card
from .providers import GroqProvider, Provider
from .service import ApiError, Assistant, Caller, client_ip

log = logging.getLogger("candidate_agent")
STATIC_DIR = Path(__file__).parent / "static"
bearer = HTTPBearer(auto_error=False, description="Personal access code (rk_...)")


class AskRequest(BaseModel):
    question: str
    stream: bool = False
    lang: Literal["auto", "en", "pl", "uk", "ru"] = Field(
        "auto",
        description="Answer language. `auto` (default) answers in the language of the question; "
        "`en`, `pl`, `uk` or `ru` fixes it.",
    )


class AskResponse(BaseModel):
    answer: str
    model: str
    request_id: str
    latency_ms: int


class Error(BaseModel):
    """Every error response has this shape."""

    error: str
    message: str


def _err(description: str) -> dict:
    return {"model": Error, "description": description}


ERRORS_ASK = {
    401: _err("Missing, invalid, expired or revoked access code (`unauthorized`)."),
    413: _err("Request body too large (`payload_too_large`)."),
    422: _err("Invalid body (`invalid_request`), empty question (`empty_question`) or too long (`question_too_long`)."),
    429: _err("A per-code, per-IP or global limit was hit (`rate_limited`, with `scope` and `retry_after_seconds`), "
              "or too many failed codes (`too_many_failed_attempts`). See the `Retry-After` header."),
    502: _err("The model provider rejected the service's credentials (`upstream_error`)."),
    503: _err("All free model tiers are busy (`over_capacity`). Retry in a minute."),
}
ERRORS_PROFILE = {k: ERRORS_ASK[k] for k in (401, 413, 429)}


class CreateCode(BaseModel):
    label: str
    days_valid: int = 60
    per_day: int | None = None
    per_min: int | None = None
    with_claim_link: bool = False


class ClosingStreamingResponse(StreamingResponse):
    """Starlette leaves the body generator suspended when the client disconnects mid-stream (it is only
    finalised by the garbage collector, if ever). Close it right away so the request row is finished."""

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.body_iterator.aclose()


def _sse(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def create_app(settings: Settings | None = None, provider: Provider | None = None, card: str | None = None) -> FastAPI:
    if settings is None:
        load_dotenv()
        settings = Settings.from_env()
    db = Database(settings.db_path)
    card = card if card is not None else load_card(settings.profile_path)
    provider = provider or GroqProvider(settings)
    assistant = Assistant(settings, db, provider, card)
    mcp = build_mcp(assistant)
    mcp_app = build_mcp_app(mcp)

    async def purge_loop() -> None:
        while True:
            await asyncio.sleep(86400)
            with contextlib.suppress(Exception):
                db.purge(settings.log_retention_days)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        db.purge(settings.log_retention_days)
        task = asyncio.create_task(purge_loop())
        try:
            async with mcp.session_manager.run():  # required: the MCP transport needs its task group
                yield
        finally:
            task.cancel()
            await provider.aclose()
            db.close()

    app = FastAPI(
        title=APP_TITLE,
        version=__version__,
        description=(
            "AI recruiting assistant for one candidate. Answers only from a verified fact card. "
            "Access by personal code (Authorization: Bearer). Human docs: /docs."
        ),
        docs_url=None,
        redoc_url=None,
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    app.state.assistant = assistant
    app.state.settings = settings

    # ---- helpers -----------------------------------------------------------
    def ip_of(request: Request) -> str:
        peer = request.client.host if request.client else None
        return client_ip(peer, request.headers.get("x-forwarded-for"), settings.trusted_proxies)

    def caller_dep(request: Request, creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Caller:
        channel = "web" if request.headers.get("x-channel") == "web" else "rest"
        return assistant.authenticate(creds.credentials if creds else None, ip_of(request), channel)

    def admin_dep(request: Request) -> None:
        assistant.check_admin(request.headers.get("x-admin-key"), ip_of(request))

    # ---- errors ------------------------------------------------------------
    @app.exception_handler(ApiError)
    async def api_error_handler(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(exc.payload, status_code=exc.status, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {"error": "invalid_request", "message": "Invalid request body. Expected {\"question\": string}."},
            status_code=422,
        )

    http_errors = {
        401: ("unauthorized", "Missing or invalid credentials. See /docs."),
        404: ("not_found", "No such resource."),
        405: ("method_not_allowed", "Method not allowed for this resource."),
        413: ("payload_too_large", "Request body too large."),
    }

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        error, message = http_errors.get(exc.status_code, ("http_error", "The request could not be processed."))
        return JSONResponse(
            {"error": error, "message": message}, status_code=exc.status_code, headers=getattr(exc, "headers", None)
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error", exc_info=exc)
        return JSONResponse({"error": "internal_error", "message": "Internal error."}, status_code=500)

    # ---- public ------------------------------------------------------------
    asset_version = hashlib.sha256(
        b"".join((STATIC_DIR / n).read_bytes() for n in ("app.js", "style.css"))
    ).hexdigest()[:10]

    @app.get("/", include_in_schema=False)
    async def index() -> Response:
        page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        # A content hash in the asset URLs makes every deploy load fresh JS/CSS, even from old caches.
        for name in ("app.js", "style.css"):
            page = page.replace(f'/static/{name}"', f'/static/{name}?v={asset_version}"')
        return HTMLResponse(page.replace("{{TITLE}}", html.escape(APP_TITLE)))

    # HEAD is served by separate handlers kept out of the schema, so OpenAPI has no duplicate operation ids.
    @app.head("/", include_in_schema=False)
    async def index_head() -> Response:
        return await index()

    @app.get("/healthz", summary="Liveness probe")
    async def healthz() -> dict:
        return {"ok": True}

    @app.head("/healthz", include_in_schema=False)
    async def healthz_head() -> dict:
        return {"ok": True}

    @app.post("/v1/ask", response_model=AskResponse, summary="Ask a question about the candidate",
              responses={200: {"content": {"text/event-stream": {}}, "description": "JSON, or SSE when stream=true"},
                         **ERRORS_ASK})
    async def ask(body: AskRequest, caller: Caller = Depends(caller_dep)) -> Response:
        ticket = await assistant.begin(caller, body.question, body.lang)
        if not body.stream:
            return JSONResponse(await assistant.answer(ticket))
        gen = assistant.stream(ticket)
        first = await gen.__anext__()  # may raise ApiError(502/503) before any byte is sent

        async def events() -> AsyncIterator[bytes]:
            try:
                yield _sse(first["event"], first["data"])
                async for ev in gen:
                    yield _sse(ev["event"], ev["data"])
            finally:
                await gen.aclose()  # client went away: lets the assistant close the request row

        return ClosingStreamingResponse(
            events(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/v1/profile", summary="Static candidate summary (no model call)", responses=ERRORS_PROFILE)
    async def profile(caller: Caller = Depends(caller_dep)) -> dict:
        return assistant.summary

    @app.get("/v1/limits", summary="Your code's limits and what is left today (no model call)", responses=ERRORS_PROFILE)
    async def limits(caller: Caller = Depends(caller_dep)) -> dict:
        return assistant.limits(caller)

    @app.get("/docs", include_in_schema=False)
    async def docs_html() -> HTMLResponse:
        return HTMLResponse(markdown_to_html(docs_markdown(settings), APP_TITLE))

    @app.get("/docs.md", include_in_schema=False)
    async def docs_md() -> PlainTextResponse:
        return PlainTextResponse(docs_markdown(settings), media_type="text/markdown; charset=utf-8")

    @app.get("/llms.txt", include_in_schema=False)
    async def llms() -> PlainTextResponse:
        return PlainTextResponse(llms_txt(settings))

    # ---- claim links (not in schema) --------------------------------------
    def claim_page(heading: str, body_html: str, status: int = 200) -> HTMLResponse:
        page = (
            "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            "<meta name=\"robots\" content=\"noindex\">"
            f"<title>{html.escape(APP_TITLE)}</title><link rel=\"stylesheet\" href=\"/static/style.css\"></head>"
            f"<body class=\"doc\"><main class=\"doc-main\"><h1>{html.escape(heading)}</h1>{body_html}</main></body></html>"
        )
        # same-origin (not no-referrer): with no-referrer browsers send "Origin: null" on the form POST.
        return HTMLResponse(page, status_code=status, headers={"Cache-Control": "no-store", "Referrer-Policy": "same-origin"})

    def same_origin(request: Request) -> bool:
        """Browsers send Sec-Fetch-Site; it is the primary proof. Origin is the fallback for older ones."""
        site = request.headers.get("sec-fetch-site")
        if site:
            return site == "same-origin"
        origin = request.headers.get("origin")
        if origin is None:
            return True  # not a browser form post (curl, scripts): no ambient credentials to abuse
        return origin != "null" and origin.split("://", 1)[-1] == request.headers.get("host", "")

    gone = (
        "This link is no longer valid: it was already used, has expired, or does not exist. "
        "Please ask Dmytro (barinov.web@gmail.com) for a new one."
    )

    @app.get("/claim/{token}", include_in_schema=False)
    async def claim_get(token: str) -> HTMLResponse:
        # Read-only: mail scanners prefetch GET requests, so nothing is revealed or consumed here.
        if db.claim_status(token) != "open":
            return claim_page("Access code", f"<p>{html.escape(gone)}</p>", 410)
        return claim_page(
            "Your access code",
            "<p>This one-time page shows your personal access code for the recruiting assistant. "
            "The code is displayed once and then removed from the server, so copy it right away.</p>"
            f"<form method=\"post\" action=\"/claim/{html.escape(token, quote=True)}\">"
            "<button type=\"submit\" class=\"btn\">Show my access code</button></form>",
        )

    @app.post("/claim/{token}", include_in_schema=False)
    async def claim_post(token: str, request: Request) -> HTMLResponse:
        if not same_origin(request):
            return claim_page("Access code", "<p>Cross-site request rejected.</p>", 403)
        plain = db.consume_claim(token)
        if plain is None:
            return claim_page("Access code", f"<p>{html.escape(gone)}</p>", 410)
        base = html.escape(settings.public_base_url)
        return claim_page(
            "Your access code",
            f"<p><code class=\"code\">{html.escape(plain)}</code></p>"
            "<p>Save it now: it will not be shown again. Open the chat and paste it when asked, "
            f"or send it as <code>Authorization: Bearer CODE</code>.</p><p><a href=\"{base}/\">Open the chat</a> · "
            f"<a href=\"{base}/docs\">Docs, REST and MCP setup</a></p>",
        )

    # ---- admin (not in schema) --------------------------------------------
    @app.post("/admin/codes", include_in_schema=False, dependencies=[Depends(admin_dep)])
    async def admin_create(body: CreateCode) -> dict:
        return issue_code(
            db, settings, label=body.label, days_valid=body.days_valid, per_day=body.per_day,
            per_min=body.per_min, with_claim_link=body.with_claim_link,
        )

    @app.get("/admin/codes", include_in_schema=False, dependencies=[Depends(admin_dep)])
    async def admin_list() -> dict:
        return {"codes": db.list_codes()}

    @app.post("/admin/codes/{code_id}/revoke", include_in_schema=False, dependencies=[Depends(admin_dep)])
    async def admin_revoke(code_id: str) -> JSONResponse:
        ok = db.revoke_code(code_id)
        return JSONResponse({"revoked": ok}, status_code=200 if ok else 404)

    @app.post("/admin/codes/{code_id}/claim-link", include_in_schema=False, dependencies=[Depends(admin_dep)])
    async def admin_claim_link(code_id: str) -> JSONResponse:
        res = rotate_with_claim_link(db, settings, code_id)
        return JSONResponse(res or {"error": "not_found", "message": "No such code."}, status_code=200 if res else 404)

    @app.get("/admin/usage", include_in_schema=False, dependencies=[Depends(admin_dep)])
    async def admin_usage() -> dict:
        usage = db.usage_today()
        usage["global_daily_cap"] = settings.global_daily_cap
        usage["global_remaining"] = max(0, settings.global_daily_cap - usage["llm_answers"])
        usage["model_ratelimit_remaining"] = provider.ratelimits()
        return usage

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # Order matters: the last one added is the outermost.
    app.add_middleware(McpGateMiddleware, mcp_app=mcp_app, assistant=assistant)
    app.add_middleware(BodyLimitMiddleware, max_bytes=settings.max_body_bytes)
    app.add_middleware(SecurityHeadersMiddleware)
    return app
