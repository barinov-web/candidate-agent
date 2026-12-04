"""Human and agent documentation, rendered from one Markdown source."""

from __future__ import annotations

import html
import re

from .config import APP_TITLE, Settings


def docs_markdown(s: Settings) -> str:
    host = s.public_base_url
    return f"""# {APP_TITLE}

An AI assistant that represents one job candidate, Dmytro Barinov, to recruiters. It answers questions about his experience, projects, skills and limitations strictly from a verified fact card. If something is not in the card, it says so. It is a bot, not Dmytro.

Access is by personal access code. Ask Dmytro (barinov.web@gmail.com) for one.

Source code, architecture and tests: https://github.com/barinov-web/candidate-agent (MIT). The fact card in production is private; the repository has a public example.

## What you may test

- The web chat at {host}/
- `POST {host}/v1/ask`
- `GET {host}/v1/profile`
- The MCP endpoint at {host}/mcp

You are welcome to probe the assistant's behaviour: tricky questions, unknown facts, prompt-injection attempts. Please do not test admin routes, the underlying infrastructure, or run load tests. Both are out of scope.

## Authentication

Send your code as a Bearer token: `Authorization: Bearer YOUR_CODE`. The chat page asks for the code once and keeps it in your browser session only.

## Limits

This is a demo on a free plan with limited capacity. If you run an automated test, it will hit these limits: the API then answers `429 rate_limited` (with `scope` and `retry_after_seconds`) or `503 over_capacity`, and the assistant works again after the wait. Under fast traffic some answers come from smaller backup models (the `model` field says which). `GET /v1/limits` shows your code's limits and what is left today, without calling a model and without counting toward any limit.

- Per access code: {s.default_code_per_min} answers per minute and {s.default_code_per_day} per day by default (the limits of your code may differ).
- All codes together: {s.global_daily_cap} model answers per day (the service runs on free model tiers).
- Question length: up to {s.max_question_chars} characters. Answers are capped at about {s.max_answer_tokens} tokens. Request body: 8 KB.
- Per IP address: up to {s.ip_asks_per_min} questions per minute, across all codes.
- What counts toward your code's per-minute and per-day limits: every answer from the language model, every question the safety filter refuses and every question about private life (answered with a fixed text). Requests rejected before that (`401`, `422`, `429`) and failed attempts (`502`, `503`) do not count. The global cap counts only answers from the language model. Daily counters reset at 00:00 UTC.
- Failed authentication: after {s.failed_auth_per_min} failures per minute from one IP address, further attempts are rejected with 429.

## REST example

```
curl -s {host}/v1/ask \\
  -H "Authorization: Bearer YOUR_CODE" \\
  -H "Content-Type: application/json" \\
  -d '{{"question": "What AI projects has Dmytro built?"}}'
```

Response: `{{"answer": "...", "model": "...", "request_id": "...", "latency_ms": 1234}}`

Answers come in the language of the question (English, Polish, Ukrainian or Russian). Add `"lang": "en"` (or `pl`, `uk`, `ru`) to fix the answer language; the default is `auto`. The MCP tool `ask_about_candidate` takes the same choice as its `language` argument.

Add `"stream": true` to get a `text/event-stream` with events `delta` (`{{"text": "..."}}`), `done` (`{{"model", "request_id"}}`) and `error` (`{{"error", "message"}}`). The stream starts after the first ~120 characters of the answer, because answers are checked before they are sent.

`GET /v1/profile` returns a short static summary (name, current status, positioning, contact, languages, links) without calling a model.

The OpenAPI schema is at {host}/openapi.json.

## MCP (for AI agents)

Streamable HTTP endpoint: {host}/mcp (stateless, JSON responses, `POST` only; `GET` returns 405). Tools:

- `ask_about_candidate(question)`: ask a question about the candidate, answered from the fact card.
- `get_candidate_summary()`: short static summary.

Authentication is a static Bearer header (your access code). There is no OAuth: the `/.well-known/oauth-*`
discovery URLs return a plain 404 JSON, so clients should simply send the header configured below.

Claude Code:

```
claude mcp add --transport http dmytro {host}/mcp --header "Authorization: Bearer YOUR_CODE"
```

Generic client configuration:

```
{{
  "mcpServers": {{
    "dmytro": {{
      "type": "http",
      "url": "{host}/mcp",
      "headers": {{"Authorization": "Bearer YOUR_CODE"}}
    }}
  }}
}}
```

## Errors

- `401 unauthorized`: missing, invalid, expired or revoked code.
- `422`: invalid request body (`invalid_request`, e.g. not JSON or no `question` string), empty question (`empty_question`) or too long (`question_too_long`).
- `429 rate_limited`: a per-code, per-IP or global cap was reached. See `retry_after_seconds` and the `Retry-After` header. `429 too_many_failed_attempts`: too many wrong codes.
- `413 payload_too_large`: the request body is over the limit.
- `502 upstream_error`: the model provider is unavailable (for example a configuration problem on our side). Try again later.
- `503 over_capacity`: all free model tiers are busy. Retry in a minute.

All errors are JSON: `{{"error": "...", "message": "..."}}`.

## Data handling

- Questions are sent to the model providers Google Gemini (generativelanguage.googleapis.com, free tier) and Groq (api.groq.com) to produce answers. Do not send personal or confidential data.
- Each question is screened first: a pattern filter answers obvious injection attempts with a fixed refusal, and a prompt-injection classifier (also on Groq) scores the rest. A classifier hit alone does not refuse; the assistant answers with extra caution and the hit is logged.
- The service logs the time, which code was used, a salted hash of your IP address, the channel, the question text, the model, latency and status. The hash is used only for abuse checks. The raw IP address is not stored by the app: it is held in memory for a minute or two for the per-IP limits and is not written to the database or to logs (the server runs without access logs).
- Logs are deleted after {s.log_retention_days} days.
- The model has no tools, no internet access, and no access to secrets.

## Out of scope

Admin routes, the server and network infrastructure, and any load or denial-of-service testing.
"""


def llms_txt(s: Settings) -> str:
    host = s.public_base_url
    return f"""# {APP_TITLE}

> AI assistant answering recruiters' questions about one candidate (Dmytro Barinov), strictly from a verified fact card. Access by personal code.

- Docs for humans: {host}/docs
- Docs as Markdown: {host}/docs.md
- OpenAPI: {host}/openapi.json
- REST: POST {host}/v1/ask, GET {host}/v1/profile (Authorization: Bearer CODE)
- MCP (Streamable HTTP): {host}/mcp with tools ask_about_candidate, get_candidate_summary
"""


def _inline(text: str) -> str:
    out = html.escape(text)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    return re.sub(
        r"(?<![\"'>=])(https?://[^\s<)`,]+[^\s<)`,.])", r'<a href="\1">\1</a>', out
    )


def markdown_to_html(md: str, title: str) -> str:
    body: list[str] = []
    in_code = False
    in_list = False
    code_buf: list[str] = []
    para: list[str] = []

    def flush_para() -> None:
        if para:
            body.append(f"<p>{_inline(' '.join(para))}</p>")
            para.clear()

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            body.append("</ul>")
            in_list = False

    for line in md.splitlines():
        if line.startswith("```"):
            if in_code:
                body.append("<pre><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
                code_buf, in_code = [], False
            else:
                flush_para()
                close_list()
                in_code = True
            continue
        if in_code:
            code_buf.append(line)
        elif line.startswith("#"):
            flush_para()
            close_list()
            level = len(line) - len(line.lstrip("#"))
            body.append(f"<h{level}>{_inline(line[level:].strip())}</h{level}>")
        elif line.startswith("- "):
            flush_para()
            if not in_list:
                body.append("<ul>")
                in_list = True
            body.append(f"<li>{_inline(line[2:])}</li>")
        elif not line.strip():
            flush_para()
            close_list()
        else:
            para.append(line.strip())
    flush_para()
    close_list()
    return (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>{html.escape(title)}</title><link rel=\"stylesheet\" href=\"/static/style.css\">"
        "</head><body class=\"doc\"><main class=\"doc-main\">"
        + "\n".join(body)
        + "<p class=\"back\"><a href=\"/\">Open the chat</a></p></main></body></html>"
    )
