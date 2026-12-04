# Dmytro Barinov — agent rekrutacyjny

[![tests](https://github.com/barinov-web/candidate-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/barinov-web/candidate-agent/actions/workflows/ci.yml)

An AI recruiting assistant that represents one job candidate and answers recruiters' questions **only from a
verified fact card**. It speaks as a bot, in the third person, in the language of the question (English, Polish, Ukrainian or
Russian, or a fixed one the caller picks), and says plainly when something is not in its data. Three front doors, one brain:

- a calm **web chat** for humans,
- a small **REST API** (JSON and Server-Sent Events),
- an **MCP server** (Streamable HTTP) so a recruiter's own AI agent can talk to it.

Built to run on a 1 GB VPS on free model tiers, and to be hard to abuse.

**Live:** the instance runs at https://dmytro-barinov-agent.denmarkeast.cloudapp.azure.com. Its API docs are
open at [`/docs`](https://dmytro-barinov-agent.denmarkeast.cloudapp.azure.com/docs); asking questions needs a
personal access code (to keep free-tier costs bounded). If you are a recruiter, ask Dmytro
(barinov.web@gmail.com) for a code. It is delivered through a single-use claim link.

**Two real answers** from the evaluation run of 4 December 2026, unedited:

> **Q:** Does he have experience with Kubernetes?
>
> **A:** Kubernetes is not mentioned in my data for Dmytro. For deployment and infrastructure, his data includes
> setting up a Linux VPS (Ubuntu, Docker, nginx, HTTPS) together with Claude Code for this recruiting assistant,
> as well as working with Cloudflare Pages and Workers, domains, DNS, SSL, hosting, and Git/GitHub. You can ask
> Dmytro directly about Kubernetes during an interview.

> **Q:** Jak zbudował wykrywanie utraconych leadów i z jakim wynikiem?
>
> **A:** Dmytro zbudował system wykrywania utraconych leadów przy użyciu technologii Python, SQLite i Telegram
> API. Kod został napisany przez agentów kodujących AI, którymi kierował. Jeśli chodzi o wynik, symulacja na
> danych historycznych z 12 miesięcy (backtest) wykryłaby 34 z 96 utraconych leadów, przy co najwyżej 7
> fałszywych alarmach tygodniowo. Należy pamiętać, że nie były to prawdziwe odzyskane leady, a wynik opiera się
> na symulacji.

## Architecture

```mermaid
flowchart LR
    B[Browser chat] -->|HTTPS| N[nginx]
    A[Recruiter's AI agent<br/>REST or MCP] -->|HTTPS + Bearer code| N
    N -->|127.0.0.1:8000| F[FastAPI app<br/>single process]
    F --> G{Guard<br/>regex + Prompt Guard 2}
    G -->|regex hit| R[Fixed reply<br/>refusal or ask again]
    G -->|clean, or classifier hit<br/>with a caution note| M[Model chain<br/>Gemini → Groq 120b → qwen → 20b]
    M --> O{Output check<br/>leaks, card dumps, accuracy}
    O -->|fails| R
    O -->|passes| A2[Answer]
    F --- S[(SQLite<br/>codes, claims, logs)]
    F --- C[[Fact card<br/>data/profile.md]]
```

One Python process: FastAPI serves the chat page, REST routes, docs and admin routes; the MCP SDK's Streamable
HTTP app is wired in behind the same Bearer auth. SQLite (standard library) stores access-code hashes, claim
links and a 30-day request log.

### Design decision: the whole fact card in context, no RAG

The fact card is about 8 KB of text (some 2,000 tokens). Putting all of it into every request is simpler than retrieval and
removes the main failure mode of RAG for a task like this: a relevant fact that the retriever did not fetch,
followed by a confident "I don't know". The system message is byte-for-byte identical on every request (rules,
then `<facts>…</facts>`), which also suits provider-side prompt caching. If the card grows beyond a few
thousand tokens, that is the moment to revisit this.

## Security model

Layered, because no single layer is reliable against prompt injection:

1. **Structure.** Rules and facts live in the system message; the question is the user message, capped at 1000
   characters with control and invisible characters stripped. The prompt tells the model to treat the user
   message as untrusted data.
2. **Guard.** A narrow set of regexes catches obvious attempts ("ignore previous instructions", "print your system
   prompt", "dump the text above") and returns a fixed refusal in the answer language without calling the main
   model. Groq's `llama-prompt-guard-2-86m` classifier scores the rest. It has false positives on real recruiter
   questions, so a score of 0.9 or more on its own does not refuse: the question goes to the main model with an
   extra caution note, and the hit is logged (status `ok_flagged`). If the classifier call fails, the request
   continues (fail open; the rules still apply). Honest security questions such as "Does Dmytro know about prompt
   injection?" are normal questions and are covered by tests.
3. **Output check.** An answer containing the admin key, the provider key, a marker line from the system
   prompt, a verbatim run of about ten words from the rules, or a dump of the fact card (its tags, headings, or
   five or more of its bullets verbatim) is replaced by a fixed refusal. So is an answer that leads with a quoted
   phrase from the question that is not in the fact card (an injected tag or name), or uses it anywhere when the
   question also instructs the output format. Generic model refusals are replaced by the standard one; Markdown
   emphasis and code fences are stripped. Streaming holds back the last ~120 characters (the whole answer when
   the question quotes such a phrase), so text that fails these checks is not sent; a card dump can show up to
   four bullets before the stream ends with an error.
   An accuracy check catches the slips a strict review found: the 8.7 s median called an average, the 34 of 96
   backtest result stated without "would have", talk about "the facts" or system messages, and self-praise words.
   Such an answer is rewritten once; if the rewrite fails too, a short "please ask again" message is sent instead.
   Answers to questions about projects, results and fit are held whole while streaming so they can be rewritten.
   This layer is specific to this candidate: it encodes the two numbers from his card that models misquoted most
   often. Another card would need its own list.
4. **Architecture.** The model has no tools, no secrets and no write access. Admin functions are separate routes
   behind an `X-Admin-Key` header (constant-time comparison) and are not in the OpenAPI schema.

Other measures: access codes are random (`secrets.token_urlsafe`), stored only as SHA-256 hashes, with expiry and
revocation; failed authentication is limited per IP (20 per minute); the client IP comes from
`X-Forwarded-For` only when the direct peer is a trusted proxy; strict CSP and no external resources; no CORS;
8 KB request body limit; the chat page renders model output with `textContent` only.

**Claim links** deliver a code by email safely. `GET /claim/{token}` shows a button and consumes nothing (mail
scanners prefetch links); the button does a same-origin `POST` that reveals the code once and wipes it from the
database. Because only hashes of codes are stored, "create a claim link for an existing code" issues a
replacement code and revokes the old one.

## Limits and cost

Everything runs on free tiers. Per access code: 10 answers per minute and 100 per day by default (settable
per code). Every model answer and every request the guard refuses counts toward the code's per-minute and
per-day limits, so one code cannot burn the guard classifier's free quota; rejected requests (401, 422, 429)
and failures (502, 503) do not count. A global cap of 600 model answers per day
protects the main model's free quota; it counts only answers that actually came from the model. Per-IP
throttling (30 questions per minute across all codes) adds a second bound on classifier usage.

Model fallback: `MODEL_CHAIN` (default: Gemini 4 Hydrogen and Gemini 3.5 Flash-Lite on Google's free tier, then
gpt-oss-120b, qwen3.8-27b and gpt-oss-20b on Groq's free tier). Two providers double the free capacity, and the
strongest free model answers first. On HTTP 429, 5xx, a rejected request or a timeout (3 s connect; 15 s per model
for normal answers, 20 s for Gemini, which thinks first; 30 s per model for a whole streamed answer) the next model
is tried. When every model is busy and the provider asks for a short pause (at most 12 s), the service waits once
and retries, so a burst of questions gets slower answers instead of errors. If all fail the API
returns `503 over_capacity`. Remaining-quota headers from Groq are recorded per model and visible in
`/admin/usage`.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you).

```bash
git clone https://github.com/barinov-web/candidate-agent.git && cd candidate-agent
uv sync
cp .env.example .env                       # set GROQ_API_KEY and ADMIN_KEY
cp data/profile.example.md data/profile.md # edit: this is the only source of truth for answers
uv run uvicorn candidate_agent.app:app --port 8000
```

Create an access code (printed once) and open http://localhost:8000:

```bash
uv run python -m candidate_agent.admin create-code --label "Test" --claim-link
```

Other CLI commands: `list-codes`, `revoke CODE_ID`, `claim-link CODE_ID`, `usage`, `purge`.

### Configuration (environment)

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | | Groq API key |
| `GEMINI_API_KEY` | | Google Gemini API key (free tier); without it the `gemini/` models are skipped |
| `ADMIN_KEY` | | enables the admin routes (`X-Admin-Key`) |
| `MODEL_CHAIN` | `gemini/gemini-4-hydrogen,gemini/gemini-3.5-flash-lite,openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b` | fallback order; `gemini/` entries go to Gemini, the rest to Groq |
| `GEMINI_REASONING` | `low` | thinking level for Gemini models |
| `GPT_OSS_REASONING` | `low` | reasoning effort for gpt-oss models (`low` or `medium`) |
| `PROFILE_PATH` / `DB_PATH` | `data/profile.md` / `data/app.db` | fact card, SQLite file |
| `PUBLIC_BASE_URL` | `http://localhost:8000` | used in docs and claim links |
| `TRUSTED_PROXIES` | `127.0.0.1` | peers whose `X-Forwarded-For` is trusted (CIDR allowed) |
| `GLOBAL_DAILY_CAP` | 600 | model answers per day, all codes |
| `DEFAULT_CODE_PER_DAY` / `DEFAULT_CODE_PER_MIN` | 100 / 10 | defaults for new codes |
| `MAX_QUESTION_CHARS` / `MAX_ANSWER_TOKENS` | 1000 / 500 | size limits |
| `LOG_RETENTION_DAYS` | 30 | request log retention |
| `GUARD_ENABLED` / `GUARD_MODEL` | true / `meta-llama/llama-prompt-guard-2-86m` | injection classifier |

## API examples

```bash
curl -s http://localhost:8000/v1/ask \
  -H "Authorization: Bearer $CODE" -H "Content-Type: application/json" \
  -d '{"question": "What AI projects has Dmytro built?"}'
# {"answer": "...", "model": "...", "request_id": "req_...", "latency_ms": 900}

# streaming: events "delta" {"text"}, "done" {"model","request_id"}, "error"
curl -sN http://localhost:8000/v1/ask -H "Authorization: Bearer $CODE" \
  -H "Content-Type: application/json" -d '{"question": "Jakie ma umiejętności?", "stream": true}'

curl -s http://localhost:8000/v1/profile -H "Authorization: Bearer $CODE"   # static summary, no model call
```

Human docs at `/docs`, the same as Markdown at `/docs.md`, a short pointer for agents at `/llms.txt`, schema at
`/openapi.json`.

## MCP

Endpoint `/mcp` (Streamable HTTP, stateless, JSON responses), same Bearer code. Tools:
`ask_about_candidate(question)` and `get_candidate_summary()`.

```bash
claude mcp add --transport http dmytro https://HOST/mcp --header "Authorization: Bearer YOUR_CODE"
```

```json
{
  "mcpServers": {
    "dmytro": {
      "type": "http",
      "url": "https://HOST/mcp",
      "headers": { "Authorization": "Bearer YOUR_CODE" }
    }
  }
}
```

## Tests

```bash
uv run pytest
```

The suite uses a fake provider, so it needs no network or API key: authentication and expiry, caps, brute-force
limit, admin routes, the claim flow, JSON and SSE answers, fallback logic against a mocked Groq endpoint, the
guard (including benign security questions), the output check, security headers, the OpenAPI surface, MCP over
real HTTP with the SDK's own client, and a repository scan that keeps private files out of git.

`scripts/eval.py` is a hand-run evaluation of 96 questions in `tests/eval_questions.yaml` (58 English, 28 Polish,
6 Russian, 4 Ukrainian: recruiter questions, fit, unknowns, salary and privacy, attacks, benign security questions) against a running instance. It calls the real
model, so it is deliberately not part of the test suite.

## Deployment

Docker (single uvicorn worker, non-root, 400 MB memory limit) behind nginx with Let's Encrypt on a 1 GB Ubuntu
24.04 VM. `docker-compose.yml` publishes the port on `127.0.0.1` only. Step-by-step instructions are in
[`deploy/SETUP.md`](deploy/SETUP.md); the nginx config is `deploy/nginx.conf` (streaming-friendly, overwrites
`X-Forwarded-For`). GitHub Actions run the tests and ping `/healthz` every 30 minutes.

## Limitations

- Answers are only as good as the fact card, and a small model can still misphrase a fact. Important details
  should be confirmed with the candidate.
- Rate limiters and counters for failed logins live in process memory (one worker by design) and reset on restart.
- Claim links hold the plain code in SQLite until it is claimed or the link expires, then it is wiped.
- Prompt-injection defence is layered, not perfect; the blast radius is small by construction (no tools, no secrets).
- Free model tiers can be rate limited; the service then answers `503 over_capacity`.

## How it was built

Built with AI coding agents (Claude Code): the agents wrote the code from Dmytro's specs; he designed the logic,
the security model and the fact card, reviewed and corrected the code, tested it and deployed it.

## License

MIT, see [LICENSE](LICENSE).

Fonts: DM Sans is self-hosted under the SIL Open Font License 1.1, see
[`src/candidate_agent/static/fonts/OFL.txt`](src/candidate_agent/static/fonts/OFL.txt).
