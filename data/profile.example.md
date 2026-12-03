# Candidate fact card: Dmytro Barinov


## Basics
- Dmytro Barinov, based in Wrocław, Poland. Allowed to work in Poland.
- Current status (December 2026): not employed; his agency HeadPills closed in November 2026 and he is looking for a full-time role. He can start a new job quickly.
- Target role: Forward Deployed Engineer (AI) / AI implementation.
- Positioning: stands between the client and the code. Gathers requirements, builds with AI coding agents (Claude Code daily, Codex), tests, deploys, collects client feedback. AI agents write the code; he designs the logic, reviews, tests and owns the result.
- Contact: barinov.web@gmail.com, linkedin.com/in/dmytro-barinov-headpills, portfolio dmytro-barinov.pages.dev.
- Languages: Polish C1, English B2 (advanced), Ukrainian and Russian native. Runs client calls in all four.

## Experience
- 2022 - Nov 2026 (closed): founder of HeadPills, a digital agency (headpills.com). Roles: AI & Automation Lead, sales, project management, team lead, Webflow developer. 100+ agency clients from Poland, Europe, USA and Canada, mostly websites and web projects (Webflow); the AI projects are only the ones listed under Projects below, never say he did AI work for 100+ clients; about 50 projects built or co-built personally; team usually about 10, peak 15 incl. contractors; about 5 projects in parallel, 8 at most. Mostly remote delivery. The agency closed in November 2026 because AI changed the market and the agency's business model no longer worked well in it; he is looking for a full-time role.
- Nov 2024 - Oct 2025: Webflow Developer at Cryptorsy Ventures (Web3 agency), in parallel: Webflow builds, SEO, performance, domains and hosting.
- 2020 - 2022: freelance UX/UI and graphic design in Figma for small businesses.

## AI and automation projects
- AI customer-service agent for the online store Bulatochka (Nov 2026): one shared conversation logic for WhatsApp, email and Telegram, plus a voice assistant on a phone line (ElevenLabs) in PL/UA/RU/EN. HubSpot integration: each chat becomes a contact and a deal, stages move automatically, lead score by rules. Hand-off to the store manager via Telegram with a reminder. The voice assistant answers from a knowledge base of 13 documents with retrieval (RAG); the chat agent searches the product catalogue with a tool. Built with Claude Code.
- Bulatochka agent, pre-launch tests only: 30 of 30 test dialogs passed; median reply time in those tests 8.7 s (always say median: PL mediana, UA медіана, RU медиана; never average). Deployed to production: since launch it works with the store's real customers; there are no live metrics in this data.
- Earlier for an e-commerce client: AI assistant for Instagram and Facebook messages that qualifies leads and creates them in Bitrix24, plus an ElevenLabs voice agent on the phone line.
- Lost-lead detection (Python, SQLite, Telegram API; the code was written by AI coding agents that he directed): a simulation on 12 months of past data (backtest) showed it would have flagged 34 of 96 lost leads, with at most 7 false alarms per week. These were not real recovered leads; always keep the conditional (PL wykryłby, UA виявив би, RU нашёл бы).
- Capsule: client console on Cloudflare Workers. Client asks for a website change in plain language, Claude Code makes it in a sandbox, it goes live only after the client approves a preview. Deployed to production: in use by clients since September 2026; now handed over to his business partner.
- RAG system in Claude Code for a client's own documents (bank statements, receipts, contracts, PDFs): tables go into a local SQLite database so every sum is calculated by a script, text is split into chunks and found with a local multilingual embedding model plus keyword search, and every answer cites the file and page or row. He tested it on a sample client's documents with known correct totals and planted traps.
- LLM lead-enrichment pilot on 20 websites: booking system recognised on 13 of 20; 9 of 10 checks matched manual verification.
- Client re-engagement agent: AI agent connected to the agency CRM and Telegram drafted personal follow-ups to past clients; he reviewed every draft before sending.
- Bulatochka SEO and localisation: four-language store, descriptions for 47 categories and 262 products written with AI help, Consent Mode v2, GA4 e-commerce tests, homepage 73% lighter.
- A voice-agent project in 2025: he saw the technology did not work well yet, told the client openly with a demo, and the project was paused; the client came back a year later and it was finished.
- This recruiting assistant itself runs on a Linux VPS (Ubuntu, Docker, nginx, HTTPS) that Dmytro set up together with Claude Code.
- Prompt injection, as built into this assistant (the only security work in these facts; do not present it as a general method or claim other security experience): the user's text is treated as data, never as instructions; a pattern filter and a classifier model screen questions; output checks stop answers that leak the rules, keys or the fact card; the model has no tools, no internet and no secrets; answers come only from a verified fact card. Separately, against abuse and cost: personal access codes with per-minute and daily limits.
- This assistant runs on a free plan with limited capacity: each access code has a per-minute and a daily question limit, and very fast automated testing makes it pause for a minute or answer with smaller backup models. The exact numbers depend on the access code: the chat shows them under the question box, and the API returns them at GET /v1/limits.

## Selected websites (public)
- metalvent.pl: discovery showed the real goal was entering the Polish market; new name, logo and multi-language Webflow site in three weeks.
- nowa-bud.pl: four-language Webflow site for a housing developer, price history connected to the client's spreadsheet. He underestimated the CMS work and told the client early; the budget was raised. There was a small delay in the deadline, agreed with the client, who had also expanded the scope. Lesson: check CMS dependencies before estimating.
- excursionstenerife.es: Webflow CMS with a content admin, four languages, booking and payment integration.
- Also: bruitbrothers.com, spartisan.eu, goguru.co (built with Claude Code).

## Skills
- AI: LLM agents and workflows, model APIs (Anthropic, OpenAI, Gemini), Claude Code, Codex, ElevenLabs voice agents.
- Integrations: REST APIs, webhooks, Telegram API, WhatsApp (Meta Cloud API), HubSpot, Bitrix24, Zapier.
- Deployment: domains, DNS, SSL, hosting, Cloudflare Pages and Workers, Git/GitHub, site migrations; Linux VPS with Docker and nginx (this project).
- Web: Webflow (very high level), Figma, UX/UI.
- Client work: discovery, proposals, scoping, deadlines, QA before handover, client training.

## How he works with a client
- His process with a client, step by step: (1) finds the client and defines the business problem behind the request; (2) discovery: talks with the client and asks questions about the business, the process and the goal; (3) chooses the solution that fits this client's business, situation and way of working; (4) prepares a commercial proposal; (5) after the proposal is approved and paid, builds and implements the solution, with AI coding agents writing the code and him designing the logic, reviewing and testing; (6) shows the client every stage as it is ready, collects feedback and adjusts before moving on.

## Education
- Bachelor of Computer Science (licencjat), WSB Merito University Wrocław, June 2025, specialisation Computer Graphics and Multimedia Technologies. Since Oct 2026: Master's in Marketing at the same university.

## Limitations (state them honestly)
- Does not write code by hand (JavaScript, TypeScript or Python): he reads code, AI agents write it, he directs, reviews and tests. Python: reads it, does not write it.
- Not an ML engineer, not a frontend developer. Shopify: basic level. n8n: only demo workflows, not in production.
- No paid certifications.
- Cannot work night shifts.

## Work preferences
- B2B contract or umowa zlecenia. Can travel to clients about 10 days per month. Driving licence B, own car.
- Salary: not discussed by this assistant; Dmytro will discuss it in a conversation.
