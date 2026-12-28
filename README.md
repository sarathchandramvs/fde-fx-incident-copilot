# FDE FX Break & Incident Triage Copilot (v2.0)

![CI & AI Evals](https://github.com/sarathchandramvs/fde-fx-incident-copilot/actions/workflows/ci.yml/badge.svg?branch=main)

**Live Demo:** [https://fde-fx-incident-copilot.onrender.com](https://fde-fx-incident-copilot.onrender.com) *(note: free-tier container typically takes ~30-60s to wake on first visit)*

Forward Deployed Engineering (FDE) multi-agent incident triage app that monitors FX settlement breaks against live Frankfurter v2 reference rates and GitHub Status feeds, runs a bounded Analyst vs. Risk Skeptic vs. Judge debate in LangGraph, and escalates to humans only on unresolved exceptions.

## Highlights
- **Deterministic core first:** Python `Decimal` math computes basis-point drift and `SEV-1` / `SEV-2` / `SEV-3` severity floors before any agent debates.
- **Bounded multi-agent debate:** LangGraph loops **FX Analyst** and **Risk & Security Skeptic** (default `max_rounds=2`, hard cap `4`), then **Arbiter Judge** enforces the severity floor and autonomy gate.
- **3 autonomy modes:** `policy_auto` (default, autonomous on consensus and exception-only HITL on deadlocks/prompt-injection/notional >= `$1M`), `full_auto` (Judge conservative tie-break, 0 pauses), and `strict_hitl` (legacy pause on `SEV-1`/`SEV-2`).
- **Prompt-injection defense & graceful fallback:** Untrusted text is sanitized, checked for injection markers, and fenced in `<telemetry>` tags; JSON outputs are validated and fall back deterministically when no LLM is reachable.
- **Idempotency & auditability:** Duplicate `/triage` and already-completed `/approve/{thread_id}` calls return HTTP `409 Conflict`; connectors deduplicate by `event_id:target` and log `logged_at_utc` in dry-run mode.
- **Read-only MCP SDK v2 surface:** `mcp_server.py` exposes only lookup tools (`get_fx_break_check`, `check_upstream_status`, `get_sla_policy`), keeping outbound actions gated inside the LangGraph workflow.
- **Zero-cost offline CI:** GitHub Actions runs `ruff` linting and 19 `pytest` unit, debate, deadlock, idempotency, and adversarial evals with mocked HTTP (`respx`).

## Run Locally (macOS)
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
ruff check . && python -m pytest -v --cov=.
uvicorn app:app --reload --port 8000
```

## Key Endpoints
- `/` — Interactive multi-agent debate UI
- `/docs` — Swagger / OpenAPI docs
- `/health` — Health check (`"architecture": "multi-agent-debate"`)
- `/audit` — Structured JSONL audit trail
