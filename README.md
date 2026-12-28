# FDE FX Break & Incident Triage Copilot

![CI & AI Evals](https://github.com/sarathchandramvs/fde-fx-incident-copilot/actions/workflows/ci.yml/badge.svg?branch=main)

**Live Demo:** https://fde-fx-incident-copilot.onrender.com *(note: free-tier container typically takes 30-60s to wake on first visit)*

Real-time Forward Deployed Engineering (FDE) reference project demonstrating deterministic FX drift triage, LangGraph human-in-the-loop (HITL) approvals, MCP SDK v2 tooling, prompt-injection defenses, and automated offline evals in CI.

## Highlights
- **Deterministic core first:** Python `Decimal` math calculates basis-point drift and SLA severity before any LLM sees telemetry.
- **Interactive web demo & API:** Built-in UI at `/` plus OpenAPI/Swagger docs at `/docs`.
- **Prompt-injection & output evals:** Untrusted text is sanitized and fenced in `<telemetry>` tags; `validate_triage_brief` falls back deterministically on bad math or injection markers.
- **HITL write isolation:** Ticket and alert connectors run only after LangGraph `interrupt()` approval (safe dry-run mode when write keys are omitted).
- **Zero-cost CI:** `ruff` linting + `pytest` unit tests and adversarial evals run offline with mocked HTTP.

## Run Locally (macOS)
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
ruff check . && python -m pytest -v --cov=.
fastapi dev app.py
```
