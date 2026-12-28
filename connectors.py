import json
import os
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

FRANKFURTER_BASE = "https://api.frankfurter.dev"
GITHUB_STATUS_URL = "https://www.githubstatus.com/api/v2/summary.json"
AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG_PATH", str(Path(__file__).parent / "audit_log.jsonl")))

_STATUS_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_STATUS_TTL_SECONDS = 300

SLA_POLICIES = {
    "SEV-1": "Critical: FX drift >= 150 bps OR major/critical outage. Lead approval within 15 min.",
    "SEV-2": "High: FX drift >= 50 bps OR minor degradation. On-call triage within 60 min.",
    "SEV-3": "Low: FX drift < 50 bps and operational upstream. Log only; no page required.",
}


def append_audit(record: dict[str, Any]) -> None:
    entry = {
        **record,
        "logged_at_epoch": round(time.time(), 3),
        "logged_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def _find_existing_audit(idempotency_key: str) -> dict[str, Any] | None:
    if not idempotency_key or not AUDIT_LOG_PATH.exists():
        return None
    for line in AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        if row.get("idempotency_key") == idempotency_key:
            return row
    return None


def fetch_fx_rate(base: str, quote: str, provider: str | None = None) -> dict[str, Any]:
    """Fetch reference FX rate from Frankfurter v2 using Decimal-safe JSON parsing."""
    base_clean = base.strip().lower()
    quote_clean = quote.strip().lower()
    params = {"providers": provider} if provider else None

    with httpx.Client(timeout=10.0) as client:
        resp = client.get(f"{FRANKFURTER_BASE}/v2/rate/{base_clean}/{quote_clean}", params=params)
        resp.raise_for_status()
        parsed = json.loads(resp.text, parse_float=Decimal)

    return {
        "date": str(parsed["date"]),
        "base": str(parsed["base"]).upper(),
        "quote": str(parsed["quote"]).upper(),
        "rate_str": str(parsed["rate"]),
        "provider": provider or "blend",
    }


def fetch_github_status() -> dict[str, Any]:
    """Fetch GitHub operational status (cached 5 min, no auth)."""
    now = time.time()
    if _STATUS_CACHE["data"] is not None and (now - _STATUS_CACHE["ts"]) < _STATUS_TTL_SECONDS:
        return _STATUS_CACHE["data"]

    with httpx.Client(timeout=10.0) as client:
        resp = client.get(GITHUB_STATUS_URL)
        resp.raise_for_status()
        raw = resp.json()

    degraded = [
        {"name": c.get("name", ""), "status": c.get("status", "")}
        for c in raw.get("components", [])
        if not c.get("group", False) and c.get("status") not in ("operational", "", None)
    ]
    summary = {
        "indicator": raw.get("status", {}).get("indicator", "unknown"),
        "description": raw.get("status", {}).get("description", ""),
        "degraded_components": degraded[:10],
        "updated_at": raw.get("page", {}).get("updated_at", ""),
    }
    _STATUS_CACHE["ts"] = now
    _STATUS_CACHE["data"] = summary
    return summary


def calculate_fx_drift(live_rate_str: str, booked_rate_str: str) -> dict[str, str]:
    """Deterministic Decimal arithmetic for basis-point drift (never delegated to an LLM)."""
    live = Decimal(live_rate_str)
    booked = Decimal(booked_rate_str)
    if booked <= 0:
        raise ValueError("booked_rate must be positive")
    diff = live - booked
    bps = (diff / booked) * Decimal("10000")
    return {
        "abs_diff": f"{diff:.6f}",
        "drift_bps": f"{bps:.2f}",
        "abs_drift_bps": f"{abs(bps):.2f}",
    }


def create_github_issue(
    title: str,
    body: str,
    labels: list[str] | None = None,
    event_id: str = "",
) -> dict[str, Any]:
    """Post an approved incident ticket to GitHub REST API, or dry-run locally."""
    idempotency_key = f"{event_id}:github_issue" if event_id else ""
    existing = _find_existing_audit(idempotency_key)
    if existing is not None:
        return {**existing, "deduplicated": True}

    token = os.getenv("GITHUB_TOKEN", "").strip()
    repo = os.getenv("GITHUB_REPO", "").strip()
    payload = {"title": title[:240], "body": body, "labels": labels or ["incident", "fx-break"]}
    meta: dict[str, Any] = {}
    if event_id:
        meta = {"event_id": event_id, "idempotency_key": idempotency_key}

    if not token or not repo or "YOUR_GITHUB_USERNAME" in repo or "your-username" in repo:
        result = {**meta, "mode": "dry_run", "target": "github_issue", "payload": payload}
        append_audit(result)
        return result

    url = f"https://api.github.com/repos/{repo}/issues"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2026-03-10",
        "User-Agent": "fde-fx-incident-copilot",
    }
    with httpx.Client(timeout=15.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    result = {
        **meta,
        "mode": "live",
        "target": "github_issue",
        "issue_number": data.get("number"),
        "html_url": data.get("html_url"),
    }
    append_audit(result)
    return result


def send_discord_alert(content: str, event_id: str = "") -> dict[str, Any]:
    """Send an approved one-way alert to Discord webhook (<= 2000 chars), or dry-run locally."""
    idempotency_key = f"{event_id}:discord_webhook" if event_id else ""
    existing = _find_existing_audit(idempotency_key)
    if existing is not None:
        return {**existing, "deduplicated": True}

    webhook = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    trimmed = content[:1990]
    meta: dict[str, Any] = {}
    if event_id:
        meta = {"event_id": event_id, "idempotency_key": idempotency_key}

    if not webhook:
        result = {
            **meta,
            "mode": "dry_run",
            "target": "discord_webhook",
            "content_preview": trimmed[:200],
        }
        append_audit(result)
        return result

    with httpx.Client(timeout=10.0) as client:
        resp = client.post(webhook, json={"content": trimmed})
        resp.raise_for_status()

    result = {**meta, "mode": "live", "target": "discord_webhook", "status_code": resp.status_code}
    append_audit(result)
    return result
