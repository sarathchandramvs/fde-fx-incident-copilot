from unittest.mock import patch

from fastapi.testclient import TestClient

import agent
import app as app_module
import connectors
import mcp_server


def test_home_and_health_endpoints():
    client = TestClient(app_module.app)
    home = client.get("/")
    assert home.status_code == 200
    assert "Multi-Agent Debate" in home.text

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"


def test_fastapi_autonomous_debate_and_409_duplicate(monkeypatch):
    monkeypatch.setattr(app_module, "_graph", agent.build_graph())
    client = TestClient(app_module.app)
    fake_fx = {
        "date": "2026-12-28",
        "base": "USD",
        "quote": "INR",
        "rate_str": "92.81",
        "provider": "blend",
    }
    fake_status = {
        "indicator": "none",
        "description": "All Systems Operational",
        "degraded_components": [],
    }

    with (
        patch("agent.fetch_fx_rate", return_value=fake_fx),
        patch("agent.fetch_github_status", return_value=fake_status),
        patch("llm_gateway.OpenAI", side_effect=RuntimeError("offline")),
    ):
        resp = client.post(
            "/triage",
            json={
                "event_id": "FX-API-AUTO",
                "base": "USD",
                "quote": "INR",
                "booked_rate": "82.00",
                "notional_usd": "250000",
                "autonomy_mode": "policy_auto",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "autonomous_completed"
        assert body["consensus"] is True
        assert len(body["debate_transcript"]) == 5

        dup = client.post(
            "/triage",
            json={"event_id": "FX-API-AUTO", "base": "USD", "quote": "INR", "booked_rate": "82.00"},
        )
        assert dup.status_code == 409

        audit = client.get("/audit").json()
        assert len(audit) == 2
        assert all(row["event_id"] == "FX-API-AUTO" for row in audit)
        assert all("idempotency_key" in row and "logged_at_utc" in row for row in audit)


def test_fastapi_exception_hitl_approve_and_duplicate_409(monkeypatch):
    monkeypatch.setattr(app_module, "_graph", agent.build_graph())
    client = TestClient(app_module.app)
    fake_fx = {
        "date": "2026-12-28",
        "base": "USD",
        "quote": "INR",
        "rate_str": "92.81",
        "provider": "blend",
    }
    fake_status = {
        "indicator": "none",
        "description": "All Systems Operational",
        "degraded_components": [],
    }

    with (
        patch("agent.fetch_fx_rate", return_value=fake_fx),
        patch("agent.fetch_github_status", return_value=fake_status),
        patch("llm_gateway.OpenAI", side_effect=RuntimeError("offline")),
    ):
        start = client.post(
            "/triage",
            json={
                "event_id": "FX-API-HITL",
                "base": "USD",
                "quote": "INR",
                "booked_rate": "82.00",
                "notional_usd": "2500000",
                "autonomy_mode": "policy_auto",
            },
        )
        assert start.status_code == 200
        assert start.json()["status"] == "awaiting_approval"

        approved = client.post(
            "/approve/FX-API-HITL",
            json={"approved": True, "reviewer": "desk-lead", "note": "Approved"},
        )
        assert approved.status_code == 200

        dup_approve = client.post(
            "/approve/FX-API-HITL",
            json={"approved": True, "reviewer": "desk-lead", "note": "Retry"},
        )
        assert dup_approve.status_code == 409

        missing = client.post("/approve/DOES-NOT-EXIST", json={"approved": True})
        assert missing.status_code == 404


def test_connector_idempotency_deduplicates_by_event_id():
    first = connectors.create_github_issue("Title", "Body", event_id="FX-IDEMP-1")
    second = connectors.create_github_issue("Title", "Body", event_id="FX-IDEMP-1")
    assert "deduplicated" not in first
    assert second["deduplicated"] is True
    assert second["idempotency_key"] == "FX-IDEMP-1:github_issue"
    assert len(connectors.AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines()) == 1


def test_mcp_tool_functions():
    fake_fx = {
        "date": "2026-12-26",
        "base": "USD",
        "quote": "INR",
        "rate_str": "84.50",
        "provider": "blend",
    }
    with patch("mcp_server.fetch_fx_rate", return_value=fake_fx):
        res = mcp_server.get_fx_break_check("USD", "INR", "82.00")
    assert res["drift_bps"] == "304.88"

    policy = mcp_server.get_sla_policy("sev-1")
    assert "Critical" in policy["policy"]
    assert "Unknown" in mcp_server.get_sla_policy("SEV-9")["policy"]
