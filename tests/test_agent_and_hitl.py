from unittest.mock import patch

import httpx
from langgraph.types import Command

import agent
import connectors


def _mock_feeds(
    respx_mock,
    rate_text: str,
    indicator: str = "none",
    desc: str = "All Systems Operational",
):
    respx_mock.get("https://api.frankfurter.dev/v2/rate/usd/inr").mock(
        return_value=httpx.Response(
            200,
            text=f'{{"date": "2026-12-28", "base": "USD", "quote": "INR", "rate": {rate_text}}}',
            headers={"Content-Type": "application/json"},
        )
    )
    respx_mock.get(connectors.GITHUB_STATUS_URL).mock(
        return_value=httpx.Response(
            200,
            json={"status": {"indicator": indicator, "description": desc}, "components": []},
        )
    )


def test_sev3_auto_logs_after_round1_consensus(respx_mock):
    _mock_feeds(respx_mock, rate_text="92.81", indicator="none")
    with patch("llm_gateway.OpenAI", side_effect=RuntimeError("offline")):
        graph = agent.build_graph()
        res = graph.invoke(
            {
                "event_id": "FX-SEV3-DEB",
                "base": "USD",
                "quote": "INR",
                "booked_rate": "92.71",
                "notional_usd": "250000",
                "autonomy_mode": "policy_auto",
            },
            {"configurable": {"thread_id": "FX-SEV3-DEB"}},
        )

    assert "__interrupt__" not in res
    assert res["severity"] == "SEV-3"
    assert res["debate_round"] == 1
    assert res["consensus"] is True
    assert res["final_action"] == "AUTO_LOG_CLOSE"
    assert len(res["debate_transcript"]) == 3
    assert res["dispatch_result"]["action"] == "auto_logged_autonomous"


def test_sev1_debates_two_rounds_then_auto_dispatches(respx_mock):
    _mock_feeds(respx_mock, rate_text="92.81", indicator="none")
    with (
        patch("llm_gateway.OpenAI", side_effect=RuntimeError("offline")),
        patch("agent.create_github_issue", return_value={"mode": "mocked_live"}) as mock_issue,
        patch("agent.send_discord_alert", return_value={"mode": "mocked_live"}) as mock_discord,
    ):
        graph = agent.build_graph()
        res = graph.invoke(
            {
                "event_id": "FX-SEV1-AUTO",
                "base": "USD",
                "quote": "INR",
                "booked_rate": "82.00",
                "notional_usd": "250000",
                "autonomy_mode": "policy_auto",
            },
            {"configurable": {"thread_id": "FX-SEV1-AUTO"}},
        )

    assert "__interrupt__" not in res
    assert res["debate_round"] == 2
    assert res["consensus"] is True
    assert res["final_action"] == "PAGE_LEAD_IMMEDIATELY"
    assert res["debate_transcript"][1]["stance"] == "CHALLENGE"
    assert res["debate_transcript"][3]["stance"] == "ACCEPT"
    assert res["dispatch_result"]["execution_mode"] == "autonomous"
    assert mock_issue.call_count == 1
    assert mock_discord.call_count == 1


def test_high_notional_deadlock_escalates_to_hitl_exception(respx_mock):
    _mock_feeds(respx_mock, rate_text="92.81", indicator="none")
    with (
        patch("llm_gateway.OpenAI", side_effect=RuntimeError("offline")),
        patch("agent.create_github_issue") as mock_issue,
        patch("agent.send_discord_alert") as mock_discord,
    ):
        graph = agent.build_graph()
        cfg = {"configurable": {"thread_id": "FX-DEADLOCK"}}
        paused = graph.invoke(
            {
                "event_id": "FX-DEADLOCK",
                "base": "USD",
                "quote": "INR",
                "booked_rate": "82.00",
                "notional_usd": "2500000",
                "autonomy_mode": "policy_auto",
            },
            cfg,
        )
        assert "__interrupt__" in paused
        assert paused["consensus"] is False
        assert "unresolved_debate_deadlock" in paused["escalation_reasons"]
        assert "high_notional_exposure" in paused["escalation_reasons"]
        assert mock_issue.call_count == 0
        assert mock_discord.call_count == 0

        done = graph.invoke(
            Command(resume={"approved": False, "reviewer": "desk-lead", "note": "Covered by hedge"}),
            cfg,
        )

    assert done["dispatch_result"]["action"] == "rejected_by_human"
    assert mock_issue.call_count == 0
    assert mock_discord.call_count == 0


def test_full_auto_breaks_deadlock_with_safer_action(respx_mock):
    _mock_feeds(respx_mock, rate_text="92.81", indicator="none")
    with (
        patch("llm_gateway.OpenAI", side_effect=RuntimeError("offline")),
        patch("agent.create_github_issue", return_value={"mode": "mocked_live"}) as mock_issue,
        patch("agent.send_discord_alert", return_value={"mode": "mocked_live"}) as mock_discord,
    ):
        graph = agent.build_graph()
        res = graph.invoke(
            {
                "event_id": "FX-FULL-AUTO",
                "base": "USD",
                "quote": "INR",
                "booked_rate": "82.00",
                "notional_usd": "2500000",
                "autonomy_mode": "full_auto",
            },
            {"configurable": {"thread_id": "FX-FULL-AUTO"}},
        )

    assert "__interrupt__" not in res
    assert res["consensus"] is False
    assert res["autonomous_tiebreak"] is True
    assert res["final_action"] == "PAGE_LEAD_IMMEDIATELY"
    assert mock_issue.call_count == 1
    assert mock_discord.call_count == 1


def test_strict_hitl_pauses_even_when_agents_agree(respx_mock):
    _mock_feeds(respx_mock, rate_text="92.81", indicator="none")
    with patch("llm_gateway.OpenAI", side_effect=RuntimeError("offline")):
        graph = agent.build_graph()
        res = graph.invoke(
            {
                "event_id": "FX-STRICT",
                "base": "USD",
                "quote": "INR",
                "booked_rate": "92.17",
                "notional_usd": "100000",
                "autonomy_mode": "strict_hitl",
            },
            {"configurable": {"thread_id": "FX-STRICT"}},
        )

    assert res["severity"] == "SEV-2"
    assert res["consensus"] is True
    assert "__interrupt__" in res
    assert "strict_hitl_policy" in res["escalation_reasons"]
