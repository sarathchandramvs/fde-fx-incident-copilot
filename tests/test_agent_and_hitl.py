from unittest.mock import MagicMock, patch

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
            text=f'{{"date": "2026-12-26", "base": "USD", "quote": "INR", "rate": {rate_text}}}',
            headers={"Content-Type": "application/json"},
        )
    )
    respx_mock.get(connectors.GITHUB_STATUS_URL).mock(
        return_value=httpx.Response(
            200,
            json={"status": {"indicator": indicator, "description": desc}, "components": []},
        )
    )


def _fake_openai_response(content: str) -> MagicMock:
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def test_sev3_auto_logs_without_interrupt(respx_mock):
    _mock_feeds(respx_mock, rate_text="82.20", indicator="none")
    fake_llm = _fake_openai_response(
        "- **Summary:** SEV-3 break, live 82.20, drift 24.39 bps.\n"
        "- **Probable Cause:** Normal spread.\n"
        "- **Immediate Action:** Log.\n"
        "- **Verification Step:** None."
    )
    with patch("llm_gateway.OpenAI") as mock_cls:
        mock_cls.return_value.chat.completions.create.return_value = fake_llm
        graph = agent.build_graph()
        res = graph.invoke(
            {"event_id": "FX-SEV3", "base": "USD", "quote": "INR", "booked_rate": "82.00"},
            {"configurable": {"thread_id": "FX-SEV3"}},
        )

    assert "__interrupt__" not in res
    assert res["severity"] == "SEV-3"
    assert res["eval_status"] == "passed"
    assert res["dispatch_result"]["action"] == "auto_logged_no_page"


def test_sev1_pauses_then_dispatches_only_after_approval(respx_mock):
    _mock_feeds(respx_mock, rate_text="84.50", indicator="none")
    fake_llm = _fake_openai_response(
        "- **Summary:** SEV-1 break, live 84.50, drift 304.88 bps.\n"
        "- **Probable Cause:** Feed drift.\n"
        "- **Immediate Action:** Page.\n"
        "- **Verification Step:** Check."
    )
    with (
        patch("llm_gateway.OpenAI") as mock_cls,
        patch("agent.create_github_issue", return_value={"mode": "mocked_live"}) as mock_issue,
        patch("agent.send_discord_alert", return_value={"mode": "mocked_live"}) as mock_discord,
    ):
        mock_cls.return_value.chat.completions.create.return_value = fake_llm
        graph = agent.build_graph()
        cfg = {"configurable": {"thread_id": "FX-SEV1"}}

        paused = graph.invoke(
            {"event_id": "FX-SEV1", "base": "USD", "quote": "INR", "booked_rate": "82.00"},
            cfg,
        )
        assert "__interrupt__" in paused
        assert mock_issue.call_count == 0
        assert mock_discord.call_count == 0

        resumed = graph.invoke(
            Command(resume={"approved": True, "reviewer": "demo-user", "note": "LGTM"}),
            cfg,
        )
        assert mock_issue.call_count == 1
        assert mock_discord.call_count == 1
        assert resumed["dispatch_result"]["github"]["mode"] == "mocked_live"


def test_rejected_hitl_blocks_all_external_writes(respx_mock):
    _mock_feeds(respx_mock, rate_text="82.50", indicator="minor", desc="Minor degradation")
    with (
        patch("llm_gateway.OpenAI", side_effect=RuntimeError("offline")),
        patch("agent.create_github_issue") as mock_issue,
        patch("agent.send_discord_alert") as mock_discord,
    ):
        graph = agent.build_graph()
        cfg = {"configurable": {"thread_id": "FX-REJ"}}
        graph.invoke(
            {"event_id": "FX-REJ", "base": "USD", "quote": "INR", "booked_rate": "82.00"},
            cfg,
        )
        done = graph.invoke(
            Command(resume={"approved": False, "reviewer": "demo-user", "note": "False alarm"}),
            cfg,
        )

    assert done["severity"] == "SEV-2"
    assert done["eval_status"] == "fallback_used"
    assert done["dispatch_result"]["action"] == "rejected_by_human"
    assert mock_issue.call_count == 0
    assert mock_discord.call_count == 0
