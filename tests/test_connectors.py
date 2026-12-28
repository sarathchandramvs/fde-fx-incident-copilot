import httpx
import pytest

import connectors


def test_fetch_fx_rate_preserves_decimal_precision(respx_mock):
    route = respx_mock.get("https://api.frankfurter.dev/v2/rate/usd/inr").mock(
        return_value=httpx.Response(
            200,
            text='{"date": "2026-12-26", "base": "USD", "quote": "INR", "rate": 84.50}',
            headers={"Content-Type": "application/json"},
        )
    )
    result = connectors.fetch_fx_rate("USD", "INR")
    assert route.called
    assert result["base"] == "USD"
    assert result["quote"] == "INR"
    assert result["rate_str"] == "84.50"
    assert result["date"] == "2026-12-26"


def test_fetch_fx_rate_raises_on_upstream_500(respx_mock):
    respx_mock.get("https://api.frankfurter.dev/v2/rate/eur/usd").mock(
        return_value=httpx.Response(500, json={"error": "upstream down"})
    )
    with pytest.raises(httpx.HTTPStatusError):
        connectors.fetch_fx_rate("EUR", "USD")


def test_calculate_fx_drift_exact_basis_points():
    drift = connectors.calculate_fx_drift("84.50", "82.00")
    assert drift == {"abs_diff": "2.500000", "drift_bps": "304.88", "abs_drift_bps": "304.88"}

    small = connectors.calculate_fx_drift("82.20", "82.00")
    assert small["drift_bps"] == "24.39"

    with pytest.raises(ValueError, match="positive"):
        connectors.calculate_fx_drift("84.50", "0")


def test_fetch_github_status_caches_and_skips_group_parents(respx_mock):
    payload = {
        "status": {"indicator": "minor", "description": "Minor Service Outage"},
        "page": {"updated_at": "2026-12-28T04:00:00Z"},
        "components": [
            {"name": "Git Operations", "status": "operational", "group": False},
            {"name": "Parent Group", "status": "degraded_performance", "group": True},
            {"name": "Actions", "status": "degraded_performance", "group": False},
        ],
    }
    route = respx_mock.get(connectors.GITHUB_STATUS_URL).mock(
        return_value=httpx.Response(200, json=payload)
    )
    first = connectors.fetch_github_status()
    second = connectors.fetch_github_status()

    assert route.call_count == 1
    assert first == second
    assert first["indicator"] == "minor"
    assert first["degraded_components"] == [{"name": "Actions", "status": "degraded_performance"}]


def test_write_connectors_default_to_dry_run():
    issue = connectors.create_github_issue("Test Title", "Test Body")
    alert = connectors.send_discord_alert("Test Alert")

    assert issue["mode"] == "dry_run"
    assert alert["mode"] == "dry_run"
    assert connectors.AUDIT_LOG_PATH.exists()
