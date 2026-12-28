import sys
from typing import Any

from mcp.server import MCPServer

from connectors import SLA_POLICIES, calculate_fx_drift, fetch_fx_rate, fetch_github_status

mcp = MCPServer("fde-fx-incident-tools")


@mcp.tool()
def get_fx_break_check(base: str, quote: str, booked_rate: str, provider: str = "") -> dict[str, Any]:
    """Fetch a Frankfurter v2 reference rate and compute exact Decimal bps drift."""
    fx = fetch_fx_rate(base=base, quote=quote, provider=provider or None)
    drift = calculate_fx_drift(live_rate_str=fx["rate_str"], booked_rate_str=booked_rate)
    return {**fx, "booked_rate": booked_rate, **drift}


@mcp.tool()
def check_upstream_status() -> dict[str, Any]:
    """Read cached operational status from GitHub Status API (no auth required)."""
    return fetch_github_status()


@mcp.tool()
def get_sla_policy(severity: str) -> dict[str, str]:
    """Return the escalation SLA policy for SEV-1, SEV-2, or SEV-3."""
    key = severity.strip().upper()
    return {"severity": key, "policy": SLA_POLICIES.get(key, "Unknown severity tier.")}


if __name__ == "__main__":
    print("Starting fde-fx-incident-tools MCP server...", file=sys.stderr)
    if "--http" in sys.argv:
        mcp.run("streamable-http", host="127.0.0.1", port=8040)
    else:
        mcp.run()
