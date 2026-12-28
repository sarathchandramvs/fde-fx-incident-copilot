import os
import sqlite3
from decimal import Decimal
from typing import Any, TypedDict

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from connectors import (
    SLA_POLICIES,
    append_audit,
    calculate_fx_drift,
    create_github_issue,
    fetch_fx_rate,
    fetch_github_status,
    send_discord_alert,
)
from llm_gateway import generate_triage_brief

load_dotenv()
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")


class TriageState(TypedDict, total=False):
    event_id: str
    base: str
    quote: str
    booked_rate: str
    notional_usd: str
    live_rate: str
    rate_date: str
    drift_bps: str
    abs_drift_bps: str
    upstream_indicator: str
    upstream_summary: str
    severity: str
    sla_policy: str
    llm_provider: str
    eval_status: str
    triage_brief: str
    draft_title: str
    draft_body: str
    approved: bool
    reviewer: str
    review_note: str
    dispatch_result: dict[str, Any]


def deterministic_enrich_node(state: TriageState) -> TriageState:
    fx = fetch_fx_rate(state["base"], state["quote"])
    drift = calculate_fx_drift(fx["rate_str"], state["booked_rate"])
    status = fetch_github_status()

    abs_bps = Decimal(drift["abs_drift_bps"])
    indicator = status["indicator"]

    if abs_bps >= Decimal("150") or indicator in ("major", "critical"):
        severity = "SEV-1"
    elif abs_bps >= Decimal("50") or indicator == "minor":
        severity = "SEV-2"
    else:
        severity = "SEV-3"

    return {
        "live_rate": fx["rate_str"],
        "rate_date": fx["date"],
        "drift_bps": drift["drift_bps"],
        "abs_drift_bps": drift["abs_drift_bps"],
        "upstream_indicator": indicator,
        "upstream_summary": status["description"],
        "severity": severity,
        "sla_policy": SLA_POLICIES[severity],
    }


def llm_triage_node(state: TriageState) -> TriageState:
    facts = {
        "event_id": state["event_id"],
        "pair": f"{state['base'].upper()}/{state['quote'].upper()}",
        "live_rate": state["live_rate"],
        "booked_rate": state["booked_rate"],
        "drift_bps": state["drift_bps"],
        "rate_date": state["rate_date"],
        "notional_usd": state.get("notional_usd", "0"),
        "upstream_indicator": state["upstream_indicator"],
        "upstream_summary": state["upstream_summary"],
        "severity": state["severity"],
        "sla_policy": state["sla_policy"],
    }
    llm_out = generate_triage_brief(facts)
    title = (
        f"[{state['severity']}] FX Break {facts['pair']} "
        f"({state['drift_bps']} bps) - {state['event_id']}"
    )
    body = (
        f"### Automated Triage Draft (`{llm_out['provider']}` | eval: `{llm_out['eval_status']}`)\n\n"
        f"{llm_out['brief']}\n\n"
        "| Field | Value |\n| --- | --- |\n"
        f"| Live Reference Rate ({state['rate_date']}) | `{state['live_rate']}` |\n"
        f"| Booked Rate | `{state['booked_rate']}` |\n"
        f"| Drift | `{state['drift_bps']} bps` |\n"
        f"| Upstream Status | `{state['upstream_indicator']}` ({state['upstream_summary']}) |\n"
    )
    return {
        "llm_provider": llm_out["provider"],
        "eval_status": llm_out["eval_status"],
        "triage_brief": llm_out["brief"],
        "draft_title": title,
        "draft_body": body,
    }


def route_after_triage(state: TriageState) -> str:
    return "log_only" if state["severity"] == "SEV-3" else "hitl_approval"


def log_only_node(state: TriageState) -> TriageState:
    record = {"event_id": state["event_id"], "severity": "SEV-3", "action": "auto_logged_no_page"}
    append_audit(record)
    return {"approved": False, "dispatch_result": record}


def hitl_approval_node(state: TriageState) -> TriageState:
    decision = interrupt(
        {
            "event_id": state["event_id"],
            "severity": state["severity"],
            "eval_status": state.get("eval_status", "unknown"),
            "proposed_title": state["draft_title"],
            "proposed_body": state["draft_body"],
            "instruction": "Reply with {'approved': true/false, 'reviewer': 'name', 'note': '...'}",
        }
    )
    return {
        "approved": bool(decision.get("approved", False)),
        "reviewer": str(decision.get("reviewer", "unknown")),
        "review_note": str(decision.get("note", "")),
    }


def dispatch_node(state: TriageState) -> TriageState:
    if not state.get("approved"):
        rec = {
            "event_id": state["event_id"],
            "action": "rejected_by_human",
            "reviewer": state.get("reviewer", "unknown"),
            "note": state.get("review_note", ""),
        }
        append_audit(rec)
        return {"dispatch_result": rec}

    issue_res = create_github_issue(
        title=state["draft_title"],
        body=f"{state['draft_body']}\n\n**Approved by:** `{state['reviewer']}` ({state['review_note']})",
        event_id=state["event_id"],
    )
    alert_res = send_discord_alert(
        f"**{state['draft_title']}**\nApproved by `{state['reviewer']}`\n{state['triage_brief']}",
        event_id=state["event_id"],
    )
    return {"dispatch_result": {"github": issue_res, "discord": alert_res}}


def build_graph(db_path: str | None = None):
    resolved_path = db_path or os.getenv("CHECKPOINT_DB_PATH", "audit_checkpoints.db")
    conn = sqlite3.connect(resolved_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    builder = StateGraph(TriageState)
    builder.add_node("deterministic_enrich", deterministic_enrich_node)
    builder.add_node("llm_triage", llm_triage_node)
    builder.add_node("log_only", log_only_node)
    builder.add_node("hitl_approval", hitl_approval_node)
    builder.add_node("dispatch", dispatch_node)

    builder.add_edge(START, "deterministic_enrich")
    builder.add_edge("deterministic_enrich", "llm_triage")
    builder.add_conditional_edges(
        "llm_triage",
        route_after_triage,
        {"log_only": "log_only", "hitl_approval": "hitl_approval"},
    )
    builder.add_edge("log_only", END)
    builder.add_edge("hitl_approval", "dispatch")
    builder.add_edge("dispatch", END)

    return builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    graph = build_graph()
    cfg = {"configurable": {"thread_id": "FX-DEMO-001"}}
    initial = {
        "event_id": "FX-DEMO-001",
        "base": "USD",
        "quote": "INR",
        "booked_rate": "82.00",
        "notional_usd": "250000",
    }
    res = graph.invoke(initial, cfg)
    if "__interrupt__" in res:
        print("\n=== PAUSED FOR HUMAN APPROVAL ===")
        print(res["__interrupt__"][0].value["proposed_title"])
        answer = input("Approve ticket + alert dispatch? [y/N]: ").strip().lower()
        resume_payload = {"approved": answer == "y", "reviewer": "demo-user", "note": "CLI demo"}
        final = graph.invoke(Command(resume=resume_payload), cfg)
        print("\n=== DISPATCH RESULT ===")
        print(final["dispatch_result"])
    else:
        print("\n=== AUTO-LOGGED (SEV-3) ===")
        print(res["dispatch_result"])
