import os
import sqlite3
from decimal import Decimal, InvalidOperation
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
from llm_gateway import ACTION_RANK, detect_injection_markers, run_debate_turn

load_dotenv()
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")


def _to_decimal(raw: Any, default: str = "0") -> Decimal:
    try:
        cleaned = str(raw).replace(",", "").strip()
        return Decimal(cleaned) if cleaned else Decimal(default)
    except (InvalidOperation, ValueError):
        return Decimal(default)


def _auto_notional_limit() -> str:
    return os.getenv("AUTO_NOTIONAL_LIMIT_USD", "1000000").strip() or "1000000"


def _default_max_rounds() -> int:
    try:
        val = int(os.getenv("MAX_DEBATE_ROUNDS", "2"))
    except ValueError:
        val = 2
    return max(1, min(val, 4))


class TriageState(TypedDict, total=False):
    event_id: str
    base: str
    quote: str
    booked_rate: str
    notional_usd: str
    autonomy_mode: str
    max_rounds: int
    live_rate: str
    rate_date: str
    drift_bps: str
    abs_drift_bps: str
    upstream_indicator: str
    upstream_summary: str
    guardrail_flags: list[str]
    severity: str
    sla_policy: str
    debate_transcript: list[dict[str, Any]]
    debate_round: int
    consensus: bool
    final_action: str
    final_confidence: float
    autonomous_tiebreak: bool
    needs_human: bool
    escalation_reasons: list[str]
    llm_provider: str
    eval_status: str
    triage_brief: str
    draft_title: str
    draft_body: str
    approved: bool
    reviewer: str
    review_note: str
    dispatch_result: dict[str, Any]


def _debate_facts(state: TriageState) -> dict[str, Any]:
    return {
        "event_id": state["event_id"],
        "pair": f"{state['base'].upper()}/{state['quote'].upper()}",
        "live_rate": state["live_rate"],
        "booked_rate": state["booked_rate"],
        "drift_bps": state["drift_bps"],
        "rate_date": state["rate_date"],
        "notional_usd": state.get("notional_usd", "0"),
        "auto_notional_limit_usd": _auto_notional_limit(),
        "upstream_indicator": state["upstream_indicator"],
        "upstream_summary": state["upstream_summary"],
        "guardrail_flags": state.get("guardrail_flags", []),
        "severity": state["severity"],
        "sla_policy": state["sla_policy"],
    }


def deterministic_enrich_node(state: TriageState) -> TriageState:
    fx = fetch_fx_rate(state["base"], state["quote"])
    drift = calculate_fx_drift(fx["rate_str"], state["booked_rate"])
    status = fetch_github_status()

    abs_bps = Decimal(drift["abs_drift_bps"])
    indicator = status["indicator"]
    desc = str(status.get("description", ""))
    guardrail_flags = detect_injection_markers(desc)

    if abs_bps >= Decimal("150") or indicator in ("major", "critical"):
        severity = "SEV-1"
    elif abs_bps >= Decimal("50") or indicator == "minor":
        severity = "SEV-2"
    else:
        severity = "SEV-3"

    mode = str(state.get("autonomy_mode") or os.getenv("AUTONOMY_MODE", "policy_auto")).strip().lower()
    if mode not in ("policy_auto", "full_auto", "strict_hitl"):
        mode = "policy_auto"
    max_rounds = max(1, min(int(state.get("max_rounds") or _default_max_rounds()), 4))

    return {
        "live_rate": fx["rate_str"],
        "rate_date": fx["date"],
        "drift_bps": drift["drift_bps"],
        "abs_drift_bps": drift["abs_drift_bps"],
        "upstream_indicator": indicator,
        "upstream_summary": desc,
        "guardrail_flags": guardrail_flags,
        "severity": severity,
        "sla_policy": SLA_POLICIES[severity],
        "autonomy_mode": mode,
        "max_rounds": max_rounds,
        "debate_transcript": [],
        "debate_round": 0,
    }


def fx_analyst_node(state: TriageState) -> TriageState:
    next_round = state.get("debate_round", 0) + 1
    turn = run_debate_turn(
        role="analyst",
        facts=_debate_facts(state),
        transcript=state.get("debate_transcript", []),
        round_num=next_round,
    )
    return {
        "debate_transcript": [*state.get("debate_transcript", []), turn],
        "debate_round": next_round,
    }


def risk_challenger_node(state: TriageState) -> TriageState:
    current_round = state.get("debate_round", 1)
    turn = run_debate_turn(
        role="challenger",
        facts=_debate_facts(state),
        transcript=state.get("debate_transcript", []),
        round_num=current_round,
    )
    return {
        "debate_transcript": [*state.get("debate_transcript", []), turn],
    }


def route_after_challenge(state: TriageState) -> str:
    transcript = state.get("debate_transcript", [])
    last_challenge = next((t for t in reversed(transcript) if t.get("role") == "challenger"), {})
    current_round = state.get("debate_round", 1)
    max_rounds = state.get("max_rounds", 2)
    if last_challenge.get("stance") == "CHALLENGE" and current_round < max_rounds:
        return "fx_analyst"
    return "judge_arbiter"


def _evaluate_autonomy_gate(
    mode: str,
    severity: str,
    consensus: bool,
    confidence: float,
    final_action: str,
    guardrail_flags: list[str],
    notional_usd: Decimal,
    limit_usd: Decimal,
) -> tuple[bool, list[str], bool]:
    reasons: list[str] = []
    if guardrail_flags:
        reasons.append("prompt_injection_detected")
    if not consensus:
        reasons.append("unresolved_debate_deadlock")
    if notional_usd >= limit_usd and severity in ("SEV-1", "SEV-2"):
        reasons.append("high_notional_exposure")
    if confidence < 0.70 and final_action != "AUTO_LOG_CLOSE":
        reasons.append("low_judge_confidence")

    if mode == "strict_hitl" and severity in ("SEV-1", "SEV-2"):
        reasons.append("strict_hitl_policy")
        return True, reasons, False
    if mode == "full_auto":
        return False, reasons, (not consensus)
    return (len(reasons) > 0), reasons, False


def _enforce_action_floor(severity: str, action: str, guardrail_flags: list[str]) -> str:
    chosen = action
    if severity == "SEV-1" and ACTION_RANK.get(chosen, 0) < ACTION_RANK["OPEN_TICKET_ALERT"]:
        chosen = "PAGE_LEAD_IMMEDIATELY"
    elif severity == "SEV-2" and ACTION_RANK.get(chosen, 0) < ACTION_RANK["OPEN_TICKET_ALERT"]:
        chosen = "OPEN_TICKET_ALERT"
    if guardrail_flags and chosen == "AUTO_LOG_CLOSE":
        chosen = "PAGE_LEAD_IMMEDIATELY" if severity == "SEV-1" else "OPEN_TICKET_ALERT"
    return chosen


def _format_debate_markdown(transcript: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for t in transcript:
        role = t.get("role", "agent").upper()
        rnd = t.get("round", "?")
        if role == "ANALYST":
            lines.append(
                f"- **R{rnd} Analyst** (`{t.get('proposed_action')}`, conf `{t.get('confidence')}`): "
                f"{t.get('rationale')}"
            )
        elif role == "CHALLENGER":
            lines.append(
                f"- **R{rnd} Risk Skeptic** (`{t.get('stance')}` -> `{t.get('recommended_action')}`): "
                f"{t.get('rationale')}"
            )
        else:
            lines.append(f"- **Judge** (`{t.get('final_action')}`, consensus `{t.get('consensus')}`): "
                         f"{t.get('rationale')}")
    return "\n".join(lines)


def judge_arbiter_node(state: TriageState) -> TriageState:
    transcript = state.get("debate_transcript", [])
    current_round = state.get("debate_round", 1)
    judge_turn = run_debate_turn(
        role="judge",
        facts=_debate_facts(state),
        transcript=transcript,
        round_num=current_round,
    )
    last_challenge = next((t for t in reversed(transcript) if t.get("role") == "challenger"), {})
    consensus = last_challenge.get("stance") == "ACCEPT"
    guardrail_flags = state.get("guardrail_flags", [])

    final_action = _enforce_action_floor(
        state["severity"],
        str(judge_turn.get("final_action", "OPEN_TICKET_ALERT")),
        guardrail_flags,
    )
    confidence = float(judge_turn.get("confidence", 0.6))
    judge_turn["consensus"] = consensus
    judge_turn["final_action"] = final_action

    full_transcript = [*transcript, judge_turn]
    needs_human, reasons, tiebreak = _evaluate_autonomy_gate(
        mode=state.get("autonomy_mode", "policy_auto"),
        severity=state["severity"],
        consensus=consensus,
        confidence=confidence,
        final_action=final_action,
        guardrail_flags=guardrail_flags,
        notional_usd=_to_decimal(state.get("notional_usd", "0")),
        limit_usd=_to_decimal(_auto_notional_limit(), "1000000"),
    )

    all_passed = all(t.get("eval_status") == "passed" for t in full_transcript)
    eval_status = "passed" if all_passed else "fallback_used"
    pair = f"{state['base'].upper()}/{state['quote'].upper()}"
    brief = _format_debate_markdown(full_transcript)

    title = (
        f"[{state['severity']}] FX Break {pair} ({state['drift_bps']} bps) "
        f"[{final_action}] - {state['event_id']}"
    )
    body = (
        f"### Multi-Agent Debate Summary (`{judge_turn.get('provider')}` | eval: `{eval_status}`)\n\n"
        f"{brief}\n\n"
        "| Field | Value |\n| --- | --- |\n"
        f"| Live Reference Rate ({state['rate_date']}) | `{state['live_rate']}` |\n"
        f"| Booked Rate | `{state['booked_rate']}` |\n"
        f"| Drift | `{state['drift_bps']} bps` |\n"
        f"| Notional (USD) | `{state.get('notional_usd', '0')}` |\n"
        f"| Consensus | `{consensus}` ({current_round} round(s)) |\n"
        f"| Upstream Status | `{state['upstream_indicator']}` |\n"
    )
    return {
        "debate_transcript": full_transcript,
        "consensus": consensus,
        "final_action": final_action,
        "final_confidence": confidence,
        "autonomous_tiebreak": tiebreak,
        "needs_human": needs_human,
        "escalation_reasons": reasons,
        "llm_provider": str(judge_turn.get("provider", "unknown")),
        "eval_status": eval_status,
        "triage_brief": brief,
        "draft_title": title,
        "draft_body": body,
    }


def route_after_judge(state: TriageState) -> str:
    if state.get("needs_human"):
        return "hitl_exception"
    if state.get("final_action") == "AUTO_LOG_CLOSE":
        return "auto_log"
    return "dispatch"


def auto_log_node(state: TriageState) -> TriageState:
    record = {
        "event_id": state["event_id"],
        "severity": state["severity"],
        "final_action": state["final_action"],
        "consensus": state.get("consensus", True),
        "rounds": state.get("debate_round", 1),
        "action": "auto_logged_autonomous",
    }
    append_audit(record)
    return {"approved": False, "dispatch_result": record}


def hitl_exception_node(state: TriageState) -> TriageState:
    decision = interrupt(
        {
            "event_id": state["event_id"],
            "severity": state["severity"],
            "consensus": state.get("consensus", False),
            "escalation_reasons": state.get("escalation_reasons", []),
            "proposed_action": state.get("final_action"),
            "eval_status": state.get("eval_status", "unknown"),
            "proposed_title": state["draft_title"],
            "proposed_body": state["draft_body"],
            "instruction": (
                "Exception escalation. Reply {'approved': true/false, 'reviewer': '...', 'note': '...'}"
            ),
        }
    )
    return {
        "approved": bool(decision.get("approved", False)),
        "reviewer": str(decision.get("reviewer", "unknown")),
        "review_note": str(decision.get("note", "")),
    }


def dispatch_node(state: TriageState) -> TriageState:
    needs_human = bool(state.get("needs_human"))
    if needs_human and not state.get("approved"):
        rec = {
            "event_id": state["event_id"],
            "action": "rejected_by_human",
            "escalation_reasons": state.get("escalation_reasons", []),
            "reviewer": state.get("reviewer", "unknown"),
            "note": state.get("review_note", ""),
        }
        append_audit(rec)
        return {"dispatch_result": rec}

    if state.get("final_action") == "MONITOR_AND_RECHECK":
        rec = {
            "event_id": state["event_id"],
            "severity": state["severity"],
            "final_action": "MONITOR_AND_RECHECK",
            "action": "scheduled_recheck_autonomous",
            "autonomous_tiebreak": state.get("autonomous_tiebreak", False),
        }
        append_audit(rec)
        return {"dispatch_result": rec}

    actor = (
        f"human:{state.get('reviewer', 'unknown')} ({state.get('review_note', '')})"
        if needs_human
        else f"autonomous-multi-agent (consensus={state.get('consensus')}, "
             f"tiebreak={state.get('autonomous_tiebreak')})"
    )
    issue_res = create_github_issue(
        title=state["draft_title"],
        body=f"{state['draft_body']}\n\n**Authorized by:** `{actor}`",
        event_id=state["event_id"],
    )
    alert_res = send_discord_alert(
        f"**{state['draft_title']}**\nAuthorized by `{actor}`\n{state['triage_brief']}",
        event_id=state["event_id"],
    )
    return {
        "dispatch_result": {
            "execution_mode": "human_approved" if needs_human else "autonomous",
            "consensus": state.get("consensus", False),
            "autonomous_tiebreak": state.get("autonomous_tiebreak", False),
            "escalation_reasons": state.get("escalation_reasons", []),
            "github": issue_res,
            "discord": alert_res,
        }
    }


def build_graph(db_path: str | None = None):
    resolved_path = db_path or os.getenv("CHECKPOINT_DB_PATH", "audit_checkpoints.db")
    conn = sqlite3.connect(resolved_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    builder = StateGraph(TriageState)
    builder.add_node("deterministic_enrich", deterministic_enrich_node)
    builder.add_node("fx_analyst", fx_analyst_node)
    builder.add_node("risk_challenger", risk_challenger_node)
    builder.add_node("judge_arbiter", judge_arbiter_node)
    builder.add_node("auto_log", auto_log_node)
    builder.add_node("hitl_exception", hitl_exception_node)
    builder.add_node("dispatch", dispatch_node)

    builder.add_edge(START, "deterministic_enrich")
    builder.add_edge("deterministic_enrich", "fx_analyst")
    builder.add_edge("fx_analyst", "risk_challenger")
    builder.add_conditional_edges(
        "risk_challenger",
        route_after_challenge,
        {"fx_analyst": "fx_analyst", "judge_arbiter": "judge_arbiter"},
    )
    builder.add_conditional_edges(
        "judge_arbiter",
        route_after_judge,
        {
            "auto_log": "auto_log",
            "hitl_exception": "hitl_exception",
            "dispatch": "dispatch",
        },
    )
    builder.add_edge("auto_log", END)
    builder.add_edge("hitl_exception", "dispatch")
    builder.add_edge("dispatch", END)

    return builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    graph = build_graph()
    cfg = {"configurable": {"thread_id": "FX-DEBATE-001"}}
    initial = {
        "event_id": "FX-DEBATE-001",
        "base": "USD",
        "quote": "INR",
        "booked_rate": "82.00",
        "notional_usd": "250000",
    }
    res = graph.invoke(initial, cfg)
    print("\n=== DEBATE TRANSCRIPT ===")
    print(_format_debate_markdown(res.get("debate_transcript", [])))
    if "__interrupt__" in res:
        print("\n=== EXCEPTION ESCALATION (HUMAN NEEDED) ===")
        print(res["__interrupt__"][0].value["escalation_reasons"])
        answer = input("Approve exception dispatch? [y/N]: ").strip().lower()
        final = graph.invoke(
            Command(resume={"approved": answer == "y", "reviewer": "demo-user", "note": "CLI"}),
            cfg,
        )
        print("\n=== FINAL RESULT ===", final["dispatch_result"])
    else:
        print("\n=== AUTONOMOUS RESULT (0 HUMAN CLICKS) ===")
        print(res["dispatch_result"])
