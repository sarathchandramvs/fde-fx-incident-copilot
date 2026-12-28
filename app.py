import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

import connectors
from agent import build_graph

app = FastAPI(title="FDE FX Break & Incident Triage Copilot", version="1.0.0")
_graph = None

DEMO_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>FDE FX Break &amp; Incident Triage Copilot</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, sans-serif;
           background: #0f172a; color: #e2e8f0; margin: 0; padding: 2rem; }
    .wrap { max-width: 780px; margin: 0 auto; }
    .card { background: #1e293b; border: 1px solid #334155;
            border-radius: 12px; padding: 1.25rem; margin-bottom: 1rem; }
    h1 { margin: 0 0 0.4rem; font-size: 1.5rem; }
    .muted { color: #94a3b8; font-size: 0.92rem; }
    .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.75rem; }
    label { display: block; font-size: 0.8rem; color: #cbd5e1; margin-bottom: 0.25rem; }
    input { width: 100%; box-sizing: border-box; padding: 0.5rem; border-radius: 6px;
            border: 1px solid #475569; background: #0f172a; color: #f8fafc; }
    button { margin-top: 0.9rem; margin-right: 0.5rem; padding: 0.55rem 1rem; border: 0;
             border-radius: 8px; cursor: pointer; font-weight: 600; }
    .primary { background: #38bdf8; color: #0f172a; }
    .approve { background: #22c55e; color: #052e16; }
    .reject { background: #ef4444; color: #ffffff; }
    pre { white-space: pre-wrap; background: #0f172a; padding: 0.85rem;
          border-radius: 8px; border: 1px solid #334155; font-size: 0.85rem; }
    a { color: #38bdf8; margin-right: 1rem; text-decoration: none; font-size: 0.9rem; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>FDE FX Break &amp; Incident Triage Copilot</h1>
      <p class="muted">
        Deterministic Decimal drift math + live Frankfurter v2 &amp; GitHub Status feeds
        + LangGraph HITL approval gate (safe dry-run mode).
      </p>
      <a href="/docs">Open Swagger UI (/docs)</a>
      <a href="/health">Health (/health)</a>
      <a href="/audit">Audit Log (/audit)</a>
    </div>

    <div class="card">
      <h3>1. Simulate an FX Settlement Break</h3>
      <div class="grid">
        <div>
          <label for="eventId">Event ID</label>
          <input id="eventId" value="FX-DEMO-101" />
        </div>
        <div>
          <label for="booked">Booked Contract Rate</label>
          <input id="booked" value="82.00" />
        </div>
        <div>
          <label for="base">Base Currency</label>
          <input id="base" value="USD" />
        </div>
        <div>
          <label for="quote">Quote Currency</label>
          <input id="quote" value="INR" />
        </div>
      </div>
      <button class="primary" onclick="runTriage()">Run Triage Check</button>
    </div>

    <div id="hitlCard" class="card hidden">
      <h3>2. Human Approval Gate (Paused at LangGraph interrupt)</h3>
      <p id="hitlTitle" class="muted"></p>
      <pre id="hitlBody"></pre>
      <button class="approve" onclick="sendDecision(true)">Approve &amp; Dispatch (Dry-Run)</button>
      <button class="reject" onclick="sendDecision(false)">Reject Ticket</button>
    </div>

    <div id="resultCard" class="card hidden">
      <h3>Result</h3>
      <pre id="resultOut"></pre>
    </div>
  </div>

  <script>
    let activeThreadId = null;

    function showResult(obj) {
      document.getElementById("resultCard").classList.remove("hidden");
      document.getElementById("resultOut").textContent = JSON.stringify(obj, null, 2);
    }

    async function runTriage() {
      const eventId = document.getElementById("eventId").value.trim();
      const body = {
        event_id: eventId,
        base: document.getElementById("base").value.trim(),
        quote: document.getElementById("quote").value.trim(),
        booked_rate: document.getElementById("booked").value.trim(),
      };
      showResult({ status: "running..." });
      const resp = await fetch("/triage", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (data.status === "awaiting_approval") {
        activeThreadId = data.thread_id;
        const p = data.interrupt_payload;
        document.getElementById("hitlTitle").textContent = p.proposed_title;
        document.getElementById("hitlBody").textContent = p.proposed_body;
        document.getElementById("hitlCard").classList.remove("hidden");
      } else {
        document.getElementById("hitlCard").classList.add("hidden");
      }
      showResult(data);
    }

    async function sendDecision(approved) {
      if (!activeThreadId) return;
      const resp = await fetch("/approve/" + encodeURIComponent(activeThreadId), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          approved: approved,
          reviewer: "web-demo-reviewer",
          note: approved ? "Approved via demo UI" : "Rejected via demo UI",
        }),
      });
      const data = await resp.json();
      document.getElementById("hitlCard").classList.add("hidden");
      showResult(data);
    }
  </script>
</body>
</html>
"""


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


class BreakEvent(BaseModel):
    event_id: str = Field(..., examples=["FX-2026-101"])
    base: str = Field(default="USD", examples=["USD"])
    quote: str = Field(default="INR", examples=["INR"])
    booked_rate: str = Field(..., examples=["82.00"])
    notional_usd: str = Field(default="100000")


class ApprovalDecision(BaseModel):
    approved: bool
    reviewer: str = "demo-reviewer"
    note: str = ""


@app.get("/", response_class=HTMLResponse)
def demo_home() -> HTMLResponse:
    return HTMLResponse(content=DEMO_HTML)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "fde-fx-incident-copilot"}


@app.post("/triage")
def start_triage(event: BreakEvent) -> dict[str, Any]:
    cfg = {"configurable": {"thread_id": event.event_id}}
    existing = get_graph().get_state(cfg)
    if existing.values:
        raise HTTPException(
            status_code=409,
            detail=f"event_id '{event.event_id}' already exists; use a new event_id.",
        )
    res = get_graph().invoke(event.model_dump(), cfg)
    if "__interrupt__" in res:
        return {
            "status": "awaiting_approval",
            "thread_id": event.event_id,
            "interrupt_payload": res["__interrupt__"][0].value,
        }
    return {"status": "completed", "thread_id": event.event_id, "result": res.get("dispatch_result")}


@app.post("/approve/{thread_id}")
def approve_triage(thread_id: str, decision: ApprovalDecision) -> dict[str, Any]:
    cfg = {"configurable": {"thread_id": thread_id}}
    state = get_graph().get_state(cfg)
    if not state.values:
        raise HTTPException(status_code=404, detail="Unknown thread_id")
    if not state.next:
        raise HTTPException(status_code=409, detail="Thread already completed; cannot re-dispatch")
    res = get_graph().invoke(Command(resume=decision.model_dump()), cfg)
    return {"status": "dispatched", "thread_id": thread_id, "result": res.get("dispatch_result")}


@app.get("/audit")
def read_audit() -> list[dict[str, Any]]:
    path = connectors.AUDIT_LOG_PATH
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
