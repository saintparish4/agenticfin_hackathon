"""Simple local UI for the AgentCircuit risk demo.

    python scripts/ui.py            # then open http://127.0.0.1:9000

The page reads the audit log (JSONL). Refreshing never calls the pipeline or a model.

Backend: if MONGODB_URI and MONGODB_TEST_DATABASE are set, "Run demo" runs
scripts/demo.py --keep (MongoDB is the demo default), and the Database tab reads that one demo run LIVE
from MongoDB (read-only, scoped to the demo run recorded in <log>.run.json).
Without them it falls back to the in-memory demo and shows its end-of-run snapshot,
and the page says so. Use --memory to force the in-memory demo.

It binds to 127.0.0.1 only and has no authentication, so it is for local use.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from typing import Optional
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_dotenv_file(path: Path) -> None:
    """Read KEY=VALUE lines from .env into os.environ without overwriting existing values."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv_file(ROOT / ".env")

from agentcircuit.shared.observability import read_events  # noqa: E402

LOG = ROOT / "demo_events.jsonl"
_run_lock = threading.Lock()
FORCE_MEMORY = False
_mongo_repo = None
_mongo_lock = threading.Lock()


def mongo_configured() -> bool:
    test_db = os.environ.get("MONGODB_TEST_DATABASE", "")
    return bool(not FORCE_MEMORY and os.environ.get("MONGODB_URI") and test_db
                and test_db != os.environ.get("MONGODB_DATABASE"))


def get_mongo_repo():
    """One read-only-by-use connection to the TEST database, created on first use."""
    global _mongo_repo
    with _mongo_lock:
        if _mongo_repo is None:
            from agentcircuit.shared.database import (
                _mongo_uri, check_topology, create_mongo_client,
            )
            from agentcircuit.shared.repository import MongoRepository

            # Built directly so this process's environment is never modified.
            client = create_mongo_client(_mongo_uri())
            check_topology(client)
            _mongo_repo = MongoRepository(client, os.environ["MONGODB_TEST_DATABASE"])
        return _mongo_repo

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AgentCircuit risk demo</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --ink:#1c2430; --mute:#667085; --line:#e4e7ec;
          --ok:#067647; --okbg:#ecfdf3; --bad:#b42318; --badbg:#fef3f2; --hold:#b54708; --holdbg:#fffaeb; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#14181f; --card:#1c2230; --ink:#e8ecf3; --mute:#9aa4b5; --line:#2b3345;
            --ok:#6ce9a6; --okbg:#10291d; --bad:#fda29b; --badbg:#2e1513; --hold:#fec84b; --holdbg:#2b2110; } }
  * { box-sizing:border-box }
  body { margin:0; font:14px/1.45 system-ui,sans-serif; background:var(--bg); color:var(--ink) }
  header { display:flex; gap:12px; align-items:center; padding:14px 20px; border-bottom:1px solid var(--line);
           background:var(--card); position:sticky; top:0 }
  h1 { font-size:16px; margin:0; flex:1 }
  button { font:inherit; padding:7px 14px; border-radius:8px; border:1px solid var(--line);
           background:var(--ink); color:var(--card); cursor:pointer }
  button.ghost { background:transparent; color:var(--ink) }
  button:disabled { opacity:.5; cursor:wait }
  main { max-width:1100px; margin:0 auto; padding:18px 20px 40px; display:grid; gap:16px }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px }
  .card h2 { font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--mute); margin:0 0 10px }
  .checks { display:flex; flex-wrap:wrap; gap:8px }
  .pill { padding:4px 10px; border-radius:999px; font-size:13px; border:1px solid transparent }
  .pass { color:var(--ok); background:var(--okbg) } .fail { color:var(--bad); background:var(--badbg) }
  .stats { display:flex; gap:10px; flex-wrap:wrap }
  .stat { flex:1; min-width:120px; padding:10px 12px; border:1px solid var(--line); border-radius:10px }
  .stat b { display:block; font-size:22px }
  table { width:100%; border-collapse:collapse }
  th { text-align:left; color:var(--mute); font-weight:500; font-size:12px; padding:6px 8px; border-bottom:1px solid var(--line) }
  td { padding:8px; border-bottom:1px solid var(--line); vertical-align:top }
  tr.row { cursor:pointer } tr.row:hover td { background:var(--bg) } tr.sel td { background:var(--bg) }
  .tag { padding:2px 8px; border-radius:6px; font-size:12px; font-weight:600 }
  .APPROVED { color:var(--ok); background:var(--okbg) } .REJECTED { color:var(--bad); background:var(--badbg) }
  .HELD { color:var(--hold); background:var(--holdbg) }
  .mono { font-family:ui-monospace,monospace; font-size:12px } .mute { color:var(--mute) }
  .num { text-align:right; font-variant-numeric:tabular-nums }
  .trace li { margin:0 0 6px } .trace { padding-left:18px; margin:0 }
  .empty { color:var(--mute); padding:18px 0; text-align:center }
  #msg { color:var(--mute); font-size:13px }
  [hidden] { display:none !important }
  nav { display:flex; gap:6px }
  .colls { display:flex; flex-wrap:wrap; gap:6px; margin:10px 0 }
  button.coll { background:transparent; color:var(--ink); padding:4px 10px; font-size:13px }
  button.coll.on { background:var(--ink); color:var(--card) }
  textarea { width:100%; min-height:90px; resize:vertical; font:inherit; padding:9px 10px;
             color:var(--ink); background:var(--bg); border:1px solid var(--line); border-radius:8px }
</style></head>
<body>
<header>
  <h1>AgentCircuit risk demo</h1>
  <nav><button id="tab-pay">Payments</button><button class="ghost" id="tab-inv">Investigations</button><button class="ghost" id="tab-db">Database</button></nav>
  <span id="msg"></span>
  <button class="ghost" id="refresh">Refresh</button>
  <select id="role" title="Investigator role"><option value="user">User</option><option value="admin">Admin</option></select>
  <select id="model" title="Investigation engine"><option value="dspy">DSPy ReAct (live)</option><option value="deepseek">LangGraph + DeepSeek (live)</option><option value="mock">LangGraph + mock (offline)</option></select>
  <button id="run">Run demo</button>
</header>
<main id="view-pay">
  <section class="card"><h2>Checks recomputed from the log</h2><div class="checks" id="checks"></div></section>
  <section class="card"><h2>Overview</h2><div class="stats" id="stats"></div></section>
  <section class="card"><h2>Payments (click one for its trace)</h2><div id="txs"></div></section>
  <section class="card"><h2>Trace</h2><div id="trace" class="empty">Select a payment.</div></section>
</main>
<main id="view-inv" hidden>
  <section class="card"><h2>Investigation description</h2>
    <textarea id="description" maxlength="2000" placeholder="Describe what happened, concerns to examine, or useful case context. DSPy treats this as untrusted context and verifies claims with tools."></textarea>
  </section>
  <section class="card"><h2>Investigations (held payments)</h2><div id="invs" class="empty">Loading...</div></section>
</main>
<main id="view-db" hidden>
  <section class="card"><h2>Database (read-only)</h2><div id="dbview" class="empty">Loading...</div></section>
</main>
<script>
const $ = id => document.getElementById(id);
const money = c => c == null ? "" : "$" + (c / 100).toLocaleString(undefined, {minimumFractionDigits: 2});
function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k === "class" ? e.className = v : e[k] = v;
  for (const k of kids) e.append(k);
  return e;
}
let selected = null;

async function load() {
  const res = await fetch("/api/state"); const s = await res.json();
  $("checks").replaceChildren(...(s.checks.length ? s.checks.map(c =>
    el("span", {class: "pill " + (c.ok ? "pass" : "fail"), textContent: (c.ok ? "PASS  " : "FAIL  ") + c.name}))
    : [el("span", {class: "mute", textContent: "No events yet. Click Run demo."})]));
  $("stats").replaceChildren(...s.stats.map(x =>
    el("div", {class: "stat"}, el("b", {textContent: x.value}), el("span", {class: "mute", textContent: x.label}))));
  if (!s.transactions.length) { $("txs").replaceChildren(el("div", {class: "empty", textContent: "No payments recorded."})); return; }
  const head = el("tr", {}, ...["Payment", "From", "To", "Amount", "Outcome", "Rule", "Why"].map(h =>
    el("th", {textContent: h, className: h === "Amount" ? "num" : ""})));
  const rows = s.transactions.map(t => {
    const tr = el("tr", {class: "row" + (t.id === selected ? " sel" : "")},
      el("td", {class: "mono", textContent: t.id.slice(0, 12)}),
      el("td", {textContent: t.sender}), el("td", {textContent: t.receiver}),
      el("td", {class: "num", textContent: money(t.amount_cents)}),
      el("td", {}, el("span", {class: "tag " + t.final, textContent: t.final}),
         t.final !== t.initial ? el("span", {class: "mute", textContent: "  (was " + t.initial + ")"}) : ""),
      el("td", {class: "mono", textContent: t.rule || ""}),
      el("td", {class: "mute", textContent: t.reasons.join(", ")}));
    tr.onclick = () => { selected = t.id; load(); showTrace(t.id); };
    return tr;
  });
  $("txs").replaceChildren(el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows)));
  if (selected) showTrace(selected);
  loadInvestigations();
}

async function loadInvestigations() {
  const res = await fetch("/api/investigations"); const d = await res.json();
  if (d.error) { $("invs").className = "empty"; $("invs").textContent = d.error; return; }
  if (!d.count) { $("invs").className = "empty"; $("invs").textContent = "No investigations yet. Click Run demo."; return; }
  $("invs").className = "";
  const banner = el("div", {class: "mute", textContent: d.live
    ? "LIVE from MongoDB database " + d.database + " | run " + d.run_id + " | read-only"
    : "From the audit log (in-memory run)"});
  const detail = d.investigations.filter(i => i.summary).map(i => el("details", {},
    el("summary", {textContent: (i.transaction_id || "").slice(0, 12) + ": " + (i.recommendation || "") + " | " + i.evidence.length + " evidence"}),
    el("p", {textContent: i.summary}),
    el("ul", {}, ...i.findings.map(f => el("li", {textContent: f.pattern + ": " + (f.statement || "") + "  [" + f.policy_ids.join(", ") + "]"}))),
    i.validation_errors.length ? el("p", {class: "mute", textContent: "validation errors: " + i.validation_errors.join("; ")}) : ""));
  const head = el("tr", {}, ...["Payment", "Tools called", "Report", "Recommendation", "Enforcement", "Verified patterns"].map(h =>
    el("th", {textContent: h})));
  const rows = d.investigations.map(i => el("tr", {},
    el("td", {class: "mono", textContent: (i.transaction_id || "").slice(0, 12)}),
    el("td", {class: "mute", textContent: i.live_tools_note || i.tools.map(t => t.tool + (t.decision === "COMPLETED" ? "" : " (" + t.decision + ")")).join(", ")}),
    el("td", {}, el("span", {class: "tag " + (i.status === "COMPLETE" ? "APPROVED" : ""), textContent: i.status || "NONE"})),
    el("td", {textContent: i.recommendation || ""}),
    el("td", {}, el("span", {class: "tag " + (i.enforcement === "REJECT" ? "REJECTED" : "HELD"), textContent: i.enforcement || ""}),
       el("span", {class: "mute", textContent: "  " + (i.enforcement_reason || "")})),
    el("td", {class: "mono", textContent: (i.verified_patterns || []).join(", ")})));
  $("invs").replaceChildren(banner, el("div", {style: "overflow:auto"}, el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows))), ...detail);
}

async function showTrace(id) {
  const res = await fetch("/api/trace?transaction_id=" + encodeURIComponent(id)); const t = await res.json();
  $("trace").className = "";
  $("trace").replaceChildren(el("ol", {class: "trace"}, ...t.events.map(e =>
    el("li", {}, el("b", {textContent: e.event_type}), "  ",
       el("span", {class: "tag " + (["APPROVED","REJECTED","HELD"].includes(e.decision) ? e.decision : ""), textContent: e.decision}),
       el("span", {class: "mute", textContent: "  " + e.reason_code + (e.rule_id ? "  " + e.rule_id : "") +
         (e.attempt ? "  attempt " + e.attempt : "") + (e.reason ? " : " + e.reason : "")})))));
}

let dbData = null, dbColl = null;
const cell = v => v === null || v === undefined ? "" : (typeof v === "object" ? JSON.stringify(v) : String(v));

async function loadDb() {
  const res = await fetch("/api/db"); dbData = await res.json(); renderDb();
}

function renderDb() {
  const box = $("dbview");
  if (!dbData || !dbData.exists) {
    box.className = "empty";
    box.replaceChildren(dbData && dbData.error ? dbData.error : "No database data yet. Click Run demo."); return;
  }
  box.className = "";
  const names = Object.keys(dbData.collections);
  if (!dbColl || !names.includes(dbColl)) dbColl = names[0];
  const buttons = names.map(n => {
    const b = el("button", {class: "coll" + (n === dbColl ? " on" : ""), textContent: n + " (" + dbData.collections[n].length + ")"});
    b.onclick = () => { dbColl = n; renderDb(); };
    return b;
  });
  const docs = dbData.collections[dbColl] || [];
  const cols = [];
  for (const d of docs) for (const k of Object.keys(d)) if (!cols.includes(k)) cols.push(k);
  const head = el("tr", {}, ...cols.map(c => el("th", {textContent: c})));
  const rows = docs.map(d => el("tr", {}, ...cols.map(c => {
    const t = cell(d[c]);
    return el("td", {class: "mono", textContent: t.length > 90 ? t.slice(0, 90) + "..." : t, title: t});
  })));
  const source = dbData.live
    ? "LIVE from MongoDB database " + dbData.database + " | run " + dbData.run_id + " | read-only"
    : "IN-MEMORY snapshot (not MongoDB) | run " + dbData.run_id + " | taken when the demo finished";
  box.replaceChildren(
    el("div", {class: "mute", textContent: source}),
    el("div", {class: "colls"}, ...buttons),
    el("div", {style: "overflow:auto"}, el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows))));
}

const TABS = ["pay", "inv", "db"];
function tab(name) {
  for (const t of TABS) { $("view-" + t).hidden = t !== name; $("tab-" + t).className = t === name ? "" : "ghost"; }
}
for (const t of TABS) $("tab-" + t).onclick = () => tab(t);
$("refresh").onclick = () => { load(); loadDb(); };
$("run").onclick = async () => {
  $("run").disabled = true; $("msg").textContent = "Running demo...";
  try {
    const model = $("model").value, role = $("role").value, description = $("description").value.trim();
    const qs = new URLSearchParams({model, role, description});
    const r = await fetch("/api/run?" + qs, {method: "POST"}); const j = await r.json();
    $("msg").textContent = j.ok ? "Demo finished (" + j.backend + ", " + model + ")." : "Demo failed: " + j.error;
    selected = null; $("trace").className = "empty"; $("trace").textContent = "Select a payment.";
    await load(); await loadDb();
  } finally { $("run").disabled = false; }
};
load(); loadDb();
</script></body></html>
"""


def build_state(path: Path) -> dict:
    events = list(read_events(path))
    txs: dict[str, dict] = {}
    for e in events:
        tid = e.get("transaction_id")
        if not tid:
            continue
        if e["event_type"] == "risk.decision":
            data = e.get("data", {})
            txs[tid] = {
                "id": tid, "sender": e.get("sender_id"), "receiver": e.get("receiver_id"),
                "amount_cents": e.get("amount_cents"), "initial": e["decision"], "final": e["decision"],
                "rule": e.get("rule_id"), "reasons": data.get("reason_codes", []), "at": e["recorded_at_ns"],
            }
        elif e["event_type"] == "risk.resolution" and tid in txs:
            txs[tid].update(final=e["decision"], rule=e.get("rule_id") or txs[tid]["rule"])
    rows = sorted(txs.values(), key=lambda t: t["at"])

    terminal: dict[str, int] = {}
    for e in events:
        if e.get("terminal"):
            terminal[e["transaction_id"]] = terminal.get(e["transaction_id"], 0) + 1
    received = {e["transaction_id"] for e in events if e["event_type"] == "transaction.received"}
    decided = {e["transaction_id"] for e in events if e["event_type"] == "risk.decision"}
    held_ids = {t["id"] for t in rows if t["initial"] == "HELD"}
    transfers = {e["transaction_id"] for e in events if e["event_type"] == "ledger.transfer"}
    checks = [] if not events else [
        {"name": "each transaction has at most one final decision", "ok": all(v == 1 for v in terminal.values())},
        {"name": "every received transaction got a decision", "ok": received == decided},
        {"name": "held payments moved no money", "ok": not (held_ids & transfers)},
        {"name": "no held payment was ever approved", "ok": not any(t["final"] == "APPROVED" for t in rows if t["id"] in held_ids)},
    ]
    count = lambda s: sum(1 for t in rows if t["final"] == s)  # noqa: E731
    stats = [
        {"label": "payments", "value": len(rows)}, {"label": "approved", "value": count("APPROVED")},
        {"label": "rejected", "value": count("REJECTED")}, {"label": "held", "value": count("HELD")},
        {"label": "audit events", "value": len(events)},
    ]
    return {"checks": checks, "stats": stats, "transactions": rows}


def build_trace(path: Path, transaction_id: str) -> dict:
    events = [e for e in read_events(path) if e.get("transaction_id") == transaction_id]
    events.sort(key=lambda e: (e["recorded_at_ns"], e["pid"], e["seq"]))
    keep = ("event_type", "decision", "reason_code", "reason", "rule_id", "attempt")
    return {"events": [{k: e.get(k) for k in keep} for e in events]}


def build_db(path: Path) -> dict:
    """Live read of the kept demo run from MongoDB when available, else the snapshot."""
    pointer = Path(str(path) + ".run.json")
    if mongo_configured() and pointer.exists():
        try:
            run = json.loads(pointer.read_text())["run_id"]
            if not run.startswith("demo-"):  # never read anything but a demo run
                raise ValueError("not a demo run")
            repo = get_mongo_repo()
            from agentcircuit.shared.repository import COLLECTIONS

            cols = {}
            for coll in sorted(COLLECTIONS):
                rows = [r["data"] for r in repo._db[coll].find({"simulation_run_id": run}).limit(500)]
                if rows:
                    cols[coll] = rows
            return {"exists": True, "live": True, "backend": "mongodb", "run_id": run,
                    "database": repo._db.name, "collections": cols}
        except Exception as exc:  # report, never fall back silently to a different source
            return {"exists": False, "live": True, "collections": {},
                    "error": "live MongoDB read failed: " + (getattr(exc, "code", None) or type(exc).__name__)}
    snap = Path(str(path) + ".db.json")
    try:
        data = json.loads(snap.read_text())
    except (OSError, json.JSONDecodeError):
        return {"exists": False, "collections": {}}
    data["exists"] = True
    data["live"] = False
    return data


def build_investigations_db(path: Path) -> Optional[dict]:
    """Live read of the kept demo run's investigations and evidence from MongoDB (read-only)."""
    pointer = Path(str(path) + ".run.json")
    if not (mongo_configured() and pointer.exists()):
        return None
    try:
        run = json.loads(pointer.read_text())["run_id"]
        if not run.startswith("demo-"):
            raise ValueError("not a demo run")
        db = get_mongo_repo()._db
        evidence = {d["data"]["evidence_id"]: d["data"]
                    for d in db["evidence"].find({"simulation_run_id": run}).limit(500)}
        rows = []
        for d in db["investigations"].find({"simulation_run_id": run}).limit(100):
            inv = d["data"]
            report = inv.get("report") or {}
            enf = inv.get("enforcement") or {}
            ev_ids = sorted(e for e, v in evidence.items() if v.get("investigation_id") == inv["investigation_id"])
            rows.append({
                "investigation_id": inv["investigation_id"], "transaction_id": inv["payment_id"],
                "status": inv.get("status"), "recommendation": report.get("recommendation"),
                "summary": report.get("summary"), "findings": report.get("findings", []),
                "validation_errors": inv.get("validation_errors", []),
                "enforcement": enf.get("action"), "enforcement_reason": enf.get("reason"),
                "verified_patterns": enf.get("verified_patterns", []),
                "evidence": [{"id": e, "source": evidence[e].get("source"), "status": evidence[e].get("status"),
                              "pattern": evidence[e].get("pattern"), "summary": evidence[e].get("summary")}
                             for e in ev_ids],
                "tools": [],
                "live_tools_note": ", ".join(sorted({e.split("-")[3] if e.count("-") > 3 else e for e in ev_ids})),
            })
        return {"investigations": rows, "count": len(rows), "live": True, "database": db.name, "run_id": run}
    except Exception as exc:  # report, never fall back silently to a different source
        return {"investigations": [], "count": 0, "live": True,
                "error": "live MongoDB read failed: " + (getattr(exc, "code", None) or type(exc).__name__)}


def build_investigations(path: Path) -> dict:
    live = build_investigations_db(path)
    if live is not None:
        return live
    return build_investigations_log(path)


def build_investigations_log(path: Path) -> dict:
    """Investigations from the audit log: tool calls, the report, and the enforcement outcome.

    Read-only. Investigation rows come from the same log the Payments tab uses, so
    nothing here calls the model or the pipeline."""
    by_inv: dict[str, dict] = {}
    for e in sorted(read_events(path), key=lambda e: (e["recorded_at_ns"], e["pid"], e["seq"])):
        inv_id = e.get("investigation_id")
        if not inv_id:
            continue
        row = by_inv.setdefault(inv_id, {"investigation_id": inv_id, "transaction_id": e.get("transaction_id"),
                                         "tools": [], "evidence_ids": [], "status": None, "recommendation": None,
                                         "stop_reason": None, "enforcement": None, "verified_patterns": []})
        t = e["event_type"]
        data = e.get("data", {})
        if t == "investigation.tool":
            row["tools"].append({"tool": data.get("tool"), "decision": e["decision"],
                                 "reason_code": e["reason_code"], "evidence_ids": data.get("evidence_ids", [])})
            row["evidence_ids"] += [i for i in data.get("evidence_ids", []) if i not in row["evidence_ids"]]
        elif t == "investigation.report":
            row["status"] = "COMPLETE" if e["decision"] == "INVESTIGATION_COMPLETE" else "INCOMPLETE"
            row["recommendation"] = data.get("recommendation")
            row["stop_reason"] = data.get("stop_reason")
        elif t == "enforcement.decision":
            row["enforcement"] = e["decision"]
            row["verified_patterns"] = data.get("verified_patterns", [])
            row["enforcement_reason"] = e.get("reason")
    rows = list(by_inv.values())
    return {"investigations": rows, "count": len(rows)}


def run_demo(path: Path, model: str = "mock", role: str = "user", description: str = "") -> dict:
    if role not in {"user", "admin"}:
        return {"ok": False, "error": "role must be user or admin"}
    if model not in {"mock", "deepseek", "dspy"}:
        return {"ok": False, "error": "unsupported investigator"}
    if len(description) > 2000:
        return {"ok": False, "error": "description is limited to 2000 characters"}
    if model == "deepseek" and not os.environ.get("LLM_MODEL"):
        return {"ok": False, "error": "deepseek needs LLM_MODEL in .env"}
    if model == "dspy" and not (os.environ.get("DSPY_MODEL") or os.environ.get("LLM_MODEL")):
        return {"ok": False, "error": "dspy needs DSPY_MODEL or LLM_MODEL in .env"}
    if not _run_lock.acquire(blocking=False):
        return {"ok": False, "error": "a demo run is already in progress"}
    try:
        cmd = [sys.executable, str(ROOT / "scripts" / "demo.py"), "--log", str(path), "--model", model]
        if description:
            cmd += ["--description", description]
        cmd += ["--keep"] if mongo_configured() else ["--memory"]
        proc = subprocess.run(  # fixed argument list; no request data reaches the command
            cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=180,
        )
        if proc.returncode != 0:
            return {"ok": False, "error": f"demo exited with code {proc.returncode}"}
        return {"ok": True, "backend": "mongodb" if mongo_configured() else "memory", "model": model, "role": role}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "demo timed out"}
    finally:
        _run_lock.release()


class Handler(BaseHTTPRequestHandler):
    log_path = LOG

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: dict, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        from urllib.parse import parse_qs, urlparse

        url = urlparse(self.path)
        if url.path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif url.path == "/api/state":
            self._json(build_state(self.log_path))
        elif url.path == "/api/db":
            self._json(build_db(self.log_path))
        elif url.path == "/api/investigations":
            self._json(build_investigations(self.log_path))
        elif url.path == "/api/trace":
            tid = parse_qs(url.query).get("transaction_id", [""])[0]
            self._json(build_trace(self.log_path, tid))
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?")[0] == "/api/run":
            from urllib.parse import parse_qs, urlparse

            query = parse_qs(urlparse(self.path).query)
            model = query.get("model", ["mock"])[0]
            role = query.get("role", ["user"])[0]
            description = query.get("description", [""])[0]
            self._json(run_demo(self.log_path, model, role, description))
        else:
            self._json({"error": "not found"}, 404)

    def log_message(self, *args) -> None:  # keep the terminal quiet
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--log", default=str(LOG))
    ap.add_argument("--memory", action="store_true", help="force the in-memory demo even if MongoDB is configured")
    args = ap.parse_args()
    global FORCE_MEMORY
    FORCE_MEMORY = args.memory
    Handler.log_path = Path(args.log)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"AgentCircuit UI on http://127.0.0.1:{args.port}  (log: {Handler.log_path})  Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
