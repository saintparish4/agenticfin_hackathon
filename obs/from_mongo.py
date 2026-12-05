"""Adapter: a simulator run kept in MongoDB -> the run files the dashboard reads.

    python -m obs.from_mongo                        # every run in RISK_MONGODB_DATABASE
    python -m obs.from_mongo --run sim2-town-200    # one run
    python -m obs.from_mongo --database simulation_2

A simulator run started with --db mongodb keeps its own data in three
collections of its database (agentcircuit/simulator/store.py): sim_event_log
is a mirror of the shared event log, sim_events is the simulator's own log,
and sim_runs holds the run's summary. This writes them back as the files a
run on disk leaves behind,

    runs/<run id>/events.jsonl  sim_events.jsonl  summary.json

and then hands that directory to obs.from_teamlog. A run from the database so
reaches the dashboard through the same adapter as a run from disk, and every
page (the town page reads sim_events.jsonl, the checks read summary.json)
shows it with no change of its own.

Needs RISK_MONGODB_URI and RISK_MONGODB_DATABASE, the risk service's own
settings, from the environment or from ./.env. Nothing here imports the
pipeline or the simulator.

Rules this file keeps:
- It only reads the database: three finds per run and one on sim_runs.
- Nothing is made up and nothing is left out. A row loses the _id MongoDB gave
  it, and a sim_events row also the seq the store numbered it with. Every
  other field is written as stored.
- Order is the order the rows were written in: _id for the shared log, which
  is what file order was, and seq for the simulator's log. obs.from_teamlog
  judges clock steps against that order, so the rows are not sorted by time.
- A snapshot, not a follower. A run still marked "running" has no summary yet,
  so no summary.json is written and the dashboard reports it as it does any
  run that has not ended. Run this again to pick up the rest.
- The connection string is never printed, in a message or in an error.

Each run also gets runs/<run id>.log, one line saying which database it came
from and when, which is what the dashboard's debug page prints as that run's
process output.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

from obs import from_teamlog

RUNS, EVENTS, TEAM = "sim_runs", "sim_events", "sim_event_log"  # the names in agentcircuit/simulator/store.py


def shared_row(doc: dict) -> dict:
    """One sim_event_log document as the events.jsonl line it mirrors."""
    return {k: v for k, v in doc.items() if k != "_id"}


def sim_row(doc: dict) -> dict:
    """One sim_events document as the sim_events.jsonl line the simulator wrote."""
    return {k: v for k, v in doc.items() if k not in ("_id", "seq")}


def _write(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, default=str) + "\n" for r in rows)


def export_run(db, run: dict, runs_dir: str) -> tuple[str, int]:
    """Write one run's files under runs_dir and convert them. Returns (the run log's path, events in it)."""
    run_id = run["_id"]
    run_dir = os.path.join(runs_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    shared = [shared_row(d) for d in db[TEAM].find({"run_id": run_id}).sort("_id", 1)]
    sim = [sim_row(d) for d in db[EVENTS].find({"run_id": run_id}).sort("seq", 1)]
    _write(os.path.join(run_dir, "events.jsonl"), shared)
    _write(os.path.join(run_dir, "sim_events.jsonl"), sim)
    summary = os.path.join(run_dir, "summary.json")
    if run.get("summary") is not None:
        with open(summary, "w", encoding="utf-8") as fh:
            json.dump(run["summary"], fh, indent=2, default=str)
    elif os.path.exists(summary):
        os.remove(summary)  # left by an earlier export of another run with this id
    out = run_dir + ".obs.jsonl"
    if os.path.exists(out):
        os.remove(out)  # a derived file, as in obs.from_teamlog: a re-export replaces it
    n = from_teamlog.export(run_dir, out)
    with open(run_dir + ".log", "w", encoding="utf-8") as fh:
        fh.write(f"obs.from_mongo: run {run_id} copied from MongoDB database {db.name} at "
                 f"{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}: status {run.get('status')}, "
                 f"{len(shared)} shared-log rows, {len(sim)} simulator rows. It was not run on this machine.\n")
    return out, n


def export(db, runs_dir: str, run_id: str | None = None) -> list[tuple[str, int]]:
    """Every run in the database, oldest first, or the one named. Oldest first leaves the newest run's
    log the newest file, which is the one the dashboard opens."""
    runs = list(db[RUNS].find({"_id": run_id} if run_id else {}).sort("started_at", 1))
    return [export_run(db, run, runs_dir) for run in runs]


def _dotenv(path: str = ".env") -> None:
    """KEY=VALUE lines into os.environ, without replacing a value that is already set."""
    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return
    for line in lines:
        key, eq, value = line.strip().partition("=")
        if eq and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _safe(text: str) -> str:
    """An error message with any connection string's user and password removed."""
    return re.sub(r"(mongodb(?:\+srv)?://)[^@/\s]*@", r"\1***@", text)


def main(argv: list[str] | None = None) -> int:
    _dotenv()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--database", default=os.environ.get("RISK_MONGODB_DATABASE", ""),
                   help="default: RISK_MONGODB_DATABASE")
    p.add_argument("--run", help="one run id; default: every run in the database")
    p.add_argument("--runs-dir", default=os.environ.get("OBS_RUNS_DIR", "runs"), help="default: OBS_RUNS_DIR or runs")
    a = p.parse_args(argv)
    uri = os.environ.get("RISK_MONGODB_URI", "")
    if not uri or not a.database:
        print("obs.from_mongo needs RISK_MONGODB_URI and RISK_MONGODB_DATABASE (or --database)", file=sys.stderr)
        return 2
    try:
        from pymongo import MongoClient

        client = MongoClient(uri, serverSelectionTimeoutMS=10000)
        done = export(client[a.database], a.runs_dir, a.run)
    except Exception as exc:  # whatever went wrong, the caller gets one line and no connection string
        print(f"obs.from_mongo: {type(exc).__name__}: {_safe(str(exc))[:500]}", file=sys.stderr)
        return 1
    for out, n in done:
        print(out, n, "events")
    if not done:
        print(f"obs.from_mongo: no simulator run{' ' + a.run if a.run else ''} in database {a.database}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
