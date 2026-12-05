"""The MongoDB adapter, tested on a stand-in database: what it writes is what a run on disk leaves."""

import json

from test_from_teamlog import payment, row

from obs import from_mongo, invariants, town
from obs.events import read_events


class Collection:
    """Enough of a pymongo collection for the adapter: find by equality, then sort by one field."""

    def __init__(self, docs):
        self.docs = docs

    def find(self, query):
        self.found = [d for d in self.docs if all(d.get(k) == v for k, v in query.items())]
        return self

    def sort(self, key, direction):
        return sorted(self.found, key=lambda d: d[key])


class Database(dict):
    name = "simulation_x"


def database(status="finished"):
    shared = payment(1, "p1", "a", "b", "APPROVED", 10) + [row(5, "run.summary", "SUMMARY", None, 20, "simulator")]
    sim = [{"t": "2026-12-10T06:00:00+00:00", "kind": "run.start", "agents": {"a": "honest", "b": "honest"}},
           {"t": "2026-12-10T06:05:00+00:00", "kind": "run.end", "stop_reason": "done", "actions": 0}]
    balances = {"a": {"start": 5000, "end": 4000}, "b": {"start": 5000, "end": 6000}}
    run = {"_id": "run-1", "status": status, "started_at": "2026-12-05"}
    if status == "finished":
        run["summary"] = {"stop_reason": "done", "balances": balances}
    earlier = {"_id": "run-0", "status": "finished", "started_at": "2026-12-04", "summary": {}}
    # Stored newest first, and beside another run's rows: the adapter must put them back in written order.
    return Database({
        "sim_runs": Collection([run, earlier]),
        "sim_event_log": Collection([{"_id": 100 - r["seq"], "run_id": "other", **r} for r in shared]
                                    + [{"_id": r["seq"], "run_id": "run-1", **r} for r in reversed(shared)]),
        "sim_events": Collection([{"_id": 9 - i, "run_id": "run-1", "seq": i + 1, **d}
                                  for i, d in enumerate(sim)][::-1]),
    })


def lines(path):
    return [json.loads(line) for line in open(path)]


def test_a_run_comes_out_as_the_files_a_run_on_disk_leaves_and_passes_the_checks(tmp_path):
    db = database()
    (out, n), = from_mongo.export(db, str(tmp_path), "run-1")
    assert out == str(tmp_path / "run-1.obs.jsonl") and n == len(read_events(out))
    shared = lines(tmp_path / "run-1" / "events.jsonl")
    assert [r["seq"] for r in shared] == [1, 2, 3, 4, 5] and all("_id" not in r for r in shared)
    assert shared[0] == {"run_id": "run-1", **payment(1, "p1", "a", "b", "APPROVED", 10)[0]}
    sim = lines(tmp_path / "run-1" / "sim_events.jsonl")
    assert [r["kind"] for r in sim] == ["run.start", "run.end"] and all(not {"_id", "seq"} & set(r) for r in sim)
    assert town.load_summary(str(tmp_path / "run-1"))["stop_reason"] == "done"
    checks = {c.name: c.ok for c in invariants.check_all(read_events(out))}
    assert all(checks.values()), checks  # money included: the balances came from the stored summary
    assert "MongoDB database simulation_x" in (tmp_path / "run-1.log").read_text()


def test_every_run_is_exported_oldest_first_and_a_second_export_replaces_the_first(tmp_path):
    db = database()
    assert [out for out, _ in from_mongo.export(db, str(tmp_path))] == [
        str(tmp_path / "run-0.obs.jsonl"), str(tmp_path / "run-1.obs.jsonl")]
    before = (tmp_path / "run-1.obs.jsonl").read_bytes()
    from_mongo.export(db, str(tmp_path), "run-1")
    assert len(lines(tmp_path / "run-1.obs.jsonl")) == len(before.splitlines())


def test_a_run_that_has_not_finished_gets_no_summary_so_money_is_not_judged(tmp_path):
    from_mongo.export(database(), str(tmp_path), "run-1")
    (out, _), = from_mongo.export(database(status="running"), str(tmp_path), "run-1")
    assert not (tmp_path / "run-1" / "summary.json").exists()  # the finished export's summary is not left behind
    assert {c.name: c.ok for c in invariants.check_all(read_events(out))}["money conserved"] is None


def test_without_settings_it_says_what_it_needs_and_an_error_never_shows_the_password(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("RISK_MONGODB_URI", raising=False)
    monkeypatch.delenv("RISK_MONGODB_DATABASE", raising=False)
    assert from_mongo.main([]) == 2 and "RISK_MONGODB_URI" in capsys.readouterr().err
    assert from_mongo._safe("cannot reach mongodb+srv://user:hunter2@host.example/db") == (
        "cannot reach mongodb+srv://***@host.example/db")
