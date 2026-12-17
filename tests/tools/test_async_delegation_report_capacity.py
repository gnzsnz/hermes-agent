"""A dispatch the delegation ledger refuses for report capacity (``delegation_capacity``) is rejected before its runner
starts, and the refusal retracts nothing: the ledger wrote no row, so an earlier row of the same id must stay.
These tests write real rows into a temp ``state.db`` through the module's own persistence calls.
"""

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from agent.subagents import background as ad
from persistence.authority import coordination as coordination_spec


@pytest.fixture(autouse=True)
def home(tmp_path):
    ad._reset_for_tests()
    token = set_hermes_home_override(str(tmp_path))
    yield tmp_path
    reset_hermes_home_override(token)
    ad._reset_for_tests()


def _seed(delegation_id: str, goal: str) -> None:
    ad._persist_dispatch({"delegation_id": delegation_id, "session_key": "", "origin_ui_session_id": "ui-1",
                          "parent_session_id": "agent-1", "dispatched_at": 1.0, "goal": goal})


def _inflight_goals() -> dict:
    with ad._ledger() as store:
        return {row.delegation_id: row.task.get("goal") for row in store.coordination.list_inflight_delegations()}


def test_a_refused_dispatch_rejects_before_the_runner_and_keeps_the_same_id_row(monkeypatch):
    _seed("deleg-same", "earlier")
    _seed("deleg-other", "other")
    monkeypatch.setattr(coordination_spec, "DELEGATION_MAX_DURABLE_PENDING", 1)
    started = []

    def runner():
        started.append(True)
        return {"results": [], "total_duration_seconds": 0}

    handle = ad.dispatch_async_delegation_batch(
        goals=["g"], context=None, toolsets=None, role="leaf", model=None, session_key="", runner=runner,
        delegation_id="deleg-same", max_async_children=3)

    assert handle == {"status": "rejected", "reason": "reports_full", "error": ad._REPORTS_FULL_ERROR}
    assert started == [] and not ad._records, "the refused dispatch started work or kept its slot"
    assert _inflight_goals() == {"deleg-same": "earlier", "deleg-other": "other"}


def test_a_full_report_ledger_runs_the_batch_inline_with_its_own_note(monkeypatch):
    """The pool has room but the ledger still owes earlier reports: the call runs inline, and its note says the
    results must reach the chat first instead of advising a bigger pool (no pool setting frees a report slot)."""
    import json
    from types import SimpleNamespace

    from agent.subagents import batch as batch_mod
    _seed("deleg-earlier", "earlier")
    monkeypatch.setattr(coordination_spec, "DELEGATION_MAX_DURABLE_PENDING", 1)
    ran = []
    # Only the child run and the parent's stop wiring are stubbed: the dispatch and its ledger refusal are real.
    monkeypatch.setattr(batch_mod, "_resolve_async_wake_sid", lambda *args, **kwargs: "")
    monkeypatch.setattr(batch_mod, "_execute_and_aggregate",
                        lambda unit, **kwargs: ran.append(unit) or {"results": [{"status": "completed"}]})
    monkeypatch.setattr(batch_mod, "_detach_child", lambda parent, child: None)
    monkeypatch.setattr(batch_mod, "_attach_child", lambda parent, child: None)
    call = batch_mod._Batch(
        task_list=[{"goal": "g"}], children=[(0, {"goal": "g"}, SimpleNamespace(model="m"))],
        parent_agent=SimpleNamespace(session_id="agent-1"), creds={"model": None}, context=None, top_role="leaf",
        max_children=3, live_deleg_id=None, live_writers=[], live_paths=[], origin_wake_sid="",
        origin_ui_session_id="ui-1", origin_owner_transport=None, origin_owner_session_record=None,
        origin_session_history_delivery=False, overall_start=0.0)

    result = json.loads(batch_mod._dispatch_background(call))

    assert ran == [call], "the refused call did not run inline"
    assert result["note"] == batch_mod._SYNC_FALLBACK_NOTES["reports_full"]
    assert "Raise" not in result["note"], "a full report ledger was answered with the pool's remedy"


def test_a_unit_refused_mid_call_runs_inline_without_a_retry_promise_or_a_running_count(monkeypatch):
    """``independent_completions`` on, two tasks, one free report slot: the first unit is admitted and the
    second is refused ``reports_full`` and runs inline. The inline child carries no unit id (no ledger row
    exists for it, so nothing could ever schedule the auto-resume a unit id promises), and the handle counts
    and names only the admitted unit, as the ledger does."""
    import json
    import threading
    import time
    from types import SimpleNamespace

    from agent.subagents import batch as batch_mod
    from agent.subagents import config as config_mod
    monkeypatch.setattr(coordination_spec, "DELEGATION_MAX_DURABLE_PENDING", 1)
    monkeypatch.setattr(config_mod, "_get_independent_completions", lambda: True)
    inline_unit_ids, running = [], threading.Event()

    def run(unit, **kwargs):  # the async runner passes honor_parent_interrupt=False; the inline run does not
        if kwargs.get("honor_parent_interrupt") is False:
            running.wait(10)
        else:
            inline_unit_ids.extend(getattr(c, "_delegation_unit_id", None) for _, _, c in unit.children)
        return {"results": [{"status": "completed", "task_index": i} for i, _, _ in unit.children]}
    monkeypatch.setattr(batch_mod, "_resolve_async_wake_sid", lambda *args, **kwargs: "")
    monkeypatch.setattr(batch_mod, "_execute_and_aggregate", run)
    monkeypatch.setattr(batch_mod, "_detach_child", lambda parent, child: None)
    monkeypatch.setattr(batch_mod, "_attach_child", lambda parent, child: None)
    tasks = [{"goal": "a"}, {"goal": "b"}]
    call = batch_mod._Batch(
        task_list=tasks, children=[(i, t, SimpleNamespace(model="m", _subagent_id=f"sub-{i}")) for i, t in enumerate(tasks)],
        parent_agent=SimpleNamespace(session_id="agent-1"), creds={"model": None}, context=None, top_role="leaf",
        max_children=3, live_deleg_id="call", live_writers=[], live_paths=[], origin_wake_sid="",
        origin_ui_session_id="ui-1", origin_owner_transport=None, origin_owner_session_record=None,
        origin_session_history_delivery=False, overall_start=0.0)

    try:
        result = json.loads(batch_mod._dispatch_background(call))
        ledger = sorted(_inflight_goals())
    finally:
        running.set()
        deadline = time.monotonic() + 10  # the admitted unit's worker finishes before the home is torn down
        while any(r.get("status") in ad._ACTIVE_STATES for r in list(ad._records.values())) and time.monotonic() < deadline:
            time.sleep(0.01)

    assert inline_unit_ids == [None], "the inline child kept a unit id no ledger row backs"
    assert ledger == ["call-1"]
    assert (result["count"], [u["delegation_id"] for u in result["units"]]) == (1, ledger)
    assert result["subagent_ids"] == ["sub-0"] and result["delegation_id"] == "call"
    assert [r["task_index"] for r in result["inline_results"]] == [1]
