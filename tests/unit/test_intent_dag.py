"""Unit tests for EpisodicIntentDAG and Pre/Post-Pause IntentReconciler."""

from __future__ import annotations

import pytest

from services.agent_core.memory.intent_dag import IntentDAGManager
from services.agent_core.memory.intent_reconciler import IntentReconciler
from services.agent_core.schemas import IntentStatus, ReconciliationOp


@pytest.mark.asyncio
async def test_pause_contradiction_supersedes_and_stacks_pending_intent() -> None:
    dag = IntentDAGManager(session_id="sess_092a")
    reconciler = IntentReconciler(use_remote_llm=False)

    # Pre-pause partial utterance
    r1 = await reconciler.reconcile(dag, "", "Check the logs for node A", timestamp_ms=1732801190000)
    assert r1[0].operation == ReconciliationOp.NEW_INTENT

    # Post-pause contradiction + stacked secondary intent from blueprint Section 1.2 / 4.3
    r2 = await reconciler.reconcile(
        dag,
        "Check the logs for node A",
        "wait, actually check node B first, and also give me the memory stats",
        timestamp_ms=1732801193200,
    )
    assert r2[0].operation == ReconciliationOp.SUPERSEDE
    assert r2[0].cancelled_intent_ids == ["int_01"]
    assert r2[1].operation == ReconciliationOp.APPEND_QUEUE

    snap = dag.snapshot()
    assert len(snap.nodes) == 3

    n1, n2, n3 = snap.nodes
    assert n1.status == IntentStatus.SUPERSEDED
    assert n1.superseded_by == "int_02"
    assert n2.status == IntentStatus.ACTIVE
    assert n2.priority == 1
    assert n2.entities["target_node"] == "node_b"
    assert n3.status == IntentStatus.PENDING
    assert n3.priority == 2
    assert n3.depends_on == ["int_02"]
    assert n3.entities["action"] == "get_memory_stats"

    # Resolving int_02 automatically promotes int_03 to ACTIVE
    promoted = dag.resolve_intent("int_02")
    assert promoted is not None
    assert promoted.intent_id == "int_03"
    assert promoted.status == IntentStatus.ACTIVE


@pytest.mark.asyncio
async def test_pause_refinement_merges_constraints_without_duplicating_node() -> None:
    dag = IntentDAGManager(session_id="sess_merge")
    reconciler = IntentReconciler(use_remote_llm=False)

    await reconciler.reconcile(dag, "", "Book a flight to Delhi", timestamp_ms=1000)
    res = await reconciler.reconcile(dag, "Book a flight to Delhi", "for next Tuesday morning", timestamp_ms=2000)

    assert res[0].operation == ReconciliationOp.MERGE
    snap = dag.snapshot()
    assert len(snap.nodes) == 1
    assert snap.nodes[0].status == IntentStatus.ACTIVE
    assert snap.nodes[0].entities["destination"] == "Delhi"
    assert snap.nodes[0].entities["time_constraint"] == "next Tuesday morning"


@pytest.mark.asyncio
async def test_deploy_staging_to_prod_contradiction() -> None:
    dag = IntentDAGManager(session_id="sess_deploy")
    reconciler = IntentReconciler(use_remote_llm=False)

    await reconciler.reconcile(dag, "", "Deploy to staging")
    res = await reconciler.reconcile(dag, "Deploy to staging", "actually push straight to prod")

    assert res[0].operation == ReconciliationOp.SUPERSEDE
    snap = dag.snapshot()
    assert snap.nodes[0].status == IntentStatus.SUPERSEDED
    assert snap.nodes[0].entities["environment"] == "staging"
    assert snap.nodes[1].status == IntentStatus.ACTIVE
    assert snap.nodes[1].entities["environment"] == "production"


def test_dag_rejects_missing_dependency() -> None:
    dag = IntentDAGManager(session_id="sess_err")
    with pytest.raises(ValueError, match="does not exist"):
        dag.add_intent("notify QA", depends_on=["int_missing"])


@pytest.mark.asyncio
async def test_ellipsis_stacking_carryover_and_sliding_archive_cap() -> None:
    dag = IntentDAGManager(session_id="sess_e2_e3", max_nodes=40)
    reconciler = IntentReconciler(use_remote_llm=False)

    # E-01: "...and also ..." must stay PENDING while primary remains ACTIVE
    await reconciler.reconcile(dag, "", "Check node A latency")
    await reconciler.reconcile(dag, "Check node A latency", "...and also pull the billing error logs.")
    snap = dag.snapshot()
    assert snap.nodes[0].status == IntentStatus.ACTIVE
    assert snap.nodes[0].utterance_span == "Check node A latency"
    assert snap.nodes[1].status == IntentStatus.PENDING
    assert "billing error logs" in snap.nodes[1].utterance_span

    # E-02: Bare weekday + "and don't forget to" carryover
    dag2 = IntentDAGManager(session_id="sess_week")
    await reconciler.reconcile(dag2, "", "Book it for Tuesday")
    await reconciler.reconcile(dag2, "Book it for Tuesday", "actually make it Thursday, and don't forget to summarize memory")
    s2 = dag2.snapshot()
    assert s2.nodes[0].status == IntentStatus.SUPERSEDED
    assert s2.nodes[0].entities["time_constraint"] == "Tuesday"
    assert s2.nodes[1].status == IntentStatus.ACTIVE
    assert s2.nodes[1].entities["time_constraint"] == "Thursday"
    assert s2.nodes[2].status == IntentStatus.PENDING

    # E-03: 100 turns stay bounded to max_nodes=40
    for i in range(100):
        n = dag.add_intent(f"Check node {i}")
        dag.resolve_intent(n.intent_id)
    assert len(dag.snapshot().nodes) <= 40


@pytest.mark.asyncio
async def test_slot_conflict_supersede_without_lexical_cue_words() -> None:
    reconciler = IntentReconciler(use_remote_llm=False)

    # Dropped "actually": Tuesday -> Thursday slot conflict
    dag1 = IntentDAGManager(session_id="slot_time")
    await reconciler.reconcile(dag1, "", "Book flight Tuesday", timestamp_ms=1000)
    res1 = await reconciler.reconcile(dag1, "Book flight Tuesday", "make it Thursday", timestamp_ms=2500)
    assert res1[0].operation == ReconciliationOp.SUPERSEDE
    assert dag1.snapshot().nodes[0].status == IntentStatus.SUPERSEDED
    assert dag1.snapshot().nodes[1].entities["time_constraint"] == "Thursday"
    assert dag1.snapshot().nodes[1].entities["action"] == "book_flight"

    # Dropped "actually": staging -> prod slot conflict
    dag2 = IntentDAGManager(session_id="slot_env")
    await reconciler.reconcile(dag2, "", "Deploy to staging", timestamp_ms=1000)
    res2 = await reconciler.reconcile(dag2, "Deploy to staging", "um push to prod", timestamp_ms=2500)
    assert res2[0].operation == ReconciliationOp.SUPERSEDE
    assert dag2.snapshot().nodes[0].status == IntentStatus.SUPERSEDED
    assert dag2.snapshot().nodes[1].entities["environment"] == "production"

    # Dropped "wait": node_a -> node_b slot conflict
    dag3 = IntentDAGManager(session_id="slot_node")
    await reconciler.reconcile(dag3, "", "Check server A", timestamp_ms=1000)
    res3 = await reconciler.reconcile(dag3, "Check server A", "check server B", timestamp_ms=2500)
    assert res3[0].operation == ReconciliationOp.SUPERSEDE
    assert dag3.snapshot().nodes[0].status == IntentStatus.SUPERSEDED
    assert dag3.snapshot().nodes[1].entities["target_node"] == "node_b"

    # Standalone fresh command with empty previous_partial MUST NOT erase prior queued work
    dag4 = IntentDAGManager(session_id="standalone_new")
    await reconciler.reconcile(dag4, "", "Check server A", timestamp_ms=1000)
    res4 = await reconciler.reconcile(dag4, "", "Check server C", timestamp_ms=2000)
    assert res4[0].operation == ReconciliationOp.NEW_INTENT
    assert dag4.snapshot().nodes[0].status == IntentStatus.PENDING


@pytest.mark.asyncio
async def test_resolved_turn_never_superseded_within_reconciliation_window() -> None:
    """E-01 regression: completed Turn 1 (RESOLVED) stays RESOLVED when Turn 2 arrives 8s later."""
    reconciler = IntentReconciler(use_remote_llm=False, reconciliation_window_ms=15000.0)
    dag = IntentDAGManager(session_id="resolved_guard")

    await reconciler.reconcile(dag, "", "Check node A", timestamp_ms=10_000)
    n1 = dag.snapshot().nodes[0]
    dag.resolve_intent(n1.intent_id)
    assert dag.snapshot().nodes[0].status == IntentStatus.RESOLVED

    # Turn 2 arrives 8s later (within 15s window) with conflicting target_node
    res2 = await reconciler.reconcile(dag, "", "Check node B", timestamp_ms=18_000)
    snap = dag.snapshot()
    assert res2[0].operation == ReconciliationOp.NEW_INTENT
    assert snap.nodes[0].status == IntentStatus.RESOLVED
    assert snap.nodes[0].superseded_by is None
    assert snap.nodes[1].status == IntentStatus.ACTIVE
    assert snap.nodes[1].entities["target_node"] == "node_b"
