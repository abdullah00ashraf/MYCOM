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
