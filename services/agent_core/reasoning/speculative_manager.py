"""Speculative pause-triggered prefetch manager with draft promotion and cancellation."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import structlog

from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.memory.intent_dag import IntentDAGManager
from services.agent_core.reasoning.llm_client import StreamingLLMClient
from services.agent_core.reasoning.prompt_assembler import PromptAssembler

logger = structlog.get_logger(__name__)


@dataclass
class SpeculativeDraft:
    signature: str
    started_at_ms: int
    tokens: list[str] = field(default_factory=list)
    completed: bool = False
    first_token_ms: float | None = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None


class SpeculativeManager:
    """Starts LLM draft generation on THINKING_PAUSE and promotes on END_OF_TURN."""

    def __init__(
        self,
        llm_client: StreamingLLMClient,
        prompt_assembler: PromptAssembler | None = None,
        enabled: bool = True,
    ) -> None:
        self.llm_client = llm_client
        self.prompt_assembler = prompt_assembler or PromptAssembler()
        self.enabled = enabled
        self._draft: SpeculativeDraft | None = None

    @property
    def has_active_draft(self) -> bool:
        return self._draft is not None

    async def start_prefetch(
        self,
        store: DualHorizonStore,
        dag: IntentDAGManager,
        utterance: str,
        tool_outputs: dict[str, Any] | None = None,
        extra_context: str = "",
    ) -> str:
        """Cancels stale draft if signature changed, otherwise starts async token prefetch."""
        sig = self.prompt_assembler.compute_context_signature(dag, utterance)
        if not self.enabled:
            return sig

        if self._draft is not None and self._draft.signature == sig:
            return sig

        await self.cancel_prefetch()

        messages = self.prompt_assembler.build_messages(
            store,
            dag,
            latest_user_utterance=utterance,
            extra_context=extra_context,
            tool_outputs=tool_outputs,
        )
        cancel_event = asyncio.Event()
        draft = SpeculativeDraft(
            signature=sig,
            started_at_ms=int(time.time() * 1000),
            cancel_event=cancel_event,
        )
        self._draft = draft

        async def _consume() -> None:
            t0 = time.perf_counter_ns()
            try:
                async for tok in self.llm_client.stream_response(
                    messages=messages,
                    dag=dag,
                    tool_outputs=tool_outputs,
                    cancel_event=cancel_event,
                ):
                    if cancel_event.is_set():
                        return
                    if draft.first_token_ms is None:
                        draft.first_token_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                    draft.tokens.append(tok)
                draft.completed = True
            except asyncio.CancelledError:
                cancel_event.set()
                raise

        draft.task = asyncio.create_task(_consume(), name=f"speculative-prefetch-{sig}")
        return sig

    async def consume_or_stream(
        self,
        store: DualHorizonStore,
        dag: IntentDAGManager,
        utterance: str,
        tool_outputs: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        extra_context: str = "",
        omni_packet: Any | None = None,
    ) -> tuple[bool, list[str], float]:
        """Promotes matching speculative draft (cache hit) or streams fresh tokens.

        Returns `(cache_hit, tokens, ttft_ms)`.
        """
        t0 = time.perf_counter_ns()
        sig = self.prompt_assembler.compute_context_signature(dag, utterance)

        if self._draft is not None and self._draft.signature == sig and omni_packet is None:
            draft = self._draft
            self._draft = None
            # Wait briefly if prefetch started very recently so buffered tokens are ready
            if draft.task is not None and not draft.completed and not draft.tokens:
                try:
                    await asyncio.wait_for(asyncio.shield(draft.task), timeout=0.05)
                except asyncio.TimeoutError:
                    pass
            if draft.task is not None and not draft.completed:
                await draft.task

            ttft_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return True, list(draft.tokens), round(ttft_ms, 3)

        # Signature diverged (e.g. post-pause SUPERSEDE) or multimodal packet present -> stream fresh
        await self.cancel_prefetch()
        messages = self.prompt_assembler.build_messages(
            store,
            dag,
            latest_user_utterance=utterance,
            extra_context=extra_context,
            omni_packet=omni_packet,
            tool_outputs=tool_outputs,
        )
        tokens: list[str] = []
        first_token_ms: float | None = None
        async for tok in self.llm_client.stream_response(
            messages=messages,
            dag=dag,
            tool_outputs=tool_outputs,
            cancel_event=cancel_event,
        ):
            if first_token_ms is None:
                first_token_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            tokens.append(tok)

        ttft_ms = first_token_ms if first_token_ms is not None else (time.perf_counter_ns() - t0) / 1_000_000.0
        return False, tokens, round(ttft_ms, 3)

    async def prepare_token_iterator(
        self,
        store: DualHorizonStore,
        dag: IntentDAGManager,
        utterance: str,
        tool_outputs: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        extra_context: str = "",
        omni_packet: Any | None = None,
    ) -> tuple[bool, list[str] | None, Any | None, float]:
        """Returns either cached draft tokens or a live async token iterator without whole-reply buffering."""
        t0 = time.perf_counter_ns()
        sig = self.prompt_assembler.compute_context_signature(dag, utterance)

        if self._draft is not None and self._draft.signature == sig and omni_packet is None:
            draft = self._draft
            self._draft = None
            if draft.task is not None and not draft.completed and not draft.tokens:
                try:
                    await asyncio.wait_for(asyncio.shield(draft.task), timeout=0.05)
                except asyncio.TimeoutError:
                    pass
            if draft.task is not None and not draft.completed:
                await draft.task
            ttft_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return True, list(draft.tokens), None, round(ttft_ms, 3)

        await self.cancel_prefetch()
        messages = self.prompt_assembler.build_messages(
            store,
            dag,
            latest_user_utterance=utterance,
            extra_context=extra_context,
            omni_packet=omni_packet,
            tool_outputs=tool_outputs,
        )
        token_iter = self.llm_client.stream_response(
            messages=messages,
            dag=dag,
            tool_outputs=tool_outputs,
            cancel_event=cancel_event,
        )
        return False, None, token_iter, 0.0

    async def cancel_prefetch(self) -> bool:
        """Aborts any running speculative prefetch task cleanly."""
        if self._draft is None:
            return False
        draft = self._draft
        self._draft = None
        draft.cancel_event.set()
        if draft.task is not None and not draft.task.done():
            draft.task.cancel()
            try:
                await draft.task
            except asyncio.CancelledError:
                pass
        return True
