"""Layer 3B Reasoning: Streaming LLM client, speculative prefetch, prompt assembler, interrupt-safe tools."""

from services.agent_core.reasoning.llm_client import StreamingLLMClient
from services.agent_core.reasoning.prompt_assembler import PromptAssembler
from services.agent_core.reasoning.speculative_manager import SpeculativeDraft, SpeculativeManager
from services.agent_core.reasoning.tool_executor import ToolExecutionRecord, ToolExecutor

__all__ = [
    "PromptAssembler",
    "SpeculativeDraft",
    "SpeculativeManager",
    "StreamingLLMClient",
    "ToolExecutionRecord",
    "ToolExecutor",
]
