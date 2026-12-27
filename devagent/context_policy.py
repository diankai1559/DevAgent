from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from typing import Any

from langchain.agents.middleware import FilesystemFileSearchMiddleware, SummarizationMiddleware
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.utils.function_calling import convert_to_openai_tool


DEFAULT_MAX_INPUT_TOKENS = 400_000
DEFAULT_COMPRESS_TRIGGER_FRACTION = 0.85
DEFAULT_COMPRESS_KEEP_TOKENS = 15_000
DEFAULT_FALLBACK_TRIGGER_TOKENS = 340_000
COMPRESS_HEADROOM_TOKENS = 20_000

COMPACTION_INSTRUCTION = """【上下文压缩请求】
请把以上完整对话压缩成一份可继续工作的结构化摘要。最近约 15,000 tokens 的对话会原样保留在摘要旁边，因此请重点覆盖更早的对话内容。
只输出摘要正文，不要调用任何工具，不要输出客套话。全篇控制在 1500 字以内。
请包含以下部分（没有就写“无”）：
## SESSION INTENT
## KEY DECISIONS / CONSTRAINTS
## ARTIFACTS / FILES
## ERRORS & FIXES
## NEXT STEPS
保留：用户目标与约束、关键决策、已完成文件与改动、报错与修复、尚未完成动作。"""


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts).strip()
    return str(content or "").strip()


def summary_trigger(model: Any) -> tuple[str, float] | tuple[str, int]:
    """Prefer the provider's real context-window fraction; allow explicit env overrides.

    OpenCode-style compaction happens only when the conversation approaches the
    model context limit, not on an arbitrary small live-history threshold.
    """
    raw_tokens = os.environ.get("DEVAGENT_COMPRESS_TRIGGER_TOKENS")
    if raw_tokens:
        return ("tokens", int(raw_tokens))
    profile = getattr(model, "profile", None)
    if isinstance(profile, Mapping):
        max_input = profile.get("max_input_tokens")
        if isinstance(max_input, int) and max_input > 0:
            fraction = float(
                os.environ.get(
                    "DEVAGENT_COMPRESS_TRIGGER_FRACTION",
                    str(DEFAULT_COMPRESS_TRIGGER_FRACTION),
                )
            )
            return ("fraction", fraction)
    return ("tokens", DEFAULT_FALLBACK_TRIGGER_TOKENS)


def summary_keep_tokens() -> int:
    return int(os.environ.get("DEVAGENT_COMPRESS_KEEP_TOKENS", str(DEFAULT_COMPRESS_KEEP_TOKENS)))


def estimate_prompt_overhead_tokens(ctx: Any, tools: list[Any]) -> int:
    """Count the fixed prompt parts that sit outside agent state messages.

    LangChain's SummarizationMiddleware counts state["messages"] only. Our
    request additionally carries system_text (anchor + plan), tool schemas and
    the two stage blocks, so the trigger must account for them to reflect the
    real request size.
    """
    from .metrics import _token_counter

    count, _ = _token_counter()
    system_text, _ = ctx.compose_prompts()
    blocks = ctx.context_prefix_texts()
    overhead = (
        int(count(system_text))
        + int(count(blocks.get("index", "")))
        + int(count(blocks.get("stage", "")))
    )
    try:
        schemas = [convert_to_openai_tool(tool) for tool in tools]
        overhead += int(count(json.dumps(schemas, ensure_ascii=False, sort_keys=True)))
    except Exception:  # noqa: BLE001
        pass
    return overhead


class CachedSummarizationMiddleware(SummarizationMiddleware):
    """LangChain summarization middleware with prompt-cache-friendly summary calls.

    When compaction triggers, instead of building a brand-new summary prompt
    containing a separate system prompt + all old messages (which breaks the
    provider prompt cache), append the compaction instruction to the tail of
    the current conversation and invoke the same model with the same
    system/tools/history prefix. Only the instruction tail is new tokens.
    """

    def __init__(
        self,
        model: Any,
        *,
        ctx: Any,
        tools: list[Any] | None = None,
        overhead_tokens: Callable[[], int] | None = None,
    ) -> None:
        super().__init__(
            model=model,
            trigger=summary_trigger(model),
            keep=("tokens", summary_keep_tokens()),
            trim_tokens_to_summarize=None,
        )
        self._ctx = ctx
        self._tools = list(tools or [])
        self._overhead_tokens = overhead_tokens
        self._active_messages: list[Any] | None = None
        self._last_summary = ""
        self._last_summary_usage: dict[str, int] = {}
        self._last_summary_source = ""
        if overhead_tokens is not None:
            base_counter = self.token_counter
            base_partial_counter = self._partial_token_counter  # noqa: SLF001

            def counted(messages: Any) -> int:
                return int(base_counter(messages)) + max(0, int(overhead_tokens()))

            self.token_counter = counted
            self._partial_token_counter = base_partial_counter  # noqa: SLF001
        # Keep the exact same tool block as the main request: overriding
        # tool_choice (e.g. "none") makes the provider drop the tool schemas, which
        # changes the token sequence and invalidates the whole prompt cache.
        bound = model.bind_tools(self._tools) if self._tools else model
        self._summary_model = bound.with_retry(stop_after_attempt=3)
        self._summary_model_strict = (
            model.bind_tools(self._tools, tool_choice="none") if self._tools else model
        )

    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        self._enforce_trigger_headroom()
        self._active_messages = list(state["messages"])
        self._last_summary = ""
        self._last_summary_usage = {}
        self._last_summary_source = ""
        ctx = self._ctx
        cost_before = ctx.current_cost_cny()
        try:
            result = super().before_model(state, runtime)
        finally:
            self._active_messages = None
        if result is not None:
            ctx.compression_count += 1
            if ctx.metrics is not None:
                ctx.metrics.compression_count = ctx.compression_count
            summary = result["messages"][1].content if len(result["messages"]) > 1 else ""
            if isinstance(summary, str):
                summary = summary.split("\n\n", 1)[-1]
            summary_text = str(summary or self._last_summary or "")
            stage = ctx.machine.current_stage
            cost_after = ctx.current_cost_cny()
            ctx.logger.log(
                "context_compressed",
                stage_id=stage.id if stage else None,
                plan_revision=ctx.plan.revision,
                compression_count=ctx.compression_count,
                before_messages=len(state["messages"]),
                kept_messages=max(0, len(result["messages"]) - 2),
                summary_tokens=ctx.estimate_text_tokens(summary_text),
                summary=summary_text,
                compression_cost_cny=round(max(0.0, cost_after - cost_before), 6),
                summary_input_tokens=self._last_summary_usage.get("input_tokens", 0),
                summary_cached_tokens=self._last_summary_usage.get("cached_tokens", 0),
                summary_uncached_tokens=self._last_summary_usage.get("uncached_tokens", 0),
                summary_output_tokens=self._last_summary_usage.get("output_tokens", 0),
                summary_prefix_source=self._last_summary_source,
                mechanism="langchain_summarization_cached_prompt",
            )
        return result

    def _trigger_token_limit(self) -> int | None:
        for clause in self._trigger_clauses:
            if "tokens" in clause:
                return int(clause["tokens"])
        for clause in self._trigger_clauses:
            if "fraction" in clause:
                max_input = self._get_profile_limits()
                if isinstance(max_input, int) and max_input > 0:
                    return int(max_input * float(clause["fraction"]))
        return None

    def _enforce_trigger_headroom(self) -> None:
        """Keep the trigger above prompt overhead + retention.

        If trigger <= overhead + keep, the compacted context is already over the
        trigger, so compaction repeats on every single turn: each repeat is a
        full-context summary call, which looks like a hang and burns budget.
        """
        if self._overhead_tokens is None:
            return
        limit = self._trigger_token_limit()
        if limit is None:
            return
        overhead = max(0, int(self._overhead_tokens()))
        keep = summary_keep_tokens()
        minimum = overhead + keep + COMPRESS_HEADROOM_TOKENS
        if limit >= minimum:
            return
        self.trigger = ("tokens", minimum)
        self._trigger_clauses = self._normalize_trigger(self.trigger)  # noqa: SLF001
        self._ctx.logger.log(
            "compression_guard_adjusted",
            requested_trigger_tokens=limit,
            adjusted_trigger_tokens=minimum,
            prompt_overhead_tokens=overhead,
            keep_tokens=keep,
            headroom_tokens=COMPRESS_HEADROOM_TOKENS,
            reason="trigger must exceed prompt overhead + retention, otherwise compaction repeats every turn",
        )

    def _create_summary(self, messages_to_summarize: list[Any]) -> str:
        ctx = self._ctx
        system_text, _ = ctx.compose_prompts()
        captured = list(getattr(ctx, "last_request_messages", None) or [])
        captured_system = getattr(ctx, "last_request_system", None) or system_text
        if captured:
            # Reuse the exact prefix the provider just saw (system + index + stage +
            # history), so the summary request only pays for the appended instruction.
            prefix_messages = [
                SystemMessage(content=captured_system),
                *captured,
                HumanMessage(content=COMPACTION_INSTRUCTION),
            ]
            self._last_summary_source = "captured_last_request"
        else:
            blocks = ctx.context_prefix_texts()
            messages = self._active_messages if self._active_messages is not None else messages_to_summarize
            prefix_messages = [
                SystemMessage(content=system_text),
                SystemMessage(content=blocks.get("index", "")),
                SystemMessage(content=blocks.get("stage", "")),
                *list(messages),
                HumanMessage(content=COMPACTION_INSTRUCTION),
            ]
            self._last_summary_source = "reconstructed_prefix"
        stage = ctx.machine.current_stage
        callbacks = []
        if ctx.metrics is not None:
            callbacks.append(
                ctx.metrics.callback(
                    actor="summarizer",
                    stage_id=stage.id if stage else "",
                    plan_revision=ctx.plan.revision,
                )
            )
        response = self._summary_model.invoke(
            prefix_messages,
            config={"callbacks": callbacks},
        )
        if getattr(response, "tool_calls", None) and not _response_text(response):
            # 模型仍然尝试调用工具时退回 tool_choice="none"（会损失缓存，但保证产出摘要）。
            response = self._summary_model_strict.invoke(
                prefix_messages,
                config={"callbacks": callbacks},
            )
        try:
            from .metrics import _extract_usage

            self._last_summary_usage = dict(_extract_usage(response) or {})
        except Exception:  # noqa: BLE001
            self._last_summary_usage = {}
        summary = _response_text(response)
        if not summary:
            raise RuntimeError("压缩摘要模型返回空内容")
        self._last_summary = summary
        return summary


def build_summarization_middleware(
    model: Any,
    *,
    ctx: Any | None = None,
    tools: list[Any] | None = None,
    overhead_tokens: Callable[[], int] | None = None,
) -> SummarizationMiddleware:
    """Use LangChain's summarization middleware with OpenCode-style retention.

    - trigger near 85% of the model context window;
    - keep recent context by token budget (~15k tokens), not message count;
    - summary call reuses the current conversation prefix + tools and appends
      the compaction instruction at the tail (prompt-cache friendly);
    - count system prompt / tool schemas / stage blocks in the trigger, while
      keeping the 15k suffix budget message-only.
    """
    if ctx is not None:
        return CachedSummarizationMiddleware(
            model,
            ctx=ctx,
            tools=tools,
            overhead_tokens=overhead_tokens,
        )
    middleware = SummarizationMiddleware(
        model=model,
        trigger=summary_trigger(model),
        keep=("tokens", summary_keep_tokens()),
        trim_tokens_to_summarize=None,
    )
    if overhead_tokens is not None:
        base_counter = middleware.token_counter
        base_partial_counter = middleware._partial_token_counter  # noqa: SLF001

        def counted(messages: Any) -> int:
            return int(base_counter(messages)) + max(0, int(overhead_tokens()))

        middleware.token_counter = counted
        middleware._partial_token_counter = base_partial_counter  # noqa: SLF001
    return middleware


def build_file_search_middleware(workspace_root: Any) -> FilesystemFileSearchMiddleware:
    """Use LangChain's built-in ripgrep/Python-fallback glob + grep tools."""
    use_ripgrep = os.environ.get("DEVAGENT_USE_RIPGREP", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }
    return FilesystemFileSearchMiddleware(
        root_path=str(workspace_root),
        use_ripgrep=use_ripgrep,
    )
