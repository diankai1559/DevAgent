from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import SystemMessage

from .prompts import BASE_SYSTEM_PROMPT

CN_TZ = timezone(timedelta(hours=8))
PRICING_SOURCE_URL = "https://api-docs.deepseek.com/zh-cn/quick_start/pricing/"
PRICING_AS_OF = "2026-12-21"
PRICING_NOTE = (
    "DeepSeek 官方价格页（抓取于 2026-12-21）；单位：人民币元 / 百万 tokens。"
    "高峰时段为北京时间周一至周五 9:00-12:00、14:00-18:00（未扣除法定节假日）；其余为空闲时段。"
)
# Official DeepSeek price table for deepseek-flash (CNY per 1M tokens).
PRICING_TABLE: dict[str, dict[str, dict[str, float]]] = {
    "deepseek-flash": {
        "peak": {"cached_input": 0.04, "uncached_input": 2.0, "output": 8.0},
        "off_peak": {"cached_input": 0.02, "uncached_input": 1.0, "output": 4.0},
    },
    "deepseek-v4-pro": {
        "peak": {"cached_input": 0.30, "uncached_input": 9.0, "output": 27.0},
        "off_peak": {"cached_input": 0.15, "uncached_input": 4.5, "output": 13.5},
    },
}
BREAKDOWN_KEYS = ("history_delta", "injected_requirement", "latest_message", "other_prefix", "unattributed")


def cn_now_iso() -> str:
    return datetime.now(CN_TZ).isoformat(timespec="milliseconds")


def _price_band(timestamp: str | datetime | None) -> str:
    if timestamp is None:
        moment = datetime.now(CN_TZ)
    elif isinstance(timestamp, datetime):
        moment = timestamp
    else:
        moment = datetime.fromisoformat(str(timestamp))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=CN_TZ)
    moment = moment.astimezone(CN_TZ)
    weekday = moment.weekday() < 5
    hour = moment.hour + moment.minute / 60.0
    peak = weekday and ((9 <= hour < 12) or (14 <= hour < 18))
    return "peak" if peak else "off_peak"


def _prices_for(model: str, timestamp: str | datetime | None) -> tuple[str, dict[str, float]]:
    band = _price_band(timestamp)
    table = PRICING_TABLE.get(model, PRICING_TABLE["deepseek-flash"])
    return band, table[band]


def _cost_breakdown(
    *,
    cached_tokens: int,
    uncached_tokens: int,
    output_tokens: int,
    model: str,
    timestamp: str | datetime | None,
) -> tuple[float, dict[str, float], str]:
    band, prices = _prices_for(model, timestamp)
    cached = cached_tokens / 1_000_000 * prices["cached_input"]
    uncached = uncached_tokens / 1_000_000 * prices["uncached_input"]
    output = output_tokens / 1_000_000 * prices["output"]
    return cached + uncached + output, {
        "cached_input": cached,
        "uncached_input": uncached,
        "output": output,
    }, band


def _token_counter():
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")

        def count(text: str) -> int:
            if not text:
                return 0
            return len(encoding.encode(str(text), disallowed_special=()))

        return count, "tiktoken:cl100k_base (approximate; DeepSeek tokenizer may differ)"
    except Exception:  # noqa: BLE001
        def count(text: str) -> int:
            if not text:
                return 0
            clean = str(text)
            ascii_chars = len(re.findall(r"[\x00-\x7f]", clean))
            non_ascii = len(clean) - ascii_chars
            return max(1, (ascii_chars + 3) // 4 + (non_ascii + 1) // 2)

        return count, "heuristic:ceil(ascii/4)+ceil(non_ascii/2)"


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        return str(content)


def _message_text(message: Any) -> str:
    role = getattr(message, "type", type(message).__name__)
    parts = [str(role), _content_text(getattr(message, "content", ""))]
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        parts.append(json.dumps(tool_calls, ensure_ascii=False, default=str))
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        parts.append(str(tool_call_id))
    name = getattr(message, "name", None)
    if name:
        parts.append(str(name))
    return "\n".join(parts)


def _message_sig(message: Any) -> str:
    return hashlib.sha256(_message_text(message).encode("utf-8")).hexdigest()


def _tools_json(tools: Any) -> str:
    if not tools:
        return "[]"
    try:
        return json.dumps(tools, ensure_ascii=False, default=str, sort_keys=True)
    except Exception:  # noqa: BLE001
        return str(tools)


def _common_prefix_len(left: str, right: str) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def _common_message_prefix_len(left: list[str], right: list[str]) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def _allocate(weights: dict[str, int], total: int) -> dict[str, int]:
    result = {key: 0 for key in BREAKDOWN_KEYS}
    if total <= 0:
        return result
    positive = {key: max(0, int(value)) for key, value in weights.items() if value and value > 0}
    weight_sum = sum(positive.values())
    if weight_sum <= 0:
        result["other_prefix"] = total
        return result
    if weight_sum < total:
        positive["other_prefix"] = positive.get("other_prefix", 0) + (total - weight_sum)
        weight_sum = total
    allocated = 0
    fractions: list[tuple[float, str]] = []
    for key, value in positive.items():
        exact = value * total / weight_sum
        base = int(exact)
        result[key] = base
        allocated += base
        fractions.append((exact - base, key))
    remainder = total - allocated
    for _, key in sorted(fractions, reverse=True)[:remainder]:
        result[key] += 1
    return result


def _extract_usage(response: Any) -> dict[str, Any]:
    if response is None:
        return {}
    usage_metadata = getattr(response, "usage_metadata", None) or {}
    response_metadata = getattr(response, "response_metadata", None) or {}
    token_usage = response_metadata.get("token_usage") or response_metadata.get("usage") or {}
    if not usage_metadata and not token_usage:
        result = getattr(response, "result", None)
        if isinstance(result, list):
            for item in result:
                usage = _extract_usage(item)
                if usage.get("input_tokens"):
                    return usage
        if isinstance(response, dict):
            for key in ("messages", "result"):
                nested = response.get(key)
                if isinstance(nested, list):
                    for item in nested:
                        usage = _extract_usage(item)
                        if usage.get("input_tokens"):
                            return usage
    input_tokens = usage_metadata.get("input_tokens") or token_usage.get("prompt_tokens")
    output_tokens = usage_metadata.get("output_tokens") or token_usage.get("completion_tokens")
    cached = None
    input_details = usage_metadata.get("input_token_details") or {}
    if isinstance(input_details, dict):
        cached = input_details.get("cache_read")
    if cached is None:
        prompt_details = token_usage.get("prompt_tokens_details") or {}
        if isinstance(prompt_details, dict):
            cached = prompt_details.get("cached_tokens")
    if cached is None:
        cached = token_usage.get("prompt_cache_hit_tokens")
    uncached = token_usage.get("prompt_cache_miss_tokens")
    if input_tokens is None and token_usage:
        input_tokens = token_usage.get("prompt_tokens")
    if input_tokens is None and output_tokens is None and cached is None and uncached is None:
        return {}
    if cached is None:
        cached = 0
    if uncached is None:
        uncached = max(0, int(input_tokens or 0) - int(cached or 0))
    return {
        "input_tokens": int(input_tokens or 0),
        "cached_tokens": int(cached or 0),
        "uncached_tokens": int(uncached or 0),
        "output_tokens": int(output_tokens or 0),
    }


def _extract_callback_usage(response: Any) -> dict[str, Any]:
    llm_output = getattr(response, "llm_output", None) or {}
    token_usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
    if token_usage:
        cached = token_usage.get("prompt_cache_hit_tokens")
        if cached is None:
            cached = (token_usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        uncached = token_usage.get("prompt_cache_miss_tokens")
        if uncached is None:
            uncached = max(0, int(token_usage.get("prompt_tokens") or 0) - int(cached or 0))
        return {
            "input_tokens": int(token_usage.get("prompt_tokens") or 0),
            "cached_tokens": int(cached or 0),
            "uncached_tokens": int(uncached or 0),
            "output_tokens": int(token_usage.get("completion_tokens") or 0),
        }
    for generation in getattr(response, "generations", []) or []:
        for item in generation:
            usage = _extract_usage(getattr(item, "message", None))
            if usage.get("input_tokens"):
                return usage
    return {}


@dataclass
class CallMetrics:
    call_index: int
    stage_id: str
    input_tokens_total: int
    cached_tokens: int
    uncached_tokens: int
    uncached_breakdown: dict[str, int]
    output_tokens: int
    actor: str = "main_agent"
    plan_revision: int | None = None
    model: str = ""
    timestamp: str = ""
    usage_source: str = "api"
    breakdown_source: str = "tokenizer_estimate_scaled_to_api"
    injected_requirement_total_tokens: int = 0
    reminder_tokens: int = 0
    history_messages_in_request: int = 0
    system_changed: bool = False
    tools_changed: bool = False
    cost_cny: float = 0.0
    cost_breakdown_cny: dict[str, float] = field(default_factory=dict)
    price_band: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunMetrics:
    run_id: str
    scenario: str
    total_input_tokens: int
    total_cached_tokens: int
    total_uncached_tokens: int
    cost_cny: float
    model_calls: int
    tool_calls: int
    compressions_count: int
    peak_context_tokens: int
    task_success: bool
    stage_pass_rate: float
    revisions: int
    tool_accuracy: float
    calls: list[CallMetrics] = field(default_factory=list)
    uncached_breakdown_totals: dict[str, int] = field(default_factory=dict)
    total_output_tokens: int = 0
    cost_breakdown_cny: dict[str, float] = field(default_factory=dict)
    cached_rate: float = 0.0
    peak_main_agent_context_tokens: int = 0
    stages_passed_first_try: int = 0
    stage_count: int = 0
    tool_recall: float = 0.0
    tool_precision: float = 0.0
    tool_accuracy_detail: dict[str, Any] = field(default_factory=dict)
    actor_totals: dict[str, dict[str, Any]] = field(default_factory=dict)
    model: str = ""
    temperature: float | None = None
    started_at: str = ""
    finished_at: str = ""
    token_estimator: str = ""
    pricing: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["calls"] = [call.to_dict() for call in self.calls]
        return payload


@dataclass
class ModelCallCapture:
    call_index: int
    stage_id: str | None
    plan_revision: int
    system_text: str
    stable_prefix: str
    reminder: str
    messages: list[Any]
    tools: Any
    timestamp: str
    system_hash: str
    tools_hash: str
    message_sigs: list[str]
    history_sigs: list[str]
    history_messages: list[Any]


def build_model_call_capture(
    *,
    call_index: int,
    stage_id: str | None,
    plan_revision: int,
    system_text: str,
    stable_prefix: str,
    reminder: str,
    messages: list[Any] | None,
    tools: Any,
    timestamp: str | None = None,
) -> ModelCallCapture:
    all_messages = list(messages or [])
    history = list(all_messages)
    if (
        reminder
        and history
        and isinstance(history[-1], SystemMessage)
        and _content_text(getattr(history[-1], "content", "")) == reminder
    ):
        history = history[:-1]
    history_sigs = [_message_sig(message) for message in history]
    message_sigs = [_message_sig(message) for message in all_messages]
    tools_text = _tools_json(tools)
    return ModelCallCapture(
        call_index=call_index,
        stage_id=stage_id,
        plan_revision=plan_revision,
        system_text=system_text,
        stable_prefix=stable_prefix,
        reminder=reminder,
        messages=all_messages,
        tools=tools,
        timestamp=timestamp or cn_now_iso(),
        system_hash=hashlib.sha256(system_text.encode("utf-8")).hexdigest(),
        tools_hash=hashlib.sha256(tools_text.encode("utf-8")).hexdigest(),
        message_sigs=message_sigs,
        history_sigs=history_sigs,
        history_messages=history,
    )


class _UsageCallback(BaseCallbackHandler):
    def __init__(
        self,
        recorder: "MetricsRecorder",
        *,
        actor: str,
        stage_id: str,
        plan_revision: int | None = None,
    ) -> None:
        self.recorder = recorder
        self.actor = actor
        self.stage_id = stage_id
        self.plan_revision = plan_revision

    def on_llm_end(self, response, **kwargs: Any) -> None:  # noqa: ANN001
        self.recorder.record_external_call(
            actor=self.actor,
            stage_id=self.stage_id,
            plan_revision=self.plan_revision,
            usage=_extract_callback_usage(response),
        )


class MetricsRecorder:
    def __init__(
        self,
        *,
        run_id: str = "pending",
        scenario: str = "adhoc",
        model: str = "",
        temperature: float | None = None,
        logger: Any | None = None,
    ) -> None:
        self.run_id = run_id
        self.scenario = scenario
        self.model = model
        self.temperature = temperature
        self.logger = logger
        self.calls: list[CallMetrics] = []
        self.call_index = 0
        self.compression_count = 0
        self._previous: ModelCallCapture | None = None
        self._count, self.token_estimator = _token_counter()

    def set_run_id(self, run_id: str) -> None:
        self.run_id = run_id

    def total_cost_cny(self) -> float:
        return float(sum(call.cost_cny for call in self.calls))

    def attach_logger(self, logger: Any) -> None:
        self.logger = logger

    def callback(self, *, actor: str, stage_id: str, plan_revision: int | None = None) -> BaseCallbackHandler:
        return _UsageCallback(self, actor=actor, stage_id=stage_id, plan_revision=plan_revision)

    def estimate_text_tokens(self, text: str) -> int:
        return int(self._count(text))

    def estimate_message_tokens(self, message: Any) -> int:
        return int(self._count(_message_text(message)))

    def _base_call(
        self,
        *,
        actor: str,
        stage_id: str,
        plan_revision: int | None,
        usage: dict[str, Any],
        timestamp: str,
        error: str | None = None,
    ) -> CallMetrics:
        self.call_index += 1
        input_tokens = int(usage.get("input_tokens") or 0)
        cached = int(usage.get("cached_tokens") or 0)
        uncached = int(usage.get("uncached_tokens") or max(0, input_tokens - cached))
        output = int(usage.get("output_tokens") or 0)
        cost, cost_parts, band = _cost_breakdown(
            cached_tokens=cached,
            uncached_tokens=uncached,
            output_tokens=output,
            model=self.model or "deepseek-flash",
            timestamp=timestamp,
        )
        return CallMetrics(
            call_index=self.call_index,
            stage_id=stage_id,
            input_tokens_total=input_tokens,
            cached_tokens=cached,
            uncached_tokens=uncached,
            uncached_breakdown={key: 0 for key in BREAKDOWN_KEYS},
            output_tokens=output,
            actor=actor,
            plan_revision=plan_revision,
            model=self.model,
            timestamp=timestamp,
            usage_source="api" if usage else "missing",
            breakdown_source="unattributed",
            cost_cny=cost,
            cost_breakdown_cny=cost_parts,
            price_band=band,
            error=error,
        )

    def _emit(self, call: CallMetrics) -> None:
        self.calls.append(call)
        if self.logger is not None:
            self.logger.log("model_call_metrics", **call.to_dict())

    def record_external_call(
        self,
        *,
        actor: str,
        stage_id: str,
        plan_revision: int | None,
        usage: dict[str, Any],
        timestamp: str | None = None,
    ) -> CallMetrics:
        call = self._base_call(
            actor=actor,
            stage_id=stage_id,
            plan_revision=plan_revision,
            usage=usage,
            timestamp=timestamp or cn_now_iso(),
        )
        call.uncached_breakdown["unattributed"] = call.uncached_tokens
        self._emit(call)
        return call

    def record_main_call(
        self,
        capture: ModelCallCapture,
        response: Any = None,
        *,
        error: str | None = None,
    ) -> CallMetrics:
        usage = _extract_usage(response)
        call = self._base_call(
            actor="main_agent",
            stage_id=capture.stage_id or "",
            plan_revision=capture.plan_revision,
            usage=usage,
            timestamp=capture.timestamp,
            error=error,
        )
        if error is not None:
            self._emit(call)
            return call
        if not usage:
            call.usage_source = "missing"
            call.uncached_breakdown["unattributed"] = call.uncached_tokens
            self._emit(call)
            return call
        breakdown = self._main_breakdown(capture, call.uncached_tokens)
        call.uncached_breakdown = breakdown
        call.breakdown_source = "tokenizer_estimate_scaled_to_api"
        call.injected_requirement_total_tokens = max(0, self._count(capture.system_text) - self._count(BASE_SYSTEM_PROMPT))
        call.reminder_tokens = self._count(capture.reminder)
        call.history_messages_in_request = len(capture.history_messages)
        call.system_changed = self._previous is None or self._previous.system_hash != capture.system_hash
        call.tools_changed = self._previous is None or self._previous.tools_hash != capture.tools_hash
        self._previous = capture
        self._emit(call)
        return call

    def _main_breakdown(self, capture: ModelCallCapture, actual_uncached: int) -> dict[str, int]:
        previous = self._previous
        history = capture.history_messages
        history_tokens = sum(self._count(_message_text(message)) + 4 for message in history)
        reminder_tokens = (self._count(capture.reminder) + 4) if capture.reminder else 0
        tools_tokens = self._count(_tools_json(capture.tools))
        weights: dict[str, int] = {
            "history_delta": 0,
            "injected_requirement": 0,
            "latest_message": reminder_tokens,
            "other_prefix": 0,
        }
        if previous is None:
            base_tokens = self._count(BASE_SYSTEM_PROMPT)
            system_tokens = self._count(capture.system_text)
            weights["injected_requirement"] = max(0, system_tokens - base_tokens)
            weights["other_prefix"] = base_tokens + tools_tokens
            weights["history_delta"] = history_tokens
            return _allocate(weights, actual_uncached)

        system_changed = previous.system_hash != capture.system_hash
        tools_changed = previous.tools_hash != capture.tools_hash
        if system_changed:
            common_chars = _common_prefix_len(previous.system_text, capture.system_text)
            changed_system_tokens = self._count(capture.system_text[common_chars:])
            base_common_chars = _common_prefix_len(BASE_SYSTEM_PROMPT, capture.system_text)
            base_changed_tokens = max(
                0,
                self._count(BASE_SYSTEM_PROMPT) - self._count(BASE_SYSTEM_PROMPT[:base_common_chars]),
            )
            weights["injected_requirement"] = max(0, changed_system_tokens - base_changed_tokens)
            weights["other_prefix"] = base_changed_tokens + tools_tokens
            weights["history_delta"] = history_tokens
            return _allocate(weights, actual_uncached)

        common_messages = _common_message_prefix_len(previous.history_sigs, capture.history_sigs)
        weights["history_delta"] = sum(
            self._count(_message_text(message)) + 4 for message in history[common_messages:]
        )
        if tools_changed:
            weights["other_prefix"] += tools_tokens
        return _allocate(weights, actual_uncached)

    def finalize(
        self,
        *,
        run_id: str,
        scenario: str,
        task_success: bool,
        tool_calls: int,
        compressions_count: int,
        stage_records: list[Any],
        revisions: int,
        tool_expectations: list[dict[str, Any]] | None,
        tool_order: list[str],
        tool_records: dict[str, Any],
        started_at: str,
        finished_at: str,
        model: str,
        temperature: float | None,
    ) -> RunMetrics:
        self.run_id = run_id
        self.scenario = scenario
        total_input = sum(call.input_tokens_total for call in self.calls)
        total_cached = sum(call.cached_tokens for call in self.calls)
        total_uncached = sum(call.uncached_tokens for call in self.calls)
        total_output = sum(call.output_tokens for call in self.calls)
        cost = sum(call.cost_cny for call in self.calls)
        cost_parts = {
            key: sum(call.cost_breakdown_cny.get(key, 0.0) for call in self.calls)
            for key in ("cached_input", "uncached_input", "output")
        }
        stage_count = len(stage_records)
        first_try = 0
        for record in stage_records:
            status = getattr(record, "status", "")
            status_value = getattr(status, "value", status)
            if status_value == "passed" and int(getattr(record, "attempts", 0)) == 1:
                first_try += 1
        tool_accuracy, detail = _tool_accuracy(tool_order, tool_records, tool_expectations or [])
        actor_totals: dict[str, dict[str, Any]] = {}
        for call in self.calls:
            bucket = actor_totals.setdefault(
                call.actor,
                {"calls": 0, "input_tokens": 0, "cached_tokens": 0, "uncached_tokens": 0, "output_tokens": 0, "cost_cny": 0.0},
            )
            bucket["calls"] += 1
            bucket["input_tokens"] += call.input_tokens_total
            bucket["cached_tokens"] += call.cached_tokens
            bucket["uncached_tokens"] += call.uncached_tokens
            bucket["output_tokens"] += call.output_tokens
            bucket["cost_cny"] += call.cost_cny
        main_calls = [call for call in self.calls if call.actor == "main_agent"]
        breakdown_totals = {
            key: sum(call.uncached_breakdown.get(key, 0) for call in self.calls)
            for key in BREAKDOWN_KEYS
        }
        return RunMetrics(
            run_id=run_id,
            scenario=scenario,
            total_input_tokens=total_input,
            total_cached_tokens=total_cached,
            total_uncached_tokens=total_uncached,
            cost_cny=cost,
            model_calls=len(self.calls),
            tool_calls=tool_calls,
            compressions_count=compressions_count,
            peak_context_tokens=max((call.input_tokens_total for call in self.calls), default=0),
            task_success=task_success,
            stage_pass_rate=(first_try / stage_count) if stage_count else 0.0,
            revisions=revisions,
            tool_accuracy=tool_accuracy,
            calls=list(self.calls),
            uncached_breakdown_totals=breakdown_totals,
            total_output_tokens=total_output,
            cost_breakdown_cny=cost_parts,
            cached_rate=(total_cached / total_input) if total_input else 0.0,
            peak_main_agent_context_tokens=max((call.input_tokens_total for call in main_calls), default=0),
            stages_passed_first_try=first_try,
            stage_count=stage_count,
            tool_recall=detail["recall"],
            tool_precision=detail["precision"],
            tool_accuracy_detail=detail,
            actor_totals=actor_totals,
            model=model,
            temperature=temperature,
            started_at=started_at,
            finished_at=finished_at,
            token_estimator=self.token_estimator,
            pricing={
                "source_url": PRICING_SOURCE_URL,
                "as_of": PRICING_AS_OF,
                "note": PRICING_NOTE,
                "table_cny_per_million_tokens": PRICING_TABLE,
                "bands_observed": sorted({call.price_band for call in self.calls if call.price_band}),
                "formula": "cached/1e6*hit_price + uncached/1e6*miss_price + output/1e6*output_price",
            },
            notes=[
                "main_agent 的 cached/uncached 取 API 的 prompt_cache_hit_tokens / prompt_cache_miss_tokens；"
                "uncached_breakdown 用 tokenizer 估算后按 API 未命中总量等比缩放，因此总和精确等于 uncached_tokens。",
                "tester/planner 调用由回调记录总量，没有请求级 tokenizer 分解，故其未命中全部计入 unattributed。",
                "peak_context_tokens 取所有模型调用中的最大 input_tokens；主 Agent 的峰值另见 peak_main_agent_context_tokens。",
                "tool_accuracy = 按顺序规则匹配的期望步骤数 / max(期望步骤数, 实际工具调用数)；额外探索调用会降低该值。",
            ],
        )


def _tool_matches(expectation: dict[str, Any], record: Any) -> bool:
    if expectation.get("tool") != getattr(record, "tool_name", None):
        return False
    args = getattr(record, "args", {}) or {}
    for key, needle in (expectation.get("args_contains") or {}).items():
        haystack = str(args.get(key, ""))
        if str(needle) not in haystack:
            return False
    for key, minimum in (expectation.get("args_gte") or {}).items():
        try:
            if int(args.get(key, 0)) < int(minimum):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _tool_accuracy(
    tool_order: list[str],
    tool_records: dict[str, Any],
    expectations: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    actual = [tool_records[item] for item in tool_order if item in tool_records]
    used: set[int] = set()
    steps: list[dict[str, Any]] = []
    matched = 0
    for index, expectation in enumerate(expectations):
        hit_index = None
        for actual_index, record in enumerate(actual):
            if actual_index in used:
                continue
            if _tool_matches(expectation, record):
                hit_index = actual_index
                break
        if hit_index is not None:
            used.add(hit_index)
            matched += 1
            steps.append(
                {
                    "step": index + 1,
                    "expected": expectation,
                    "matched_tool_call_id": getattr(actual[hit_index], "tool_call_id", None),
                    "matched_tool_name": getattr(actual[hit_index], "tool_name", None),
                }
            )
        else:
            steps.append({"step": index + 1, "expected": expectation, "matched_tool_call_id": None})
    expected_count = len(expectations)
    actual_count = len(actual)
    denominator = max(expected_count, actual_count)
    accuracy = (matched / denominator) if denominator else 0.0
    recall = (matched / expected_count) if expected_count else 0.0
    precision = (matched / actual_count) if actual_count else 0.0
    return accuracy, {
        "expected_steps": expected_count,
        "actual_tool_calls": actual_count,
        "matched_steps": matched,
        "recall": recall,
        "precision": precision,
        "denominator": denominator,
        "steps": steps,
    }
