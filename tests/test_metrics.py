from __future__ import annotations

from types import SimpleNamespace

from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from devagent.metrics import (
    MetricsRecorder,
    _allocate,
    _cost_breakdown,
    _extract_callback_usage,
    _extract_usage,
    _price_band,
    _tool_accuracy,
    build_model_call_capture,
)
from devagent.middleware import build_anchor_middleware
from devagent.prompts import BASE_SYSTEM_PROMPT
from tests.helpers import make_context


def _usage_message(
    *,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
) -> AIMessage:
    uncached = input_tokens - cached_tokens
    return AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_token_details": {"cache_read": cached_tokens},
        },
        response_metadata={
            "token_usage": {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "prompt_cache_hit_tokens": cached_tokens,
                "prompt_cache_miss_tokens": uncached,
            }
        },
    )


def _response(*, input_tokens: int, cached_tokens: int, output_tokens: int = 10) -> ModelResponse:
    return ModelResponse(
        result=[
            _usage_message(
                input_tokens=input_tokens,
                cached_tokens=cached_tokens,
                output_tokens=output_tokens,
            )
        ]
    )


def test_extract_usage_reads_model_response_and_deepseek_cache_fields():
    response = _response(input_tokens=2045, cached_tokens=1792, output_tokens=2)
    usage = _extract_usage(response)
    assert usage == {
        "input_tokens": 2045,
        "cached_tokens": 1792,
        "uncached_tokens": 253,
        "output_tokens": 2,
    }


def test_extract_usage_handles_missing_usage():
    assert _extract_usage(SimpleNamespace(result=[AIMessage(content="no usage")])) == {}


def test_extract_callback_usage_reads_llm_output_token_usage():
    response = SimpleNamespace(
        llm_output={
            "token_usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "prompt_cache_hit_tokens": 600,
                "prompt_cache_miss_tokens": 400,
            }
        },
        generations=[],
    )
    usage = _extract_callback_usage(response)
    assert usage == {
        "input_tokens": 1000,
        "cached_tokens": 600,
        "uncached_tokens": 400,
        "output_tokens": 50,
    }


def test_cost_breakdown_peak_and_off_peak_deepseek_flash_prices():
    assert _price_band("2026-12-21T10:00:00+08:00") == "peak"
    assert _price_band("2026-12-21T12:30:00+08:00") == "off_peak"
    assert _price_band("2026-12-21T19:00:00+08:00") == "off_peak"
    assert _price_band("2026-12-20T10:00:00+08:00") == "off_peak"

    peak_cost, peak_parts, peak_band = _cost_breakdown(
        cached_tokens=1_000_000,
        uncached_tokens=1_000_000,
        output_tokens=1_000_000,
        model="deepseek-flash",
        timestamp="2026-12-21T10:00:00+08:00",
    )
    assert peak_band == "peak"
    assert peak_cost == 0.04 + 2.0 + 8.0
    assert peak_parts == {"cached_input": 0.04, "uncached_input": 2.0, "output": 8.0}

    off_cost, _, off_band = _cost_breakdown(
        cached_tokens=1_000_000,
        uncached_tokens=1_000_000,
        output_tokens=1_000_000,
        model="deepseek-flash",
        timestamp="2026-12-21T20:00:00+08:00",
    )
    assert off_band == "off_peak"
    assert off_cost == 0.02 + 1.0 + 4.0


def test_allocate_sums_exactly_to_actual_uncached_tokens():
    result = _allocate(
        {
            "history_delta": 30,
            "injected_requirement": 70,
            "latest_message": 10,
            "other_prefix": 25,
        },
        total=1000,
    )
    assert sum(result.values()) == 1000
    assert set(result) == {
        "history_delta",
        "injected_requirement",
        "latest_message",
        "other_prefix",
        "unattributed",
    }
    assert result["unattributed"] == 0


def _capture(
    *,
    call_index: int,
    system_text: str,
    messages: list,
    reminder: str = "程序提醒｜最新：继续当前阶段",
):
    return build_model_call_capture(
        call_index=call_index,
        stage_id="S1",
        plan_revision=0,
        system_text=system_text,
        stable_prefix=system_text,
        reminder=reminder,
        messages=messages,
        tools=[],
        timestamp="2026-12-21T10:00:00+08:00",
    )


def test_recorder_attributes_requirement_history_and_latest_reminder():
    recorder = MetricsRecorder(model="deepseek-flash")
    system_text = BASE_SYSTEM_PROMPT + "\n已确认需求锚点：测试需求"
    reminder = "程序提醒｜最新：继续当前阶段"

    first = _capture(
        call_index=1,
        system_text=system_text,
        messages=[HumanMessage(content="开始执行"), SystemMessage(content=reminder)],
        reminder=reminder,
    )
    first_call = recorder.record_main_call(
        first,
        _response(input_tokens=1000, cached_tokens=600, output_tokens=20),
    )
    assert first_call.usage_source == "api"
    assert first_call.uncached_tokens == 400
    assert sum(first_call.uncached_breakdown.values()) == 400
    assert first_call.uncached_breakdown["injected_requirement"] > 0
    assert first_call.uncached_breakdown["latest_message"] > 0
    assert first_call.system_changed is True
    assert first_call.system_changed is True

    second = _capture(
        call_index=2,
        system_text=system_text,
        messages=[
            HumanMessage(content="开始执行"),
            AIMessage(content="好的"),
            HumanMessage(content="继续"),
            SystemMessage(content=reminder),
        ],
        reminder=reminder,
    )
    second_call = recorder.record_main_call(
        second,
        _response(input_tokens=1200, cached_tokens=1000, output_tokens=30),
    )
    assert second_call.uncached_tokens == 200
    assert sum(second_call.uncached_breakdown.values()) == 200
    assert second_call.uncached_breakdown["injected_requirement"] == 0
    assert second_call.uncached_breakdown["history_delta"] > 0
    assert second_call.uncached_breakdown["latest_message"] > 0
    assert second_call.system_changed is False
    assert second_call.history_messages_in_request == 3


def test_recorder_marks_external_and_missing_usage_calls_unattributed():
    recorder = MetricsRecorder(model="deepseek-flash")
    external = recorder.record_external_call(
        actor="tester",
        stage_id="S1",
        plan_revision=None,
        usage={"input_tokens": 500, "cached_tokens": 200, "uncached_tokens": 300, "output_tokens": 40},
        timestamp="2026-12-21T10:00:00+08:00",
    )
    assert external.actor == "tester"
    assert external.breakdown_source == "unattributed"
    assert external.uncached_breakdown["unattributed"] == 300

    capture = _capture(
        call_index=2,
        system_text=BASE_SYSTEM_PROMPT,
        messages=[HumanMessage(content="hi")],
    )
    missing = recorder.record_main_call(capture, AIMessage(content="no usage"))
    assert missing.usage_source == "missing"
    assert missing.uncached_breakdown["unattributed"] == missing.uncached_tokens
    assert missing.cost_cny == 0.0


def test_tool_accuracy_uses_rule_based_sequential_matching():
    records = {
        "t1": SimpleNamespace(tool_name="list_files", args={"pattern": "**/*.py"}, tool_call_id="t1"),
        "t2": SimpleNamespace(tool_name="read_file", args={"path": "a.py", "start_line": 1}, tool_call_id="t2"),
        "t3": SimpleNamespace(tool_name="run_command", args={"command": "python -m unittest"}, tool_call_id="t3"),
    }
    expectations = [
        {"tool": "list_files", "args_contains": {"pattern": ".py"}},
        {"tool": "read_file", "args_contains": {"path": "a.py"}, "args_gte": {"start_line": 1}},
    ]
    accuracy, detail = _tool_accuracy(["t1", "t2", "t3"], records, expectations)
    assert detail["matched_steps"] == 2
    assert detail["actual_tool_calls"] == 3
    assert detail["recall"] == 1.0
    assert detail["precision"] == 2 / 3
    assert accuracy == 2 / 3

    wrong_order_accuracy, wrong_detail = _tool_accuracy(
        ["t2", "t1"],
        records,
        [{"tool": "list_files"}, {"tool": "read_file"}],
    )
    assert wrong_detail["matched_steps"] == 2
    assert wrong_order_accuracy == 1.0


def test_finalize_aggregates_cost_stage_pass_rate_and_actors(tmp_path):
    logger = make_context(tmp_path).logger
    try:
        recorder = MetricsRecorder(model="deepseek-flash", logger=logger)
        capture = _capture(
            call_index=1,
            system_text=BASE_SYSTEM_PROMPT + "\n需求锚点",
            messages=[HumanMessage(content="go")],
        )
        recorder.record_main_call(capture, _response(input_tokens=1000, cached_tokens=500, output_tokens=100))
        recorder.record_external_call(
            actor="tester",
            stage_id="S1",
            plan_revision=None,
            usage={"input_tokens": 200, "cached_tokens": 0, "uncached_tokens": 200, "output_tokens": 20},
            timestamp="2026-12-21T10:00:00+08:00",
        )
        tool_records = {
            "t1": SimpleNamespace(
                tool_name="read_file",
                args={"path": "a.py"},
                tool_call_id="t1",
                raw_content="x" * 4000,
            )
        }
        metrics = recorder.finalize(
            run_id="run-1",
            scenario="unit",
            task_success=True,
            tool_calls=1,
            compressions_count=0,
            stage_records=[
                SimpleNamespace(status="passed", attempts=1),
                SimpleNamespace(status="passed", attempts=2),
            ],
            revisions=1,
            tool_expectations=[{"tool": "read_file"}],
            tool_order=["t1"],
            tool_records=tool_records,
            started_at="2026-12-21T02:00:00+00:00",
            finished_at="2026-12-21T02:01:00+00:00",
            model="deepseek-flash",
            temperature=0.0,
        )
        payload = metrics.to_dict()
        assert payload["run_id"] == "run-1"
        assert payload["model_calls"] == 2
        assert payload["total_input_tokens"] == 1200
        assert payload["total_cached_tokens"] == 500
        assert payload["total_uncached_tokens"] == 700
        assert payload["total_output_tokens"] == 120
        assert payload["cached_rate"] == 500 / 1200
        assert payload["stage_pass_rate"] == 0.5
        assert payload["tool_accuracy"] == 1.0
        assert payload["actor_totals"]["main_agent"]["calls"] == 1
        assert payload["actor_totals"]["tester"]["calls"] == 1
        assert payload["cost_cny"] > 0
        assert sum(payload["cost_breakdown_cny"].values()) == payload["cost_cny"]
        assert sum(payload["uncached_breakdown_totals"].values()) == payload["total_uncached_tokens"]
        assert payload["pricing"]["source_url"].startswith("https://api-docs.deepseek.com/")
    finally:
        logger.close()


def test_middleware_records_main_call_and_error_path(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        recorder = MetricsRecorder(model="deepseek-flash")
        ctx.metrics = recorder
        recorder.attach_logger(ctx.logger)
        middleware = build_anchor_middleware(ctx)
        request = ModelRequest(model=_fake_model(), messages=[HumanMessage(content="开始")])

        def handler(req):
            return _response(input_tokens=800, cached_tokens=300, output_tokens=15)

        middleware.wrap_model_call(request, handler)
        assert len(recorder.calls) == 1
        call = recorder.calls[0]
        assert call.actor == "main_agent"
        assert call.stage_id == "S1"
        assert call.input_tokens_total == 800
        assert call.cached_tokens == 300
        assert call.uncached_tokens == 500
        assert sum(call.uncached_breakdown.values()) == 500

        def failing_handler(req):
            raise RuntimeError("boom")

        marker = ModelRequest(model=_fake_model(), messages=[HumanMessage(content="再来")])
        try:
            middleware.wrap_model_call(marker, failing_handler)
        except RuntimeError:
            pass
        else:
            raise AssertionError("handler error should propagate")
        assert len(recorder.calls) == 2
        assert "boom" in (recorder.calls[1].error or "")
    finally:
        ctx.logger.close()


def _fake_model() -> ChatOpenAI:
    return ChatOpenAI(model="not-called", api_key="test-key", base_url="http://127.0.0.1:9")
