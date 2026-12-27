from __future__ import annotations

import json

from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from devagent.context_policy import (
    build_file_search_middleware,
    build_summarization_middleware,
    summary_trigger,
)
from devagent.middleware import build_anchor_middleware
from devagent.prompts import (
    COMPLETED_INDEX_HEADER,
    STAGE_FOCUS_HEADER,
    render_anchor,
)
from devagent.state_machine import anchor_hash as anchor_hash_of_anchor
from devagent.tools import build_main_tools
from tests.helpers import make_context, make_revised_plan, make_verdict


class FakePlanner:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def revise_plan(self, anchor, current_plan, *, reason, target_stage_id, recent_failures=None):
        self.calls.append(
            {"reason": reason, "target_stage_id": target_stage_id, "recent_failures": recent_failures}
        )
        return make_revised_plan(revision=0)


def _fake_model() -> ChatOpenAI:
    return ChatOpenAI(model="not-called", api_key="test-key", base_url="http://127.0.0.1:9")


def test_full_anchor_overview_and_stage_focus_are_injected_separately(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        system_text, stable_prefix = ctx.compose_prompts()
        anchor = ctx.anchor
        for item in anchor.requirements:
            assert f"[{item.id}] {item.text}" in system_text
        for constraint in anchor.constraints:
            assert constraint in system_text
        assert anchor.objective in system_text
        assert "结构总览" in system_text and "验收标准总览" in system_text
        for line in ctx.plan.structural_overview + ctx.plan.acceptance_overview:
            assert line in system_text

        assert system_text == stable_prefix
        assert STAGE_FOCUS_HEADER not in system_text
        assert "S1-AC1" not in system_text and "S2-AC1" not in system_text

        blocks = ctx.context_prefix_texts()
        assert set(blocks) == {"index", "stage"}
        assert blocks["index"].startswith(COMPLETED_INDEX_HEADER)
        assert blocks["stage"].startswith(STAGE_FOCUS_HEADER)
        assert "S1-AC1" in blocks["stage"] and "S1-AC2" in blocks["stage"]
        assert "S2-AC1" not in blocks["stage"] and "S2-AC2" not in blocks["stage"]
        assert "summary" not in blocks
        assert "kickoff" not in blocks
        assert "short_stage" not in blocks
        assert "task_state" not in blocks
    finally:
        ctx.logger.close()


def test_middleware_injects_only_stage_blocks_and_full_system(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        middleware = build_anchor_middleware(ctx)
        original_messages = [HumanMessage(content="开始"), AIMessage(content="好的")]
        request = ModelRequest(model=_fake_model(), messages=original_messages)
        seen = {}

        def handler(req):
            seen["request"] = req
            return AIMessage(content="done")

        middleware.wrap_model_call(request, handler)
        injected = seen["request"]
        assert isinstance(injected.messages[0], SystemMessage)
        assert injected.messages[0].content.startswith(COMPLETED_INDEX_HEADER)
        assert isinstance(injected.messages[1], SystemMessage)
        assert injected.messages[1].content.startswith(STAGE_FOCUS_HEADER)
        assert "S1-AC1" in injected.messages[1].content
        assert [m.content for m in injected.messages[2:]] == [m.content for m in original_messages]
        assert len(injected.messages) == 4
        rendered = "\n".join(str(message.content) for message in injected.messages)
        assert "程序提醒｜最新" not in rendered
        assert "压缩后阶段需求锚点" not in rendered
        assert "【阶段任务】" not in rendered
        assert "当前阶段任务状态" not in rendered
        assert "尚未压缩" not in rendered
        assert len(original_messages) == 2
        assert "已确认需求锚点" in injected.system_message.content
        assert ctx.anchor.requirements[0].text in injected.system_message.content
        assert "S1-AC1" not in injected.system_message.content
        assert ctx.model_call_count == 1

        log_text = (ctx.run_dir / "events.jsonl").read_text(encoding="utf-8")
        assert '"event": "model_call_injected"' in log_text
        assert ctx.anchor_hash in log_text
    finally:
        ctx.logger.close()


def test_stage_switch_changes_focus_but_stable_prefix_and_anchor_unchanged(tmp_path):
    class PassTester:
        def evaluate(self, stage, attempt_no):
            return make_verdict(stage, [(criterion.id, True, "ok") for criterion in stage.acceptance_criteria])

    ctx = make_context(tmp_path, tester=PassTester())
    try:
        ctx.begin()
        system_1, prefix_1 = ctx.compose_prompts()
        anchor_block_1 = render_anchor(ctx.anchor, ctx.anchor_hash)
        assert anchor_block_1 in system_1

        result = ctx.advance_stage()
        assert result["advanced"] and result["next_stage"]["id"] == "S2"
        assert ctx.machine.current_stage.id == "S2"

        system_2, prefix_2 = ctx.compose_prompts()
        anchor_block_2 = render_anchor(ctx.anchor, ctx.anchor_hash)
        assert system_2 == system_1
        assert prefix_2 == prefix_1
        assert anchor_block_2 == anchor_block_1
        blocks = ctx.context_prefix_texts()
        assert "S2-AC1" in blocks["stage"] and "S2-AC2" in blocks["stage"]
        assert "S1-AC1" not in blocks["stage"]
        assert "S1" in blocks["index"] and COMPLETED_INDEX_HEADER in blocks["index"]
        assert "尚无已完成阶段" not in blocks["index"]
        assert set(blocks) == {"index", "stage"}
        assert ctx.anchor_hash == anchor_hash_of_anchor(ctx.anchor)
    finally:
        ctx.logger.close()


def test_plan_revision_changes_overview_and_rolls_back_but_anchor_never_changes(tmp_path):
    planner = FakePlanner()
    ctx = make_context(tmp_path, planner=planner)
    try:
        ctx.begin()
        old_hash = ctx.anchor_hash
        anchor_snapshot = ctx.anchor.model_dump(mode="json")
        system_1, prefix_1 = ctx.compose_prompts()
        s1 = ctx.plan.stages[0]
        ctx.machine.submit_verdict(make_verdict(s1, [("S1-AC1", True, "ok"), ("S1-AC2", True, "ok")]))
        assert ctx.machine.current_stage.id == "S2"
        s2 = ctx.plan.stages[1]
        fail = make_verdict(
            s2,
            [("S2-AC1", False, "README 缺少退出码说明"), ("S2-AC2", True, "回归通过")],
            recommendation="revise_plan",
            note="验收标准需要明确退出码要求",
        )
        ctx.machine.submit_verdict(fail)

        result = ctx.apply_plan_revision("验收标准对文档的说明不够明确，需要修订总览", "S2")
        assert result["revised"] is True
        assert result["plan_revision"] == 1
        assert result["anchor_changed"] is False
        assert ctx.anchor_hash == old_hash
        assert ctx.anchor.model_dump(mode="json") == anchor_snapshot
        assert ctx.machine.plan_revision == 1
        assert ctx.machine.current_stage.id == "S2"
        assert ctx.machine.rollback_count == 1
        assert planner.calls and planner.calls[0]["target_stage_id"] == "S2"
        assert planner.calls[0]["recent_failures"]

        system_2, prefix_2 = ctx.compose_prompts()
        blocks = ctx.context_prefix_texts()
        assert render_anchor(ctx.anchor, old_hash) in system_2
        assert prefix_2 != prefix_1
        assert "S3" in system_2 and "最终检查" in system_2
        assert "r1" in system_2
        assert "S2-AC1" in blocks["stage"] and "退出码" in blocks["stage"]
        assert "S3-AC1" not in blocks["stage"]
        assert "S1" in blocks["index"]
        assert set(blocks) == {"index", "stage"}

        log_text = (ctx.run_dir / "events.jsonl").read_text(encoding="utf-8")
        assert '"event": "plan_revised"' in log_text
        assert old_hash in log_text
    finally:
        ctx.logger.close()


def test_stage_reset_keeps_history_for_continuous_context_and_writes_completed_index(tmp_path):
    class PassTester:
        def evaluate(self, stage, attempt_no):
            return make_verdict(
                stage,
                [(criterion.id, True, "ok") for criterion in stage.acceptance_criteria],
                summary="S1 全部通过",
            )

    ctx = make_context(tmp_path, tester=PassTester())
    try:
        ctx.workspace.write_text("tool.py", "def hello():\n    return 'hello'\n")
        ctx.begin()
        system_1, _ = ctx.compose_prompts()
        ctx.record_tool_result(
            tool_call_id="call_s1",
            tool_name="write_file",
            args={"path": "tool.py"},
            effect="write",
            raw_content='{"status":"ok","path":"tool.py"}',
            factual_summary='write_file path="tool.py" status=ok',
        )

        result = ctx.advance_stage()
        assert result["advanced"] and ctx.machine.current_stage.id == "S2"
        assert ctx.stage_epoch == 1
        assert len(ctx.completed_stage_index) == 1
        entry = ctx.completed_stage_index[0]
        assert "S1: 通过" in entry and "tool.py" in entry and "S1-AC1" in entry
        assert "S1 全部通过" in entry

        system_2, _ = ctx.compose_prompts()
        assert system_2 == system_1
        blocks = ctx.context_prefix_texts()
        assert "S1: 通过" in blocks["index"] and "tool.py" in blocks["index"]
        assert "S2-AC1" in blocks["stage"]
        assert set(blocks) == {"index", "stage"}

        old_history = [
            HumanMessage(content="旧阶段用户消息"),
            AIMessage(
                content="",
                tool_calls=[{"name": "write_file", "args": {"path": "tool.py"}, "id": "call_s1", "type": "tool_call"}],
            ),
            ToolMessage(content='{"status":"ok"}', tool_call_id="call_s1", name="write_file"),
        ]
        assert [m.content for m in old_history] == ["旧阶段用户消息", "", '{"status":"ok"}']

        snapshot = ctx.report_snapshot()
        assert snapshot["stage_epoch"] == 1
        assert snapshot["completed_stage_index"] == [entry]
        assert "stage_summary" not in snapshot
        assert "read_index" not in snapshot
    finally:
        ctx.logger.close()


def test_stage_advance_control_result_is_attributed_to_previous_stage(tmp_path):
    class PassTester:
        def evaluate(self, stage, attempt_no):
            return make_verdict(
                stage,
                [(criterion.id, True, "ok") for criterion in stage.acceptance_criteria],
                summary="S1 全部通过",
            )

    ctx = make_context(tmp_path, tester=PassTester())
    try:
        ctx.begin()
        tools = {tool.name: tool for tool in build_main_tools(ctx)}
        tool_message = tools["request_stage_advance"].invoke(
            {"name": "request_stage_advance", "args": {}, "type": "tool_call", "id": "call_advance"}
        )
        raw = tool_message.content
        payload = json.loads(raw)
        assert payload["advanced"] is True
        assert payload["stage_id"] == "S1"
        assert ctx.machine.current_stage.id == "S2"

        record = ctx.tool_records["call_advance"]
        assert record.stage_id == "S1"
        assert record.tool_name == "request_stage_advance"

        history = [
            HumanMessage(content="继续"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "request_stage_advance",
                        "args": {},
                        "id": "call_advance",
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(content=raw, tool_call_id="call_advance", name="request_stage_advance"),
        ]
        assert len(history) == 3

        events = [
            json.loads(line)
            for line in (ctx.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        executed = next(
            event
            for event in events
            if event.get("event") == "tool_executed" and event.get("tool_call_id") == "call_advance"
        )
        assert executed["stage_id"] == "S1"
    finally:
        ctx.logger.close()


def test_program_state_tracks_deliverables_without_injecting_task_state(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        blocks = ctx.context_prefix_texts()
        assert set(blocks) == {"index", "stage"}
        _, missing = ctx.stage_deliverable_status()
        assert missing == ["tool.py"]

        tools = {tool.name: tool for tool in build_main_tools(ctx)}
        tools["write_file"].invoke(
            {
                "name": "write_file",
                "args": {"path": "tool.py", "content": "def hello():\n    return 'hello'\n"},
                "type": "tool_call",
                "id": "call_write_progress",
            }
        )
        present, missing = ctx.stage_deliverable_status()
        assert present == ["tool.py"] and missing == []
        assert "task_state" not in ctx.context_prefix_texts()
    finally:
        ctx.logger.close()


def test_stage_deliverable_status_lists_missing_for_partial_workspace(tmp_path):
    plan = make_revised_plan()
    plan = plan.model_copy(deep=True)
    # Use S1 from make_plan with three deliverables for a carved test
    from tests.helpers import make_plan

    stage = make_plan().stages[0]
    stage = stage.model_copy(update={"deliverables": ["tool.py", "README.md", "extra.py"]})
    plan = plan.model_copy(update={"stages": [stage] + plan.stages[1:]})
    ctx = make_context(tmp_path, plan=plan)
    try:
        ctx.begin()
        ctx.workspace.write_text("tool.py", "def run():\n    print('hello')\n")
        ctx.workspace.write_text("README.md", "# demo\n")
        present, missing = ctx.stage_deliverable_status()
        assert present == ["tool.py", "README.md"]
        assert missing == ["extra.py"]
        assert set(ctx.context_prefix_texts()) == {"index", "stage"}
    finally:
        ctx.logger.close()


def test_middleware_limits_parallel_tool_calls_to_three(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        middleware = build_anchor_middleware(ctx)
        tool_calls = [
            {
                "name": "read_file",
                "args": {"path": f"file_{index}.py"},
                "id": f"call_{index}",
                "type": "tool_call",
            }
            for index in range(5)
        ]

        def handler(_request):
            return AIMessage(content="", tool_calls=tool_calls)

        response = middleware.wrap_model_call(
            ModelRequest(model=_fake_model(), messages=[HumanMessage(content="go")]),
            handler,
        )
        assert len(response.tool_calls) == 3
        assert [item["id"] for item in response.tool_calls] == ["call_0", "call_1", "call_2"]
        assert ctx.tool_batch_sizes == [5]
        assert ctx.parallel_batches_limited == 1
        events = [
            json.loads(line)
            for line in (ctx.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        batch_events = [event for event in events if event.get("event") == "parallel_tool_calls"]
        assert batch_events[-1]["tool_call_count"] == 5
        assert batch_events[-1]["served_count"] == 3
        assert batch_events[-1]["limited"] is True
    finally:
        ctx.logger.close()


def test_middleware_limits_parallel_tool_calls_inside_model_response(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        middleware = build_anchor_middleware(ctx)
        tool_calls = [
            {
                "name": "read_file",
                "args": {"path": f"doc_{index}.py"},
                "id": f"call_{index}",
                "type": "tool_call",
            }
            for index in range(4)
        ]

        def handler(_request):
            return ModelResponse(result=[AIMessage(content="", tool_calls=tool_calls)])

        response = middleware.wrap_model_call(
            ModelRequest(model=_fake_model(), messages=[HumanMessage(content="go")]),
            handler,
        )
        assert isinstance(response, ModelResponse)
        assert len(response.result[0].tool_calls) == 3
        assert ctx.parallel_batches_limited == 1
        events = [
            json.loads(line)
            for line in (ctx.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        batch_events = [event for event in events if event.get("event") == "parallel_tool_calls"]
        assert batch_events[-1]["tool_call_count"] == 4
        assert batch_events[-1]["served_count"] == 3
        assert batch_events[-1]["limited"] is True
    finally:
        ctx.logger.close()


def test_stop_loss_guards_and_pause_after_stage(tmp_path):
    import pytest

    from devagent.context import RunStopRequested
    from devagent.metrics import MetricsRecorder

    class PassTester:
        def evaluate(self, stage, attempt_no):
            return make_verdict(stage, [(criterion.id, True, "ok") for criterion in stage.acceptance_criteria])

    ctx = make_context(tmp_path)
    recorder = MetricsRecorder(scenario="test", model="deepseek-flash")
    ctx.metrics = recorder
    try:
        ctx.begin()
        # cost limit
        recorder.calls.append(type("Call", (), {"cost_cny": 5.01})())
        with pytest.raises(RunStopRequested) as exc_info:
            ctx.check_stop_loss()
        assert exc_info.value.reason == "cost_limit"
        recorder.calls.clear()

        # compression limit
        ctx.compression_count = 51
        with pytest.raises(RunStopRequested) as exc_info:
            ctx.check_stop_loss()
        assert exc_info.value.reason == "compression_limit"
        ctx.compression_count = 0

        # read-only streak
        for index in range(20):
            ctx.record_tool_result(
                tool_call_id=f"r_{index}",
                tool_name="read_file",
                args={"path": "a.py"},
                effect="read",
                raw_content="x",
                factual_summary=f'read_file path="a.py" line {index}',
            )
        with pytest.raises(RunStopRequested) as exc_info:
            ctx.check_stop_loss()
        assert exc_info.value.reason == "read_only_loop"

        ctx2 = make_context(tmp_path / "pause", tester=PassTester())
        try:
            ctx2.begin()
            result = ctx2.advance_stage()
            assert result["advanced"] and ctx2.machine.current_stage.id == "S2"
            ctx2.stop_after_stage = "S1"
            with pytest.raises(RunStopRequested) as exc_info:
                ctx2.check_stop_loss()
            assert exc_info.value.reason == "paused_after_stage"

            state = ctx2.report_snapshot()
            ctx3 = make_context(tmp_path / "resume", tester=PassTester())
            try:
                ctx3.restore_from_state(state)
                assert ctx3.machine.run_status.value == "running"
                assert ctx3.machine.current_stage.id == "S2"
                assert ctx3.machine.records[0].status.value == "passed"
                assert ctx3.completed_stage_index == ctx2.completed_stage_index
                ctx3.stop_after_stage = None
                ctx3.check_stop_loss()
            finally:
                ctx3.logger.close()
        finally:
            ctx2.logger.close()
    finally:
        ctx.logger.close()


def test_prose_deliverable_is_not_treated_as_missing_file(tmp_path):
    from tests.helpers import make_plan

    stage = make_plan().stages[0]
    stage = stage.model_copy(
        update={
            "deliverables": [
                "tool.py",
                "可重复运行的测试命令：`python -m unittest` 退出码 0",
            ]
        }
    )
    plan = make_plan().model_copy(update={"stages": [stage, make_plan().stages[1]]})
    ctx = make_context(tmp_path, plan=plan)
    try:
        ctx.begin()
        ctx.workspace.write_text("tool.py", "print('hi')\n")
        present, missing = ctx.stage_deliverable_status()
        assert present == ["tool.py"]
        assert missing == []
        assert "task_state" not in ctx.context_prefix_texts()
    finally:
        ctx.logger.close()


def test_middleware_injects_loop_warning_after_repeated_read_only_calls(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        for index in range(10):
            ctx.record_tool_result(
                tool_call_id=f"call_read_{index}",
                tool_name="read_file",
                args={"path": "tool.py"},
                effect="read",
                raw_content="x",
                factual_summary=f'read_file path="tool.py" lines=1-1/1 chars=1',
            )
        assert ctx.read_only_streak() == 10
        middleware = build_anchor_middleware(ctx)
        seen = {}

        def handler(req):
            seen["request"] = req
            return AIMessage(content="done")

        middleware.wrap_model_call(
            ModelRequest(model=_fake_model(), messages=[HumanMessage(content="继续")]),
            handler,
        )
        last = seen["request"].messages[-1]
        assert isinstance(last, SystemMessage)
        assert "程序防循环提醒" in last.content
        assert "tool.py" in last.content
        assert "request_stage_advance" in last.content
    finally:
        ctx.logger.close()
