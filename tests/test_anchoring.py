from __future__ import annotations

from langchain.agents.middleware import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from devagent.middleware import build_anchor_middleware
from devagent.prompts import STAGE_FOCUS_HEADER, render_anchor
from devagent.state_machine import anchor_hash as anchor_hash_of_anchor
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
        system_text, stable_prefix, reminder = ctx.compose_prompts()
        anchor = ctx.anchor
        for item in anchor.requirements:
            assert f"[{item.id}] {item.text}" in system_text
        for constraint in anchor.constraints:
            assert constraint in system_text
        assert anchor.objective in system_text
        assert "结构总览" in system_text and "验收标准总览" in system_text
        for line in ctx.plan.structural_overview + ctx.plan.acceptance_overview:
            assert line in system_text

        assert STAGE_FOCUS_HEADER in system_text
        assert "S1-AC1" in system_text and "S1-AC2" in system_text
        assert "S2-AC1" not in system_text and "S2-AC2" not in system_text
        assert system_text.startswith(stable_prefix)
        assert "S1-AC1" not in stable_prefix
        assert "已确认需求锚点" in stable_prefix

        assert 0 < len(reminder) < 340
        assert "程序提醒｜最新" in reminder
        assert "S1" in reminder and "核心实现与参数" in reminder
        assert anchor.constraints[0] in reminder
        assert "request_stage_advance" in reminder
    finally:
        ctx.logger.close()


def test_middleware_appends_ephemeral_reminder_at_latest_position_and_injects_full_system(tmp_path):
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
        assert isinstance(injected.messages[-1], SystemMessage)
        assert "程序提醒｜最新" in injected.messages[-1].content
        assert injected.messages[:-1] == original_messages
        assert len(original_messages) == 2
        assert "已确认需求锚点" in injected.system_message.content
        assert ctx.anchor.requirements[0].text in injected.system_message.content
        assert ctx.model_call_count == 1

        log_text = (ctx.run_dir / "events.jsonl").read_text(encoding="utf-8")
        assert '"event": "model_call_injected"' in log_text
        assert ctx.anchor_hash in log_text
        assert '"folded_tool_call_ids_in_view": []' in log_text
    finally:
        ctx.logger.close()


def test_folded_results_are_projected_in_model_request_but_controls_stay_visible(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        raw = "RAW_READ_PAYLOAD_SHOULD_DISAPPEAR_AFTER_FOLD"
        ctx.record_tool_result(
            tool_call_id="call_read",
            tool_name="read_file",
            args={"path": "a.py"},
            effect="read",
            raw_content=raw,
            factual_summary='read_file path="a.py" lines=1-1/1 chars=18',
        )
        ctx.fold_tool_result("call_read", "已读完")
        ctx.record_tool_result(
            tool_call_id="call_advance",
            tool_name="request_stage_advance",
            args={},
            effect="control",
            raw_content='{"advanced": false}',
            factual_summary="request_stage_advance result=failed",
        )
        messages = [
            HumanMessage(content="go"),
            AIMessage(
                content="",
                tool_calls=[{"name": "read_file", "args": {"path": "a.py"}, "id": "call_read", "type": "tool_call"}],
            ),
            ToolMessage(content=raw, tool_call_id="call_read", name="read_file"),
            AIMessage(
                content="",
                tool_calls=[{"name": "request_stage_advance", "args": {}, "id": "call_advance", "type": "tool_call"}],
            ),
            ToolMessage(content='{"advanced": false}', tool_call_id="call_advance", name="request_stage_advance"),
        ]
        middleware = build_anchor_middleware(ctx)
        seen = {}

        def handler(req):
            seen["request"] = req
            return AIMessage(content="done")

        middleware.wrap_model_call(ModelRequest(model=_fake_model(), messages=messages), handler)
        injected = seen["request"].messages
        tool_messages = [message for message in injected if isinstance(message, ToolMessage)]
        assert tool_messages[0].content.startswith("[已折叠")
        assert raw not in tool_messages[0].content
        assert tool_messages[1].content == '{"advanced": false}'
        assert "RAW_READ_PAYLOAD_SHOULD_DISAPPEAR_AFTER_FOLD" not in " ".join(
            str(message.content) for message in injected[:-1]
        )
        log_text = (ctx.run_dir / "events.jsonl").read_text(encoding="utf-8")
        assert '"folded_tool_call_ids_in_view": ["call_read"]' in log_text
    finally:
        ctx.logger.close()


def test_stage_switch_changes_focus_and_reminder_but_stable_prefix_and_anchor_unchanged(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        system_1, prefix_1, reminder_1 = ctx.compose_prompts()
        anchor_block_1 = render_anchor(ctx.anchor, ctx.anchor_hash)
        assert anchor_block_1 in system_1

        s1 = ctx.plan.stages[0]
        outcome = ctx.machine.submit_verdict(
            make_verdict(s1, [("S1-AC1", True, "ok"), ("S1-AC2", True, "ok")])
        )
        assert outcome.advanced and ctx.machine.current_stage.id == "S2"

        system_2, prefix_2, reminder_2 = ctx.compose_prompts()
        anchor_block_2 = render_anchor(ctx.anchor, ctx.anchor_hash)
        assert prefix_2 == prefix_1
        assert anchor_block_2 == anchor_block_1
        assert system_2.startswith(prefix_1)
        assert anchor_block_1 in system_2
        assert "S2-AC1" in system_2 and "S2-AC2" in system_2
        assert "S1-AC1" not in system_2
        assert reminder_2 != reminder_1
        assert "S2" in reminder_2 and "文档与回归" in reminder_2
        assert "S1/2" not in reminder_2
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
        system_1, prefix_1, _ = ctx.compose_prompts()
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

        system_2, prefix_2, reminder_2 = ctx.compose_prompts()
        assert render_anchor(ctx.anchor, old_hash) in system_2
        assert prefix_2 != prefix_1
        assert "S3" in system_2 and "最终检查" in system_2
        assert "r1" in system_2
        assert "S2-AC1" in system_2 and "退出码" in system_2
        assert "S3-AC1" not in system_2
        assert "r1" in reminder_2 and "S2" in reminder_2

        log_text = (ctx.run_dir / "events.jsonl").read_text(encoding="utf-8")
        assert '"event": "plan_revised"' in log_text
        assert old_hash in log_text
    finally:
        ctx.logger.close()
