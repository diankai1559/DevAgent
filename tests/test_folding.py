from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from devagent.context import FoldError
from tests.helpers import add_tool_record, make_context


def test_read_result_fold_is_one_line_projection_and_raw_stays_in_log(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        raw = '{"path":"a.py","content":"1| print(42)\\n2| # TOP_SECRET_RAW_CONTENT"}'
        ctx.record_tool_result(
            tool_call_id="call_read",
            tool_name="read_file",
            args={"path": "a.py"},
            effect="read",
            raw_content=raw,
            factual_summary='read_file path="a.py" lines=1-2/2 chars=35 sha256=abcdef123456',
            foldable=True,
        )
        history = [
            HumanMessage(content="读取 a.py"),
            AIMessage(
                content="",
                tool_calls=[{"name": "read_file", "args": {"path": "a.py"}, "id": "call_read", "type": "tool_call"}],
            ),
            ToolMessage(content=raw, tool_call_id="call_read", name="read_file"),
        ]
        result = ctx.fold_tool_result("call_read", "文件内容已理解，不再需要\n原始输出")
        folded = result["folded_content"]
        assert result["folded"] is True and result["already_folded"] is False
        assert "\n" not in folded and folded.startswith("[已折叠")
        assert "只读结果" in folded and "要点" in folded
        assert 'read_file path="a.py" lines=1-2/2 chars=35 sha256=abcdef123456' in folded
        assert "原始结果见日志 events.jsonl#" in folded
        assert "TOP_SECRET_RAW_CONTENT" not in folded

        projected, folded_ids = ctx.project_messages(history)
        assert folded_ids == ["call_read"]
        assert projected[2].content == folded
        assert projected[2].tool_call_id == "call_read"
        assert history[2].content == raw

        log_text = (ctx.run_dir / "events.jsonl").read_text(encoding="utf-8")
        assert "TOP_SECRET_RAW_CONTENT" in log_text
        assert '"event": "tool_result_folded"' in log_text
        assert result["raw_ref"] in log_text
    finally:
        ctx.logger.close()


def test_write_result_fold_keeps_factual_summary_and_missing_summary_is_refused(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        raw = '{"status":"ok","path":"tool.py","bytes":120,"sha256":"deadbeefcafebabe"}'
        summary = 'write_file path="tool.py" status=ok bytes=120 sha256=deadbeefcafe'
        ctx.record_tool_result(
            tool_call_id="call_write",
            tool_name="write_file",
            args={"path": "tool.py", "content": "print('hello')"},
            effect="write",
            raw_content=raw,
            factual_summary=summary,
            foldable=True,
        )
        result = ctx.fold_tool_result("call_write", "旧版本已写入且不再需要内容")
        folded = result["folded_content"]
        assert "写操作" in folded and "事实摘要" in folded
        assert summary in folded
        assert "deadbeefcafebabe" not in folded

        with pytest.raises(ValueError, match="事实摘要"):
            ctx.record_tool_result(
                tool_call_id="call_bad_write",
                tool_name="write_file",
                args={},
                effect="write",
                raw_content="{}",
                factual_summary="   ",
            )

        add_tool_record(
            ctx,
            tool_call_id="call_legacy_write",
            tool_name="write_file",
            effect="write",
            raw_content='{"status":"ok"}',
            factual_summary="",
        )
        with pytest.raises(FoldError, match="事实摘要"):
            ctx.fold_tool_result("call_legacy_write", "尝试折叠")
    finally:
        ctx.logger.close()


def test_control_results_and_unknown_targets_are_refused(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        ctx.record_tool_result(
            tool_call_id="call_advance",
            tool_name="request_stage_advance",
            args={},
            effect="control",
            raw_content='{"advanced": false}',
            factual_summary="request_stage_advance result=failed",
            foldable=True,
        )
        assert ctx.tool_records["call_advance"].foldable is False
        with pytest.raises(FoldError, match="控制面"):
            ctx.fold_tool_result("call_advance", "想折叠控制结果")

        ctx.record_tool_result(
            tool_call_id="call_read_2",
            tool_name="read_file",
            args={"path": "b.py"},
            effect="read",
            raw_content="raw-b",
            factual_summary='read_file path="b.py" lines=1-2/2 chars=5',
        )
        with pytest.raises(FoldError) as excinfo:
            ctx.fold_tool_result("call_missing", "不存在")
        assert excinfo.value.candidates
        assert excinfo.value.candidates[0]["tool_call_id"] == "call_read_2"

        first = ctx.fold_tool_result("call_read_2", "不再需要")
        second = ctx.fold_tool_result("call_read_2", "再次折叠")
        assert first["already_folded"] is False
        assert second["already_folded"] is True
        assert ctx.folded_ids == ["call_read_2"]
    finally:
        ctx.logger.close()
