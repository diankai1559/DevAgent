from __future__ import annotations

import json


from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from devagent.context_policy import (
    COMPACTION_INSTRUCTION,
    COMPRESS_HEADROOM_TOKENS,
    DEFAULT_MAX_INPUT_TOKENS,
    CachedSummarizationMiddleware,
    build_file_search_middleware,
    build_summarization_middleware,
    estimate_prompt_overhead_tokens,
    summary_trigger,
)
from devagent.tools import build_main_tools
from tests.helpers import make_context


def _model_with_profile() -> ChatOpenAI:
    model = ChatOpenAI(model="not-called", api_key="test-key", base_url="http://127.0.0.1:9")
    model.profile = {"max_input_tokens": 1_000_000, "max_output_tokens": 100_000}
    return model


def test_summarization_middleware_uses_model_context_fraction_and_keeps_recent_tokens(monkeypatch):
    monkeypatch.delenv("DEVAGENT_COMPRESS_TRIGGER_TOKENS", raising=False)
    monkeypatch.delenv("DEVAGENT_COMPRESS_KEEP_TOKENS", raising=False)
    model = _model_with_profile()
    assert summary_trigger(model) == ("fraction", 0.85)
    middleware = build_summarization_middleware(model)
    assert isinstance(middleware, SummarizationMiddleware)
    assert middleware.trigger == ("fraction", 0.85)
    assert middleware.keep == ("tokens", 15000)
    assert middleware.trim_tokens_to_summarize is None

    monkeypatch.setenv("DEVAGENT_COMPRESS_TRIGGER_TOKENS", "50000")
    assert summary_trigger(model) == ("tokens", 50000)
    monkeypatch.setenv("DEVAGENT_COMPRESS_KEEP_TOKENS", "12000")
    assert build_summarization_middleware(model).keep == ("tokens", 12000)


def test_summarization_trigger_counts_fixed_prompt_overhead_but_keep_budget_is_message_only(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        model = _model_with_profile()
        tools = build_main_tools(ctx)
        search = build_file_search_middleware(tmp_path)
        overhead = estimate_prompt_overhead_tokens(ctx, list(search.tools) + tools)
        assert overhead > 0
        assert DEFAULT_MAX_INPUT_TOKENS == 400_000

        middleware = build_summarization_middleware(model, overhead_tokens=lambda: 10_000)
        messages = [HumanMessage(content="hello " * 100)]
        base_partial = middleware._partial_token_counter(messages)
        assert middleware.token_counter(messages) == base_partial + 10_000
        # The 15k retention budget must not include the fixed prompt overhead.
        assert middleware._partial_token_counter is not middleware.token_counter
    finally:
        ctx.logger.close()


def test_cached_summarization_appends_instruction_to_current_conversation(tmp_path, monkeypatch):
    monkeypatch.setenv("DEVAGENT_COMPRESS_TRIGGER_TOKENS", "1000")

    captured: list[dict] = []

    class CapturingModel(FakeListChatModel):
        def bind_tools(self, tools, **kwargs):
            captured.append({"bound_tools": list(tools), "kwargs": kwargs})
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            captured.append({"messages": list(messages)})
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    @tool
    def ping(text: str) -> str:
        """ping"""
        return text

    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        model = CapturingModel(responses=["SUMMARY_OK"])
        model.profile = {"max_input_tokens": 400_000, "max_output_tokens": 393_216}
        middleware = build_summarization_middleware(
            model,
            ctx=ctx,
            tools=[ping],
            overhead_tokens=lambda: 500,
        )
        assert isinstance(middleware, CachedSummarizationMiddleware)
        messages = [HumanMessage(content="old " * 60000), AIMessage(content="recent")]
        result = middleware.before_model({"messages": messages}, None)

        assert result is not None
        assert ctx.compression_count == 1
        assert [type(m).__name__ for m in result["messages"]] == [
            "RemoveMessage",
            "HumanMessage",
            "AIMessage",
        ]
        assert "SUMMARY_OK" in result["messages"][1].content

        bind = next(item for item in captured if "bound_tools" in item)
        assert len(bind["bound_tools"]) == 1
        # 摘要调用必须与主请求保持同样的工具块：覆盖 tool_choice 会让 provider
        # 丢掉工具 schema，整段 prompt cache 失效。
        assert "tool_choice" not in bind["kwargs"]

        sent = next(item["messages"] for item in captured if "messages" in item)
        assert sent[0].content.startswith("你是")
        assert sent[1].content.startswith("## 已完成阶段索引")
        assert sent[2].content.startswith("## 当前阶段需求")
        assert sent[3].content == messages[0].content
        assert sent[4].content == messages[1].content
        assert sent[-1].content == COMPACTION_INSTRUCTION

        events = [
            json.loads(line)
            for line in (ctx.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        compressed = [event for event in events if event.get("event") == "context_compressed"][-1]
        assert compressed["mechanism"] == "langchain_summarization_cached_prompt"
        assert compressed["compression_count"] == 1
        assert "compression_cost_cny" in compressed
    finally:
        ctx.logger.close()


def test_trigger_below_overhead_plus_keep_is_raised_to_avoid_recompression_loop(tmp_path, monkeypatch):
    monkeypatch.setenv("DEVAGENT_COMPRESS_TRIGGER_TOKENS", "20000")
    monkeypatch.setenv("DEVAGENT_COMPRESS_KEEP_TOKENS", "15000")
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        model = _model_with_profile()
        middleware = build_summarization_middleware(
            model,
            ctx=ctx,
            tools=[],
            overhead_tokens=lambda: 12_000,
        )
        assert middleware.trigger == ("tokens", 20_000)
        assert middleware.before_model({"messages": [HumanMessage(content="hi")]}, None) is None

        expected = 12_000 + 15_000 + COMPRESS_HEADROOM_TOKENS
        assert middleware.trigger == ("tokens", expected)
        assert middleware._trigger_clauses == [{"tokens": expected}]  # noqa: SLF001

        events = [
            json.loads(line)
            for line in (ctx.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        guard = [event for event in events if event.get("event") == "compression_guard_adjusted"]
        assert guard, "trigger 被抬高时必须留审计日志"
        assert guard[-1]["requested_trigger_tokens"] == 20_000
        assert guard[-1]["adjusted_trigger_tokens"] == expected
    finally:
        ctx.logger.close()


def test_file_search_middleware_provides_langchain_grep_and_glob_tools(tmp_path):
    (tmp_path / "app.py").write_text("def hello():\n    return 'hello'\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# demo\nhello\n", encoding="utf-8")
    middleware = build_file_search_middleware(tmp_path)
    tools = {tool.name: tool for tool in middleware.tools}
    assert set(tools) == {"glob_search", "grep_search"}

    glob_result = tools["glob_search"].invoke({"pattern": "**/*.py"})
    assert "/app.py" in glob_result

    grep_result = tools["grep_search"].invoke(
        {"pattern": "hello", "path": "/", "include": "*.py", "output_mode": "content"}
    )
    assert "/app.py:1:def hello():" in grep_result
    assert "/app.py:2:    return 'hello'" in grep_result


def test_read_file_allows_repeated_reads_and_virtual_root_path(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        (ctx.workspace.root / "tool.py").write_text("print('hello')\nprint('world')\n", encoding="utf-8")
        tools = {tool.name: tool for tool in build_main_tools(ctx)}
        assert {"read_file", "write_file", "edit_file", "run_command", "request_stage_advance", "request_plan_revision"} == set(tools)
        assert not hasattr(ctx, "read_index")

        args = {"path": "tool.py", "start_line": 1, "end_line": 2}
        first = json.loads(
            tools["read_file"].invoke(
                {"name": "read_file", "args": args, "type": "tool_call", "id": "read_1"}
            ).content
        )
        second = json.loads(
            tools["read_file"].invoke(
                {"name": "read_file", "args": args, "type": "tool_call", "id": "read_2"}
            ).content
        )
        virtual = json.loads(
            tools["read_file"].invoke(
                {
                    "name": "read_file",
                    "args": {"path": "/tool.py", "start_line": 1, "end_line": 1},
                    "type": "tool_call",
                    "id": "read_3",
                }
            ).content
        )
        assert "1| print('hello')" in first["content"]
        assert second == first
        assert virtual["path"] == "tool.py"
        assert "1| print('hello')" in virtual["content"]
    finally:
        ctx.logger.close()


def test_edit_file_replaces_unique_fragment_and_rejects_ambiguous_or_missing(tmp_path):
    ctx = make_context(tmp_path)
    try:
        ctx.begin()
        ctx.workspace.write_text(
            "tool.py",
            "def hello():\n    return 'hello'\n\n\ndef bye():\n    return 'bye'\n",
        )
        tools = {tool.name: tool for tool in build_main_tools(ctx)}

        def call(tool_call_id: str, **args) -> dict:
            return json.loads(
                tools["edit_file"].invoke(
                    {"name": "edit_file", "args": args, "type": "tool_call", "id": tool_call_id}
                ).content
            )

        ok = call("edit_1", path="tool.py", old_string="return 'bye'", new_string="return 'bye!'")
        assert ok["status"] == "ok" and ok["replaced"] == 1
        content = (ctx.workspace.root / "tool.py").read_text(encoding="utf-8")
        assert "return 'bye!'" in content and "return 'hello'" in content
        assert ctx.tool_records["edit_1"].tool_name == "edit_file"
        assert ctx.tool_records["edit_1"].effect == "write"

        ambiguous = call("edit_2", path="tool.py", old_string="return", new_string="return")
        assert ambiguous["status"] == "error" and "无法唯一定位" in ambiguous["error"]

        missing = call("edit_3", path="tool.py", old_string="not-present", new_string="x")
        assert missing["status"] == "error"

        new_file = call("edit_4", path="new.py", old_string="a", new_string="b")
        assert new_file["status"] == "error" and "write_file" in new_file["error"]
    finally:
        ctx.logger.close()
