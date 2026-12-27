from __future__ import annotations

import json

from devagent.subagent import (
    build_test_payload,
    build_tester_user_message,
    _build_sandbox_tools,
)
from devagent.workspace import Workspace
from tests.helpers import make_plan


def test_test_payload_contains_only_criteria_artifacts_and_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-should-not-leak")
    workspace = Workspace(tmp_path / "ws")
    workspace.write_text("tool.py", "print('hello')\n")
    workspace.write_text("README.md", "# demo\n")
    workspace.write_text("__pycache__/ignored.pyc", "binary-ish")
    stage = make_plan().stages[0]

    payload = build_test_payload(
        stage,
        workspace,
        baseline_facts={"runtime_contract": {"start": "python run.py"}, "facts": ["3 个食堂"]},
    )
    data = payload.model_dump(mode="json")
    assert set(data.keys()) == {
        "stage_id",
        "stage_title",
        "acceptance_criteria",
        "artifacts",
        "environment",
        "baseline_facts",
    }
    assert data["stage_id"] == "S1"
    assert data["acceptance_criteria"] == [item.model_dump(mode="json") for item in stage.acceptance_criteria]
    assert {item["path"] for item in data["artifacts"]} == {"README.md", "tool.py"}
    assert all(set(item.keys()) == {"path", "bytes", "sha256"} for item in data["artifacts"])
    serialized = json.dumps(data, ensure_ascii=False)
    for forbidden in ("messages", "conversation", "history", "main_agent", "sk-should-not-leak", "events.jsonl"):
        assert forbidden not in serialized
    assert data["environment"]["workspace_label"] == "sandbox"
    assert data["environment"]["python_version"]
    assert data["baseline_facts"]["facts"] == ["3 个食堂"]
    assert data["baseline_facts"]["runtime_contract"]["start"] == "python run.py"

    user_message = build_tester_user_message(payload)
    assert "<test_input>" in user_message and "</test_input>" in user_message
    assert "S1-AC1" in user_message and "S1-AC2" in user_message
    assert "README.md" in user_message and "tool.py" in user_message
    assert "不要重新探索启动方式" in user_message
    assert "sk-should-not-leak" not in user_message


def test_sandbox_exposes_only_read_and_command_tools(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    workspace.write_text("tool.py", "print('hello')\n")
    trace: list[dict] = []
    tools = _build_sandbox_tools(
        workspace,
        trace,
        default_timeout_seconds=30,
        max_timeout_seconds=60,
        max_output_chars=4000,
    )
    assert [tool.name for tool in tools] == ["list_files", "read_file", "run_command"]
    for tool in tools:
        assert set(tool.args.keys()) <= {"pattern", "path", "start_line", "end_line", "command", "timeout_seconds"}
    assert "write" not in " ".join(tool.name for tool in tools)
