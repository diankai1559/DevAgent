from __future__ import annotations

import json
import platform
import re
from pathlib import Path
from typing import Annotated, Any, Callable

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import InjectedToolCallId, tool

from .logging_utils import to_json, utc_now
from .models import (
    StageSpec,
    StageTestVerdict,
    TestArtifact,
    TestEnvironment,
    TestPayload,
)
from .prompts import TESTER_SYSTEM_PROMPT
from .workspace import Workspace


class TesterError(RuntimeError):
    pass


def _clip(text: str, limit: int = 160) -> str:
    clean = re.sub(r"\s+", " ", str(text)).strip()
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


def _format_numbered(content: str, start_line: int) -> str:
    if content == "":
        return ""
    return "\n".join(f"{start_line + idx:4d}| {line}" for idx, line in enumerate(content.split("\n")))


def build_test_payload(
    stage: StageSpec,
    workspace: Workspace,
    *,
    default_timeout_seconds: int = 30,
    max_timeout_seconds: int = 60,
) -> TestPayload:
    environment = TestEnvironment(
        workspace_label="sandbox",
        working_directory="workspace root",
        os=platform.platform(),
        python_version=platform.python_version(),
        execution="工具调用在工作区根目录执行；run_command 使用系统 shell 与净化后的环境变量（不包含模型或云凭证）",
        default_command_timeout_seconds=default_timeout_seconds,
        max_command_timeout_seconds=max_timeout_seconds,
        network_policy="策略禁止联网；未做系统级网络隔离",
    )
    return TestPayload(
        stage_id=stage.id,
        stage_title=stage.title,
        acceptance_criteria=stage.acceptance_criteria,
        artifacts=workspace.manifest(),
        environment=environment,
    )


def build_tester_user_message(payload: TestPayload) -> str:
    payload_json = json.dumps(payload.model_dump(mode="json"), ensure_ascii=False, indent=2)
    return (
        f"<test_input>\n{payload_json}\n</test_input>\n\n"
        f"请独立验收阶段 {payload.stage_id}「{payload.stage_title}」的全部验收标准。"
        "你没有参与开发，也看不到开发对话；只能依据上述输入与工具观察到的真实结果。"
        "请先检查产物清单/读取文件，再实际执行验证命令，最后通过结构化输出返回 StageTestVerdict。"
    )


def _serialize_message(message: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "type": getattr(message, "type", type(message).__name__),
        "content": getattr(message, "content", ""),
    }
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        data["tool_calls"] = tool_calls
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        data["tool_call_id"] = tool_call_id
    name = getattr(message, "name", None)
    if name:
        data["name"] = name
    return data


def _build_sandbox_tools(
    workspace: Workspace,
    trace: list[dict[str, Any]],
    *,
    default_timeout_seconds: int,
    max_timeout_seconds: int,
    max_output_chars: int,
) -> list:
    def _record(tool_call_id: str, name: str, args: dict[str, Any], raw: str) -> None:
        trace.append(
            {
                "tool_call_id": tool_call_id,
                "tool_name": name,
                "args": args,
                "raw_result": raw,
            }
        )

    @tool
    def list_files(tool_call_id: Annotated[str, InjectedToolCallId], pattern: str = "**/*") -> str:
        """验收用只读：列出工作区文件（相对路径），用于确认产物存在。"""
        try:
            listed = workspace.list_files(pattern)
            raw = json.dumps(
                {"files": listed.paths, "count": len(listed.paths), "truncated": listed.truncated},
                ensure_ascii=False,
            )
        except Exception as exc:  # noqa: BLE001
            raw = json.dumps({"error": str(exc)}, ensure_ascii=False)
        _record(tool_call_id, "list_files", {"pattern": pattern}, raw)
        return raw

    @tool
    def read_file(
        path: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        start_line: int = 1,
        end_line: int = 0,
    ) -> str:
        """验收用只读：读取工作区 UTF-8 文本文件（带行号，单次最多约 8000 字符）。"""
        args = {"path": path, "start_line": start_line, "end_line": end_line}
        try:
            read = workspace.read_text(path, start_line=start_line, end_line=end_line)
            raw = json.dumps(
                {
                    "path": read.path,
                    "start_line": read.start_line,
                    "end_line": read.end_line,
                    "total_lines": read.total_lines,
                    "truncated": read.truncated,
                    "content": _format_numbered(read.content, read.start_line),
                },
                ensure_ascii=False,
            )
        except Exception as exc:  # noqa: BLE001
            raw = json.dumps({"error": str(exc)}, ensure_ascii=False)
        _record(tool_call_id, "read_file", args, raw)
        return raw

    @tool
    def run_command(
        command: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        timeout_seconds: int = 30,
    ) -> str:
        """验收用命令执行：在工作区根目录用系统 shell 运行只读验证/测试命令，不得修改、创建或删除产物，不得联网或安装依赖。"""
        args = {"command": command, "timeout_seconds": timeout_seconds}
        try:
            timeout = max(1, min(int(timeout_seconds or default_timeout_seconds), max_timeout_seconds))
            result = workspace.run_command(command, timeout_seconds=timeout, max_output_chars=max_output_chars)
            raw = to_json(result.to_dict())
        except Exception as exc:  # noqa: BLE001
            raw = json.dumps({"error": str(exc)}, ensure_ascii=False)
        _record(tool_call_id, "run_command", args, raw)
        return raw

    return [list_files, read_file, run_command]


class Tester:
    def __init__(
        self,
        llm: Any,
        workspace: Workspace,
        tests_dir: Path,
        *,
        default_timeout_seconds: int = 30,
        max_timeout_seconds: int = 60,
        max_output_chars: int = 8000,
        recursion_limit: int = 45,
        inner_attempts: int = 2,
        echo: Callable[[str], None] | None = None,
    ) -> None:
        self.llm = llm
        self.workspace = workspace
        self.tests_dir = Path(tests_dir)
        self.tests_dir.mkdir(parents=True, exist_ok=True)
        self.default_timeout_seconds = default_timeout_seconds
        self.max_timeout_seconds = max_timeout_seconds
        self.max_output_chars = max_output_chars
        self.recursion_limit = recursion_limit
        self.inner_attempts = max(1, inner_attempts)
        self.echo = echo

    def _say(self, text: str) -> None:
        if self.echo is not None:
            self.echo(text)

    def _write_json(self, name: str, payload: dict[str, Any]) -> None:
        (self.tests_dir / name).write_text(to_json(payload, indent=2), encoding="utf-8")

    def evaluate(self, stage: StageSpec, attempt_no: int) -> StageTestVerdict:
        payload = build_test_payload(
            stage,
            self.workspace,
            default_timeout_seconds=self.default_timeout_seconds,
            max_timeout_seconds=self.max_timeout_seconds,
        )
        prefix = f"{stage.id}_attempt{attempt_no}"
        self._write_json(f"{prefix}_input.json", payload.model_dump(mode="json"))
        user_text = build_tester_user_message(payload)
        last_error = "未知错误"
        for inner_try in range(1, self.inner_attempts + 1):
            trace: list[dict[str, Any]] = []
            tools = _build_sandbox_tools(
                self.workspace,
                trace,
                default_timeout_seconds=self.default_timeout_seconds,
                max_timeout_seconds=self.max_timeout_seconds,
                max_output_chars=self.max_output_chars,
            )
            agent = create_agent(
                model=self.llm,
                tools=tools,
                system_prompt=TESTER_SYSTEM_PROMPT,
                response_format=StageTestVerdict,
                name="isolated_tester",
            )
            trace_doc: dict[str, Any] = {
                "stage_id": stage.id,
                "attempt_no": attempt_no,
                "inner_try": inner_try,
                "started_at": utc_now(),
                "isolated_payload": payload.model_dump(mode="json"),
                "tool_trace": trace,
            }
            try:
                result = agent.invoke(
                    {"messages": [HumanMessage(content=user_text)]},
                    config={"recursion_limit": self.recursion_limit},
                )
                verdict = result.get("structured_response")
                if verdict is None:
                    raise TesterError("测试子 Agent 未返回结构化验收结论（structured_response 为空）")
                if not isinstance(verdict, StageTestVerdict):
                    verdict = StageTestVerdict.model_validate(verdict)
                trace_doc["messages"] = [_serialize_message(message) for message in result.get("messages", [])]
                trace_doc["verdict"] = verdict.model_dump(mode="json")
                trace_doc["finished_at"] = utc_now()
                trace_doc["ok"] = True
                self._write_json(f"{prefix}_trace_{inner_try}.json", trace_doc)
                self._write_json(f"{prefix}_verdict.json", verdict.model_dump(mode="json"))
                return verdict
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {exc}"
                trace_doc["error"] = last_error
                trace_doc["finished_at"] = utc_now()
                trace_doc["ok"] = False
                self._write_json(f"{prefix}_trace_{inner_try}.json", trace_doc)
                self._say(f"  ! 测试子 Agent 第 {inner_try} 次尝试失败：{_clip(last_error, 140)}")
        raise TesterError(f"测试子 Agent 连续 {self.inner_attempts} 次未产出有效结论：{last_error}")
