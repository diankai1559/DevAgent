from __future__ import annotations

import json
import re
from typing import Annotated, TYPE_CHECKING

from langchain_core.tools import InjectedToolCallId, tool

from .context import FoldError
from .logging_utils import to_json

if TYPE_CHECKING:
    from .context import RunContext


def _clip(text: str, limit: int = 120) -> str:
    clean = re.sub(r"\s+", " ", str(text)).strip()
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


def _raw(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _format_numbered(content: str, start_line: int) -> str:
    if content == "":
        return ""
    return "\n".join(f"{start_line + idx:4d}| {line}" for idx, line in enumerate(content.split("\n")))


def build_main_tools(ctx: "RunContext") -> list:
    @tool
    def list_files(tool_call_id: Annotated[str, InjectedToolCallId], pattern: str = "**/*") -> str:
        """只读：列出工作区文件（相对路径，glob 模式，默认 **/*）。返回 JSON：files、count、truncated。"""
        args = {"pattern": pattern}
        try:
            listed = ctx.workspace.list_files(pattern)
            raw = _raw({"files": listed.paths, "count": len(listed.paths), "truncated": listed.truncated})
            summary = (
                f'list_files pattern="{pattern}" -> {len(listed.paths)} 个文件'
                + ("（已截断）" if listed.truncated else "")
            )
            ctx.record_tool_result(
                tool_call_id=tool_call_id,
                tool_name="list_files",
                args=args,
                effect="read",
                raw_content=raw,
                factual_summary=summary,
                foldable=True,
            )
            return raw
        except Exception as exc:  # noqa: BLE001
            raw = _raw({"error": str(exc)})
            ctx.record_tool_result(
                tool_call_id=tool_call_id,
                tool_name="list_files",
                args=args,
                effect="read",
                raw_content=raw,
                factual_summary=f'list_files pattern="{pattern}" -> error: {_clip(str(exc), 120)}',
                foldable=True,
            )
            return raw

    @tool
    def read_file(
        path: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        start_line: int = 1,
        end_line: int = 0,
    ) -> str:
        """只读：读取工作区 UTF-8 文本文件，返回带行号内容。end_line=0 表示读到文件末尾；单次最多约 8000 字符。"""
        args = {"path": path, "start_line": start_line, "end_line": end_line}
        try:
            read = ctx.workspace.read_text(path, start_line=start_line, end_line=end_line)
            numbered = _format_numbered(read.content, read.start_line)
            payload = {
                "path": read.path,
                "start_line": read.start_line,
                "end_line": read.end_line,
                "total_lines": read.total_lines,
                "truncated": read.truncated,
                "content": numbered,
            }
            raw = _raw(payload)
            lines_part = (
                f"{read.start_line}-{read.end_line}/{read.total_lines}" if read.end_line else f"0/{read.total_lines}"
            )
            summary = (
                f'read_file path="{read.path}" lines={lines_part} chars={len(read.content)} '
                f"sha256={read.sha256[:12]}" + ("（已截断）" if read.truncated else "")
            )
            ctx.record_tool_result(
                tool_call_id=tool_call_id,
                tool_name="read_file",
                args=args,
                effect="read",
                raw_content=raw,
                factual_summary=summary,
                foldable=True,
            )
            return raw
        except Exception as exc:  # noqa: BLE001
            raw = _raw({"error": str(exc)})
            ctx.record_tool_result(
                tool_call_id=tool_call_id,
                tool_name="read_file",
                args=args,
                effect="read",
                raw_content=raw,
                factual_summary=f'read_file path="{path}" -> error: {_clip(str(exc), 120)}',
                foldable=True,
            )
            return raw

    @tool
    def write_file(path: str, content: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
        """写操作：在工作区内创建或整体覆盖 UTF-8 文本文件（自动创建父目录）。返回 JSON：status、path、bytes、sha256。"""
        args = {"path": path, "content": content}
        try:
            written = ctx.workspace.write_text(path, content)
            raw = _raw({"status": "ok", **written})
            summary = (
                f'write_file path="{written["path"]}" status=ok bytes={written["bytes"]} '
                f'sha256={written["sha256"][:12]}'
            )
            ctx.record_tool_result(
                tool_call_id=tool_call_id,
                tool_name="write_file",
                args=args,
                effect="write",
                raw_content=raw,
                factual_summary=summary,
                foldable=True,
            )
            return raw
        except Exception as exc:  # noqa: BLE001
            raw = _raw({"status": "error", "error": str(exc)})
            ctx.record_tool_result(
                tool_call_id=tool_call_id,
                tool_name="write_file",
                args=args,
                effect="write",
                raw_content=raw,
                factual_summary=f'write_file path="{_clip(path, 80)}" status=error error="{_clip(str(exc), 120)}"',
                foldable=True,
            )
            return raw

    @tool
    def run_command(
        command: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        timeout_seconds: int = 30,
    ) -> str:
        """有副作用：在工作区根目录用系统 shell 执行命令（超时 1~120 秒）。返回 JSON：exit_code、timed_out、duration_ms、stdout、stderr。不要用它做无意义的常驻进程。"""
        args = {"command": command, "timeout_seconds": timeout_seconds}
        try:
            result = ctx.workspace.run_command(command, timeout_seconds=timeout_seconds)
            raw = to_json(result.to_dict())
            exit_part = "None" if result.exit_code is None else str(result.exit_code)
            summary = (
                f"run_command exit={exit_part} timed_out={str(result.timed_out).lower()} "
                f"duration_ms={result.duration_ms} stdout_chars={len(result.stdout)} "
                f'stderr_chars={len(result.stderr)} cmd="{_clip(command, 100)}"'
            )
            ctx.record_tool_result(
                tool_call_id=tool_call_id,
                tool_name="run_command",
                args=args,
                effect="write",
                raw_content=raw,
                factual_summary=summary,
                foldable=True,
            )
            return raw
        except Exception as exc:  # noqa: BLE001
            raw = _raw({"error": str(exc)})
            ctx.record_tool_result(
                tool_call_id=tool_call_id,
                tool_name="run_command",
                args=args,
                effect="write",
                raw_content=raw,
                factual_summary=f'run_command cmd="{_clip(command, 100)}" status=error error="{_clip(str(exc), 120)}"',
                foldable=True,
            )
            return raw

    @tool
    def fold_tool_result(
        target_tool_call_id: str,
        reason: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> str:
        """把一条旧的工具结果折叠成一行结构化摘要，保持上下文精简。仅只读结果或带程序事实摘要的写/命令结果可折叠；控制面工具（request_stage_advance 等）不可折叠。原始结果保留在日志中。"""
        args = {"target_tool_call_id": target_tool_call_id, "reason": reason}
        try:
            result = ctx.fold_tool_result(target_tool_call_id, reason)
            raw = _raw(result)
            summary = (
                f"fold_tool_result target={target_tool_call_id} result="
                f"{'already_folded' if result.get('already_folded') else 'folded'}"
            )
        except FoldError as exc:
            raw = _raw({"folded": False, "error": str(exc), "candidates": exc.candidates})
            summary = f"fold_tool_result target={target_tool_call_id} result=refused error=\"{_clip(str(exc), 100)}\""
        except Exception as exc:  # noqa: BLE001
            raw = _raw({"folded": False, "error": str(exc)})
            summary = f"fold_tool_result target={target_tool_call_id} result=error error=\"{_clip(str(exc), 100)}\""
        ctx.record_tool_result(
            tool_call_id=tool_call_id,
            tool_name="fold_tool_result",
            args=args,
            effect="control",
            raw_content=raw,
            factual_summary=summary,
            foldable=False,
        )
        return raw

    @tool
    def request_stage_advance(tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
        """请求程序状态机推进到下一阶段。无参数。程序会调用独立测试子 Agent（只看到当前阶段验收标准、产物清单与环境）验收；只有全部验收标准通过才切换阶段。验收失败会返回结构化证据，修复后再次调用。"""
        args: dict = {}
        try:
            result = ctx.advance_stage()
            raw = _raw(result)
            if result.get("advanced"):
                summary = (
                    f"request_stage_advance stage={result.get('stage_id')} result=passed "
                    f"all_complete={str(bool(result.get('all_complete'))).lower()}"
                )
            elif result.get("error"):
                summary = f"request_stage_advance stage={result.get('stage_id')} result=error error={result.get('error')}"
            else:
                verdict = result.get("verdict") or {}
                failed = [item["criterion_id"] for item in verdict.get("criterion_results", []) if not item.get("passed")]
                summary = (
                    f"request_stage_advance stage={result.get('stage_id')} result=failed "
                    f"attempt={result.get('attempt')} failed={','.join(failed) or 'none'}"
                )
        except Exception as exc:  # noqa: BLE001
            raw = _raw({"advanced": False, "error": "internal_error", "message": str(exc)})
            summary = f"request_stage_advance result=error error=\"{_clip(str(exc), 100)}\""
        ctx.record_tool_result(
            tool_call_id=tool_call_id,
            tool_name="request_stage_advance",
            args=args,
            effect="control",
            raw_content=raw,
            factual_summary=summary,
            foldable=False,
        )
        return raw

    @tool
    def request_plan_revision(
        reason: str,
        target_stage_id: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> str:
        """请求规划器修订结构总览/验收总览/阶段计划（需求锚点绝不变），并把程序状态机回退到 target_stage_id（当前或更早阶段）。仅当验收标准/计划缺陷或反复失败需要改总览时调用。"""
        args = {"reason": reason, "target_stage_id": target_stage_id}
        try:
            result = ctx.apply_plan_revision(reason, target_stage_id)
            raw = _raw(result)
            summary = (
                f"request_plan_revision target={target_stage_id} result=revised "
                f"plan_revision={result.get('plan_revision')} current_stage={result.get('current_stage_id')}"
            )
        except Exception as exc:  # noqa: BLE001
            raw = _raw({"revised": False, "error": str(exc)})
            summary = f"request_plan_revision target={target_stage_id} result=refused error=\"{_clip(str(exc), 100)}\""
        ctx.record_tool_result(
            tool_call_id=tool_call_id,
            tool_name="request_plan_revision",
            args=args,
            effect="control",
            raw_content=raw,
            factual_summary=summary,
            foldable=False,
        )
        return raw

    return [
        list_files,
        read_file,
        write_file,
        run_command,
        fold_tool_result,
        request_stage_advance,
        request_plan_revision,
    ]
