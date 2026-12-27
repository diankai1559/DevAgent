from __future__ import annotations

import json
import re
from typing import Annotated, TYPE_CHECKING

from langchain_core.tools import InjectedToolCallId, tool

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


def _duplicate_command_reason(ctx: "RunContext", command: str) -> str | None:
    stage = ctx.current_stage
    stage_id = stage.id if stage else None
    recent = []
    for item in ctx.tool_order:
        record = ctx.tool_records.get(item)
        if record is None or record.stage_id != stage_id:
            continue
        if record.tool_name == "write_file":
            recent.clear()
            continue
        recent.append(record)
    normalized = re.sub(r"\s+", " ", command).strip()
    same = [
        item
        for item in recent
        if item.tool_name == "run_command"
        and re.sub(r"\s+", " ", str(item.args.get("command", ""))).strip() == normalized
    ]
    if any("timed_out=true" in item.factual_summary for item in same):
        return f'相同命令已超时过一次："{_clip(command, 100)}"'
    if len(same) >= 3:
        return f'相同命令自最后一次 write_file 后已执行 {len(same)} 次："{_clip(command, 100)}"'
    return None


def _next_step_hint(ctx: "RunContext") -> str:
    _, missing = ctx.stage_deliverable_status()
    if missing:
        return "立即用 write_file 创建缺失交付物：" + "、".join(missing[:6]) + "。"
    return "若交付物已完整，请立即调用 request_stage_advance 请求独立验收。"


def _duplicate_guard_payload(ctx: "RunContext", tool_name: str, reason: str) -> str:
    next_step = _next_step_hint(ctx)
    _, missing = ctx.stage_deliverable_status()
    return _raw(
        {
            "blocked": True,
            "reason": "repeated_command_blocked",
            "message": (
                f"已拦截重复调用：{reason}。不要再次重复相同调用；"
                f"请基于已有内容、工具结果和当前工作区继续。{next_step}"
            ),
            "missing_deliverables": missing,
        }
    )


def build_main_tools(ctx: "RunContext") -> list:
    @tool
    def read_file(
        path: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        start_line: int = 1,
        end_line: int = 0,
    ) -> str:
        """只读：按行范围读取工作区 UTF-8 文本文件，返回带行号 JSON（支持重复读取，不做已读拦截）。start_line 从 1 开始；end_line=0 表示按默认上限读取（最多 2000 行 / 约 50000 字符），超出会 truncated=true。path 可用相对路径或 grep_search 返回的 / 开头虚拟路径。"""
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
                factual_summary=summary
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
                factual_summary=f'read_file path="{path}" -> error: {_clip(str(exc), 120)}'
            )
            return raw

    @tool
    def write_file(path: str, content: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
        """写操作：在工作区内创建或整体覆盖 UTF-8 文本文件（自动创建父目录），并让该文件结构索引失效。返回 JSON：status、path、bytes、sha256。"""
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
                factual_summary=summary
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
                factual_summary=f'write_file path="{_clip(path, 80)}" status=error error="{_clip(str(exc), 120)}"'
            )
            return raw

    @tool
    def edit_file(
        path: str,
        old_string: str,
        new_string: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        replace_all: bool = False,
    ) -> str:
        """写操作：对已存在文件做精确字符串替换（改动已有文件优先用它，不要用 write_file 全量覆盖，也不要写临时补丁脚本再执行）。old_string 必须原样出现在文件中且唯一；不唯一时提供更长上下文或设置 replace_all=true。new_string 为空表示删除该片段。返回 JSON：status、path、replaced、bytes、sha256。"""
        args = {"path": path, "old_string": old_string, "new_string": new_string, "replace_all": replace_all}
        try:
            if not old_string:
                raise ValueError("old_string 不能为空")
            target = ctx.workspace.resolve(path)
            if not target.exists():
                raise ValueError(f"文件不存在（新建文件请用 write_file）: {path}")
            if not target.is_file():
                raise ValueError(f"不是普通文件: {path}")
            original = target.read_bytes().decode("utf-8")
            occurrences = original.count(old_string)
            if occurrences == 0:
                raise ValueError("未找到 old_string，文件未修改；请先用 read_file 核对确切内容（含缩进与换行）")
            if occurrences > 1 and not replace_all:
                raise ValueError(
                    f"old_string 在文件中出现 {occurrences} 次，无法唯一定位；请提供更长的上下文片段，或设置 replace_all=true"
                )
            updated = (
                original.replace(old_string, new_string)
                if replace_all
                else original.replace(old_string, new_string, 1)
            )
            written = ctx.workspace.write_text(path, updated)
            replaced = occurrences if replace_all else 1
            raw = _raw({"status": "ok", **written, "replaced": replaced})
            summary = (
                f'edit_file path="{written["path"]}" status=ok replaced={replaced} '
                f'bytes={written["bytes"]} sha256={written["sha256"][:12]}'
            )
            ctx.record_tool_result(
                tool_call_id=tool_call_id,
                tool_name="edit_file",
                args=args,
                effect="write",
                raw_content=raw,
                factual_summary=summary
            )
            return raw
        except Exception as exc:  # noqa: BLE001
            raw = _raw({"status": "error", "error": str(exc)})
            ctx.record_tool_result(
                tool_call_id=tool_call_id,
                tool_name="edit_file",
                args=args,
                effect="write",
                raw_content=raw,
                factual_summary=f'edit_file path="{_clip(path, 80)}" status=error error="{_clip(str(exc), 120)}"'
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
            duplicate_reason = _duplicate_command_reason(ctx, command)
            if duplicate_reason:
                raw = _duplicate_guard_payload(ctx, "run_command", duplicate_reason)
                ctx.record_tool_result(
                    tool_call_id=tool_call_id,
                    tool_name="run_command",
                    args=args,
                    effect="write",
                    raw_content=raw,
                    factual_summary=f'run_command cmd="{_clip(command, 100)}" blocked=repeated_command',
                    )
                return raw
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
                factual_summary=summary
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
                factual_summary=f'run_command cmd="{_clip(command, 100)}" status=error error="{_clip(str(exc), 120)}"'
            )
            return raw

    @tool
    def request_stage_advance(tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
        """请求程序状态机推进到下一阶段。无参数。程序会调用独立测试子 Agent（只看到当前阶段验收标准、产物清单与环境）验收；只有全部验收标准通过才切换阶段。验收失败会返回结构化证据，修复后再次调用。"""
        args: dict = {}
        prior_stage_id = ctx.current_stage.id if ctx.current_stage else None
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
            stage_id=prior_stage_id,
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
        prior_stage_id = ctx.current_stage.id if ctx.current_stage else None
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
            stage_id=prior_stage_id,
        )
        return raw

    return [
        read_file,
        write_file,
        edit_file,
        run_command,
        request_stage_advance,
        request_plan_revision,
    ]
