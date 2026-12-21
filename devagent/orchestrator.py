from __future__ import annotations

import re
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage

from .context import RunContext
from .llm import make_llm
from .logging_utils import EventLogger, to_json, utc_now
from .middleware import build_anchor_middleware
from .models import RequirementDraft
from .planner import Planner
from .state_machine import anchor_hash, plan_hash, validate_anchor, validate_plan
from .subagent import Tester
from .tools import build_main_tools
from .workspace import Workspace

KICKOFF = (
    "开始执行已确认需求。已确认的需求锚点、规划总览与当前阶段焦点已由程序注入，不需要再向用户追问已确认内容。"
    "请只推进当前阶段：用工具完成交付物；完成交付物后、调用 request_stage_advance 之前，"
    "先调用 fold_tool_result 折叠当前阶段至少一条不再需要的旧工具结果（保留最近关键证据）。"
    "然后调用 request_stage_advance 触发独立验收；只有验收全部通过，程序状态机才会切换阶段。"
)

ConfirmCallback = Callable[[RequirementDraft], tuple[bool, str | None]]


class OrchestrationError(RuntimeError):
    pass


@dataclass
class RunResult:
    success: bool
    run_id: str
    run_dir: Path
    final_answer: str
    error: str | None
    report: dict[str, Any]


def _slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return slug[:40] or "task"


def _make_run_dir(out_root: Path, title: str) -> tuple[str, Path]:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = f"{stamp}-{_slugify(title)}"
    run_id = base
    candidate = out_root / run_id
    suffix = 2
    while candidate.exists():
        run_id = f"{base}-{suffix}"
        candidate = out_root / run_id
        suffix += 1
    (candidate / "workspace").mkdir(parents=True, exist_ok=False)
    return run_id, candidate.resolve()


def _message_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts).strip()
    return str(content).strip()


def _last_ai_text(messages: list[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            text = _message_text(message)
            if text:
                return text
    for message in reversed(messages):
        if getattr(message, "type", None) == "ai":
            text = _message_text(message)
            if text:
                return text
    return ""


def _md_escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _render_report_markdown(report: dict[str, Any]) -> str:
    anchor = report["anchor"]
    machine = report["machine"]
    lines = [
        f"# DevAgent MVP 运行报告：{anchor['title']}",
        "",
        f"- run_id：`{report['run_id']}`",
        f"- 结果：{'成功' if report['success'] else '失败'}" + (f"（{report['error']}）" if report.get("error") else ""),
        f"- 模型：`{report['model']}`",
        f"- 用时：{report['duration_seconds']} 秒",
        f"- 需求锚点 SHA-256：`{report['anchor_sha256']}`",
        f"- 最终计划修订：r{report['plan']['revision']}（修订 {len(report['plan_revisions'])} 次）",
        f"- 状态机：{machine['run_status']}，切换 {machine['transition_count']} 次，回退 {machine['rollback_count']} 次",
        f"- 模型调用：{report['model_call_count']} 次；工具调用：{report['tool_calls']} 次；折叠结果：{report['folded_count']} 条",
        "",
        "## 已确认需求锚点（不可变）",
        "",
        f"**目标**：{anchor['objective']}",
        "",
        "**详细需求**",
        "",
    ]
    lines.extend(f"- `{item['id']}` {item['text']}" for item in anchor["requirements"])
    lines.extend(["", "**硬约束**", ""])
    lines.extend(f"- {item}" for item in anchor["constraints"])
    if not anchor["constraints"]:
        lines.append("- （无）")
    lines.extend(["", "**明确不做**", ""])
    lines.extend(f"- {item}" for item in anchor["non_goals"])
    if not anchor["non_goals"]:
        lines.append("- （无）")
    lines.extend(["", "## 验收结果", "", "| 阶段 | 状态 | 尝试次数 | 结论 |", "|---|---|---|---|"])
    for stage in machine["stages"]:
        verdict = stage.get("last_verdict") or {}
        verdict_text = "未验收"
        if verdict:
            verdict_text = "通过" if verdict.get("passed") else "未通过"
            if verdict.get("summary"):
                verdict_text += f"：{_md_escape(verdict['summary'])}"
        lines.append(f"| {stage['stage_id']} | {stage['status']} | {stage['attempts']} | {verdict_text} |")
    lines.extend(["", "## 上下文折叠", ""])
    if report["folds"]:
        for item in report["folds"]:
            lines.append(
                f"- `{item['tool_name']}`（{item['effect']}，`{item['tool_call_id']}`）："
                f"{_md_escape(item['factual_summary'])}（原始结果 `{item['raw_ref']}`）"
            )
    else:
        lines.append("- 本次运行未发生折叠")
    lines.extend(["", "## 计划修订", ""])
    if report["plan_revisions"]:
        for item in report["plan_revisions"]:
            lines.append(
                f"- r{item['from_revision']} → r{item['to_revision']}，回退到 {item['target_stage_id']}：{_md_escape(item['reason'])}"
            )
    else:
        lines.append("- 本次运行未修订计划")
    lines.extend(["", "## 产物清单", ""])
    if report["artifacts"]:
        for item in report["artifacts"]:
            lines.append(f"- `{item['path']}`（{item['bytes']} 字节，sha256 `{item['sha256'][:16]}…`）")
    else:
        lines.append("- 无产物")
    lines.extend(["", "## 最终摘要", "", report.get("final_answer") or "（无）", ""])
    return "\n".join(lines)


def run_confirmed_draft(
    draft: RequirementDraft,
    *,
    user_request: str = "",
    llm: Any | None = None,
    model: str | None = None,
    out_root: str | Path = "runs",
    echo: Callable[[str], None] | None = None,
    max_attempts: int = 6,
    max_plan_revisions: int = 3,
    max_continuations: int = 3,
    recursion_limit: int = 160,
    confirmation_mode: str = "confirmed",
) -> RunResult:
    say = echo or (lambda _text: None)
    anchor = draft.anchor.model_copy(deep=True)
    plan = draft.plan.model_copy(update={"revision": 0, "revision_reason": ""})
    validate_anchor(anchor)
    validate_plan(anchor, plan)
    model_obj = llm if llm is not None else make_llm(model=model)
    model_name = getattr(model_obj, "model_name", None) or model or "custom-llm"
    run_id, run_dir = _make_run_dir(Path(out_root), anchor.title)
    workspace = Workspace(run_dir / "workspace")
    logger = EventLogger(run_dir / "events.jsonl")
    started_at = utc_now()
    started_wall = time.time()
    fixed_anchor_hash = anchor_hash(anchor)
    frozen_plan_hash = plan_hash(plan)
    requirement_doc = {
        "run_id": run_id,
        "confirmed_at": started_at,
        "confirmation_mode": confirmation_mode,
        "user_request": user_request,
        "anchor": anchor.model_dump(mode="json"),
        "anchor_sha256": fixed_anchor_hash,
        "plan": plan.model_dump(mode="json"),
        "plan_sha256": frozen_plan_hash,
        "assumptions": draft.assumptions,
        "open_questions": draft.open_questions,
    }
    (run_dir / "requirement.json").write_text(to_json(requirement_doc, indent=2), encoding="utf-8")
    logger.log(
        "requirement_frozen",
        run_id=run_id,
        mode=confirmation_mode,
        anchor_hash=fixed_anchor_hash,
        plan_sha256=frozen_plan_hash,
        plan_revision=plan.revision,
        requirement_ids=[item.id for item in anchor.requirements],
        stage_ids=[stage.id for stage in plan.stages],
        assumptions=draft.assumptions,
        open_questions=draft.open_questions,
    )
    say(f"已冻结需求锚点 sha256={fixed_anchor_hash[:16]}…（{len(anchor.requirements)} 条需求，不可变）")
    say("阶段计划：" + " → ".join(f"{stage.id} {stage.title}" for stage in plan.stages))

    planner = Planner(model_obj)
    tester = Tester(model_obj, workspace, run_dir / "tests", echo=say)
    ctx = RunContext(
        run_id=run_id,
        run_dir=run_dir,
        anchor=anchor,
        plan=plan,
        workspace=workspace,
        logger=logger,
        max_attempts=max_attempts,
        max_plan_revisions=max_plan_revisions,
        echo=say,
        planner=planner,
        tester=tester,
        model_name=model_name,
    )
    success = False
    error: str | None = None
    final_answer = ""
    report: dict[str, Any] = {}
    try:
        ctx.begin()
        tools = build_main_tools(ctx)
        middleware = build_anchor_middleware(ctx)
        agent = create_agent(model=model_obj, tools=tools, middleware=[middleware], name="dev_specialist")
        messages: list[Any] = [HumanMessage(content=KICKOFF)]
        say("▶ 启动单 Agent：每次模型调用前由程序注入需求锚点 + 总览 + 当前阶段 + 最新提醒")
        for turn in range(1, max_continuations + 2):
            say(f"… 主 Agent 运行（第 {turn} 轮）")
            result = agent.invoke({"messages": messages}, config={"recursion_limit": recursion_limit})
            messages = list(result.get("messages", []))
            if ctx.machine.is_completed:
                success = True
                final_answer = _last_ai_text(messages) or "全部阶段已通过独立验收。"
                logger.log(
                    "run_finished",
                    success=True,
                    turns=turn,
                    final_answer=final_answer,
                    model_calls=ctx.model_call_count,
                    tool_calls=len(ctx.tool_records),
                    folded_count=len(ctx.folded_ids),
                )
                break
            stage = ctx.machine.current_stage
            stage_id = stage.id if stage else "unknown"
            stage_title = stage.title if stage else "未知"
            attempts = ctx.machine.current_record.attempts if ctx.machine.current_record else 0
            logger.log(
                "agent_stopped_incomplete",
                turn=turn,
                current_stage_id=stage_id,
                attempts=attempts,
                message_count=len(messages),
            )
            say(f"! 主 Agent 提前停止，状态机仍在阶段 {stage_id}「{stage_title}」（已验收 {attempts} 次）；发送程序续跑指令")
            messages.append(
                HumanMessage(
                    content=(
                        f"【程序续跑】状态机尚未完成，当前阶段 {stage_id}「{stage_title}」，已尝试验收 {attempts} 次。"
                        "请继续使用工具完成当前阶段并调用 request_stage_advance；不要只回复文本。"
                    )
                )
            )
        if not success:
            error = f"主 Agent 在 {max_continuations + 1} 轮内未完成全部阶段"
            logger.log("run_failed", error_type="IncompleteRun", error=error)
            ctx.fail(error)
            say(f"✗ 运行失败：{error}")
    except Exception as exc:  # noqa: BLE001
        if ctx.machine.is_completed:
            success = True
            final_answer = final_answer or "全部阶段已通过独立验收。"
            logger.log("run_finished", success=True, final_answer=final_answer, note=f"final summary fallback: {type(exc).__name__}: {exc}")
        else:
            success = False
            error = f"{type(exc).__name__}: {exc}"
            logger.log("run_failed", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
            ctx.fail(error)
            say(f"✗ 运行失败：{error}")
    finally:
        finished_at = utc_now()
        duration = round(time.time() - started_wall, 2)
        snapshot = ctx.report_snapshot()
        report = {
            "run_id": run_id,
            "success": success,
            "error": error,
            "model": model_name,
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_seconds": duration,
            "confirmation_mode": confirmation_mode,
            "user_request": user_request,
            "assumptions": draft.assumptions,
            "open_questions": draft.open_questions,
            "final_answer": final_answer,
            "run_dir": str(run_dir),
            **snapshot,
        }
        (run_dir / "state.json").write_text(to_json(snapshot, indent=2), encoding="utf-8")
        (run_dir / "report.json").write_text(to_json(report, indent=2), encoding="utf-8")
        (run_dir / "report.md").write_text(_render_report_markdown(report), encoding="utf-8")
        logger.log("report_written", success=success, report=str(run_dir / "report.json"))
        logger.close()
        say(f"报告：{run_dir / 'report.md'}")
        say(f"日志：{run_dir / 'events.jsonl'}")
        say(f"产物：{workspace.root}")
    return RunResult(
        success=success,
        run_id=run_id,
        run_dir=run_dir,
        final_answer=final_answer,
        error=error,
        report=report,
    )


def run_task(
    user_request: str,
    *,
    model: str | None = None,
    llm: Any | None = None,
    out_root: str | Path = "runs",
    auto_confirm: bool = False,
    confirm_callback: ConfirmCallback | None = None,
    echo: Callable[[str], None] | None = None,
    max_attempts: int = 6,
    max_plan_revisions: int = 3,
    max_continuations: int = 3,
    recursion_limit: int = 160,
    planner_max_attempts: int = 3,
) -> RunResult:
    say = echo or (lambda _text: None)
    if not auto_confirm and confirm_callback is None:
        raise OrchestrationError("非自动确认模式必须提供 confirm_callback")
    model_obj = llm if llm is not None else make_llm(model=model)
    planner = Planner(model_obj, max_attempts=planner_max_attempts)
    feedback: str | None = None
    draft: RequirementDraft | None = None
    for round_no in range(1, 9):
        say(f"… 规划器生成需求草案（第 {round_no} 轮）")
        draft = planner.draft(user_request, feedback=feedback)
        if auto_confirm:
            say("✓ 自动确认需求草案（跳过人工确认；仅用于演示/测试）")
            break
        assert confirm_callback is not None
        confirmed, feedback = confirm_callback(draft)
        if confirmed:
            say("✓ 用户已确认需求草案，冻结为需求锚点")
            break
        draft = None
        if not feedback:
            feedback = "用户拒绝当前草案，请重新生成一版更清晰、范围更聚焦的草案"
        say(f"… 根据反馈重新规划：{feedback}")
    if draft is None:
        raise OrchestrationError("需求草案经过多轮反馈后仍未确认")
    return run_confirmed_draft(
        draft,
        user_request=user_request,
        llm=model_obj,
        model=model,
        out_root=out_root,
        echo=say,
        max_attempts=max_attempts,
        max_plan_revisions=max_plan_revisions,
        max_continuations=max_continuations,
        recursion_limit=recursion_limit,
        confirmation_mode="auto" if auto_confirm else "user",
    )
