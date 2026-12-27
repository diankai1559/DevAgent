from __future__ import annotations

import json
import re
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError

from .context import RunContext, RunStopRequested
from .context_policy import (
    build_file_search_middleware,
    build_summarization_middleware,
    estimate_prompt_overhead_tokens,
)
from .llm import make_llm
from .logging_utils import EventLogger, to_json, utc_now
from .metrics import MetricsRecorder
from .middleware import build_anchor_middleware
from .models import ExecutionPlan, RequirementAnchor, RequirementDraft
from .planner import Planner
from .state_machine import anchor_hash, plan_hash, validate_anchor, validate_plan
from .subagent import Tester
from .tools import build_main_tools
from .workspace import Workspace

KICKOFF = (
    "开始执行已确认需求。已确认的需求锚点、规划总览与当前阶段需求已由程序注入，不需要再向用户追问已确认内容。"
    "请只推进当前阶段：先用 grep_search 搜内容、glob_search 找文件，再用 read_file 按行范围读取；"
    "用 write_file/run_command 完成交付物，完成后调用 request_stage_advance 触发独立验收；"
    "只有验收全部通过，程序状态机才会切换阶段。"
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
    stop_reason: str | None = None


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


def _model_temperature(model_obj: Any) -> float | None:
    value = getattr(model_obj, "temperature", None)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _seed_workspace(workspace: Workspace, seed_files: dict[str, str] | None) -> list[str]:
    seeded: list[str] = []
    for relative_path, content in (seed_files or {}).items():
        target = workspace.resolve(relative_path)
        if target.exists() and target.is_dir():
            raise OrchestrationError(f"种子文件路径是目录: {relative_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(str(content).encode("utf-8"))
        seeded.append(relative_path)
    return seeded


def _render_report_markdown(report: dict[str, Any]) -> str:
    anchor = report["anchor"]
    machine = report["machine"]
    lines = [
        f"# DevAgent MVP 运行报告：{anchor['title']}",
        "",
        f"- run_id：`{report['run_id']}`",
        (
            f"- 结果：成功"
            if report["success"]
            else (
                f"- 结果：自动停止（{report.get('stop_reason')}）"
                if report.get("stop_reason")
                else f"- 结果：失败" + (f"（{report['error']}）" if report.get("error") else "")
            )
        ),
        f"- 模型：`{report['model']}`",
        f"- 用时：{report['duration_seconds']} 秒",
        f"- 需求锚点 SHA-256：`{report['anchor_sha256']}`",
        f"- 最终计划修订：r{report['plan']['revision']}（修订 {len(report['plan_revisions'])} 次）",
        f"- 状态机：{machine['run_status']}，切换 {machine['transition_count']} 次，回退 {machine['rollback_count']} 次",
        f"- 模型调用：{report['model_call_count']} 次；工具调用：{report['tool_calls']} 次",
        "",
    ]
    metrics = report.get("metrics")
    if metrics:
        breakdown = metrics.get("uncached_breakdown_totals") or {}
        cost_parts = metrics.get("cost_breakdown_cny") or {}
        lines.extend(
            [
                "## 成本与上下文指标",
                "",
                f"- 场景：`{metrics.get('scenario')}`；模型：`{metrics.get('model')}`；温度：{metrics.get('temperature')}",
                f"- 输入 token：{metrics.get('total_input_tokens')}（缓存命中 {metrics.get('total_cached_tokens')}，未命中 {metrics.get('total_uncached_tokens')}，命中率 {metrics.get('cached_rate', 0.0):.2%}）",
                f"- 输出 token：{metrics.get('total_output_tokens')}；模型调用：{metrics.get('model_calls')}（主 Agent / 外部调用见 metrics.json）",
                f"- 总成本：¥{metrics.get('cost_cny', 0.0):.6f}（缓存输入 ¥{cost_parts.get('cached_input', 0.0):.6f} / 未命中输入 ¥{cost_parts.get('uncached_input', 0.0):.6f} / 输出 ¥{cost_parts.get('output', 0.0):.6f}）",
                f"- 未命中分解：{breakdown}",
                f"- 峰值上下文：{metrics.get('peak_context_tokens')} token；主 Agent 峰值：{metrics.get('peak_main_agent_context_tokens')} token",
                f"- 压缩次数：{metrics.get('compressions_count')}（摘要调用成本计入总成本，见 metrics.json 中 actor=summarizer 的调用）；阶段切换：{report.get('stage_epoch', 0)} 次；已完成阶段索引条目：{len(report.get('completed_stage_index', []))}",
                f"- 任务成功：{metrics.get('task_success')}；首轮阶段通过：{metrics.get('stages_passed_first_try')}/{metrics.get('stage_count')}；计划修订：{metrics.get('revisions')}",
                f"- 工具准确率：{metrics.get('tool_accuracy', 0.0):.2%}（recall {metrics.get('tool_recall', 0.0):.2%} / precision {metrics.get('tool_precision', 0.0):.2%}）",
                f"- 成本口径：{metrics.get('pricing', {}).get('formula', '')}；价格来源：{metrics.get('pricing', {}).get('source_url', '')}（抓取于 {metrics.get('pricing', {}).get('as_of', '')}）",
                "",
            ]
        )
    lines.extend(
        [
            "## 已确认需求锚点（不可变）",
            "",
            f"**目标**：{anchor['objective']}",
            "",
            "**详细需求**",
            "",
        ]
    )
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
    scenario: str = "adhoc",
    seed_files: dict[str, str] | None = None,
    tool_expectations: list[dict[str, Any]] | None = None,
    metrics: MetricsRecorder | None = None,
    stop_after_stage: str | None = None,
    max_cost_cny: float = 5.0,
    max_compressions: int = 50,
    max_read_only_streak: int = 20,
    cost_offset_cny: float = 0.0,
    scenario_facts: dict[str, Any] | None = None,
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
    model_temperature = _model_temperature(model_obj)
    recorder = metrics or MetricsRecorder(scenario=scenario, model=model_name, temperature=model_temperature)
    recorder.scenario = scenario
    recorder.model = model_name
    recorder.temperature = model_temperature
    recorder.set_run_id(run_id)
    recorder.attach_logger(logger)
    requirement_doc = {
        "run_id": run_id,
        "confirmed_at": started_at,
        "confirmation_mode": confirmation_mode,
        "scenario": scenario,
        "user_request": user_request,
        "anchor": anchor.model_dump(mode="json"),
        "anchor_sha256": fixed_anchor_hash,
        "plan": plan.model_dump(mode="json"),
        "plan_sha256": frozen_plan_hash,
        "assumptions": draft.assumptions,
        "open_questions": draft.open_questions,
        "scenario_facts": scenario_facts,
    }
    (run_dir / "requirement.json").write_text(to_json(requirement_doc, indent=2), encoding="utf-8")
    logger.log(
        "requirement_frozen",
        run_id=run_id,
        mode=confirmation_mode,
        scenario=scenario,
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

    seeded_paths = _seed_workspace(workspace, seed_files)
    if seeded_paths:
        logger.log("scenario_seed_files", scenario=scenario, files=seeded_paths)
        say(f"已写入场景种子文件：{len(seeded_paths)} 个")

    planner = Planner(model_obj, metrics=recorder, scenario_facts=scenario_facts)
    tester = Tester(
        model_obj,
        workspace,
        run_dir / "tests",
        echo=say,
        metrics=recorder,
        scenario_facts=scenario_facts,
    )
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
        metrics=recorder,
        max_cost_cny=max_cost_cny,
        max_compressions=max_compressions,
        max_read_only_streak=max_read_only_streak,
        stop_after_stage=stop_after_stage,
        cost_offset_cny=cost_offset_cny,
    )
    success = False
    error: str | None = None
    final_answer = ""
    report: dict[str, Any] = {}
    stop_reason: str | None = None
    stop_details: dict[str, Any] = {}
    try:
        ctx.begin()
        tools = build_main_tools(ctx)
        middleware = build_anchor_middleware(ctx)
        search_middleware = build_file_search_middleware(workspace.root)
        all_tools = list(search_middleware.tools) + tools
        summarization_middleware = build_summarization_middleware(
            model_obj,
            ctx=ctx,
            tools=all_tools,
            overhead_tokens=lambda: estimate_prompt_overhead_tokens(ctx, all_tools),
        )
        agent = create_agent(
            model=model_obj,
            tools=tools,
            middleware=[
                middleware,
                summarization_middleware,
                search_middleware,
            ],
            name="dev_specialist",
        )
        messages: list[Any] = [HumanMessage(content=KICKOFF)]
        say("▶ 启动单 Agent：system prompt 逐字稳定；阶段索引/阶段需求注入其后的稳定前缀；接近模型上下文上限时由 LangChain SummarizationMiddleware 压缩")
        for turn in range(1, max_continuations + 2):
            say(f"… 主 Agent 运行（第 {turn} 轮）")
            try:
                result = agent.invoke({"messages": messages}, config={"recursion_limit": recursion_limit})
                messages = list(result.get("messages", []))
            except GraphRecursionError as exc:
                stage = ctx.machine.current_stage
                stage_id = stage.id if stage else "unknown"
                stage_title = stage.title if stage else "未知"
                attempts = ctx.machine.current_record.attempts if ctx.machine.current_record else 0
                logger.log(
                    "agent_recursion_limit",
                    turn=turn,
                    recursion_limit=recursion_limit,
                    current_stage_id=stage_id,
                    attempts=attempts,
                    error=str(exc),
                )
                say(
                    f"! 主 Agent 达到本轮递归上限 {recursion_limit}，"
                    f"状态机仍在阶段 {stage_id}「{stage_title}」；发送程序续跑指令"
                )
                messages.append(
                    HumanMessage(
                        content=(
                            f"【程序续跑】上一轮达到工具/推理步数上限。状态机仍在阶段 {stage_id}「{stage_title}」，"
                            f"已尝试验收 {attempts} 次。请根据系统注入的阶段需求、当前对话历史与工作区继续完成任务，"
                            "调用 request_stage_advance 提交验收；不要重复已完成的大段探索，不要只回复文本。"
                        )
                    )
                )
                continue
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
    except RunStopRequested as stop:
        success = False
        stop_reason = stop.reason
        stop_details = dict(stop.details)
        error = f"stopped:{stop.reason}"
        stage = ctx.machine.current_stage
        logger.log(
            "run_stopped_by_guard",
            reason=stop.reason,
            details=stop_details,
            message=str(stop),
            stage_id=stage.id if stage else None,
            compression_count=ctx.compression_count,
            cost_cny=ctx.current_cost_cny(),
            read_only_streak=ctx.read_only_streak(),
        )
        say(
            f"■ 运行自动停止（{stop.reason}）：{stop}；"
            f"状态机仍停留在阶段 {stage.id if stage else '无'}，已保存 events.jsonl / state.json"
        )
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
        snapshot["stop_reason"] = stop_reason
        snapshot["stop_details"] = stop_details
        snapshot["cost_offset_cny"] = ctx.cost_offset_cny
        snapshot["cumulative_cost_cny"] = ctx.current_cost_cny()
        metrics_payload: dict[str, Any] | None = None
        metrics_error: str | None = None
        try:
            run_metrics = recorder.finalize(
                run_id=run_id,
                scenario=scenario,
                task_success=success,
                tool_calls=len(ctx.tool_records),
                compressions_count=ctx.compression_count,
                stage_records=ctx.machine.records,
                revisions=len(ctx.plan_revision_log),
                tool_expectations=tool_expectations,
                tool_order=ctx.tool_order,
                tool_records=ctx.tool_records,
                started_at=started_at,
                finished_at=finished_at,
                model=model_name,
                temperature=model_temperature,
            )
            metrics_payload = run_metrics.to_dict()
            (run_dir / "metrics.json").write_text(to_json(metrics_payload, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            metrics_error = f"{type(exc).__name__}: {exc}"
            logger.log("metrics_failed", error=metrics_error)
        report = {
            "run_id": run_id,
            "success": success,
            "error": error,
            "model": model_name,
            "scenario": scenario,
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_seconds": duration,
            "confirmation_mode": confirmation_mode,
            "user_request": user_request,
            "assumptions": draft.assumptions,
            "open_questions": draft.open_questions,
            "final_answer": final_answer,
            "run_dir": str(run_dir),
            "metrics": metrics_payload,
            "metrics_error": metrics_error,
            **snapshot,
        }
        (run_dir / "state.json").write_text(to_json(snapshot, indent=2), encoding="utf-8")
        (run_dir / "report.json").write_text(to_json(report, indent=2), encoding="utf-8")
        (run_dir / "report.md").write_text(_render_report_markdown(report), encoding="utf-8")
        if metrics_payload:
            logger.log(
                "run_metrics",
                **{key: value for key, value in metrics_payload.items() if key != "calls"},
            )
        logger.log("report_written", success=success, report=str(run_dir / "report.json"))
        logger.close()
        say(f"报告：{run_dir / 'report.md'}")
        say(f"日志：{run_dir / 'events.jsonl'}")
        say(f"产物：{workspace.root}")
        if metrics_payload:
            say(f"指标：{run_dir / 'metrics.json'}（成本 ¥{metrics_payload.get('cost_cny', 0.0):.6f}）")
    return RunResult(
        success=success,
        run_id=run_id,
        run_dir=run_dir,
        final_answer=final_answer,
        error=error,
        report=report,
        stop_reason=stop_reason,
    )


def resume_run(
    run_dir: str | Path,
    *,
    llm: Any | None = None,
    model: str | None = None,
    echo: Callable[[str], None] | None = None,
    max_attempts: int = 6,
    max_plan_revisions: int = 3,
    max_continuations: int = 3,
    recursion_limit: int = 160,
    stop_after_stage: str | None = None,
    max_cost_cny: float = 5.0,
    max_compressions: int = 50,
    max_read_only_streak: int = 20,
    cost_offset_cny: float | None = None,
) -> RunResult:
    """Resume a paused/stopped run from its saved state.json in the same directory."""
    say = echo or (lambda _text: None)
    run_path = Path(run_dir).resolve()
    state_path = run_path / "state.json"
    if not state_path.exists():
        raise OrchestrationError(f"无法恢复：找不到 {state_path}")
    state_doc = json.loads(state_path.read_text(encoding="utf-8"))
    requirement_path = run_path / "requirement.json"
    requirement_doc = (
        json.loads(requirement_path.read_text(encoding="utf-8"))
        if requirement_path.exists()
        else {}
    )
    anchor = RequirementAnchor.model_validate(state_doc["anchor"])
    plan = ExecutionPlan.model_validate(state_doc["plan"])
    validate_anchor(anchor)
    validate_plan(anchor, plan)
    run_id = str(state_doc.get("run_id") or run_path.name)
    scenario = str(requirement_doc.get("scenario") or "adhoc")
    user_request = str(requirement_doc.get("user_request") or "")
    scenario_facts = requirement_doc.get("scenario_facts") or None
    workspace = Workspace(run_path / "workspace")
    logger = EventLogger(run_path / "events.jsonl")
    model_obj = llm if llm is not None else make_llm(model=model)
    model_name = (
        getattr(model_obj, "model_name", None)
        or model
        or str(state_doc.get("model") or "custom-llm")
    )
    started_at = utc_now()
    started_wall = time.time()
    model_temperature = _model_temperature(model_obj)
    recorder = MetricsRecorder(scenario=scenario, model=model_name, temperature=model_temperature)
    recorder.set_run_id(run_id)
    recorder.attach_logger(logger)
    if cost_offset_cny is None:
        previous_cost = state_doc.get("cumulative_cost_cny")
        if previous_cost is None:
            previous_report_path = run_path / "report.json"
            try:
                previous_report = json.loads(previous_report_path.read_text(encoding="utf-8"))
                previous_cost = float((previous_report.get("metrics") or {}).get("cost_cny") or 0.0)
            except Exception:  # noqa: BLE001
                previous_cost = 0.0
        cost_offset_cny = float(previous_cost)
    planner = Planner(model_obj, metrics=recorder, scenario_facts=scenario_facts)
    tester = Tester(
        model_obj,
        workspace,
        run_path / "tests",
        echo=say,
        metrics=recorder,
        scenario_facts=scenario_facts,
    )
    ctx = RunContext(
        run_id=run_id,
        run_dir=run_path,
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
        metrics=recorder,
        max_cost_cny=max_cost_cny,
        max_compressions=max_compressions,
        max_read_only_streak=max_read_only_streak,
        stop_after_stage=stop_after_stage,
        cost_offset_cny=cost_offset_cny,
    )
    ctx.restore_from_state(state_doc)
    current_stage = ctx.machine.current_stage
    logger.log(
        "run_resumed",
        run_id=run_id,
        stage_id=current_stage.id if current_stage else None,
        plan_revision=ctx.plan.revision,
        compression_count=ctx.compression_count,
        completed_stage_index_count=len(ctx.completed_stage_index),
        cost_offset_cny=cost_offset_cny,
    )
    say(
        f"▶ 恢复运行 {run_id}：当前阶段 {current_stage.id if current_stage else '无'}"
        f"「{current_stage.title if current_stage else '已完成'}」，已累计成本 ¥{cost_offset_cny:.4f}"
    )
    success = False
    error: str | None = None
    final_answer = ""
    stop_reason: str | None = None
    stop_details: dict[str, Any] = {}
    try:
        if ctx.machine.is_completed:
            success = True
            final_answer = "全部阶段已通过独立验收。"
        else:
            tools = build_main_tools(ctx)
            middleware = build_anchor_middleware(ctx)
            search_middleware = build_file_search_middleware(workspace.root)
            all_tools = list(search_middleware.tools) + tools
            summarization_middleware = build_summarization_middleware(
                model_obj,
                ctx=ctx,
                tools=all_tools,
                overhead_tokens=lambda: estimate_prompt_overhead_tokens(ctx, all_tools),
            )
            agent = create_agent(
                model=model_obj,
                tools=tools,
                middleware=[
                    middleware,
                    summarization_middleware,
                    search_middleware,
                ],
                name="dev_specialist",
            )
            messages: list[Any] = [HumanMessage(content=KICKOFF)]
            say("▶ 恢复单 Agent：沿用已保存状态机/工作区，前缀由程序重新注入")
            for turn in range(1, max_continuations + 2):
                say(f"… 主 Agent 运行（第 {turn} 轮）")
                try:
                    result = agent.invoke({"messages": messages}, config={"recursion_limit": recursion_limit})
                    messages = list(result.get("messages", []))
                except GraphRecursionError as exc:
                    stage = ctx.machine.current_stage
                    stage_id = stage.id if stage else "unknown"
                    stage_title = stage.title if stage else "未知"
                    attempts = ctx.machine.current_record.attempts if ctx.machine.current_record else 0
                    logger.log(
                        "agent_recursion_limit",
                        turn=turn,
                        recursion_limit=recursion_limit,
                        current_stage_id=stage_id,
                        attempts=attempts,
                        error=str(exc),
                    )
                    say(
                        f"! 主 Agent 达到本轮递归上限 {recursion_limit}，"
                        f"状态机仍在阶段 {stage_id}「{stage_title}」；发送程序续跑指令"
                    )
                    messages.append(
                        HumanMessage(
                            content=(
                                f"【程序续跑】上一轮达到工具/推理步数上限。状态机仍在阶段 {stage_id}「{stage_title}」，"
                                f"已尝试验收 {attempts} 次。请根据系统注入的阶段需求、当前对话历史与工作区继续完成任务，"
                                "调用 request_stage_advance 提交验收；不要重复已完成的大段探索，不要只回复文本。"
                            )
                        )
                    )
                    continue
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
    except RunStopRequested as stop:
        success = False
        stop_reason = stop.reason
        stop_details = dict(stop.details)
        error = f"stopped:{stop.reason}"
        stage = ctx.machine.current_stage
        logger.log(
            "run_stopped_by_guard",
            reason=stop.reason,
            details=stop_details,
            message=str(stop),
            stage_id=stage.id if stage else None,
            compression_count=ctx.compression_count,
            cost_cny=ctx.current_cost_cny(),
            read_only_streak=ctx.read_only_streak(),
        )
        say(
            f"■ 运行自动停止（{stop.reason}）：{stop}；"
            f"状态机仍停留在阶段 {stage.id if stage else '无'}，已保存 events.jsonl / state.json"
        )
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
        snapshot["stop_reason"] = stop_reason
        snapshot["stop_details"] = stop_details
        snapshot["cost_offset_cny"] = ctx.cost_offset_cny
        snapshot["cumulative_cost_cny"] = ctx.current_cost_cny()
        metrics_payload: dict[str, Any] | None = None
        metrics_error: str | None = None
        try:
            run_metrics = recorder.finalize(
                run_id=run_id,
                scenario=scenario,
                task_success=success,
                tool_calls=len(ctx.tool_records),
                compressions_count=ctx.compression_count,
                stage_records=ctx.machine.records,
                revisions=len(ctx.plan_revision_log),
                tool_expectations=None,
                tool_order=ctx.tool_order,
                tool_records=ctx.tool_records,
                started_at=started_at,
                finished_at=finished_at,
                model=model_name,
                temperature=model_temperature,
            )
            metrics_payload = run_metrics.to_dict()
            (run_path / "metrics.json").write_text(to_json(metrics_payload, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            metrics_error = f"{type(exc).__name__}: {exc}"
            logger.log("metrics_failed", error=metrics_error)
        report = {
            "run_id": run_id,
            "success": success,
            "error": error,
            "model": model_name,
            "scenario": scenario,
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_seconds": duration,
            "confirmation_mode": requirement_doc.get("confirmation_mode", "confirmed"),
            "user_request": user_request,
            "assumptions": requirement_doc.get("assumptions", []),
            "open_questions": requirement_doc.get("open_questions", []),
            "final_answer": final_answer,
            "run_dir": str(run_path),
            "metrics": metrics_payload,
            "metrics_error": metrics_error,
            **snapshot,
        }
        (run_path / "state.json").write_text(to_json(snapshot, indent=2), encoding="utf-8")
        (run_path / "report.json").write_text(to_json(report, indent=2), encoding="utf-8")
        (run_path / "report.md").write_text(_render_report_markdown(report), encoding="utf-8")
        if metrics_payload:
            logger.log(
                "run_metrics",
                **{key: value for key, value in metrics_payload.items() if key != "calls"},
            )
        logger.log("report_written", success=success, report=str(run_path / "report.json"))
        logger.close()
        say(f"报告：{run_path / 'report.md'}")
        say(f"日志：{run_path / 'events.jsonl'}")
        say(f"产物：{workspace.root}")
        if metrics_payload:
            say(f"指标：{run_path / 'metrics.json'}（本段成本 ¥{metrics_payload.get('cost_cny', 0.0):.6f}）")
    return RunResult(
        success=success,
        run_id=run_id,
        run_dir=run_path,
        final_answer=final_answer,
        error=error,
        report=report,
        stop_reason=stop_reason,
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
    scenario: str = "adhoc",
    stop_after_stage: str | None = None,
    max_cost_cny: float = 5.0,
    max_compressions: int = 50,
    max_read_only_streak: int = 20,
    scenario_facts: dict[str, Any] | None = None,
) -> RunResult:
    say = echo or (lambda _text: None)
    if not auto_confirm and confirm_callback is None:
        raise OrchestrationError("非自动确认模式必须提供 confirm_callback")
    model_obj = llm if llm is not None else make_llm(model=model)
    model_name = getattr(model_obj, "model_name", None) or model or "custom-llm"
    recorder = MetricsRecorder(
        scenario=scenario,
        model=model_name,
        temperature=_model_temperature(model_obj),
    )
    planner = Planner(
        model_obj,
        max_attempts=planner_max_attempts,
        metrics=recorder,
        scenario_facts=scenario_facts,
    )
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
        scenario=scenario,
        metrics=recorder,
        stop_after_stage=stop_after_stage,
        max_cost_cny=max_cost_cny,
        max_compressions=max_compressions,
        max_read_only_streak=max_read_only_streak,
        scenario_facts=scenario_facts,
    )
