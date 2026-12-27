from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Protocol

from .logging_utils import EventLogger, to_json, utc_now
from .metrics import MetricsRecorder, ModelCallCapture, build_model_call_capture
from .models import (
    ExecutionPlan,
    RequirementAnchor,
    StageSpec,
    StageTestVerdict,
    StateMachineSnapshot,
    ToolEffect,
    ToolRecord,
)
from .prompts import (
    STAGE_FOCUS_HEADER,
    compose_system_prompt,
    render_completed_index,
    render_stage_focus,
)
from .state_machine import (
    StageMachine,
    VerdictProtocolError,
    anchor_hash,
    plan_hash,
    reconcile_verdict,
    validate_plan,
)
from .workspace import Workspace


class PlannerProtocol(Protocol):
    def revise_plan(
        self,
        anchor: RequirementAnchor,
        current_plan: ExecutionPlan,
        *,
        reason: str,
        target_stage_id: str,
        recent_failures: list[dict[str, Any]] | None = None,
    ) -> ExecutionPlan: ...


class TesterProtocol(Protocol):
    def evaluate(self, stage: StageSpec, attempt_no: int) -> StageTestVerdict: ...


class PlanRevisionError(RuntimeError):
    pass


class RunStopRequested(RuntimeError):
    """Graceful stop raised at a model-call boundary; orchestrator saves state/logs."""

    def __init__(
        self,
        reason: str,
        details: dict[str, Any] | None = None,
        message: str | None = None,
    ) -> None:
        self.reason = reason
        self.details = details or {}
        self.message = message or f"运行停止：{reason}"
        super().__init__(self.message)


def _inline(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def _clip(text: str, limit: int) -> str:
    clean = _inline(text)
    return clean if len(clean) <= limit else clean[: max(0, limit - 1)].rstrip() + "…"


def _deliverable_path(item: str) -> str:
    clean = _inline(item)
    clean = re.split(r"[（(]", clean, maxsplit=1)[0].strip()
    if not clean:
        return ""
    # Prose deliverables (e.g. "可重复运行的测试入口：`python -m ...` 退出码 0") are not files.
    if any(token in clean for token in (" ", "\t", "：", ":", "`", "，", "。", "；", "→")):
        return ""
    if "/" in clean or "\\" in clean or "." in clean:
        return clean.replace("\\", "/")
    return ""


def _args_for_log(args: dict[str, Any], *, limit: int = 1200) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, str) and len(value) > limit:
            digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
            result[key] = f"<{len(value)} chars sha256={digest}>"
        else:
            result[key] = value
    return result


class RunContext:
    def __init__(
        self,
        *,
        run_id: str,
        run_dir: Path,
        anchor: RequirementAnchor,
        plan: ExecutionPlan,
        workspace: Workspace,
        logger: EventLogger,
        max_attempts: int = 6,
        max_plan_revisions: int = 3,
        echo: Callable[[str], None] | None = None,
        planner: PlannerProtocol | None = None,
        tester: TesterProtocol | None = None,
        model_name: str | None = None,
        metrics: MetricsRecorder | None = None,
        max_cost_cny: float = 5.0,
        max_compressions: int = 50,
        max_read_only_streak: int = 20,
        stop_after_stage: str | None = None,
        cost_offset_cny: float = 0.0,
    ) -> None:
        self.run_id = run_id
        self.run_dir = Path(run_dir)
        self.workspace = workspace
        self.logger = logger
        self.tests_dir = self.run_dir / "tests"
        self.tests_dir.mkdir(parents=True, exist_ok=True)
        self.anchor = anchor.model_copy(deep=True)
        self.plan = plan.model_copy(deep=True)
        validate_plan(self.anchor, self.plan)
        self.anchor_hash = anchor_hash(self.anchor)
        self.machine = StageMachine(self.plan, max_attempts=max_attempts)
        self.max_plan_revisions = max_plan_revisions
        self.echo = echo
        self.planner = planner
        self.tester = tester
        self.model_name = model_name or ""
        self.metrics = metrics
        self.max_cost_cny = float(max_cost_cny)
        self.max_compressions = int(max_compressions)
        self.max_read_only_streak = int(max_read_only_streak)
        self.stop_after_stage = stop_after_stage
        self.cost_offset_cny = float(cost_offset_cny)
        self.max_parallel_tool_calls = 3
        self.tool_records: dict[str, ToolRecord] = {}
        self.tool_order: list[str] = []
        self.plan_revision_log: list[dict[str, Any]] = []
        self.completed_stage_index: list[str] = []
        self.compression_count = 0
        self.stage_epoch = 0
        self.model_call_count = 0
        self.tool_batch_sizes: list[int] = []
        self.parallel_batches_limited = 0
        self.deferred_parallel_tool_calls: list[str] = []
        self.last_request_system: str | None = None
        self.last_request_messages: list[Any] = []

    def _say(self, text: str) -> None:
        if self.echo is not None:
            self.echo(text)

    def remember_model_request(self, *, system_text: str, messages: list[Any]) -> None:
        """Keep the exact request prefix the provider just saw, so compaction can reuse its cache."""
        self.last_request_system = system_text
        self.last_request_messages = list(messages)

    @property
    def current_stage(self) -> StageSpec | None:
        return self.machine.current_stage

    def begin(self) -> None:
        self.machine.start()
        stage = self.machine.current_stage
        stage_info = [
            {"id": item.id, "title": item.title, "criteria": len(item.acceptance_criteria)}
            for item in self.plan.stages
        ]
        self.logger.log(
            "run_started",
            run_id=self.run_id,
            model=self.model_name,
            anchor_hash=self.anchor_hash,
            plan_hash=plan_hash(self.plan),
            plan_revision=self.plan.revision,
            stages=stage_info,
        )
        if stage is not None:
            self.logger.log(
                "stage_started",
                stage_id=stage.id,
                title=stage.title,
                index=0,
                total=len(self.plan.stages),
                criteria=[criterion.id for criterion in stage.acceptance_criteria],
            )
            self._say(f"▶ 阶段 {stage.id}「{stage.title}」开始（{len(stage.acceptance_criteria)} 条验收标准）")

    def fail(self, error: str | None = None) -> None:
        self.machine.fail()
        if error:
            self.logger.log("run_marked_failed", error=error)

    def current_cost_cny(self) -> float:
        cost = self.cost_offset_cny
        if self.metrics is not None and hasattr(self.metrics, "total_cost_cny"):
            cost += float(self.metrics.total_cost_cny())
        return round(cost, 6)

    def check_stop_loss(self) -> None:
        """Check budget/loop guardrails at a model-call boundary, before next call."""
        if self.machine.is_completed:
            return
        stage_id = self.machine.current_stage.id if self.machine.current_stage else None
        cost = self.current_cost_cny()
        if cost > self.max_cost_cny:
            details = {
                "cost_cny": cost,
                "max_cost_cny": self.max_cost_cny,
                "stage_id": stage_id,
            }
            self.logger.log("stop_loss_triggered", reason="cost_limit", **details)
            raise RunStopRequested(
                "cost_limit",
                details,
                f"累计成本 ¥{cost:.4f} 超过上限 ¥{self.max_cost_cny:.4f}",
            )
        if self.compression_count > self.max_compressions:
            details = {
                "compression_count": self.compression_count,
                "max_compressions": self.max_compressions,
                "stage_id": stage_id,
            }
            self.logger.log("stop_loss_triggered", reason="compression_limit", **details)
            raise RunStopRequested(
                "compression_limit",
                details,
                f"压缩次数 {self.compression_count} 超过上限 {self.max_compressions}",
            )
        streak = self.read_only_streak()
        if streak >= self.max_read_only_streak:
            details = {
                "read_only_streak": streak,
                "max_read_only_streak": self.max_read_only_streak,
                "stage_id": stage_id,
            }
            self.logger.log("stop_loss_triggered", reason="read_only_loop", **details)
            raise RunStopRequested(
                "read_only_loop",
                details,
                f"连续只读调用 {streak} 次且没有写入，疑似循环",
            )
        if self.stop_after_stage:
            passed = [
                record.stage_id
                for record in self.machine.records
                if getattr(record.status, "value", record.status) == "passed"
            ]
            if self.stop_after_stage in passed:
                details = {
                    "stop_after_stage": self.stop_after_stage,
                    "current_stage_id": stage_id,
                    "passed_stages": passed,
                }
                self.logger.log("pause_after_stage_triggered", **details)
                raise RunStopRequested(
                    "paused_after_stage",
                    details,
                    f"阶段 {self.stop_after_stage} 已通过，按要求暂停",
                )

    def restore_from_state(self, state: dict[str, Any]) -> None:
        snapshot = StateMachineSnapshot.model_validate(state["machine"])
        self.machine.restore_snapshot(snapshot)
        self.plan_revision_log = list(state.get("plan_revisions") or [])
        self.completed_stage_index = list(state.get("completed_stage_index") or [])
        self.stage_epoch = int(state.get("stage_epoch", 0))
        self.compression_count = int(state.get("compression_count", 0))

    def compose_prompts(self) -> tuple[str, str]:
        system_text, stable_prefix = compose_system_prompt(
            self.anchor,
            self.anchor_hash,
            self.plan,
        )
        return system_text, stable_prefix

    def estimate_text_tokens(self, text: str) -> int:
        if self.metrics is not None and hasattr(self.metrics, "estimate_text_tokens"):
            return int(self.metrics.estimate_text_tokens(text))
        clean = str(text or "")
        ascii_chars = len(re.findall(r"[\x00-\x7f]", clean))
        non_ascii = len(clean) - ascii_chars
        return max(1, (ascii_chars + 3) // 4 + (non_ascii + 1) // 2) if clean else 0

    def estimate_message_tokens(self, message: Any) -> int:
        if self.metrics is not None and hasattr(self.metrics, "estimate_message_tokens"):
            return int(self.metrics.estimate_message_tokens(message))
        return self.estimate_text_tokens(str(getattr(message, "content", message)))

    def read_only_streak(self) -> int:
        stage = self.machine.current_stage
        if stage is None:
            return 0
        count = 0
        for item in reversed(self.tool_order):
            record = self.tool_records.get(item)
            if record is None or record.stage_id != stage.id:
                break
            if record.tool_name in {"list_files", "list_file_structure", "read_file"}:
                count += 1
            else:
                break
        return count

    def stage_deliverable_status(self) -> tuple[list[str], list[str]]:
        stage = self.machine.current_stage
        if stage is None:
            return [], []
        present: list[str] = []
        missing: list[str] = []
        seen: set[str] = set()
        for raw in stage.deliverables:
            relative = _deliverable_path(raw)
            if not relative or relative in seen:
                continue
            seen.add(relative)
            try:
                target = self.workspace.resolve(relative)
                exists = target.exists() and target.is_file()
            except Exception:  # noqa: BLE001
                exists = False
            (present if exists else missing).append(relative)
        return present, missing

    def context_prefix_texts(self) -> dict[str, str]:
        stage = self.machine.current_stage
        index = self.machine.current_index
        if stage is None or index is None:
            stage_text = (
                f"{STAGE_FOCUS_HEADER}\n"
                "所有阶段均已通过独立验收，状态机处于 completed。不要调用工具；直接输出简洁最终摘要。"
            )
        else:
            stage_text = render_stage_focus(
                stage,
                index=index,
                total=len(self.plan.stages),
                plan_revision=self.plan.revision,
            )
        return {
            "index": render_completed_index(self.completed_stage_index),
            "stage": stage_text,
        }

    def log_model_injection(
        self,
        *,
        system_text: str,
        stable_prefix: str,
        completed: bool,
        messages: list[Any] | None = None,
        tools: Any = None,
    ) -> ModelCallCapture:
        self.model_call_count += 1
        stage = self.machine.current_stage
        self.logger.log(
            "model_call_injected",
            call_index=self.model_call_count,
            stage_id=stage.id if stage else None,
            plan_revision=self.plan.revision,
            anchor_hash=self.anchor_hash,
            system_sha256=hashlib.sha256(system_text.encode("utf-8")).hexdigest(),
            stable_prefix_sha256=hashlib.sha256(stable_prefix.encode("utf-8")).hexdigest(),
            system_chars=len(system_text),
            stable_prefix_chars=len(stable_prefix),
            completed=completed,
        )
        return build_model_call_capture(
            call_index=self.model_call_count,
            stage_id=stage.id if stage else None,
            plan_revision=self.plan.revision,
            system_text=system_text,
            stable_prefix=stable_prefix,
            reminder="",
            messages=messages,
            tools=tools,
        )

    def record_call_metrics(
        self,
        capture: ModelCallCapture,
        response: Any = None,
        *,
        error: str | None = None,
    ) -> Any:
        if self.metrics is None:
            return None
        return self.metrics.record_main_call(capture, response, error=error)

    def enforce_parallel_tool_limit(self, response: Any) -> Any:
        """Limit tool calls in one model response to 3 (handles AIMessage and ModelResponse)."""
        result_list = getattr(response, "result", None)
        if isinstance(result_list, list):
            message_entries: list[tuple[int, Any, list[dict[str, Any]]]] = []
            total_calls = 0
            for index, message in enumerate(result_list):
                calls = getattr(message, "tool_calls", None) or []
                if calls:
                    message_entries.append((index, message, list(calls)))
                    total_calls += len(calls)
            if total_calls <= 0:
                return response
            self.tool_batch_sizes.append(total_calls)
            limit = max(1, int(self.max_parallel_tool_calls))
            served = total_calls
            limited = total_calls > limit
            if limited:
                served = limit
                self.parallel_batches_limited += 1
                self.deferred_parallel_tool_calls = []
                remaining = limit
                new_result: list[Any] = list(result_list)
                dropped: list[dict[str, Any]] = []
                for index, message, calls in message_entries:
                    keep = calls[:remaining]
                    drop = calls[remaining:]
                    remaining = max(0, remaining - len(keep))
                    dropped.extend(drop)
                    if len(keep) != len(calls):
                        new_result[index] = message.model_copy(update={"tool_calls": keep})
                for call in dropped:
                    args_text = json.dumps(call.get("args", {}), ensure_ascii=False, default=str)
                    self.deferred_parallel_tool_calls.append(
                        f"{call.get('name', '?')}({_clip(args_text, 120)})"
                    )
                try:
                    response = response.__class__(
                        result=new_result,
                        structured_response=getattr(response, "structured_response", None),
                    )
                except Exception:  # noqa: BLE001
                    response.result = new_result
            self.logger.log(
                "parallel_tool_calls",
                stage_id=self.machine.current_stage.id if self.machine.current_stage else None,
                tool_call_count=total_calls,
                served_count=served,
                limited=limited,
                limit=limit,
            )
            return response
        tool_calls = getattr(response, "tool_calls", None) or []
        count = len(tool_calls)
        if count <= 0:
            return response
        self.tool_batch_sizes.append(count)
        limit = max(1, int(self.max_parallel_tool_calls))
        served = count
        limited = False
        if count > limit:
            served = limit
            limited = True
            self.parallel_batches_limited += 1
            self.deferred_parallel_tool_calls = []
            for call in tool_calls[limit:]:
                args_text = json.dumps(call.get("args", {}), ensure_ascii=False, default=str)
                self.deferred_parallel_tool_calls.append(
                    f"{call.get('name', '?')}({_clip(args_text, 120)})"
                )
            if hasattr(response, "model_copy"):
                response = response.model_copy(update={"tool_calls": list(tool_calls[:limit])})
        self.logger.log(
            "parallel_tool_calls",
            stage_id=self.machine.current_stage.id if self.machine.current_stage else None,
            tool_call_count=count,
            served_count=served,
            limited=limited,
            limit=limit,
        )
        return response

    def record_tool_result(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        args: dict[str, Any],
        effect: ToolEffect,
        raw_content: str,
        factual_summary: str,
        stage_id: str | None = None,
    ) -> ToolRecord:
        summary = _inline(factual_summary)
        if effect == "write" and not summary:
            raise ValueError("写操作/有副作用的工具结果必须提供程序生成的事实摘要")
        args_logged = _args_for_log(args)
        current_stage = self.machine.current_stage
        attributed_stage_id = stage_id if stage_id is not None else (current_stage.id if current_stage else None)
        _, raw_ref = self.logger.log(
            "tool_executed",
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            stage_id=attributed_stage_id,
            plan_revision=self.plan.revision,
            effect=effect,
            args=args_logged,
            raw_content=raw_content,
            factual_summary=summary,
        )
        record = ToolRecord(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            args=args_logged,
            effect=effect,
            raw_content=raw_content,
            factual_summary=summary,
            raw_ref=raw_ref,
            stage_id=attributed_stage_id,
        )
        self.tool_records[tool_call_id] = record
        if tool_call_id not in self.tool_order:
            self.tool_order.append(tool_call_id)

        self._say(f"  · {tool_name}: {_clip(summary, 170)}")
        return record

    def _artifact_description(self, relative_path: str) -> str | None:
        try:
            target = self.workspace.resolve(relative_path)
        except Exception:  # noqa: BLE001
            return None
        if not target.exists() or not target.is_file():
            return None
        if target.suffix.lower() != ".py":
            return f"{relative_path}（{target.stat().st_size} bytes）"
        try:
            tree = ast.parse(target.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return relative_path
        symbols: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbols.append(node.name)
        suffix = f"（{' / '.join(symbols[:12])}）" if symbols else ""
        return f"{relative_path}{suffix}"

    def _completed_stage_entry(
        self,
        stage: StageSpec,
        verdict: StageTestVerdict,
        attempt: int,
    ) -> str:
        artifacts: list[str] = []
        relative_paths = list(stage.deliverables)
        if not relative_paths:
            relative_paths = [
                item.model_dump(mode="json").get("path", "")
                for item in self.workspace.manifest()
            ]
        for relative in relative_paths:
            if not relative or relative in artifacts:
                continue
            description = self._artifact_description(relative)
            if description and description not in artifacts:
                artifacts.append(description)
            if len(artifacts) >= 8:
                break
        criteria = "、".join(criterion.id for criterion in stage.acceptance_criteria)
        conclusion = _clip(verdict.summary, 160)
        return (
            f"- {stage.id}: 通过。产物：{'; '.join(artifacts) or '（无）'}。"
            f"验收：{criteria} 全过（第 {attempt} 次尝试）。结论：{conclusion or '（通过）'}"
        )

    def _reset_stage_context(
        self,
        *,
        completed_stage: StageSpec | None = None,
        verdict: StageTestVerdict | None = None,
        attempt: int = 0,
        next_stage: StageSpec | None = None,
        reason: str = "stage_completed",
    ) -> str:
        entry = ""
        if completed_stage is not None and verdict is not None:
            entry = self._completed_stage_entry(completed_stage, verdict, attempt)
            self.completed_stage_index.append(entry)
        self.stage_epoch += 1
        self.logger.log(
            "stage_context_reset",
            reason=reason,
            completed_stage_id=completed_stage.id if completed_stage else None,
            next_stage_id=next_stage.id if next_stage else None,
            stage_epoch=self.stage_epoch,
            completed_index_count=len(self.completed_stage_index),
            completed_entry=entry,
        )
        return entry

    def _rebuild_completed_index(self) -> None:
        entries: list[str] = []
        for idx, record in enumerate(self.machine.records):
            if idx >= len(self.plan.stages):
                break
            status = getattr(record.status, "value", record.status)
            if status != "passed" or record.last_verdict is None:
                continue
            entries.append(self._completed_stage_entry(self.plan.stages[idx], record.last_verdict, record.attempts))
        self.completed_stage_index = entries

    def _recent_failures(self, target_index: int) -> list[dict[str, Any]]:
        failures: list[dict[str, Any]] = []
        current_index = self.machine.current_index
        if current_index is None:
            return failures
        for idx in range(target_index, current_index + 1):
            record = self.machine.records[idx]
            if record.last_verdict is not None:
                failures.append(
                    {
                        "stage_id": record.stage_id,
                        "attempts": record.attempts,
                        "last_verdict": record.last_verdict.model_dump(mode="json"),
                    }
                )
        return failures

    def apply_plan_revision(self, reason: str, target_stage_id: str) -> dict[str, Any]:
        clean_reason = _inline(reason)
        if not clean_reason:
            raise PlanRevisionError("计划修订原因不能为空")
        if self.planner is None:
            raise PlanRevisionError("未配置 planner，无法修订计划")
        if len(self.plan_revision_log) >= self.max_plan_revisions:
            raise PlanRevisionError(f"已达到计划修订上限（{self.max_plan_revisions} 次）")
        try:
            target_index = self.machine.validate_rollback_target(target_stage_id)
        except Exception as exc:  # noqa: BLE001
            raise PlanRevisionError(str(exc)) from exc
        failures = self._recent_failures(target_index)
        old_plan = self.plan
        old_revision = old_plan.revision
        self.logger.log(
            "plan_revision_requested",
            stage_id=self.machine.current_stage.id if self.machine.current_stage else None,
            target_stage_id=target_stage_id,
            plan_revision=old_revision,
            reason=clean_reason,
        )
        self._say(f"  · 请求修订计划总览并回退到 {target_stage_id}：{_clip(clean_reason, 120)}")
        try:
            revised = self.planner.revise_plan(
                self.anchor,
                old_plan,
                reason=clean_reason,
                target_stage_id=target_stage_id,
                recent_failures=failures,
            )
        except Exception as exc:  # noqa: BLE001
            self.logger.log(
                "plan_revision_failed",
                plan_revision=old_revision,
                target_stage_id=target_stage_id,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise PlanRevisionError(f"规划器修订失败：{exc}") from exc
        new_revision = old_revision + 1
        new_plan = revised.model_copy(update={"revision": new_revision, "revision_reason": clean_reason[:500]})
        try:
            validate_plan(self.anchor, new_plan)
            self.machine.apply_plan_revision(new_plan, target_stage_id)
        except Exception as exc:  # noqa: BLE001
            self.logger.log(
                "plan_revision_failed",
                plan_revision=old_revision,
                target_stage_id=target_stage_id,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise PlanRevisionError(f"修订后的计划未通过程序校验：{exc}") from exc
        self.plan = new_plan
        self._rebuild_completed_index()
        self._reset_stage_context(reason="plan_revision")
        entry = {
            "from_revision": old_revision,
            "to_revision": new_revision,
            "target_stage_id": target_stage_id,
            "reason": clean_reason,
            "anchor_hash": self.anchor_hash,
            "old_plan_hash": plan_hash(old_plan),
            "new_plan_hash": plan_hash(new_plan),
            "structural_overview": new_plan.structural_overview,
            "acceptance_overview": new_plan.acceptance_overview,
            "stages": [
                {
                    "id": stage.id,
                    "title": stage.title,
                    "criteria": [criterion.id for criterion in stage.acceptance_criteria],
                }
                for stage in new_plan.stages
            ],
            "at": utc_now(),
        }
        self.plan_revision_log.append(entry)
        self.logger.log("plan_revised", **{key: value for key, value in entry.items() if key != "at"})
        stage = self.machine.current_stage
        self._say(
            f"↻ 计划已修订为 r{new_revision}（锚点哈希不变 {self.anchor_hash[:12]}…），"
            f"回退到阶段 {target_stage_id}，当前焦点：{stage.title if stage else '无'}"
        )
        if stage is not None:
            self.logger.log(
                "stage_started",
                stage_id=stage.id,
                title=stage.title,
                index=self.machine.current_index,
                total=len(new_plan.stages),
                criteria=[criterion.id for criterion in stage.acceptance_criteria],
                after_plan_revision=new_revision,
            )
        return {
            "revised": True,
            "plan_revision": new_revision,
            "anchor_hash": self.anchor_hash,
            "anchor_changed": False,
            "target_stage_id": target_stage_id,
            "current_stage_id": stage.id if stage else None,
            "structural_overview": new_plan.structural_overview,
            "acceptance_overview": new_plan.acceptance_overview,
            "stage_order": [{"id": item.id, "title": item.title} for item in new_plan.stages],
            "message": "计划总览与阶段验收已更新并由程序重新注入；需求锚点未改变。请按新阶段焦点继续执行，完成后调用 request_stage_advance。",
        }

    def advance_stage(self) -> dict[str, Any]:
        if self.machine.is_completed:
            return {
                "advanced": True,
                "already_complete": True,
                "all_complete": True,
                "message": "全部阶段已通过独立验收，状态机已完成。不要调用工具，直接给出简洁最终摘要。",
            }
        if self.tester is None:
            raise RuntimeError("未配置测试子 Agent")
        stage = self.machine.current_stage
        record = self.machine.current_record
        if stage is None or record is None:
            raise RuntimeError("状态机不在运行中，无法推进阶段")
        if record.attempts >= self.machine.max_attempts:
            self.logger.log(
                "stage_attempt_limit_reached",
                stage_id=stage.id,
                attempts=record.attempts,
                max_attempts=self.machine.max_attempts,
            )
            return {
                "advanced": False,
                "stage_id": stage.id,
                "error": "attempt_limit_reached",
                "attempts": record.attempts,
                "message": (
                    f"当前阶段验收已尝试 {record.attempts} 次，达到上限。"
                    "请调用 request_plan_revision 重新规划（说明原因并回退到当前或更早阶段），不要继续重复相同尝试。"
                ),
            }
        attempt_no = record.attempts + 1
        self.logger.log(
            "stage_test_started",
            stage_id=stage.id,
            attempt=attempt_no,
            criteria=[criterion.id for criterion in stage.acceptance_criteria],
            plan_revision=self.plan.revision,
        )
        self._say(f"  · 调用独立测试子 Agent 验收 {stage.id}（第 {attempt_no} 次，输入仅含标准 + 产物 + 环境）…")
        try:
            raw_verdict = self.tester.evaluate(stage, attempt_no)
        except Exception as exc:  # noqa: BLE001
            error_text = f"{type(exc).__name__}: {exc}"
            self.logger.log("tester_error", stage_id=stage.id, attempt=attempt_no, error=error_text)
            self._say(f"  ! 测试子 Agent 执行出错：{_clip(error_text, 160)}")
            return {
                "advanced": False,
                "stage_id": stage.id,
                "attempt": record.attempts,
                "error": "tester_error",
                "message": f"测试子 Agent 未产生有效结论：{error_text}。未推进状态机；请重新调用 request_stage_advance。",
            }
        try:
            normalized = reconcile_verdict(raw_verdict, stage)
        except VerdictProtocolError as exc:
            self.logger.log(
                "verdict_protocol_error",
                stage_id=stage.id,
                attempt=attempt_no,
                error=str(exc),
                raw_verdict=raw_verdict.model_dump(mode="json"),
            )
            self._say(f"  ! 验收结论不合规：{_clip(str(exc), 160)}")
            return {
                "advanced": False,
                "stage_id": stage.id,
                "attempt": record.attempts,
                "error": "verdict_protocol_error",
                "message": f"测试子 Agent 的结论未通过程序校验：{exc}。未推进状态机；请重新调用 request_stage_advance。",
            }
        self.logger.log(
            "test_verdict",
            stage_id=stage.id,
            attempt=attempt_no,
            plan_revision=self.plan.revision,
            raw_verdict=raw_verdict.model_dump(mode="json"),
            normalized_verdict=normalized.model_dump(mode="json"),
            program_recomputed_passed=normalized.passed,
        )
        outcome = self.machine.submit_verdict(normalized)
        verdict_dict = normalized.model_dump(mode="json")
        if outcome.advanced:
            next_stage = self.machine.current_stage
            self.logger.log(
                "stage_transition",
                stage_id=stage.id,
                next_stage_id=outcome.next_stage_id,
                attempt=outcome.attempt,
                all_complete=outcome.all_complete,
                plan_revision=self.plan.revision,
                transition_count=self.machine.transition_count,
            )
            self._reset_stage_context(
                completed_stage=stage,
                verdict=normalized,
                attempt=outcome.attempt,
                next_stage=next_stage,
                reason="stage_completed",
            )
            self._say(
                f"  ✓ {stage.id} 验收通过（{len(normalized.criterion_results)}/{len(normalized.criterion_results)} 条标准，"
                f"第 {outcome.attempt} 次尝试）；程序状态机已放行"
            )
            if outcome.all_complete:
                self.logger.log("run_completed", transitions=self.machine.transition_count, plan_revision=self.plan.revision)
                self._say("  ★ 全部阶段已通过独立验收，状态机完成")
                return {
                    "advanced": True,
                    "stage_id": stage.id,
                    "attempt": outcome.attempt,
                    "verdict": verdict_dict,
                    "all_complete": True,
                    "next_stage": None,
                    "message": "全部阶段已通过独立验收，状态机完成。不要调用工具，请直接给出简洁的中文最终摘要。",
                }
            assert next_stage is not None
            self.logger.log(
                "stage_started",
                stage_id=next_stage.id,
                title=next_stage.title,
                index=self.machine.current_index,
                total=len(self.plan.stages),
                criteria=[criterion.id for criterion in next_stage.acceptance_criteria],
            )
            self._say(f"▶ 阶段 {next_stage.id}「{next_stage.title}」开始（{len(next_stage.acceptance_criteria)} 条验收标准）")
            return {
                "advanced": True,
                "stage_id": stage.id,
                "attempt": outcome.attempt,
                "verdict": verdict_dict,
                "all_complete": False,
                "next_stage": {"id": next_stage.id, "title": next_stage.title, "goal": next_stage.goal},
                "message": "当前阶段验收通过，程序状态机已切换到下一阶段；下一阶段需求已重新注入。请继续执行下一阶段，完成后再次调用 request_stage_advance。",
            }
        failed_ids = [result.criterion_id for result in normalized.criterion_results if not result.passed]
        self.logger.log(
            "stage_test_failed",
            stage_id=stage.id,
            attempt=outcome.attempt,
            failed_criteria=failed_ids,
            revision_recommendation=normalized.revision_recommendation,
            attempt_limit_reached=outcome.attempt_limit_reached,
        )
        self._say(
            f"  ✗ {stage.id} 验收未通过（第 {outcome.attempt} 次）：{', '.join(failed_ids) or '未知'}；"
            f"建议 {normalized.revision_recommendation}"
        )
        if outcome.attempt_limit_reached:
            message = (
                f"验收未通过且已用完当前阶段尝试上限（{self.machine.max_attempts} 次）。"
                "请调用 request_plan_revision 重新规划（说明原因并回退到当前或更早阶段）。"
            )
        elif normalized.revision_recommendation == "revise_plan":
            message = (
                "验收未通过，测试子 Agent 判定验收标准或计划自身需要修订。"
                "请调用 request_plan_revision（说明原因，target_stage_id 为当前或更早阶段），再按修订后的计划重做。"
            )
        else:
            message = (
                "验收未通过。请根据 criterion_results 中每条失败标准的 evidence 修复产物，然后再次调用 request_stage_advance。"
                "在通过之前状态机不会进入下一阶段。"
            )
        return {
            "advanced": False,
            "stage_id": stage.id,
            "attempt": outcome.attempt,
            "verdict": verdict_dict,
            "attempt_limit_reached": outcome.attempt_limit_reached,
            "message": message,
        }

    def report_snapshot(self) -> dict[str, Any]:
        snap = self.machine.snapshot()
        return {
            "run_id": self.run_id,
            "model": self.model_name,
            "anchor": self.anchor.model_dump(mode="json"),
            "anchor_sha256": self.anchor_hash,
            "plan": self.plan.model_dump(mode="json"),
            "plan_sha256": plan_hash(self.plan),
            "machine": snap.model_dump(mode="json"),
            "plan_revisions": self.plan_revision_log,
            "completed_stage_index": self.completed_stage_index,
            "compression_count": self.compression_count,
            "stage_epoch": self.stage_epoch,
            "current_stage_id": self.machine.current_stage.id if self.machine.current_stage else None,
            "parallel_tool_batch_sizes": list(self.tool_batch_sizes),
            "parallel_batches_limited": self.parallel_batches_limited,
            "max_parallel_tool_calls": self.max_parallel_tool_calls,
            "tool_calls": len(self.tool_records),
            "model_call_count": self.model_call_count,
            "artifacts": [item.model_dump(mode="json") for item in self.workspace.manifest()],
        }

    def dump_state(self) -> str:
        return to_json(self.report_snapshot(), indent=2)
