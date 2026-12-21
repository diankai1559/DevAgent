from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Protocol

from langchain_core.messages import ToolMessage

from .logging_utils import EventLogger, to_json, utc_now
from .models import (
    ExecutionPlan,
    RequirementAnchor,
    StageSpec,
    StageTestVerdict,
    ToolEffect,
    ToolRecord,
)
from .prompts import compose_system_prompt, render_reminder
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


class FoldError(ValueError):
    def __init__(self, message: str, candidates: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.candidates = candidates or []


class PlanRevisionError(RuntimeError):
    pass


def _inline(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def _clip(text: str, limit: int) -> str:
    clean = _inline(text)
    return clean if len(clean) <= limit else clean[: max(0, limit - 1)].rstrip() + "…"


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
        self.tool_records: dict[str, ToolRecord] = {}
        self.tool_order: list[str] = []
        self.folded_ids: list[str] = []
        self.fold_log: list[dict[str, Any]] = []
        self.plan_revision_log: list[dict[str, Any]] = []
        self.model_call_count = 0
        self.folded_views_count = 0

    def _say(self, text: str) -> None:
        if self.echo is not None:
            self.echo(text)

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

    def compose_prompts(self) -> tuple[str, str, str]:
        stage = self.machine.current_stage
        index = self.machine.current_index
        record = self.machine.current_record
        attempts = record.attempts if record is not None else 0
        system_text, stable_prefix = compose_system_prompt(
            self.anchor,
            self.anchor_hash,
            self.plan,
            stage,
            index=index,
            attempts=attempts,
        )
        reminder = render_reminder(
            self.anchor,
            stage,
            index=index,
            total=len(self.plan.stages),
            completed=self.machine.is_completed,
            plan_revision=self.plan.revision,
        )
        return system_text, stable_prefix, reminder

    def project_messages(self, messages: list[Any]) -> tuple[list[Any], list[str]]:
        projected: list[Any] = []
        folded_in_view: list[str] = []
        for message in messages:
            if isinstance(message, ToolMessage):
                record = self.tool_records.get(message.tool_call_id)
                if record is not None and record.folded and record.folded_content:
                    message = message.model_copy(update={"content": record.folded_content})
                    folded_in_view.append(record.tool_call_id)
            projected.append(message)
        return projected, folded_in_view

    def log_model_injection(
        self,
        *,
        system_text: str,
        stable_prefix: str,
        reminder: str,
        folded_in_view: list[str],
        completed: bool,
    ) -> None:
        self.model_call_count += 1
        self.folded_views_count += len(folded_in_view)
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
            reminder=reminder,
            reminder_chars=len(reminder),
            folded_tool_call_ids_in_view=folded_in_view,
            completed=completed,
        )

    def record_tool_result(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        args: dict[str, Any],
        effect: ToolEffect,
        raw_content: str,
        factual_summary: str,
        foldable: bool = True,
    ) -> ToolRecord:
        summary = _inline(factual_summary)
        if effect == "write" and not summary:
            raise ValueError("写操作/有副作用的工具结果必须提供程序生成的事实摘要")
        if effect == "control":
            foldable = False
        args_logged = _args_for_log(args)
        stage = self.machine.current_stage
        _, raw_ref = self.logger.log(
            "tool_executed",
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            stage_id=stage.id if stage else None,
            plan_revision=self.plan.revision,
            effect=effect,
            foldable=foldable,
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
            foldable=foldable,
            stage_id=stage.id if stage else None,
        )
        self.tool_records[tool_call_id] = record
        if tool_call_id not in self.tool_order:
            self.tool_order.append(tool_call_id)
        self._say(f"  · {tool_name}: {_clip(summary, 170)}")
        return record

    def fold_candidates(self, *, limit: int = 8) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        for tool_call_id in self.tool_order[::-1]:
            record = self.tool_records[tool_call_id]
            if record.foldable and not record.folded:
                candidates.append(
                    {
                        "tool_call_id": record.tool_call_id,
                        "tool_name": record.tool_name,
                        "effect": record.effect,
                        "summary": _clip(record.factual_summary, 120),
                    }
                )
            if len(candidates) >= limit:
                break
        return candidates

    def fold_tool_result(self, target_tool_call_id: str, reason: str) -> dict[str, Any]:
        clean_reason = _inline(reason)
        if not clean_reason:
            raise FoldError("折叠原因不能为空")
        record = self.tool_records.get(target_tool_call_id)
        if record is None:
            raise FoldError(
                f"找不到 tool_call_id={target_tool_call_id!r} 的工具结果；只能折叠当前运行中已记录的结果",
                self.fold_candidates(),
            )
        if not record.foldable:
            raise FoldError(f"{record.tool_name} 属于控制面工具，结果不可折叠", self.fold_candidates())
        if record.effect == "write" and not record.factual_summary.strip():
            raise FoldError("写操作/有副作用的工具结果缺少程序生成的事实摘要，拒绝折叠", self.fold_candidates())
        if record.folded:
            return {
                "folded": True,
                "already_folded": True,
                "tool_call_id": record.tool_call_id,
                "tool_name": record.tool_name,
                "effect": record.effect,
                "folded_content": record.folded_content,
                "raw_ref": record.raw_ref,
            }
        effect_label = {"read": "只读结果", "write": "写操作", "control": "控制结果"}[record.effect]
        summary_label = "事实摘要" if record.effect == "write" else "要点"
        summary = _clip(record.factual_summary, 500) or "（无摘要）"
        reason_clipped = _clip(clean_reason, 300)
        folded_content = (
            f"[已折叠｜{effect_label}｜{record.tool_name}｜id={record.tool_call_id}"
            f"｜{summary_label}：{summary}｜原因：{reason_clipped}｜原始结果见日志 {record.raw_ref}]"
        )
        folded_content = _inline(folded_content)
        record.folded = True
        record.folded_content = folded_content
        record.fold_reason = reason_clipped
        self.folded_ids.append(record.tool_call_id)
        fold_entry = {
            "tool_call_id": record.tool_call_id,
            "tool_name": record.tool_name,
            "effect": record.effect,
            "factual_summary": record.factual_summary,
            "reason": reason_clipped,
            "folded_content": folded_content,
            "raw_ref": record.raw_ref,
            "stage_id": record.stage_id,
            "at": utc_now(),
        }
        self.fold_log.append(fold_entry)
        self.logger.log(
            "tool_result_folded",
            **{key: value for key, value in fold_entry.items() if key != "at"},
        )
        self._say(f"  · 折叠 {record.tool_name} [{record.effect}] → {_clip(record.factual_summary, 120)}")
        return {
            "folded": True,
            "already_folded": False,
            "tool_call_id": record.tool_call_id,
            "tool_name": record.tool_name,
            "effect": record.effect,
            "retained_summary": record.factual_summary,
            "folded_content": folded_content,
            "raw_ref": record.raw_ref,
        }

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
            "folds": self.fold_log,
            "folded_count": len(self.folded_ids),
            "tool_calls": len(self.tool_records),
            "model_call_count": self.model_call_count,
            "folded_views_count": self.folded_views_count,
            "artifacts": [item.model_dump(mode="json") for item in self.workspace.manifest()],
        }

    def dump_state(self) -> str:
        return to_json(self.report_snapshot(), indent=2)
