from __future__ import annotations

import hashlib
from typing import Iterable

from .logging_utils import to_json
from .models import (
    AcceptanceCriterion,
    ExecutionPlan,
    RequirementAnchor,
    RunStatus,
    StageRunRecord,
    StageSpec,
    StageStatus,
    StageTestVerdict,
    StateMachineSnapshot,
    TransitionOutcome,
)


class RequirementValidationError(ValueError):
    pass


class VerdictProtocolError(ValueError):
    pass


class StateTransitionError(RuntimeError):
    pass


def canonical_json(value: object) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    import json

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def anchor_hash(anchor: RequirementAnchor) -> str:
    return hashlib.sha256(canonical_json(anchor).encode("utf-8")).hexdigest()


def plan_hash(plan: ExecutionPlan) -> str:
    return hashlib.sha256(canonical_json(plan).encode("utf-8")).hexdigest()


def _duplicates(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    duplicates: list[str] = []
    for value in values:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    return duplicates


def validate_anchor(anchor: RequirementAnchor) -> None:
    if not anchor.title.strip():
        raise RequirementValidationError("需求锚点 title 不能为空")
    if not anchor.objective.strip():
        raise RequirementValidationError("需求锚点 objective 不能为空")
    if not anchor.requirements:
        raise RequirementValidationError("需求锚点必须至少包含一条需求")
    req_ids = [item.id.strip() for item in anchor.requirements]
    if any(not rid for rid in req_ids):
        raise RequirementValidationError("需求编号不能为空")
    dup_req = _duplicates(req_ids)
    if dup_req:
        raise RequirementValidationError(f"需求编号重复: {dup_req}")
    for item in anchor.requirements:
        if not item.text.strip():
            raise RequirementValidationError(f"需求 {item.id} 的内容为空")


def validate_plan(anchor: RequirementAnchor, plan: ExecutionPlan) -> None:
    validate_anchor(anchor)
    requirement_ids = {item.id.strip() for item in anchor.requirements}
    if not any(item.strip() for item in plan.structural_overview):
        raise RequirementValidationError("结构总览不能为空")
    if not any(item.strip() for item in plan.acceptance_overview):
        raise RequirementValidationError("验收标准总览不能为空")
    if not (1 <= len(plan.stages) <= 5):
        raise RequirementValidationError("阶段数量必须在 1~5 之间")
    stage_ids = [stage.id.strip() for stage in plan.stages]
    if any(not sid for sid in stage_ids):
        raise RequirementValidationError("阶段编号不能为空")
    dup_stages = _duplicates(stage_ids)
    if dup_stages:
        raise RequirementValidationError(f"阶段编号重复: {dup_stages}")

    all_criteria_ids: list[str] = []
    covered: set[str] = set()
    for stage in plan.stages:
        if not stage.title.strip() or not stage.goal.strip():
            raise RequirementValidationError(f"阶段 {stage.id} 缺少 title 或 goal")
        if not stage.tasks or any(not task.strip() for task in stage.tasks):
            raise RequirementValidationError(f"阶段 {stage.id} 的 tasks 不能为空")
        if not stage.deliverables or any(not item.strip() for item in stage.deliverables):
            raise RequirementValidationError(f"阶段 {stage.id} 的 deliverables 不能为空")
        if not (1 <= len(stage.acceptance_criteria) <= 5):
            raise RequirementValidationError(f"阶段 {stage.id} 必须有 1~5 条验收标准")
        for criterion in stage.acceptance_criteria:
            if not criterion.id.strip() or not criterion.statement.strip() or not criterion.verification.strip():
                raise RequirementValidationError(f"阶段 {stage.id} 存在字段为空的验收标准")
            if not criterion.requirement_ids:
                raise RequirementValidationError(f"验收标准 {criterion.id} 未关联任何需求编号")
            unknown = [rid for rid in criterion.requirement_ids if rid not in requirement_ids]
            if unknown:
                raise RequirementValidationError(f"验收标准 {criterion.id} 引用了不存在的需求编号: {unknown}")
            all_criteria_ids.append(criterion.id.strip())
            covered.update(rid.strip() for rid in criterion.requirement_ids)
    dup_criteria = _duplicates(all_criteria_ids)
    if dup_criteria:
        raise RequirementValidationError(f"验收标准编号重复: {dup_criteria}")
    missing = sorted(requirement_ids - covered)
    if missing:
        raise RequirementValidationError(f"以下需求未被任何验收标准覆盖: {missing}")


def reconcile_verdict(verdict: StageTestVerdict, stage: StageSpec) -> StageTestVerdict:
    if verdict.stage_id != stage.id:
        raise VerdictProtocolError(f"结论的 stage_id={verdict.stage_id!r} 与当前阶段 {stage.id!r} 不一致")
    expected_ids = [criterion.id for criterion in stage.acceptance_criteria]
    expected = set(expected_ids)
    result_ids = [result.criterion_id for result in verdict.criterion_results]
    dup = _duplicates(result_ids)
    if dup:
        raise VerdictProtocolError(f"验收结论重复返回了标准: {dup}")
    extra = [cid for cid in result_ids if cid not in expected]
    if extra:
        raise VerdictProtocolError(f"验收结论包含未知标准: {extra}")
    missing = [cid for cid in expected_ids if cid not in set(result_ids)]
    if missing:
        raise VerdictProtocolError(f"验收结论缺少标准: {missing}")
    for result in verdict.criterion_results:
        if not result.evidence.strip():
            raise VerdictProtocolError(f"验收标准 {result.criterion_id} 缺少证据")
    computed = all(result.passed for result in verdict.criterion_results)
    if computed:
        return verdict.model_copy(update={"passed": True, "revision_recommendation": "none", "revision_note": ""})
    recommendation = verdict.revision_recommendation
    if recommendation == "none":
        recommendation = "fix_artifact"
    return verdict.model_copy(update={"passed": False, "revision_recommendation": recommendation})


class StageMachine:
    def __init__(self, plan: ExecutionPlan, *, max_attempts: int = 6) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts 必须 >= 1")
        if not plan.stages:
            raise ValueError("计划至少需要一个阶段")
        self._plan = plan.model_copy(deep=True)
        self.records: list[StageRunRecord] = [StageRunRecord(stage_id=stage.id) for stage in self._plan.stages]
        self.current_index: int | None = 0
        self.run_status: RunStatus = RunStatus.READY
        self.plan_revision = plan.revision
        self.transition_count = 0
        self.rollback_count = 0
        self.max_attempts = max_attempts

    @property
    def plan(self) -> ExecutionPlan:
        return self._plan

    @property
    def is_completed(self) -> bool:
        return self.run_status == RunStatus.COMPLETED

    @property
    def is_running(self) -> bool:
        return self.run_status == RunStatus.RUNNING

    @property
    def current_stage(self) -> StageSpec | None:
        if self.run_status != RunStatus.RUNNING or self.current_index is None:
            return None
        return self._plan.stages[self.current_index]

    @property
    def current_record(self) -> StageRunRecord | None:
        if self.current_index is None:
            return None
        return self.records[self.current_index]

    def start(self) -> None:
        if self.run_status != RunStatus.READY:
            raise StateTransitionError(f"状态机不能从 {self.run_status.value} 启动")
        self.run_status = RunStatus.RUNNING
        self.current_index = 0
        self.records[0].status = StageStatus.IN_PROGRESS

    def fail(self) -> None:
        if self.run_status != RunStatus.COMPLETED:
            self.run_status = RunStatus.FAILED

    def submit_verdict(self, verdict: StageTestVerdict) -> TransitionOutcome:
        stage = self.current_stage
        record = self.current_record
        if stage is None or record is None:
            raise StateTransitionError("状态机不在运行中，无法提交验收结论")
        normalized = reconcile_verdict(verdict, stage)
        record.attempts += 1
        record.last_verdict = normalized
        record.verdict_history.append(normalized)
        if not normalized.passed:
            return TransitionOutcome(
                advanced=False,
                stage_id=stage.id,
                reason="acceptance_failed",
                attempt=record.attempts,
                attempt_limit_reached=record.attempts >= self.max_attempts,
            )
        record.status = StageStatus.PASSED
        self.transition_count += 1
        assert self.current_index is not None
        if self.current_index + 1 < len(self._plan.stages):
            self.current_index += 1
            next_record = self.records[self.current_index]
            next_record.status = StageStatus.IN_PROGRESS
            return TransitionOutcome(
                advanced=True,
                stage_id=stage.id,
                reason="all_criteria_passed",
                attempt=record.attempts,
                next_stage_id=next_record.stage_id,
            )
        self.current_index = None
        self.run_status = RunStatus.COMPLETED
        return TransitionOutcome(
            advanced=True,
            stage_id=stage.id,
            reason="all_stages_passed",
            attempt=record.attempts,
            all_complete=True,
        )

    def validate_rollback_target(self, target_stage_id: str) -> int:
        if not self.is_running or self.current_index is None:
            raise StateTransitionError("状态机不在运行中，无法回退")
        target_index = next(
            (idx for idx, stage in enumerate(self._plan.stages) if stage.id == target_stage_id),
            None,
        )
        if target_index is None:
            raise StateTransitionError(f"计划中不存在阶段 {target_stage_id!r}")
        if target_index > self.current_index:
            raise StateTransitionError(
                f"只能回退到当前阶段或更早阶段（当前 {self._plan.stages[self.current_index].id}，目标 {target_stage_id}）"
            )
        for idx in range(target_index):
            if self.records[idx].stage_id != self._plan.stages[idx].id or self.records[idx].status != StageStatus.PASSED:
                raise StateTransitionError(f"阶段 {self._plan.stages[idx].id} 尚未通过，不能在它之后重建计划")
        return target_index

    def apply_plan_revision(self, new_plan: ExecutionPlan, target_stage_id: str) -> None:
        if not self.is_running or self.current_index is None:
            raise StateTransitionError("状态机不在运行中，无法应用计划修订")
        if new_plan.revision <= self.plan_revision:
            raise StateTransitionError("新计划的 revision 必须大于当前 revision")
        target_index = next((idx for idx, stage in enumerate(new_plan.stages) if stage.id == target_stage_id), None)
        if target_index is None:
            raise StateTransitionError(f"新计划中不存在回退目标阶段 {target_stage_id!r}")
        old_records = {record.stage_id: record for record in self.records}
        new_records: list[StageRunRecord] = []
        for idx, stage in enumerate(new_plan.stages):
            if idx < target_index:
                previous = old_records.get(stage.id)
                if previous is None or previous.status != StageStatus.PASSED:
                    raise StateTransitionError(
                        f"新计划在回退目标 {target_stage_id} 之前包含未通过或新增的阶段 {stage.id}，请把回退目标设得更早"
                    )
                new_records.append(previous.model_copy(deep=True))
            elif idx == target_index:
                new_records.append(StageRunRecord(stage_id=stage.id, status=StageStatus.IN_PROGRESS))
            else:
                new_records.append(StageRunRecord(stage_id=stage.id, status=StageStatus.PENDING))
        self._plan = new_plan.model_copy(deep=True)
        self.records = new_records
        self.current_index = target_index
        self.plan_revision = new_plan.revision
        self.rollback_count += 1

    def snapshot(self) -> StateMachineSnapshot:
        current_stage = self.current_stage
        return StateMachineSnapshot(
            run_status=self.run_status,
            plan_revision=self.plan_revision,
            current_stage_id=current_stage.id if current_stage else None,
            stages=[record.model_copy(deep=True) for record in self.records],
            transition_count=self.transition_count,
            rollback_count=self.rollback_count,
            max_attempts=self.max_attempts,
        )

    def restore_snapshot(self, snapshot: StateMachineSnapshot) -> None:
        stage_ids = [stage.id for stage in self._plan.stages]
        snapshot_ids = [record.stage_id for record in snapshot.stages]
        if snapshot_ids != stage_ids:
            raise StateTransitionError(
                f"状态快照阶段列表 {snapshot_ids} 与当前计划阶段 {stage_ids} 不一致"
            )
        self.records = [record.model_copy(deep=True) for record in snapshot.stages]
        self.run_status = snapshot.run_status
        self.plan_revision = snapshot.plan_revision
        self.transition_count = snapshot.transition_count
        self.rollback_count = snapshot.rollback_count
        self.max_attempts = snapshot.max_attempts
        if snapshot.current_stage_id is None:
            self.current_index = None
        else:
            if snapshot.current_stage_id not in stage_ids:
                raise StateTransitionError(f"状态快照当前阶段不存在：{snapshot.current_stage_id}")
            self.current_index = stage_ids.index(snapshot.current_stage_id)
