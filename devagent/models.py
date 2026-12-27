from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RequirementItem(StrictModel):
    id: str = Field(description="需求编号，格式为 R1、R2、……，全部唯一")
    text: str = Field(description="一条可验证的需求：系统必须做到什么，不写实现步骤")


class RequirementAnchor(StrictModel):
    title: str = Field(description="任务标题")
    objective: str = Field(description="一句话目标")
    requirements: list[RequirementItem] = Field(description="完整、可验证的详细需求列表")
    constraints: list[str] = Field(default_factory=list, description="硬约束：语言、依赖、平台、禁止事项等")
    non_goals: list[str] = Field(default_factory=list, description="明确不做的范围外事项")


class AcceptanceCriterion(StrictModel):
    id: str = Field(description="验收标准编号，格式为 S1-AC1、S1-AC2、……，全局唯一")
    statement: str = Field(description="可观察的验收结果")
    verification: str = Field(description="独立测试者可执行的具体验证步骤/命令、输入、预期输出与退出码")
    requirement_ids: list[str] = Field(description="该标准覆盖的需求锚点编号列表，只能引用已有 R 编号")


class StageSpec(StrictModel):
    id: str = Field(description="阶段编号，格式为 S1、S2、……，全局唯一")
    title: str = Field(description="阶段短标题")
    goal: str = Field(description="当前阶段要达成的单一清晰目标")
    tasks: list[str] = Field(description="当前阶段需要完成的具体工作项")
    deliverables: list[str] = Field(description="当前阶段结束时必须存在的交付物路径或可观察结果")
    acceptance_criteria: list[AcceptanceCriterion] = Field(description="当前阶段 1~5 条可测、可执行的验收标准")


class ExecutionPlan(StrictModel):
    structural_overview: list[str] = Field(description="结构总览：目标文件、模块、接口与数据流，用于全局一致性")
    acceptance_overview: list[str] = Field(description="验收标准总览：最终验收图景、阶段验收逻辑与跨阶段依赖")
    stages: list[StageSpec] = Field(description="按执行顺序排列的 1~5 个阶段")
    revision: int = Field(default=0, ge=0, description="计划修订号，由程序维护，生成时填 0")
    revision_reason: str = Field(default="", description="计划修订原因，仅程序修订时填写")


class RequirementDraft(StrictModel):
    model_config = ConfigDict(extra="ignore")

    anchor: RequirementAnchor = Field(description="不可变需求锚点")
    plan: ExecutionPlan = Field(description="可修订的执行计划")
    assumptions: list[str] = Field(default_factory=list, description="生成草案时采用的合理默认假设")
    open_questions: list[str] = Field(default_factory=list, description="仍需向用户确认的问题，最多 3 个")


class AnchorDraft(StrictModel):
    model_config = ConfigDict(extra="ignore")

    anchor: RequirementAnchor = Field(description="不可变需求锚点")
    assumptions: list[str] = Field(default_factory=list, description="生成锚点时采用的合理默认假设")
    open_questions: list[str] = Field(default_factory=list, description="仍需向用户确认的问题，最多 3 个")


class CriterionResult(StrictModel):
    criterion_id: str = Field(description="对应的验收标准编号，必须原样使用输入中的编号")
    passed: bool = Field(description="该条验收标准是否完全满足")
    evidence: str = Field(description="可复核的证据：实际执行的命令及观察到的输出/退出码，或读取到的确切内容")


RevisionRecommendation = Literal["none", "fix_artifact", "revise_plan", "blocked"]


class StageTestVerdict(StrictModel):
    stage_id: str = Field(description="被验收的阶段编号")
    passed: bool = Field(description="仅当所有 criterion_results 都 passed 时为 true")
    criterion_results: list[CriterionResult] = Field(description="每条输入验收标准恰好一条结果")
    summary: str = Field(description="一到两句话结论")
    revision_recommendation: RevisionRecommendation = Field(
        default="fix_artifact",
        description="none=全部通过；fix_artifact=产物有缺陷；revise_plan=验收标准/计划本身矛盾或不可验证；blocked=环境阻塞",
    )
    revision_note: str = Field(default="", description="建议修订计划或阻塞时的具体说明")


class TestArtifact(StrictModel):
    path: str
    bytes: int
    sha256: str


class TestEnvironment(StrictModel):
    workspace_label: str = "sandbox"
    working_directory: str = "workspace root"
    os: str
    python_version: str
    execution: str
    default_command_timeout_seconds: int
    max_command_timeout_seconds: int
    network_policy: str


class TestPayload(StrictModel):
    stage_id: str
    stage_title: str
    acceptance_criteria: list[AcceptanceCriterion]
    artifacts: list[TestArtifact]
    environment: TestEnvironment
    baseline_facts: dict[str, Any] | None = Field(
        default=None,
        description="程序注入的固定场景事实（运行契约 + 验收基线），不含开发者对话或自述",
    )


ToolEffect = Literal["read", "write", "control"]


class ToolRecord(StrictModel):
    tool_call_id: str
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    effect: ToolEffect
    raw_content: str
    factual_summary: str
    raw_ref: str
    stage_id: str | None = None


class StageStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    PASSED = "passed"


class RunStatus(str, Enum):
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class StageRunRecord(StrictModel):
    stage_id: str
    status: StageStatus = StageStatus.PENDING
    attempts: int = 0
    last_verdict: StageTestVerdict | None = None
    verdict_history: list[StageTestVerdict] = Field(default_factory=list)


class TransitionOutcome(StrictModel):
    advanced: bool
    stage_id: str
    reason: str
    attempt: int = 0
    next_stage_id: str | None = None
    all_complete: bool = False
    attempt_limit_reached: bool = False


class StateMachineSnapshot(StrictModel):
    run_status: RunStatus
    plan_revision: int
    current_stage_id: str | None
    stages: list[StageRunRecord]
    transition_count: int
    rollback_count: int
    max_attempts: int
