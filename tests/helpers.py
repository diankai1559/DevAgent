from __future__ import annotations

from pathlib import Path
from typing import Any

from devagent.context import RunContext
from devagent.logging_utils import EventLogger
from devagent.models import (
    AcceptanceCriterion,
    CriterionResult,
    ExecutionPlan,
    RequirementAnchor,
    RequirementDraft,
    RequirementItem,
    StageRunRecord,
    StageSpec,
    StageStatus,
    StageTestVerdict,
    ToolRecord,
)
from devagent.workspace import Workspace


def make_anchor() -> RequirementAnchor:
    return RequirementAnchor(
        title="示例 CLI 工具",
        objective="实现一个只依赖标准库的示例命令行工具并通过验收",
        requirements=[
            RequirementItem(id="R1", text="工具能输出 hello"),
            RequirementItem(id="R2", text="工具支持 --name 指定名字"),
            RequirementItem(id="R3", text="附带 README 使用说明"),
        ],
        constraints=["仅使用 Python 标准库", "不得联网"],
        non_goals=["不提供图形界面"],
    )


def make_plan(*, revision: int = 0, revision_reason: str = "") -> ExecutionPlan:
    stage1 = StageSpec(
        id="S1",
        title="核心实现与参数",
        goal="实现基础命令与 --name 参数",
        tasks=["创建 tool.py", "解析 --name 参数"],
        deliverables=["tool.py"],
        acceptance_criteria=[
            AcceptanceCriterion(
                id="S1-AC1",
                statement="默认运行输出 hello",
                verification="运行 python tool.py，预期退出码 0 且 stdout 为 hello",
                requirement_ids=["R1"],
            ),
            AcceptanceCriterion(
                id="S1-AC2",
                statement="--name 能定制问候对象",
                verification="运行 python tool.py --name Ada，预期 stdout 为 hello Ada",
                requirement_ids=["R2"],
            ),
        ],
    )
    stage2 = StageSpec(
        id="S2",
        title="文档与回归",
        goal="补齐 README 并回归核心行为",
        tasks=["编写 README.md", "回归核心行为"],
        deliverables=["README.md"],
        acceptance_criteria=[
            AcceptanceCriterion(
                id="S2-AC1",
                statement="README 说明默认用法与 --name 用法",
                verification="读取 README.md，确认包含 python tool.py 与 --name 的示例",
                requirement_ids=["R3"],
            ),
            AcceptanceCriterion(
                id="S2-AC2",
                statement="核心行为未被破坏",
                verification="再次运行 python tool.py 与 python tool.py --name Ada，预期输出与 S1 一致",
                requirement_ids=["R1", "R2"],
            ),
        ],
    )
    return ExecutionPlan(
        structural_overview=["单文件 tool.py 处理参数并打印问候", "README.md 说明用法"],
        acceptance_overview=["S1 验收核心行为，S2 验收文档与回归", "最终状态：命令可用且文档齐备"],
        stages=[stage1, stage2],
        revision=revision,
        revision_reason=revision_reason,
    )


def make_revised_plan(*, revision: int = 1) -> ExecutionPlan:
    stage1 = make_plan().stages[0]
    stage2 = StageSpec(
        id="S2",
        title="文档与回归（修订）",
        goal="补齐 README、补充退出码说明并回归全部核心行为",
        tasks=["编写 README.md", "写明退出码", "回归核心行为"],
        deliverables=["README.md"],
        acceptance_criteria=[
            AcceptanceCriterion(
                id="S2-AC1",
                statement="README 说明默认用法、--name 用法与成功退出码 0",
                verification="读取 README.md，确认包含默认用法、--name 示例以及退出码 0 的说明",
                requirement_ids=["R3"],
            ),
            AcceptanceCriterion(
                id="S2-AC2",
                statement="核心行为回归通过",
                verification="再次运行默认与 --name 两种用法并核对输出与退出码",
                requirement_ids=["R1", "R2"],
            ),
        ],
    )
    stage3 = StageSpec(
        id="S3",
        title="最终检查",
        goal="确认产物清单完整",
        tasks=["检查 tool.py 与 README.md 均存在"],
        deliverables=["tool.py", "README.md"],
        acceptance_criteria=[
            AcceptanceCriterion(
                id="S3-AC1",
                statement="最终产物完整",
                verification="列出工作区文件，确认 tool.py 与 README.md 都存在",
                requirement_ids=["R1", "R3"],
            )
        ],
    )
    return ExecutionPlan(
        structural_overview=["单文件 tool.py + README.md", "S3 做最终产物存在性检查"],
        acceptance_overview=["S1 核心行为，S2 文档与回归，S3 最终完整性", "最终状态：命令可用、文档齐备、产物完整"],
        stages=[stage1, stage2, stage3],
        revision=revision,
        revision_reason="测试暴露回归与产物完整性需要更明确的验收",
    )


def make_draft() -> RequirementDraft:
    return RequirementDraft(
        anchor=make_anchor(),
        plan=make_plan(),
        assumptions=["工作区根目录即项目根目录"],
        open_questions=[],
    )


def make_verdict(
    stage: StageSpec,
    results: list[tuple[str, bool, str]],
    *,
    passed: bool | None = None,
    recommendation: str | None = None,
    note: str = "",
    summary: str = "测试结论",
) -> StageTestVerdict:
    computed = all(ok for _, ok, _ in results)
    payload: dict[str, Any] = {
        "stage_id": stage.id,
        "passed": computed if passed is None else passed,
        "criterion_results": [
            CriterionResult(criterion_id=cid, passed=ok, evidence=evidence) for cid, ok, evidence in results
        ],
        "summary": summary,
    }
    if recommendation is not None:
        payload["revision_recommendation"] = recommendation
    if note:
        payload["revision_note"] = note
    return StageTestVerdict(**payload)


def make_context(
    tmp_path: Path,
    *,
    anchor: RequirementAnchor | None = None,
    plan: ExecutionPlan | None = None,
    max_attempts: int = 6,
    max_plan_revisions: int = 3,
    planner: Any = None,
    tester: Any = None,
    echo: Any = None,
) -> RunContext:
    run_dir = tmp_path / "run"
    workspace = Workspace(run_dir / "workspace")
    logger = EventLogger(run_dir / "events.jsonl")
    return RunContext(
        run_id="test-run",
        run_dir=run_dir,
        anchor=anchor or make_anchor(),
        plan=plan or make_plan(),
        workspace=workspace,
        logger=logger,
        max_attempts=max_attempts,
        max_plan_revisions=max_plan_revisions,
        echo=echo,
        planner=planner,
        tester=tester,
        model_name="fake-model",
    )


def add_tool_record(
    ctx: RunContext,
    *,
    tool_call_id: str,
    tool_name: str,
    effect: str,
    raw_content: str,
    factual_summary: str,
    foldable: bool = True,
) -> ToolRecord:
    record = ToolRecord(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        effect=effect,
        raw_content=raw_content,
        factual_summary=factual_summary,
        raw_ref="events.jsonl#manual",
        foldable=foldable,
        stage_id="S1",
    )
    ctx.tool_records[tool_call_id] = record
    ctx.tool_order.append(tool_call_id)
    return record
