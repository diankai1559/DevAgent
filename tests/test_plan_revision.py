from __future__ import annotations

import pytest

from devagent.context import PlanRevisionError
from devagent.models import RequirementDraft
from tests.helpers import make_context, make_draft, make_plan, make_revised_plan, make_verdict


class StaticPlanner:
    def __init__(self, plan=None, error: Exception | None = None) -> None:
        self.plan = plan
        self.error = error
        self.calls = 0

    def revise_plan(self, anchor, current_plan, *, reason, target_stage_id, recent_failures=None):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.plan if self.plan is not None else make_revised_plan(revision=0)


def _pass_stage(ctx, stage_id: str) -> None:
    stage = next(item for item in ctx.plan.stages if item.id == stage_id)
    results = [(criterion.id, True, f"{criterion.id} 实测通过") for criterion in stage.acceptance_criteria]
    outcome = ctx.machine.submit_verdict(make_verdict(stage, results))
    assert outcome.advanced


def test_plan_revision_from_current_stage_to_earlier_stage_rolls_back(tmp_path):
    planner = StaticPlanner()
    ctx = make_context(tmp_path, planner=planner)
    try:
        ctx.begin()
        _pass_stage(ctx, "S1")
        assert ctx.machine.current_stage.id == "S2"
        result = ctx.apply_plan_revision("输出口径需要从 S1 起统一", "S1")
        assert result["plan_revision"] == 1
        assert result["current_stage_id"] == "S1"
        assert ctx.machine.current_stage.id == "S1"
        assert ctx.machine.rollback_count == 1
        assert [record.status.value for record in ctx.machine.records] == ["in_progress", "pending", "pending"]
        assert ctx.plan.revision == 1
        assert ctx.plan.revision_reason == "输出口径需要从 S1 起统一"
        assert ctx.machine.plan_revision == 1
        assert ctx.anchor_hash == ctx.report_snapshot()["anchor_sha256"]
    finally:
        ctx.logger.close()


def test_plan_revision_cannot_target_future_stage_and_does_not_mutate_state(tmp_path):
    planner = StaticPlanner()
    ctx = make_context(tmp_path, planner=planner)
    try:
        ctx.begin()
        with pytest.raises(PlanRevisionError, match="只能回退"):
            ctx.apply_plan_revision("想提前改后续阶段", "S2")
        assert planner.calls == 0
        assert ctx.plan.revision == 0
        assert ctx.machine.current_stage.id == "S1"
        assert ctx.machine.rollback_count == 0
        assert ctx.plan_revision_log == []
    finally:
        ctx.logger.close()


def test_plan_revision_limit_and_planner_failure_leave_state_machine_untouched(tmp_path):
    ctx_limit = make_context(tmp_path / "limit", planner=StaticPlanner(), max_plan_revisions=0)
    try:
        ctx_limit.begin()
        with pytest.raises(PlanRevisionError, match="上限"):
            ctx_limit.apply_plan_revision("超过上限", "S1")
        assert ctx_limit.machine.current_stage.id == "S1"
        assert ctx_limit.plan.revision == 0
    finally:
        ctx_limit.logger.close()

    planner = StaticPlanner(error=RuntimeError("模型超时"))
    ctx = make_context(tmp_path / "fail", planner=planner)
    try:
        ctx.begin()
        _pass_stage(ctx, "S1")
        with pytest.raises(PlanRevisionError, match="规划器修订失败"):
            ctx.apply_plan_revision("测试暴露计划缺陷", "S2")
        assert planner.calls == 1
        assert ctx.plan.revision == 0
        assert ctx.machine.plan_revision == 0
        assert ctx.machine.current_stage.id == "S2"
        assert [record.status.value for record in ctx.machine.records] == ["passed", "in_progress"]
        log_text = (ctx.run_dir / "events.jsonl").read_text(encoding="utf-8")
        assert '"event": "plan_revision_failed"' in log_text
        assert "模型超时" in log_text
    finally:
        ctx.logger.close()


def test_plan_revision_rejects_invalid_new_plan(tmp_path):
    invalid = make_plan()
    invalid.stages[1].acceptance_criteria[0].requirement_ids = ["R1"]
    invalid.stages[1].acceptance_criteria[1].requirement_ids = ["R1", "R2"]
    planner = StaticPlanner(plan=invalid)
    ctx = make_context(tmp_path, planner=planner)
    try:
        ctx.begin()
        _pass_stage(ctx, "S1")
        with pytest.raises(PlanRevisionError, match="程序校验"):
            ctx.apply_plan_revision("无效修订", "S2")
        assert ctx.plan.revision == 0
        assert ctx.machine.current_stage.id == "S2"
        assert ctx.machine.rollback_count == 0
    finally:
        ctx.logger.close()


def test_requirement_draft_ignores_stray_top_level_revision_fields():
    draft = make_draft()
    payload = draft.model_dump(mode='json')
    payload['revision'] = 2
    payload['revision_reason'] = 'misplaced'
    parsed = RequirementDraft.model_validate(payload)
    assert parsed.plan.revision == 0
    assert parsed.anchor.title == draft.anchor.title
