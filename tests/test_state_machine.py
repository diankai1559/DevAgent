from __future__ import annotations

import pytest

from devagent.models import RunStatus, StageStatus
from devagent.state_machine import (
    RequirementValidationError,
    StageMachine,
    StateTransitionError,
    VerdictProtocolError,
    reconcile_verdict,
    validate_plan,
)
from tests.helpers import make_anchor, make_plan, make_revised_plan, make_verdict


def test_validate_plan_rejects_uncovered_requirement():
    anchor = make_anchor()
    plan = make_plan()
    plan.stages[1].acceptance_criteria[0].requirement_ids = ["R1"]
    plan.stages[1].acceptance_criteria[1].requirement_ids = ["R1", "R2"]
    with pytest.raises(RequirementValidationError, match="R3"):
        validate_plan(anchor, plan)


def test_validate_plan_rejects_unknown_requirement_reference():
    anchor = make_anchor()
    plan = make_plan()
    plan.stages[0].acceptance_criteria[0].requirement_ids = ["R1", "R99"]
    with pytest.raises(RequirementValidationError, match="R99"):
        validate_plan(anchor, plan)


def test_machine_only_advances_when_all_criteria_pass_even_if_agent_claims_success():
    plan = make_plan()
    machine = StageMachine(plan, max_attempts=4)
    machine.start()
    s1, s2 = plan.stages

    lying_verdict = make_verdict(
        s1,
        [("S1-AC1", True, "python tool.py -> hello, exit 0"), ("S1-AC2", False, "python tool.py --name Ada -> 报错")],
        passed=True,
        summary="我声称全部通过",
    )
    outcome = machine.submit_verdict(lying_verdict)
    assert outcome.advanced is False
    assert outcome.attempt == 1
    assert machine.current_stage.id == "S1"
    assert machine.records[0].status == StageStatus.IN_PROGRESS
    assert machine.records[0].last_verdict.passed is False

    all_true_but_self_reported_false = make_verdict(
        s1,
        [("S1-AC1", True, "stdout=hello, exit=0"), ("S1-AC2", True, "stdout=hello Ada, exit=0")],
        passed=False,
        summary="我声称失败",
    )
    outcome = machine.submit_verdict(all_true_but_self_reported_false)
    assert outcome.advanced is True
    assert outcome.next_stage_id == "S2"
    assert machine.current_stage.id == "S2"
    assert machine.records[0].status == StageStatus.PASSED
    assert machine.records[0].last_verdict.passed is True
    assert machine.records[1].status == StageStatus.IN_PROGRESS

    final = make_verdict(
        s2,
        [("S2-AC1", True, "README 包含两种用法"), ("S2-AC2", True, "回归输出一致")],
    )
    outcome = machine.submit_verdict(final)
    assert outcome.advanced is True
    assert outcome.all_complete is True
    assert machine.is_completed is True
    assert machine.run_status == RunStatus.COMPLETED
    assert machine.current_stage is None
    assert machine.transition_count == 2


def test_missing_or_extra_criteria_are_protocol_errors_and_do_not_advance():
    plan = make_plan()
    machine = StageMachine(plan)
    machine.start()
    s1 = plan.stages[0]
    missing = make_verdict(s1, [("S1-AC1", True, "ok")], passed=True)
    with pytest.raises(VerdictProtocolError, match="缺少标准"):
        reconcile_verdict(missing, s1)
    with pytest.raises(VerdictProtocolError):
        machine.submit_verdict(missing)
    assert machine.current_stage.id == "S1"
    assert machine.records[0].attempts == 0
    assert machine.transition_count == 0

    extra = make_verdict(
        s1,
        [("S1-AC1", True, "ok"), ("S1-AC2", True, "ok"), ("S9-AC9", True, "ok")],
        passed=True,
    )
    with pytest.raises(VerdictProtocolError, match="未知标准"):
        machine.submit_verdict(extra)
    assert machine.transition_count == 0

    empty_evidence = make_verdict(s1, [("S1-AC1", True, "  "), ("S1-AC2", True, "ok")])
    with pytest.raises(VerdictProtocolError, match="缺少证据"):
        machine.submit_verdict(empty_evidence)


def test_attempt_limit_flag_after_repeated_failures():
    plan = make_plan()
    machine = StageMachine(plan, max_attempts=2)
    machine.start()
    s1 = plan.stages[0]
    failing = [("S1-AC1", False, "exit 1"), ("S1-AC2", False, "exit 1")]
    first = machine.submit_verdict(make_verdict(s1, failing, recommendation="fix_artifact"))
    assert (first.advanced, first.attempt, first.attempt_limit_reached) == (False, 1, False)
    second = machine.submit_verdict(make_verdict(s1, failing, recommendation="fix_artifact"))
    assert (second.advanced, second.attempt, second.attempt_limit_reached) == (False, 2, True)
    assert machine.current_stage.id == "S1"


def test_plan_revision_rolls_back_machine_and_preserves_passed_prefix():
    plan = make_plan()
    machine = StageMachine(plan)
    machine.start()
    s1 = plan.stages[0]
    assert machine.submit_verdict(
        make_verdict(s1, [("S1-AC1", True, "ok"), ("S1-AC2", True, "ok")])
    ).advanced
    assert machine.current_stage.id == "S2"

    revised = make_revised_plan(revision=1)
    assert machine.validate_rollback_target("S2") == 1
    with pytest.raises(StateTransitionError, match="不存在阶段"):
        machine.validate_rollback_target("S3")

    machine.apply_plan_revision(revised, "S2")
    assert machine.plan_revision == 1
    assert machine.current_stage.id == "S2"
    assert machine.rollback_count == 1
    assert [record.status for record in machine.records] == [
        StageStatus.PASSED,
        StageStatus.IN_PROGRESS,
        StageStatus.PENDING,
    ]
    assert machine.records[1].attempts == 0
    assert machine.records[0].verdict_history


def test_plan_revision_before_current_requires_passed_prefix_in_new_plan():
    plan = make_plan()
    machine = StageMachine(plan)
    machine.start()
    s1 = plan.stages[0]
    machine.submit_verdict(make_verdict(s1, [("S1-AC1", True, "ok"), ("S1-AC2", True, "ok")]))

    revised = make_revised_plan(revision=1)
    revised.stages[0].id = "S0"
    with pytest.raises(StateTransitionError, match="未通过或新增"):
        machine.apply_plan_revision(revised, "S2")
    assert machine.plan_revision == 0
    assert machine.current_stage.id == "S2"
    assert machine.rollback_count == 0
