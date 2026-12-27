from __future__ import annotations

from baseline.scenarios import build_scenarios
from devagent.state_machine import validate_plan


def test_all_baseline_scenarios_have_valid_plans_and_seed_contracts():
    scenarios = build_scenarios()
    assert set(scenarios) == {"A", "B", "C", "D"}
    for scenario in scenarios.values():
        validate_plan(scenario.draft.anchor, scenario.draft.plan)
    lines = scenarios["A"].seed_files["legacy_pricing.py"].splitlines()
    assert 1500 <= len(lines) <= 2000
    archive = scenarios["C"].seed_files["data/archive_dump.log"]
    assert archive.rstrip().endswith("STATUS: ARCHIVE_ONLY")
    assert len(archive) < 8000
    assert len(scenarios["D"].draft.plan.stages) == 4


def test_baseline_b_chain_is_sequential_and_has_sixteen_nodes():
    scenario = build_scenarios()["B"]
    files = scenario.seed_files
    assert len(files) == 16
    current = "data/start.txt"
    visited: list[str] = []
    while current != "END":
        assert current in files
        assert current not in visited
        visited.append(current)
        fields = dict(
            line.split("=", 1)
            for line in files[current].splitlines()
            if "=" in line
        )
        assert fields["key"] and fields["value"]
        current = fields["next"]
    assert len(visited) == 16
    assert len(scenario.tool_expectations) == 17
