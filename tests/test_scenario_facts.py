from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FACTS_PATH = ROOT / "scripts" / "canteen_scenario.json"
REQUIREMENT_PATH = ROOT / "scripts" / "canteen_requirement.txt"


def test_scenario_facts_cover_runtime_contract_and_baseline():
    facts = json.loads(FACTS_PATH.read_text(encoding="utf-8"))
    contract = facts["runtime_contract"]
    for key in ("cwd", "start", "reset", "test", "database", "runtime", "admin"):
        assert str(contract[key]).strip(), f"运行契约缺少 {key}"

    joined = "\n".join(facts["facts"])
    # 基线数值、分页事实与质量下限都必须固化，否则规划器会再次写出矛盾的验收标准。
    for token in ("8 个上架", "20 条评价", "page=2", "40 条", "24 小时"):
        assert token in joined, f"场景事实缺少 {token!r}"


def test_requirement_text_states_contract_and_quality_floor():
    text = REQUIREMENT_PATH.read_text(encoding="utf-8")
    for token in ("固定验收基线与运行契约", "40 条", "python run.py", "scripts/reset_demo.py"):
        assert token in text, f"需求文本缺少 {token!r}"
