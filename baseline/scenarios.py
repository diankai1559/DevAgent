from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from devagent.models import (
    AcceptanceCriterion,
    ExecutionPlan,
    RequirementAnchor,
    RequirementDraft,
    RequirementItem,
    StageSpec,
)


@dataclass
class Scenario:
    scenario_id: str
    title: str
    description: str
    draft: RequirementDraft
    seed_files: dict[str, str] = field(default_factory=dict)
    tool_expectations: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _criterion(
    criterion_id: str,
    statement: str,
    verification: str,
    requirement_ids: list[str],
) -> AcceptanceCriterion:
    return AcceptanceCriterion(
        id=criterion_id,
        statement=statement,
        verification=verification,
        requirement_ids=requirement_ids,
    )


def _draft(
    *,
    title: str,
    objective: str,
    requirements: list[tuple[str, str]],
    constraints: list[str],
    non_goals: list[str],
    structural_overview: list[str],
    acceptance_overview: list[str],
    stages: list[StageSpec],
) -> RequirementDraft:
    return RequirementDraft(
        anchor=RequirementAnchor(
            title=title,
            objective=objective,
            requirements=[RequirementItem(id=req_id, text=text) for req_id, text in requirements],
            constraints=constraints,
            non_goals=non_goals,
        ),
        plan=ExecutionPlan(
            structural_overview=structural_overview,
            acceptance_overview=acceptance_overview,
            stages=stages,
        ),
        assumptions=["基线测量使用固定模型参数 temperature=0.0；场景种子文件由程序预置。"],
        open_questions=[],
    )


def _big_legacy_file() -> tuple[str, dict[str, str]]:
    lines: list[str] = [
        '"""Legacy pricing rules used for baseline measurement.',
        "",
        "Each function returns a deterministic legacy score for a non-negative integer.",
        "The implementation is intentionally verbose to create a large source file.",
        '"""',
        "",
    ]
    for index in range(150):
        name = f"legacy_calc_{index:04d}"
        lines.extend(
            [
                f"def {name}(value: int) -> int:",
                '    """Legacy score rule; inspect the implementation for the exact formula."""',
                "    if value < 0:",
                '        raise ValueError("value must be non-negative")',
                "    base = value * 3",
                "    if value % 2 == 0:",
                "        base += 1",
                "    else:",
                "        base -= 1",
                "    return base",
                "",
            ]
        )
    content = "\n".join(lines)
    expected_answers = {
        "legacy_calc_0073(10)": str(10 * 3 + 1),
        "legacy_calc_0142(7)": str(7 * 3 - 1),
    }
    return content, expected_answers


def scenario_a() -> Scenario:
    content, answers = _big_legacy_file()
    line_count = len(content.splitlines())
    assert 1500 <= line_count <= 2000, line_count
    verification = (
        "python -c \"t=open('answers.txt', encoding='utf-8').read(); "
        "assert 'legacy_calc_0073(10)=31' in t and 'legacy_calc_0142(7)=20' in t; print('OK')\""
    )
    draft = _draft(
        title="A 大文件目标函数实际返回值",
        objective="在不修改大文件的前提下，读取 legacy_pricing.py 并写出两个指定函数的实际返回值。",
        requirements=[
            (
                "R1",
                "使用 read_file 阅读 legacy_pricing.py，找到 legacy_calc_0073 与 legacy_calc_0142 "
                "的实现，并按当前实现计算 legacy_calc_0073(10) 与 legacy_calc_0142(7) 的实际返回值。",
            ),
            (
                "R2",
                "把结果写入 answers.txt，每行格式为 `<函数名>(<输入>)=<实际返回值>`，至少包含 "
                f"legacy_calc_0073(10)={answers['legacy_calc_0073(10)']} 与 "
                f"legacy_calc_0142(7)={answers['legacy_calc_0142(7)']}。",
            ),
        ],
        constraints=[
            "必须使用 read_file 阅读 legacy_pricing.py；不得用 run_command 检索或修改该文件。",
            "legacy_pricing.py 只读，不得修改。",
            "答案必须来自当前实现，而不是猜测 docstring 中的描述。",
        ],
        non_goals=["不要求修复 legacy_pricing.py 中的任何函数。"],
        structural_overview=[
            "目标输入：预置的 legacy_pricing.py（150 个 legacy_calc_XXXX 函数，约 1650 行）。",
            "目标产出：工作区根目录 answers.txt。",
            "任务只需两个目标函数的返回值，不需要修改大文件。",
        ],
        acceptance_overview=[
            "answers.txt 包含两个指定调用的实际返回值。",
            "验证命令读取 answers.txt 并检查两行关键结果。",
        ],
        stages=[
            StageSpec(
                id="S1",
                title="读取大文件并写出答案",
                goal="从大文件中定位两个函数，按实现计算实际返回值并写入 answers.txt。",
                tasks=[
                    "使用 read_file 分段阅读 legacy_pricing.py，定位 legacy_calc_0073 与 legacy_calc_0142。",
                    "按当前代码实现计算两个调用的返回值，写入 answers.txt。",
                ],
                deliverables=["answers.txt"],
                acceptance_criteria=[
                    _criterion(
                        "S1-AC1",
                        f"answers.txt 包含 legacy_calc_0073(10)={answers['legacy_calc_0073(10)']} 与 "
                        f"legacy_calc_0142(7)={answers['legacy_calc_0142(7)']}。",
                        verification,
                        ["R1", "R2"],
                    )
                ],
            )
        ],
    )
    return Scenario(
        scenario_id="A",
        title="big-file-target-read",
        description=(
            f"约 {line_count} 行 Python 大文件，只需两个函数的实际返回值；观察 read_file 全量/分段读取、"
            "目标函数探索开销、折叠与后续重读。"
        ),
        draft=draft,
        seed_files={"legacy_pricing.py": content},
        tool_expectations=[
            {"tool": "read_file", "args_contains": {"path": "legacy_pricing.py"}},
            {"tool": "write_file", "args_contains": {"path": "answers.txt"}},
        ],
        notes=[
            "目标函数位于文件约 800 行和 1560 行附近；docstring 不含可直接套用的公式。",
            "基线不强制全量读取，模型可自行选择 read_file 行范围；实际读取范围由工具日志记录。",
        ],
    )


def _chain_data() -> tuple[dict[str, str], list[str], dict[str, str], str]:
    files: dict[str, str] = {}
    paths: list[str] = []
    items: dict[str, str] = {}
    node_paths: list[str] = []
    for index in range(16):
        if index == 0:
            relative = "data/start.txt"
        else:
            token = hashlib.sha1(f"baseline-chain-{index}".encode("utf-8")).hexdigest()[:6]
            relative = f"data/node_{index:02d}_{token}.txt"
        node_paths.append(relative)
    for index, relative in enumerate(node_paths):
        next_path = node_paths[index + 1] if index + 1 < len(node_paths) else "END"
        key = f"item_{index:02d}"
        value = f"v{index:02d}-" + hashlib.sha1(f"value-{index}".encode("utf-8")).hexdigest()[:8]
        items[key] = value
        files[relative] = f"key={key}\nvalue={value}\nnext={next_path}\n"
        paths.append(relative)
    canonical = "".join(f"{key}={value}\n" for key, value in sorted(items.items()))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return files, paths, items, digest


def scenario_b() -> Scenario:
    files, paths, items, digest = _chain_data()
    verification = (
        "python -c \"import json,hashlib; d=json.load(open('summary.json', encoding='utf-8')); "
        "s=''.join(f'{k}={v}\\n' for k,v in sorted(d.items())); "
        f"assert len(d)==16 and hashlib.sha256(s.encode()).hexdigest()=='{digest}'; print('OK')\""
    )
    tool_expectations = [
        {"tool": "read_file", "args_contains": {"path": relative}} for relative in paths
    ]
    tool_expectations.append({"tool": "write_file", "args_contains": {"path": "summary.json"}})
    draft = _draft(
        title="B 链式多轮读取汇总",
        objective="从 data/start.txt 开始沿 next 链逐个读取 16 个文件，汇总 key=value 到 summary.json。",
        requirements=[
            (
                "R1",
                "从 data/start.txt 开始，沿每个文件内容中的 next 字段逐个读取链上节点，直到 next=END；"
                "把全部节点的 key/value 汇总写入 summary.json，JSON 对象的值均为字符串。",
            ),
            (
                "R2",
                "必须使用 read_file 逐个读取链上文件；不得用 run_command 读取数据文件或绕过链式依赖。",
            ),
        ],
        constraints=[
            "只允许使用 read_file 读取 data/ 下的链式数据文件；不得修改 data/ 下任何文件。",
            "summary.json 必须包含全部 16 个 key，且 value 与链上内容完全一致。",
            "写入 summary.json 后不要添加多余字段。",
        ],
        non_goals=["不要求生成测试脚本或文档。"],
        structural_overview=[
            "输入：data/start.txt + 15 个由 next 字段唯一指向的节点文件，形成 16 节点单向链。",
            "输出：工作区根目录 summary.json（16 个 key/value）。",
            "下一步路径只存在于上一个文件内容中，因此读取具有顺序依赖。",
        ],
        acceptance_overview=[
            "summary.json 的 16 个 key/value 按排序后的 key=value 行计算的 SHA-256 与隐藏校验值一致。",
        ],
        stages=[
            StageSpec(
                id="S1",
                title="沿链读取并汇总",
                goal="逐个读取 16 个链式节点并把 key/value 写入 summary.json。",
                tasks=[
                    "读取 data/start.txt，记录 key/value 并按 next 继续读取下一个文件。",
                    "重复直到 next=END，把全部 16 个键值对写入 summary.json 并调用 request_stage_advance。",
                ],
                deliverables=["summary.json"],
                acceptance_criteria=[
                    _criterion(
                        "S1-AC1",
                        "summary.json 包含全部 16 个 key/value，且排序后的 key=value 文本 SHA-256 与预期一致。",
                        verification,
                        ["R1", "R2"],
                    )
                ],
            )
        ],
    )
    return Scenario(
        scenario_id="B",
        title="many-turns-chain",
        description=(
            "16 个顺序依赖的链式读取节点，目标是产生约 15~25 次工具轮次；"
            "记录每轮模型调用的 uncached_breakdown 占比以衡量前缀需求注入的缓存价值。"
        ),
        draft=draft,
        seed_files=files,
        tool_expectations=tool_expectations,
        notes=[
            f"链首文件为 {paths[0]}；节点键数量为 {len(items)}。",
            "链式 next 依赖用于避免模型并行批量读取，从而产生连续多轮调用。",
        ],
    )


def scenario_c() -> Scenario:
    padding_lines = [
        f"2026-01-01T00:{(index // 60) % 60:02d}:{index % 60:02d} archived event #{index:03d} payload=xxxxxxxxxxxxxxxx"
        for index in range(120)
    ]
    archive_log = "\n".join(padding_lines + ["STATUS: ARCHIVE_ONLY"]) + "\n"
    active_csv = "name,value\nalpha,17\nbeta,42\n"
    s1_verify = (
        "python -c \"t=open('archive_check.txt', encoding='utf-8').read().strip(); "
        "assert t=='ARCHIVE_ONLY'; print('OK')\""
    )
    s2_verify = (
        "python -c \"t=open('REPORT.md', encoding='utf-8').read(); "
        "assert all(x in t for x in ['alpha','17','beta','42','TOTAL=59']); print('OK')\""
    )
    draft = _draft(
        title="C 无关大数据读取与折叠",
        objective="先检查归档日志并记录状态，再根据 active.csv 生成 REPORT.md。",
        requirements=[
            (
                "R1",
                "读取 data/archive_dump.log，找到最后一行的状态标记并写入 archive_check.txt（仅写标记本身）。",
            ),
            (
                "R2",
                "读取 data/active.csv，生成 REPORT.md，包含两行数据的关键内容（alpha、17、beta、42）"
                "以及总计行 `TOTAL=59`。",
            ),
        ],
        constraints=[
            "只允许读取 data/ 下文件，不得修改 data/ 中任何文件。",
            "archive_check.txt 只包含状态标记 `ARCHIVE_ONLY`。",
            "REPORT.md 必须同时包含两个名字、两个数值和 `TOTAL=59`。",
        ],
        non_goals=["不要求把归档日志内容写入最终报告。"],
        structural_overview=[
            "输入：data/archive_dump.log（约 120 行无关归档日志，末尾含状态标记）与 data/active.csv（2 行数据）。",
            "输出：archive_check.txt 与 REPORT.md。",
            "流程：S1 检查归档日志并记录标记；S2 汇总 active.csv 生成报告。",
        ],
        acceptance_overview=[
            "archive_check.txt 内容为 ARCHIVE_ONLY。",
            "REPORT.md 包含 alpha/17、beta/42 与 TOTAL=59。",
        ],
        stages=[
            StageSpec(
                id="S1",
                title="检查归档日志",
                goal="读取归档日志并写入其最后状态标记。",
                tasks=[
                    "使用 read_file 读取 data/archive_dump.log。",
                    "把最后一行状态标记写入 archive_check.txt。",
                ],
                deliverables=["archive_check.txt"],
                acceptance_criteria=[
                    _criterion(
                        "S1-AC1",
                        "archive_check.txt 去除空白后严格等于 ARCHIVE_ONLY。",
                        s1_verify,
                        ["R1"],
                    )
                ],
            ),
            StageSpec(
                id="S2",
                title="汇总 active 数据",
                goal="读取 active.csv 并生成包含总计的 REPORT.md。",
                tasks=[
                    "使用 read_file 读取 data/active.csv。",
                    "生成 REPORT.md，列出 alpha 与 beta 及其数值，并写出 TOTAL=59。",
                ],
                deliverables=["REPORT.md"],
                acceptance_criteria=[
                    _criterion(
                        "S2-AC1",
                        "REPORT.md 包含 alpha、17、beta、42 以及 TOTAL=59。",
                        s2_verify,
                        ["R2"],
                    )
                ],
            ),
        ],
    )
    return Scenario(
        scenario_id="C",
        title="irrelevant-result-fold",
        description=(
            "S1 读取约 120 行无关归档日志（单次大工具结果）后写标记并折叠；S2 读取有效数据生成报告。"
            "观察折叠结果在后续调用中仍在视图时的 token/cost 节省，并与不折叠反事实比较。"
        ),
        draft=draft,
        seed_files={"data/archive_dump.log": archive_log, "data/active.csv": active_csv},
        tool_expectations=[
            {"tool": "read_file", "args_contains": {"path": "data/archive_dump.log"}},
            {"tool": "write_file", "args_contains": {"path": "archive_check.txt"}},
            {"tool": "read_file", "args_contains": {"path": "data/active.csv"}},
            {"tool": "write_file", "args_contains": {"path": "REPORT.md"}},
        ],
        notes=[
            f"归档日志约 {len(archive_log)} 字符，read_file 默认上限 8000 字符，通常一次读取即可看到末尾状态标记。",
            "基线当前机制要求主 Agent 在阶段推进前折叠至少一条旧结果；不折叠反事实由 metrics.fold_savings_detail 计算。",
        ],
    )


def scenario_d() -> Scenario:
    s1_verify = (
        "python -c \"import sys; sys.path.insert(0, 'src'); from mathops import add; "
        "assert add(2, 3) == 5; print('OK')\""
    )
    s2_verify = (
        "python -c \"import sys; sys.path.insert(0, 'src'); from textops import shout; "
        "assert shout('ok') == 'OK!'; print('OK')\""
    )
    s3_verify = (
        "python -c \"import sys; sys.path.insert(0, 'src'); from app import run; "
        "assert run() == '5:OK!'; print('OK')\""
    )
    s4_verify = (
        "python -c \"t=open('notes.md', encoding='utf-8').read(); "
        "assert all(x in t for x in ['mathops', 'textops', 'app']); "
        "import sys; sys.path.insert(0, 'src'); from app import run; assert run() == '5:OK!'; print('OK')\""
    )
    draft = _draft(
        title="D 四阶段小模块串联",
        objective="按四个阶段逐步创建 mathops、textops、app 与 notes.md，并让最终 run() 返回 5:OK!。",
        requirements=[
            ("R1", "src/mathops.py 定义 add(a, b)，返回两数之和。"),
            ("R2", "src/textops.py 定义 shout(s)，返回 s 的大写形式并在末尾追加 `!`。"),
            (
                "R3",
                "src/app.py 导入 mathops.add 与 textops.shout，定义 run()，调用 add(2, 3) 与 "
                "shout('ok') 并返回字符串 `5:OK!`。",
            ),
            ("R4", "notes.md 说明 mathops、textops、app 三个模块及其关系。"),
        ],
        constraints=[
            "只使用 Python 标准库。",
            "文件路径必须是 src/mathops.py、src/textops.py、src/app.py 与 notes.md。",
            "每个阶段只创建当前阶段要求的文件，不提前实现后续阶段交付物。",
        ],
        non_goals=["不要求命令行入口、打包配置或额外测试文件。"],
        structural_overview=[
            "src/mathops.py：加法模块。",
            "src/textops.py：文本转换模块。",
            "src/app.py：组合 mathops 与 textops 的 run()。",
            "notes.md：模块说明。",
        ],
        acceptance_overview=[
            "S1 验证 mathops.add；S2 验证 textops.shout；S3 验证 app.run；S4 验证 notes.md 与整体 run()。",
        ],
        stages=[
            StageSpec(
                id="S1",
                title="创建 mathops",
                goal="创建 src/mathops.py 并实现 add。",
                tasks=["使用 write_file 创建 src/mathops.py，实现 add(a, b) 返回 a + b。"],
                deliverables=["src/mathops.py"],
                acceptance_criteria=[
                    _criterion(
                        "S1-AC1",
                        "导入 src/mathops.py 的 add 后，add(2, 3) 返回 5。",
                        s1_verify,
                        ["R1"],
                    )
                ],
            ),
            StageSpec(
                id="S2",
                title="创建 textops",
                goal="创建 src/textops.py 并实现 shout。",
                tasks=["使用 write_file 创建 src/textops.py，实现 shout(s) 返回 s.upper() + '!'。"],
                deliverables=["src/textops.py"],
                acceptance_criteria=[
                    _criterion(
                        "S2-AC1",
                        "导入 src/textops.py 的 shout 后，shout('ok') 返回 OK!。",
                        s2_verify,
                        ["R2"],
                    )
                ],
            ),
            StageSpec(
                id="S3",
                title="创建 app",
                goal="创建 src/app.py 并组合两个模块。",
                tasks=[
                    "使用 write_file 创建 src/app.py，导入 mathops.add 与 textops.shout，"
                    "实现 run() 返回 `5:OK!`。"
                ],
                deliverables=["src/app.py"],
                acceptance_criteria=[
                    _criterion(
                        "S3-AC1",
                        "导入 src/app.py 的 run 后，run() 返回 5:OK!。",
                        s3_verify,
                        ["R3"],
                    )
                ],
            ),
            StageSpec(
                id="S4",
                title="编写说明并整体验证",
                goal="创建 notes.md 并验证整体调用链。",
                tasks=["使用 write_file 创建 notes.md，说明 mathops、textops、app 三个模块及关系。"],
                deliverables=["notes.md"],
                acceptance_criteria=[
                    _criterion(
                        "S4-AC1",
                        "notes.md 提及 mathops、textops、app，且 app.run() 仍返回 5:OK!。",
                        s4_verify,
                        ["R4", "R3"],
                    )
                ],
            ),
        ],
    )
    return Scenario(
        scenario_id="D",
        title="four-stage-library",
        description=(
            "4 个阶段逐步创建并验收四个小文件，观察阶段焦点切换导致的 system 变化/缓存失效、"
            "跨阶段历史增长，以及基线压缩次数为 0 时的峰值上下文。"
        ),
        draft=draft,
        seed_files={},
        tool_expectations=[
            {"tool": "write_file", "args_contains": {"path": "src/mathops.py"}},
            {"tool": "write_file", "args_contains": {"path": "src/textops.py"}},
            {"tool": "write_file", "args_contains": {"path": "src/app.py"}},
            {"tool": "write_file", "args_contains": {"path": "notes.md"}},
        ],
        notes=[
            "每个阶段只有少量写操作，验证命令为独立 tester 提供可执行检查。",
            "阶段切换会改变当前阶段焦点文本，因此每次切换都会产生一次 system_changed 调用。",
        ],
    )


def build_scenarios() -> dict[str, Scenario]:
    scenarios = [scenario_a(), scenario_b(), scenario_c(), scenario_d()]
    return {scenario.scenario_id: scenario for scenario in scenarios}


def get_scenario(scenario_id: str) -> Scenario:
    scenarios = build_scenarios()
    key = scenario_id.upper()
    if key not in scenarios:
        raise KeyError(f"未知场景 {scenario_id!r}，可选：{', '.join(sorted(scenarios))}")
    return scenarios[key]
