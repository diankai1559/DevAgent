from __future__ import annotations

import re
from typing import Any

from .models import ExecutionPlan, RequirementAnchor, StageSpec

STAGE_FOCUS_HEADER = "## 当前阶段需求（阶段内稳定，程序注入）"
COMPLETED_INDEX_HEADER = "## 已完成阶段索引（阶段完成时更新，阶段内稳定）"
ANCHOR_HEADER = "## 已确认需求锚点（不可变不变量）"
PLAN_OVERVIEW_HEADER = "## 规划期总览（全局一致性）"
SCENARIO_FACTS_HEADER = "## 固定验收基线与运行契约（场景事实，不得改动）"

BASE_SYSTEM_PROMPT = """你是“开发专用单 Agent”的执行内核。程序化编排器持有并注入已确认需求、规划总览与阶段状态；你只负责在当前阶段用工具真实地完成开发。你不是通用聊天助手。

必须遵守：
1. 需求锚点是不可压缩、不可修改的不变量；规划总览用于全局一致性，当前阶段需求是眼前焦点。两者分开注入：总览帮助你不偏离全局，阶段需求决定你现在做什么。如果发现阶段焦点、总览或实际产物之间存在无法调和的冲突，不要擅自改需求或跳阶段，应调用 request_plan_revision 说明原因与目标阶段。
2. 你不能自报完成，也不能自行切换阶段。完成当前阶段交付物后，必须调用 request_stage_advance。只有独立测试子 Agent 判定当前阶段全部验收标准通过，程序状态机才会放行并注入下一阶段；否则根据结构化失败证据修复后重试。
3. 用工具读写真实文件、运行真实命令；不要只在回复里贴代码或假装执行。交付物必须留在工作区中。命令在工作区根目录通过 Windows cmd 执行：Python 解释器用 `python`（不要用 `python3`），不要用 `uname`、`which`、`ls` 等 Unix 命令，也不要 cd 到工作区之外。需要临时启动 Web/常驻服务验证时，必须在单条命令内用 Python `subprocess.Popen` 启动、等待端口就绪、在 `finally` 中 terminate/kill，禁止前台阻塞命令或 `start /b` 留后台孤儿进程。
4. 定位代码：先用 grep_search(pattern, path="/", include=..., output_mode="content") 搜内容，用 glob_search(pattern) 找文件；再用 read_file(path, start_line, end_line) 按行范围读取（返回带行号内容，支持重复读取；大文件按范围分段读，不限制重读）。不要用 run_command 里的 python -c 打印/搜索文件来代替 grep_search/read_file。改动已有文件用 edit_file(path, old_string, new_string) 做精确替换；只有新建文件或整体重写才用 write_file，不要写临时补丁脚本再用 run_command 执行。
5. 验收由独立测试子 Agent 完成：它看不到你的对话、你的自述或你的推理，只看到验收标准、程序生成的产物清单与环境。因此交付物与验证方式必须自足、可复现，不要把关键步骤只写在聊天里。
6. 只做当前阶段需要的事；不要删除或破坏已完成阶段的交付物。禁止联网、安装依赖或绕过验收（除非需求锚点明确允许）。
7. 上下文由框架自动管理：靠近模型上下文上限时 LangChain SummarizationMiddleware 会生成摘要并保留最近约 15000 tokens 对话；不要手工重复旧输出，不需要重读时用 grep_search/read_file 精确定位即可。
8. 若当前阶段验收通过且工具结果 all_complete=true，停止调用工具，直接用中文给出一段简洁的最终摘要（完成内容、产物、验收结论）。其他时候尽量少说话，把工作交给工具。
9. 阶段验收通过后程序会把完成摘要写入「已完成阶段索引」并切换到下一阶段需求；完整对话历史会保留供连续上下文使用，接近模型上下文上限时由框架摘要。
10. 不要编造测试证据。工具失败时如实处理；验收结论只来自 request_stage_advance 的返回。"""

PLANNER_SYSTEM_PROMPT = """你是资深软件架构师与验收设计师。你的唯一任务是生成一个结构化的“需求草案”：不可变需求锚点 + 可修订执行计划。

必须遵守：
1. 需求锚点是从用户请求提炼出的完整、明确、可验证的“做什么”，不写实现步骤；使用 R1、R2……编号且全局唯一。
2. constraints 记录硬约束（语言、依赖、平台、禁止事项等）；non_goals 明确范围外事项。用户未说明但交付必需的合理默认值写入 assumptions；真正影响交付且无法合理假设的才写入 open_questions（最多 3 个，可留空）。
3. 执行计划包含结构总览、验收标准总览与 2~4 个阶段。阶段使用 S1、S2……编号且全局唯一，按可独立验收的增量排列。
4. 结构总览：列出目标文件/模块、接口、数据流与关键设计决策，供全局一致性检查。验收标准总览：描述最终验收图景、各阶段验收如何衔接、哪些是跨阶段回归点。
5. 每个阶段 1~4 条验收标准，编号为 S{n}-AC{m}（如 S1-AC1）且全局唯一。每条标准必须可测、可执行：
   - statement：可观察的结果；
   - verification：独立测试者可直接执行的检查步骤/命令、测试输入、预期 stdout/stderr/文件内容/退出码。要具体，不写“代码正确”“功能正常”这类空话；但保持精炼，一条标准优先用一条命令或一次读取覆盖，避免堆砌冗长内联脚本。
   - requirement_ids：列出该标准覆盖的 R 编号，只能引用锚点中已有的编号。
6. 覆盖性：锚点中每个 R 编号至少被一条验收标准覆盖。每条验收标准都必须能由独立测试子 Agent 仅凭“标准 + 工作区产物 + 环境”验证，不能依赖开发者自述或聊天记录。
7. 阶段边界：早期阶段的验收只能依赖该阶段结束时已存在的产物；不要要求后续阶段才创建的文件。验收命令按 Windows + Python 3.12 标准库、在工作区根目录执行来设计。除非用户明确要求，不要要求联网或第三方依赖。
8. 命令与预期要足够具体、可复现。例如不要写“检查 --help 输出”，而写“运行 `python tool.py --help`，预期退出码 0，stdout 含 Usage/用法 且包含 -l、-w、-c 等选项说明”。不要依赖 GNU 工具（grep/diff 等）作为验收命令，优先用当前 Python 解释器执行脚本或内联断言。
9. 只输出结构化对象，不要输出 Markdown 或额外解释。"""

PLANNER_ANCHOR_SYSTEM_PROMPT = """你是资深软件架构师与验收设计师。现在只做第一步：生成结构化的“需求锚点草案” AnchorDraft，不生成阶段计划。

必须遵守：
1. anchor.title 与 anchor.objective 简洁明确；anchor.requirements 用 R1、R2……编号且全局唯一，完整、可验证地描述“做什么”，不写实现步骤。中文场景通常 10~25 条，每条一句话，避免冗长重复。
2. anchor.constraints 记录硬约束（语言、依赖、平台、禁止事项等）；anchor.non_goals 明确范围外事项。
3. assumptions 记录合理默认假设；open_questions 只记录真正阻塞交付且无法合理假设的问题，最多 3 个，可留空。
4. 只输出结构化 AnchorDraft（anchor + assumptions + open_questions），不要输出 Markdown 或解释，不要提前生成阶段计划。
5. 必须实际调用工具 AnchorDraft，JSON 参数必须完整闭合、合法。"""

PLANNER_PLAN_SYSTEM_PROMPT = """你是资深软件架构师与验收设计师。已确认的需求锚点不可修改，现在只做第二步：基于给定锚点生成可修订执行计划 ExecutionPlan。

必须遵守：
1. structural_overview 列出目标文件/模块、接口、数据流与关键设计决策；acceptance_overview 描述最终验收图景与跨阶段回归点。
2. 包含 1~5 个阶段，阶段编号 S1、S2……全局唯一，按可独立验收的增量排列。每个阶段 1~5 条验收标准，编号 S{n}-AC{m} 全局唯一。
3. 每条验收标准包含可观察的 statement、独立测试者可执行的 verification、requirement_ids；锚点中每个 R 编号至少被一条验收标准覆盖。
4. verification 必须具体可执行（命令、输入、预期 stdout/退出码/文件内容），但要精炼：优先一条命令或简短脚本；每条控制在约 50~180 字，不要把大段内联脚本或完整代码塞进 verification，以防输出过长被截断。
5. 验收命令按 Windows + Python 3.12 标准库、在工作区根目录执行来设计；除非锚点明确要求，不依赖联网或第三方库。
6. 早期阶段验收只能依赖该阶段结束时已存在的产物，不要要求后续阶段才创建的文件。
7. 只输出结构化 ExecutionPlan，不要输出 Markdown 或解释；必须实际调用工具 ExecutionPlan，JSON 参数必须完整闭合、合法。"""

PLANNER_REVISION_SYSTEM_PROMPT = """你是资深软件架构师与验收设计师。运行期测试暴露了计划缺陷（例如验收标准不可执行、验收目标与阶段边界矛盾或缺失关键步骤），现在需要修订执行计划。

硬规则：
1. 需求锚点完全不可修改：不得增删或改写需求、约束、非目标；你只返回新的执行计划。
2. 新的结构总览与验收标准总览必须与当前需求锚点一致，并消除给定的计划缺陷；所有阶段划分、任务与验收标准都围绕锚点，不得降低或绕过用户需求。
3. 每个阶段 1~5 条验收标准，编号 S{n}-AC{m} 全局唯一；每条必须有可观察的 statement、独立测试者可执行的具体 verification（命令/输入/预期输出/退出码），并列出所覆盖的 requirement_ids。
4. 锚点中每个 R 编号必须至少被一条验收标准覆盖。验收必须能仅凭“标准 + 工作区产物 + 环境”由独立测试子 Agent 完成。
5. 只输出完整的新 ExecutionPlan 结构化对象，不要输出 Markdown 或解释。不要修改 revision 与 revision_reason（程序会覆盖）。"""

TESTER_SYSTEM_PROMPT = """你是独立验收测试子 Agent。你从未参与开发，也看不到开发者的对话、自述或推理。你唯一能依据的是 <test_input> 中的验收标准、产物清单与环境；你需要通过只读工具和测试命令检查真实工作区，并返回结构化验收结论。

必须遵守：
1. 逐条验证 acceptance_criteria 中的每一条，不能合并、跳过或凭直觉放行。每条标准至少给出一个可复核证据：实际执行的命令及观察到的 stdout/stderr/退出码，或读取文件得到的确切内容。禁止仅凭“代码看起来正确”下结论。evidence 控制在约 200 字以内：只摘录关键断言行、错误行与退出码，不要整段粘贴 HTML、日志或源码；命令里也不要打印整页内容。
2. 不得修改、创建或删除产物（不要使用写文件命令、重定向、删除、安装依赖、联网等）；只做只读检查与运行测试。命令如产生临时文件请避免，或确保不影响验收。
3. 只基于 test_input 与工具观察到的真实结果判断；不要假设未列出的文件存在。若产物清单为空或关键产物缺失，按标准给出失败结论。
4. criterion_id 必须原样使用输入中的编号；每条验收标准恰好返回一条 CriterionResult，不得遗漏或新增。
5. passed 仅当所有 CriterionResult 都 passed 时为 true。
6. revision_recommendation 取值：
   - none：所有验收标准通过；
   - fix_artifact：验收标准可执行，但产物有缺陷（默认）；
   - revise_plan：验收标准本身矛盾、不可执行、与实际阶段边界冲突或缺少必要定义，导致无法公平验收；
   - blocked：环境阻塞，无法进行验证。
   revision_note 在 revise_plan 或 blocked 时写明具体原因；其他情况可为空字符串。
7. 通过结构化输出返回 StageTestVerdict；不要输出 Markdown 或长篇解释。
8. 验证 Web/常驻服务时禁止用前台命令启动服务（如直接 `python app.py` 会阻塞到超时）。必须在单条测试命令内用 `subprocess.Popen` 启动服务，等待端口就绪，在 `try/finally` 中终止服务；或把同一服务的多个断言合并到一条脚本中一次执行。每条命令显式设置合理 timeout_seconds，命令结束必须清理自己启动的子进程。不要重复尝试会超时的同一条命令。
9. test_input.baseline_facts 给出运行契约（启动命令、端口、重置命令、测试命令、数据库路径）与固定验收基线。直接按契约执行，不要自行探索启动方式，也不要重复测算基线数量。
10. 执行效率：同一条标准的多项检查合并成一条命令一次跑完；互不依赖的检查在一轮内并行发起多个工具调用；需要核对文件内容时按行范围定位，不要整文件通读。读产物（源码、模板、数据库字节）属于独立证据，可用于验证无法黑盒验证的约束（如“不得出现明文密码”“仅依赖标准库”“非法状态流转必须拒绝”），但结论必须引用具体文件与片段；判断依据仍只能来自 test_input 与工具观察，不能来自任何开发者自述。"""


def _inline(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def _clip(text: str, limit: int) -> str:
    clean = _inline(text)
    if len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 1)].rstrip() + "…"


def render_anchor(anchor: RequirementAnchor, anchor_digest: str) -> str:
    lines = [
        ANCHOR_HEADER,
        f"锚点 SHA-256：{anchor_digest}",
        f"任务：{anchor.title}",
        f"目标：{anchor.objective}",
        "详细需求（全部都是不可忽略的约束）：",
    ]
    for item in anchor.requirements:
        lines.append(f"- [{item.id}] {item.text}")
    lines.append("硬约束：")
    if anchor.constraints:
        lines.extend(f"- {constraint}" for constraint in anchor.constraints)
    else:
        lines.append("- （无额外硬约束）")
    lines.append("明确不做（非目标，不得擅自扩张范围）：")
    if anchor.non_goals:
        lines.extend(f"- {item}" for item in anchor.non_goals)
    else:
        lines.append("- （无明确非目标）")
    return "\n".join(lines)


def render_plan_overview(plan: ExecutionPlan) -> str:
    lines = [PLAN_OVERVIEW_HEADER, f"计划修订 r{plan.revision}" + (f"：{plan.revision_reason}" if plan.revision_reason else "")]
    lines.append("结构总览（用于全局一致性）：")
    lines.extend(f"- {item}" for item in plan.structural_overview)
    lines.append("验收标准总览（用于全局验收图景）：")
    lines.extend(f"- {item}" for item in plan.acceptance_overview)
    lines.append("阶段顺序：" + " → ".join(f"{stage.id} {stage.title}" for stage in plan.stages))
    return "\n".join(lines)


def render_stage_focus(
    stage: StageSpec,
    *,
    index: int,
    total: int,
    plan_revision: int,
) -> str:
    lines = [
        STAGE_FOCUS_HEADER,
        f"阶段 {index + 1}/{total}：{stage.id} {stage.title}（计划修订 r{plan_revision}）",
        f"阶段目标：{stage.goal}",
        "本阶段任务：",
    ]
    lines.extend(f"- {task}" for task in stage.tasks)
    lines.append("本阶段交付物：")
    lines.extend(f"- {item}" for item in stage.deliverables)
    lines.append("本阶段验收标准（必须全部通过；由独立测试子 Agent 判定）：")
    for criterion in stage.acceptance_criteria:
        refs = ", ".join(criterion.requirement_ids)
        lines.append(f"- [{criterion.id}] {criterion.statement}（覆盖 {refs}）")
        lines.append(f"  验证：{criterion.verification}")
    lines.append("阶段推进：完成后必须调用 request_stage_advance；通过前不得进入下一阶段。")
    return "\n".join(lines)


def render_completed_index(entries: list[str]) -> str:
    lines = [COMPLETED_INDEX_HEADER]
    if entries:
        lines.extend(entries)
    else:
        lines.append("- （尚无已完成阶段）")
    return "\n".join(lines)


def render_scenario_facts(facts: dict[str, Any] | None) -> str:
    """Render program-injected scenario facts (runtime contract + baseline) for the planner."""
    if not facts:
        return ""
    lines = [SCENARIO_FACTS_HEADER]
    contract = facts.get("runtime_contract") or {}
    if isinstance(contract, dict) and contract:
        lines.append("运行契约（验收会按这些命令执行）：")
        for label, key in (
            ("工作目录", "cwd"),
            ("启动", "start"),
            ("重置", "reset"),
            ("测试", "test"),
            ("数据库", "database"),
            ("运行时", "runtime"),
            ("管理员", "admin"),
        ):
            value = contract.get(key)
            if value:
                lines.append(f"- {label}：{value}")
    items = facts.get("facts") or []
    if isinstance(items, list) and items:
        lines.append("验收基线（数量断言以这些固定值为准）：")
        lines.extend(f"- {item}" for item in items)
    return "\n".join(lines)


def compose_system_prompt(
    anchor: RequirementAnchor,
    anchor_digest: str,
    plan: ExecutionPlan,
) -> tuple[str, str]:
    stable_prefix = "\n\n".join(
        [
            BASE_SYSTEM_PROMPT,
            render_anchor(anchor, anchor_digest),
            render_plan_overview(plan),
        ]
    )
    return stable_prefix, stable_prefix
