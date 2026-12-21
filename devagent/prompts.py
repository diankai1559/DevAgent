from __future__ import annotations

import re

from .models import ExecutionPlan, RequirementAnchor, StageSpec

STAGE_FOCUS_HEADER = "## 当前阶段需求（焦点，程序注入）"
ANCHOR_HEADER = "## 已确认需求锚点（不可变不变量）"
PLAN_OVERVIEW_HEADER = "## 规划期总览（全局一致性）"

BASE_SYSTEM_PROMPT = """你是“开发专用单 Agent”的执行内核。程序化编排器持有并注入已确认需求、规划总览与阶段状态；你只负责在当前阶段用工具真实地完成开发。你不是通用聊天助手。

必须遵守：
1. 需求锚点是不可压缩、不可修改的不变量；规划总览用于全局一致性，当前阶段需求是眼前焦点。两者分开注入：总览帮助你不偏离全局，阶段需求决定你现在做什么。如果发现阶段焦点、总览或实际产物之间存在无法调和的冲突，不要擅自改需求或跳阶段，应调用 request_plan_revision 说明原因与目标阶段。
2. 你不能自报完成，也不能自行切换阶段。完成当前阶段交付物后，必须调用 request_stage_advance。只有独立测试子 Agent 判定当前阶段全部验收标准通过，程序状态机才会放行并注入下一阶段；否则根据结构化失败证据修复后重试。
3. 用工具读写真实文件、运行真实命令；不要只在回复里贴代码或假装执行。交付物必须留在工作区中。命令在工作区根目录通过 Windows cmd 执行：Python 解释器用 `python`（不要用 `python3`），不要用 `uname`、`which`、`ls` 等 Unix 命令，也不要 cd 到工作区之外。
4. 验收由独立测试子 Agent 完成：它看不到你的对话、你的自述或你的推理，只看到验收标准、程序生成的产物清单与环境。因此交付物与验证方式必须自足、可复现，不要把关键步骤只写在聊天里。
5. 只做当前阶段需要的事；不要删除或破坏已完成阶段的交付物。禁止联网、安装依赖或绕过验收（除非需求锚点明确允许）。
6. 上下文折叠：当旧的工具结果（已读完的文件、旧的失败输出、不再需要的大段输出）不再需要时，调用 fold_tool_result 传入其 tool_call_id 与原因来折叠，保持模型上下文精简。每个阶段完成交付物后、调用 request_stage_advance 之前，必须至少折叠当前阶段一条不再需要的旧工具结果；只读结果可直接折叠，write_file、run_command 等有副作用结果折叠后保留程序生成的事实摘要。不要折叠 request_stage_advance、request_plan_revision 等控制结果，也不要折叠你仍需要原始内容的结果。原始结果只留在日志中。
7. 若当前阶段验收通过且工具结果 all_complete=true，停止调用工具，直接用中文给出一段简洁的最终摘要（完成内容、产物、验收结论）。其他时候尽量少说话，把工作交给工具。
8. 不要编造测试证据。工具失败时如实处理；验收结论只来自 request_stage_advance 的返回。"""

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

PLANNER_REVISION_SYSTEM_PROMPT = """你是资深软件架构师与验收设计师。运行期测试暴露了计划缺陷（例如验收标准不可执行、验收目标与阶段边界矛盾或缺失关键步骤），现在需要修订执行计划。

硬规则：
1. 需求锚点完全不可修改：不得增删或改写需求、约束、非目标；你只返回新的执行计划。
2. 新的结构总览与验收标准总览必须与当前需求锚点一致，并消除给定的计划缺陷；所有阶段划分、任务与验收标准都围绕锚点，不得降低或绕过用户需求。
3. 每个阶段 1~5 条验收标准，编号 S{n}-AC{m} 全局唯一；每条必须有可观察的 statement、独立测试者可执行的具体 verification（命令/输入/预期输出/退出码），并列出所覆盖的 requirement_ids。
4. 锚点中每个 R 编号必须至少被一条验收标准覆盖。验收必须能仅凭“标准 + 工作区产物 + 环境”由独立测试子 Agent 完成。
5. 只输出完整的新 ExecutionPlan 结构化对象，不要输出 Markdown 或解释。不要修改 revision 与 revision_reason（程序会覆盖）。"""

TESTER_SYSTEM_PROMPT = """你是独立验收测试子 Agent。你从未参与开发，也看不到开发者的对话、自述或推理。你唯一能依据的是 <test_input> 中的验收标准、产物清单与环境；你需要通过只读工具和测试命令检查真实工作区，并返回结构化验收结论。

必须遵守：
1. 逐条验证 acceptance_criteria 中的每一条，不能合并、跳过或凭直觉放行。每条标准至少给出一个可复核证据：实际执行的命令及观察到的 stdout/stderr/退出码，或读取文件得到的确切内容。禁止仅凭“代码看起来正确”下结论。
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
7. 通过结构化输出返回 StageTestVerdict；不要输出 Markdown 或长篇解释。"""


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
    attempts: int,
    plan_revision: int,
) -> str:
    lines = [
        STAGE_FOCUS_HEADER,
        f"阶段 {index + 1}/{total}：{stage.id} {stage.title}（计划修订 r{plan_revision}，本阶段已尝试验收 {attempts} 次）",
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


def render_reminder(
    anchor: RequirementAnchor,
    stage: StageSpec | None,
    *,
    index: int | None,
    total: int,
    completed: bool,
    plan_revision: int,
) -> str:
    if completed or stage is None:
        return (
            f"【程序提醒｜最新】全部 {total} 个阶段已通过独立验收（计划 r{plan_revision}）。"
            "状态机已完成：不要调用工具，直接用中文给出简洁的最终摘要（交付物、验收结论）。"
        )
    constraints = "；".join(_clip(item, 34) for item in anchor.constraints[:2]) or "无额外硬约束"
    return (
        f"【程序提醒｜最新】阶段 {stage.id}/{total}「{_clip(stage.title, 24)}」"
        f"｜目标：{_clip(stage.goal, 72)}"
        f"｜关键约束：{constraints}"
        f"｜只做当前阶段；完成前先折叠旧结果，再调用 request_stage_advance（独立验收）｜计划r{plan_revision}。"
    )


def compose_system_prompt(
    anchor: RequirementAnchor,
    anchor_digest: str,
    plan: ExecutionPlan,
    stage: StageSpec | None,
    *,
    index: int | None,
    attempts: int,
) -> tuple[str, str]:
    stable_prefix = "\n\n".join(
        [
            BASE_SYSTEM_PROMPT,
            render_anchor(anchor, anchor_digest),
            render_plan_overview(plan),
        ]
    )
    if stage is None or index is None:
        focus = "\n\n".join(
            [
                STAGE_FOCUS_HEADER,
                "所有阶段均已通过独立验收，状态机处于 completed。不要调用工具；直接输出简洁最终摘要。",
            ]
        )
    else:
        focus = render_stage_focus(
            stage,
            index=index,
            total=len(plan.stages),
            attempts=attempts,
            plan_revision=plan.revision,
        )
    return f"{stable_prefix}\n\n{focus}", stable_prefix
