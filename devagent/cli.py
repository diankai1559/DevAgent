from __future__ import annotations

import argparse
import sys

from .demo_task import DEMO_REQUEST
from .models import RequirementDraft
from .orchestrator import RunResult, run_task


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def print_draft(draft: RequirementDraft) -> None:
    anchor = draft.anchor
    plan = draft.plan
    print("\n" + "=" * 72)
    print("需求草案（确认后，需求锚点将被冻结为不可变不变量）")
    print("=" * 72)
    print(f"任务：{anchor.title}")
    print(f"目标：{anchor.objective}")
    print("\n详细需求：")
    for item in anchor.requirements:
        print(f"  [{item.id}] {item.text}")
    print("\n硬约束：")
    for item in anchor.constraints or ["（无额外硬约束）"]:
        print(f"  - {item}")
    print("\n明确不做：")
    for item in anchor.non_goals or ["（无）"]:
        print(f"  - {item}")
    if draft.assumptions:
        print("\n采用的前提假设：")
        for item in draft.assumptions:
            print(f"  - {item}")
    if draft.open_questions:
        print("\n仍待确认的问题（可直接在修改意见中回答，或确认后按假设执行）：")
        for item in draft.open_questions:
            print(f"  - {item}")
    print("\n规划总览：")
    print("  结构总览：")
    for item in plan.structural_overview:
        print(f"    - {item}")
    print("  验收标准总览：")
    for item in plan.acceptance_overview:
        print(f"    - {item}")
    print(f"\n阶段划分（共 {len(plan.stages)} 个阶段）：")
    for idx, stage in enumerate(plan.stages, start=1):
        print(f"\n  {idx}. {stage.id}「{stage.title}」")
        print(f"     目标：{stage.goal}")
        for task in stage.tasks:
            print(f"     任务：{task}")
        print(f"     交付物：{', '.join(stage.deliverables)}")
        for criterion in stage.acceptance_criteria:
            refs = ", ".join(criterion.requirement_ids)
            print(f"     验收 [{criterion.id}]（覆盖 {refs}）：{criterion.statement}")
            print(f"       验证：{criterion.verification}")
    print("=" * 72)


def _interactive_confirm(draft: RequirementDraft) -> tuple[bool, str | None]:
    print_draft(draft)
    try:
        choice = input("\n确认以上需求与阶段计划？[y]确认 / [n]重新生成 / 直接输入修改意见：").strip()
    except EOFError:
        return False, "当前环境无法读取交互输入，请重新生成"
    lowered = choice.lower()
    if lowered in {"y", "yes", "确认", "同意"}:
        return True, None
    if lowered in {"n", "no", ""}:
        return False, "用户拒绝了上一版草案，请重新生成一版同范围但更清晰、阶段边界更明确的草案。"
    return False, choice


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=None, help="模型名（默认读取 DEVAGENT_MODEL 或 deepseek-flash）")
    parser.add_argument("--out", default="runs", help="运行产物根目录（默认 runs）")
    parser.add_argument("--max-attempts", type=int, default=6, help="每个阶段最多允许的验收尝试次数")
    parser.add_argument("--max-plan-revisions", type=int, default=3, help="计划总览最多修订次数")
    parser.add_argument("--max-continuations", type=int, default=3, help="主 Agent 提前停止后的最大程序续跑次数")
    parser.add_argument("--recursion-limit", type=int, default=160, help="单次 Agent 运行的 LangGraph recursion_limit")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="devagent",
        description="开发专用单 Agent MVP：程序化编排 + 单 Agent 执行 + 阶段化需求锚定",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="从自然语言请求开始：需求确认 → 阶段划分 → 执行 → 独立验收")
    run_parser.add_argument("request", help="用自然语言描述开发任务")
    run_parser.add_argument("--yes", "-y", action="store_true", help="自动确认需求草案（非交互）")
    _add_common(run_parser)
    demo_parser = subparsers.add_parser("demo", help="运行内置 wc_lite 命令行工具最小闭环")
    demo_parser.add_argument("--interactive", action="store_true", help="人工确认需求草案（默认自动确认）")
    _add_common(demo_parser)
    return parser


def _finish(result: RunResult) -> int:
    print("\n" + "=" * 72)
    if result.success:
        print("✓ 运行完成：全部阶段已通过独立验收")
        print("\n最终摘要：\n" + result.final_answer)
    else:
        print(f"✗ 运行未完成：{result.error}")
    print(f"\n报告：{result.run_dir / 'report.md'}")
    print(f"JSON：{result.run_dir / 'report.json'}")
    print(f"日志：{result.run_dir / 'events.jsonl'}")
    print(f"产物：{result.run_dir / 'workspace'}")
    print("=" * 72)
    return 0 if result.success else 1


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        request = args.request
        auto_confirm = bool(args.yes)
    else:
        request = DEMO_REQUEST
        auto_confirm = not bool(args.interactive)
    interactive = not auto_confirm
    if interactive and not sys.stdin.isatty():
        print("当前不是交互终端：请加 --yes（run）或直接使用 demo 默认自动确认。", file=sys.stderr)
        return 2
    confirm_callback = _interactive_confirm if interactive else None
    try:
        result = run_task(
            request,
            model=args.model,
            out_root=args.out,
            auto_confirm=auto_confirm,
            confirm_callback=confirm_callback,
            echo=lambda text: print(text, flush=True),
            max_attempts=args.max_attempts,
            max_plan_revisions=args.max_plan_revisions,
            max_continuations=args.max_continuations,
            recursion_limit=args.recursion_limit,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"✗ 启动失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return _finish(result)
