from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from devagent.orchestrator import resume_run, run_task  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    parser = argparse.ArgumentParser(description="把校园食堂评价系统的需求交给 DevAgent 完整规划、开发并验收")
    parser.add_argument("--out", default="runs/real_canteen", help="运行产物根目录")
    parser.add_argument("--model", default=None, help="模型名（默认 DEVAGENT_MODEL 或 deepseek-flash）")
    parser.add_argument("--max-attempts", type=int, default=6, help="每阶段最大验收尝试次数")
    parser.add_argument("--max-plan-revisions", type=int, default=3, help="最大计划修订次数")
    parser.add_argument("--max-continuations", type=int, default=4, help="主 Agent 提前停止后的程序续跑次数")
    parser.add_argument("--recursion-limit", type=int, default=1000, help="单次 Agent 运行的 recursion_limit")
    parser.add_argument("--planner-max-attempts", type=int, default=3, help="规划器最大尝试次数")
    parser.add_argument("--resume", default=None, help="从已有 run_dir 的 state.json 恢复运行")
    parser.add_argument("--stop-after-stage", default=None, help="指定阶段通过后自动暂停（如 S1），供分段检查")
    parser.add_argument("--max-cost-cny", type=float, default=5.0, help="累计成本上限（元），超过自动停止")
    parser.add_argument("--max-compressions", type=int, default=50, help="压缩次数上限，超过自动停止")
    parser.add_argument("--max-read-only-streak", type=int, default=20, help="连续只读调用上限，达到自动停止")
    parser.add_argument("--cost-offset-cny", type=float, default=None, help="恢复运行时已累计成本（默认读 state.json）")
    args = parser.parse_args(argv)

    requirement_path = Path(__file__).resolve().parent / "canteen_requirement.txt"
    request = requirement_path.read_text(encoding="utf-8").strip()
    if not request:
        print("需求文件为空。", file=sys.stderr)
        return 2
    scenario_path = Path(__file__).resolve().parent / "canteen_scenario.json"
    scenario_facts = json.loads(scenario_path.read_text(encoding="utf-8")) if scenario_path.exists() else None

    try:
        if args.resume:
            print(f"恢复运行：{args.resume}", flush=True)
            result = resume_run(
                args.resume,
                model=args.model,
                echo=lambda text: print(text, flush=True),
                max_attempts=args.max_attempts,
                max_plan_revisions=args.max_plan_revisions,
                max_continuations=args.max_continuations,
                recursion_limit=args.recursion_limit,
                stop_after_stage=args.stop_after_stage,
                max_cost_cny=args.max_cost_cny,
                max_compressions=args.max_compressions,
                max_read_only_streak=args.max_read_only_streak,
                cost_offset_cny=args.cost_offset_cny,
            )
        else:
            print(f"需求来源：{requirement_path}", flush=True)
            if scenario_facts:
                print(f"场景事实：{scenario_path}（运行契约 + 验收基线）", flush=True)
            result = run_task(
                request,
                model=args.model,
                out_root=args.out,
                auto_confirm=True,
                echo=lambda text: print(text, flush=True),
                max_attempts=args.max_attempts,
                max_plan_revisions=args.max_plan_revisions,
                max_continuations=args.max_continuations,
                recursion_limit=args.recursion_limit,
                planner_max_attempts=args.planner_max_attempts,
                scenario="real-canteen",
                stop_after_stage=args.stop_after_stage,
                max_cost_cny=args.max_cost_cny,
                max_compressions=args.max_compressions,
                max_read_only_streak=args.max_read_only_streak,
                scenario_facts=scenario_facts,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"运行启动失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print("\n" + "=" * 72)
    print("运行结果：", "成功" if result.success else ("自动停止" if result.stop_reason else "失败"))
    if result.stop_reason:
        print("停止原因：", result.stop_reason)
    if result.error:
        print("错误：", result.error)
    print("run_id：", result.run_id)
    print("run_dir：", result.run_dir)
    print("report.md：", result.run_dir / "report.md")
    print("report.json：", result.run_dir / "report.json")
    print("metrics.json：", result.run_dir / "metrics.json")
    metrics = result.report.get("metrics") or {}
    for key in ("task_success", "compressions_count", "peak_context_tokens", "cost_cny", "model_calls", "tool_calls"):
        print(f"{key}：{metrics.get(key)}")
    print("最终摘要：\n" + (result.final_answer or "（无）"))
    summary_path = Path(args.out) / "last_result.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                "success": result.success,
                "error": result.error,
                "stop_reason": result.stop_reason,
                "run_id": result.run_id,
                "run_dir": str(result.run_dir),
                "final_answer": result.final_answer,
                "metrics": metrics,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
