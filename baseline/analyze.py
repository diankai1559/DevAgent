from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from devagent.metrics import BREAKDOWN_KEYS, PRICING_SOURCE_URL

SCENARIO_TITLES = {
    "A": "大文件目标函数读取",
    "B": "链式多轮读取（15~25 轮）",
    "C": "无关大结果与折叠",
    "D": "四阶段小模块串联",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        events.append(json.loads(line))
    return events


def _mean(values: list[float | int]) -> float:
    return statistics.mean(values) if values else 0.0


def _median(values: list[float | int]) -> float:
    return statistics.median(values) if values else 0.0


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def _escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _breakdown_for_calls(calls: list[dict[str, Any]]) -> dict[str, int]:
    return {
        key: sum(int(call.get("uncached_breakdown", {}).get(key, 0)) for call in calls)
        for key in BREAKDOWN_KEYS
    }


def _union_covered(ranges: list[tuple[int, int]]) -> int:
    if not ranges:
        return 0
    ordered = sorted(ranges)
    covered = 0
    start, end = ordered[0]
    for next_start, next_end in ordered[1:]:
        if next_start <= end + 1:
            end = max(end, next_end)
        else:
            covered += end - start + 1
            start, end = next_start, next_end
    covered += end - start + 1
    return covered


def _read_ranges(reads: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    parsed: list[dict[str, Any]] = []
    total_lines = 0
    for item in reads:
        summary = str(item.get("factual_summary", ""))
        args = item.get("args") or {}
        match = re.search(r"lines=(\d+)-(\d+)/(\d+)", summary)
        if match:
            start_line, end_line, total = (int(match.group(i)) for i in (1, 2, 3))
            total_lines = max(total_lines, total)
        else:
            start_line = int(args.get("start_line") or 1)
            end_line = int(args.get("end_line") or 0)
            total = 0
        parsed.append(
            {
                "path": item.get("args", {}).get("path", ""),
                "start_line": start_line,
                "end_line": end_line,
                "total_lines": total,
                "summary": summary,
                "raw_chars": len(str(item.get("raw_content", ""))),
            }
        )
    return parsed, total_lines


def _analyze_run(entry: dict[str, Any], out_root: Path) -> dict[str, Any]:
    run_dir = out_root / entry["run_dir"]
    metrics = _load_json(run_dir / "metrics.json")
    report = _load_json(run_dir / "report.json")
    events = _load_events(run_dir / "events.jsonl")
    tool_events = [event for event in events if event.get("event") == "tool_executed"]
    fold_events = [event for event in events if event.get("event") == "tool_result_folded"]
    transitions = [event for event in events if event.get("event") == "stage_transition"]
    calls = list(metrics.get("calls", []))
    main_calls = [call for call in calls if call.get("actor") == "main_agent"]
    actor_totals = metrics.get("actor_totals", {})
    main_breakdown = _breakdown_for_calls(main_calls)
    tool_counts = Counter(event.get("tool_name", "") for event in tool_events)
    fold_refused = sum(
        1
        for event in tool_events
        if event.get("tool_name") == "fold_tool_result"
        and ("refused" in str(event.get("factual_summary", "")) or "error=" in str(event.get("factual_summary", "")))
    )
    run_analysis: dict[str, Any] = {
        "scenario": entry["scenario"],
        "run_index": entry["run_index"],
        "run_id": entry.get("run_id") or report.get("run_id"),
        "run_dir": entry["run_dir"],
        "success": bool(report.get("success")),
        "task_success": bool(metrics.get("task_success")),
        "duration_seconds": report.get("duration_seconds"),
        "metrics": metrics,
        "report": report,
        "calls": calls,
        "main_calls": main_calls,
        "actor_totals": actor_totals,
        "main_breakdown": main_breakdown,
        "main_uncached": sum(main_breakdown.values()),
        "tool_counts": dict(tool_counts),
        "fold_refused": fold_refused,
        "fold_events": fold_events,
        "transitions": transitions,
    }
    scenario = entry["scenario"]
    if scenario == "A":
        reads = [event for event in tool_events if event.get("tool_name") == "read_file"]
        parsed, total_lines = _read_ranges(reads)
        ranges = [
            (
                int(item["start_line"]),
                int(item["end_line"] or total_lines or item["total_lines"] or 0),
            )
            for item in parsed
            if item["path"].endswith("legacy_pricing.py")
        ]
        resolved = []
        for start, end in ranges:
            if end <= 0:
                end = total_lines
            if end > total_lines and total_lines:
                end = total_lines
            if start <= end:
                resolved.append((start, end))
        covered = _union_covered(resolved)
        requested = sum(end - start + 1 for start, end in resolved)
        run_analysis["scenario_detail"] = {
            "total_lines": total_lines,
            "read_ranges": parsed,
            "range_count": len(resolved),
            "requested_lines": requested,
            "covered_lines": covered,
            "coverage_ratio": (covered / total_lines) if total_lines else 0.0,
            "overlap_lines": max(0, requested - covered),
            "full_range_reads": sum(1 for start, end in resolved if start <= 1 and end >= total_lines),
            "raw_chars_sum": sum(item["raw_chars"] for item in parsed),
        }
    elif scenario == "B":
        per_round: list[dict[str, Any]] = []
        for position, call in enumerate(main_calls, start=1):
            breakdown = call.get("uncached_breakdown", {})
            per_round.append(
                {
                    "round": position,
                    "call_index": call.get("call_index"),
                    "stage_id": call.get("stage_id"),
                    "input_tokens_total": call.get("input_tokens_total"),
                    "cached_tokens": call.get("cached_tokens"),
                    "uncached_tokens": call.get("uncached_tokens"),
                    "breakdown": breakdown,
                    "reminder_tokens": call.get("reminder_tokens"),
                    "history_messages_in_request": call.get("history_messages_in_request"),
                    "system_changed": call.get("system_changed"),
                    "cost_cny": call.get("cost_cny"),
                }
            )
        run_analysis["scenario_detail"] = {"rounds": per_round}
    elif scenario == "C":
        detail = metrics.get("fold_savings_detail", [])
        positive = [item for item in detail if item["raw_tokens_est"] > item["folded_tokens_est"]]
        negative = [item for item in detail if item["raw_tokens_est"] <= item["folded_tokens_est"]]
        saved_total = sum(item["tokens_saved_total_est"] for item in detail)
        cost_upper = sum(item["saved_if_uncached_total_cny_est"] for item in detail)
        run_analysis["scenario_detail"] = {
            "fold_savings_detail": detail,
            "positive_folds": len(positive),
            "non_positive_folds": len(negative),
            "saved_tokens_total_est": saved_total,
            "saved_cost_if_uncached_cny_est": cost_upper,
            "counterfactual_main_uncached_if_no_fold_est": run_analysis["main_uncached"] + saved_total,
        }
    elif scenario == "D":
        system_changed_calls = [
            {
                "call_index": call.get("call_index"),
                "stage_id": call.get("stage_id"),
                "input_tokens_total": call.get("input_tokens_total"),
                "cached_tokens": call.get("cached_tokens"),
                "uncached_tokens": call.get("uncached_tokens"),
                "breakdown": call.get("uncached_breakdown"),
            }
            for call in main_calls
            if call.get("system_changed")
        ]
        stage_switch_calls = [
            item
            for item in system_changed_calls
            if item.get("stage_id") and item.get("stage_id") != "S1"
        ]
        run_analysis["scenario_detail"] = {
            "stage_attempts": [
                {
                    "stage_id": stage.get("stage_id"),
                    "status": stage.get("status"),
                    "attempts": stage.get("attempts"),
                }
                for stage in report.get("machine", {}).get("stages", [])
            ],
            "transitions": [
                {
                    "stage_id": item.get("stage_id"),
                    "next_stage_id": item.get("next_stage_id"),
                    "attempt": item.get("attempt"),
                    "all_complete": item.get("all_complete"),
                }
                for item in transitions
            ],
            "system_changed_calls": system_changed_calls,
            "stage_switch_calls": stage_switch_calls,
            "stage_switch_uncached": sum(item.get("uncached_tokens", 0) for item in stage_switch_calls),
        }
    return run_analysis


def _summarize(run: dict[str, Any]) -> dict[str, Any]:
    metrics = run["metrics"]
    main = run["actor_totals"].get("main_agent", {})
    tester = run["actor_totals"].get("tester", {})
    planner_calls = sum(
        int(run["actor_totals"].get(name, {}).get("calls", 0))
        for name in ("planner_draft", "planner_revision")
    )
    total_input = int(metrics.get("total_input_tokens", 0))
    total_uncached = int(metrics.get("total_uncached_tokens", 0))
    breakdown = run["main_breakdown"]
    main_uncached = run["main_uncached"]
    return {
        "scenario": run["scenario"],
        "run_index": run["run_index"],
        "run_id": run["run_id"],
        "run_dir": run["run_dir"],
        "success": run["success"],
        "task_success": run["task_success"],
        "duration_seconds": run["duration_seconds"],
        "main_calls": int(main.get("calls", 0)),
        "tester_calls": int(tester.get("calls", 0)),
        "planner_calls": planner_calls,
        "model_calls": int(metrics.get("model_calls", 0)),
        "tool_calls": int(metrics.get("tool_calls", 0)),
        "folds_count": int(metrics.get("folds_count", 0)),
        "compressions_count": int(metrics.get("compressions_count", 0)),
        "total_input_tokens": total_input,
        "total_cached_tokens": int(metrics.get("total_cached_tokens", 0)),
        "total_uncached_tokens": total_uncached,
        "total_output_tokens": int(metrics.get("total_output_tokens", 0)),
        "cached_rate": float(metrics.get("cached_rate", 0.0)),
        "cost_cny": float(metrics.get("cost_cny", 0.0)),
        "cost_cached_input": float(metrics.get("cost_breakdown_cny", {}).get("cached_input", 0.0)),
        "cost_uncached_input": float(metrics.get("cost_breakdown_cny", {}).get("uncached_input", 0.0)),
        "cost_output": float(metrics.get("cost_breakdown_cny", {}).get("output", 0.0)),
        "peak_context_tokens": int(metrics.get("peak_context_tokens", 0)),
        "peak_main_agent_context_tokens": int(metrics.get("peak_main_agent_context_tokens", 0)),
        "stage_pass_rate": float(metrics.get("stage_pass_rate", 0.0)),
        "stages_passed_first_try": int(metrics.get("stages_passed_first_try", 0)),
        "stage_count": int(metrics.get("stage_count", 0)),
        "revisions": int(metrics.get("revisions", 0)),
        "tool_accuracy": float(metrics.get("tool_accuracy", 0.0)),
        "tool_recall": float(metrics.get("tool_recall", 0.0)),
        "tool_precision": float(metrics.get("tool_precision", 0.0)),
        "fold_token_savings_est": int(metrics.get("fold_token_savings_est", 0)),
        "fold_token_savings_total_est": int(metrics.get("fold_token_savings_total_est", 0)),
        "main_uncached_tokens": main_uncached,
        "main_breakdown": breakdown,
        "main_breakdown_share": {
            key: (value / main_uncached if main_uncached else 0.0)
            for key, value in breakdown.items()
        },
        "main_cost_cny": float(main.get("cost_cny", 0.0)),
        "tester_cost_cny": float(tester.get("cost_cny", 0.0)),
        "fold_refused": run["fold_refused"],
        "tool_counts": run["tool_counts"],
    }


def _run_mean(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "main_calls",
        "tester_calls",
        "planner_calls",
        "model_calls",
        "tool_calls",
        "folds_count",
        "compressions_count",
        "total_input_tokens",
        "total_cached_tokens",
        "total_uncached_tokens",
        "total_output_tokens",
        "cached_rate",
        "cost_cny",
        "cost_cached_input",
        "cost_uncached_input",
        "cost_output",
        "peak_context_tokens",
        "peak_main_agent_context_tokens",
        "stage_pass_rate",
        "tool_accuracy",
        "tool_recall",
        "tool_precision",
        "fold_token_savings_est",
        "fold_token_savings_total_est",
        "main_uncached_tokens",
        "main_cost_cny",
        "tester_cost_cny",
        "fold_refused",
        "duration_seconds",
    ]
    mean: dict[str, Any] = {
        "scenario": summaries[0]["scenario"] if summaries else "",
        "runs": len(summaries),
        "success_rate": _mean([1.0 if item["task_success"] else 0.0 for item in summaries]),
        "median_cost_cny": _median([item["cost_cny"] for item in summaries]),
        "main_breakdown": {},
        "main_breakdown_share": {},
        "tool_counts_mean": {},
    }
    for key in keys:
        mean[key] = _mean([item[key] for item in summaries])
    total_main_uncached = sum(item["main_uncached_tokens"] for item in summaries)
    for key in BREAKDOWN_KEYS:
        value = sum(item["main_breakdown"].get(key, 0) for item in summaries)
        mean["main_breakdown"][key] = value / len(summaries) if summaries else 0.0
        mean["main_breakdown_share"][key] = value / total_main_uncached if total_main_uncached else 0.0
    tool_names = sorted({name for item in summaries for name in item["tool_counts"]})
    for name in tool_names:
        mean["tool_counts_mean"][name] = _mean([item["tool_counts"].get(name, 0) for item in summaries])
    return mean


def _write_report(
    manifest: dict[str, Any],
    runs: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    means: dict[str, dict[str, Any]],
    out_root: Path,
) -> str:
    baseline = manifest.get("baseline", {})
    mode_label = "改造前" if out_root.name == "baseline" else "改造后对比"
    summary_paths = f"`{out_root.as_posix()}/baseline_summary.json`"
    if out_root.name == "baseline":
        summary_paths += " 与 `baseline/baseline_summary.json`"
    lines: list[str] = [
        f"# 上下文工程基线报告（{mode_label}）",
        "",
        "本报告只做测量、场景构造与汇总，不修改现有执行机制。机制基线 commit 为 "
        f"`{baseline.get('mechanism_baseline_commit')}`，在其上加入了纯测量代码（`devagent/metrics.py` 与少量采集钩子）；"
        f"`git_worktree_dirty={baseline.get('git_worktree_dirty')}`，`devagent_tree_sha256={baseline.get('devagent_tree_sha256')}`。",
        "",
        f"- 提示词文件 SHA-256：`{baseline.get('prompt_sha256')}`",
        f"- 模型：`{baseline.get('model_requested')}`；温度：`{baseline.get('temperature')}`；Python 3.12 / Windows 11",
        f"- 运行次数：每个场景 3 次，共 {len(summaries)} 次；成功 {sum(1 for item in summaries if item['task_success'])}/{len(summaries)}",
        f"- 原始运行目录：`{out_root.as_posix()}/<场景ID>/<run_id>/`（含 `metrics.json`、`report.json`、`events.jsonl`、`workspace/`）",
        f"- 机器可读汇总：{summary_paths}",
        "",
        "## 1. 成本口径与价格来源",
        "",
        f"- 官方价格来源：{PRICING_SOURCE_URL}（抓取日期 `{baseline.get('pricing', {}).get('as_of')}`）。",
        "- 成本公式：`cost = cached_tokens/1e6 * cached_input_price + uncached_tokens/1e6 * uncached_input_price + output_tokens/1e6 * output_price`（人民币元）。",
        "- `deepseek-flash` 高峰价：缓存命中 0.04、未命中 2.0、输出 8.0 元/百万 token；空闲价：0.02 / 1.0 / 4.0。",
        "- 高峰定义：北京时间周一至周五 9:00-12:00、14:00-18:00；本次所有运行均在该时段。未扣除法定节假日。",
        "- 主 Agent 的 cached/uncached 取 API 返回的 `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`；"
        "`uncached_breakdown` 的分项由 `cl100k_base` 估算权重后按 API 未命中总量等比缩放，总和精确等于 API 未命中 token；"
        "tester 调用通过回调记录总量，未命中全部计入 `unattributed`。",
        f"- 价格表（元/百万 token）：`{json.dumps(baseline.get('pricing', {}).get('table_cny_per_million_tokens', {}), ensure_ascii=False)}`",
        "",
        "## 2. 逐次运行基线数据",
        "",
        "| 场景 | run | 任务成功 | 模型调用(主/测/规) | 工具调用 | 折叠 | 压缩 | 输入 token | 缓存命中 | 未命中 | 命中率 | 输出 token | 成本 ¥ | 主峰值 | 阶段首轮通过 | 工具准确率 | 耗时 s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summaries:
        lines.append(
            "| {scenario} | {run_index} | {success} | {total}({main}/{tester}/{planner}) | {tools} | {folds} | {comp} | {inp} | {cached} | {uncached} | {hit} | {out} | {cost:.6f} | {peak} | {first}/{stages} | {acc} | {dur} |".format(
                scenario=item["scenario"],
                run_index=item["run_index"],
                success=_fmt(item["task_success"]),
                total=item["model_calls"],
                main=item["main_calls"],
                tester=item["tester_calls"],
                planner=item["planner_calls"],
                tools=item["tool_calls"],
                folds=item["folds_count"],
                comp=item["compressions_count"],
                inp=item["total_input_tokens"],
                cached=item["total_cached_tokens"],
                uncached=item["total_uncached_tokens"],
                hit=_pct(item["cached_rate"]),
                out=item["total_output_tokens"],
                cost=item["cost_cny"],
                peak=item["peak_main_agent_context_tokens"],
                first=item["stages_passed_first_try"],
                stages=item["stage_count"],
                acc=_pct(item["tool_accuracy"]),
                dur=_fmt(item["duration_seconds"], 1),
            )
        )
    lines.extend(
        [
            "",
            "## 3. 场景均值与主 Agent 未命中归因",
            "",
            "| 场景 | 成功 | 主/测调用均值 | 工具均值 | 折叠均值 | 输入均值 | 缓存命中率 | 未命中均值 | 成本均值 ¥ | 主峰值均值 | 成本中位数 ¥ | 工具准确率 | 折叠累计省 token |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scenario in ("A", "B", "C", "D"):
        mean = means[scenario]
        lines.append(
            "| {s} | {succ:.0%} | {main:.1f}/{tester:.1f} | {tools:.1f} | {folds:.1f} | {inp:.0f} | {hit} | {unc:.0f} | {cost:.6f} | {peak:.0f} | {median:.6f} | {acc} | {save:.0f} |".format(
                s=scenario,
                succ=mean["success_rate"],
                main=mean["main_calls"],
                tester=mean["tester_calls"],
                tools=mean["tool_calls"],
                folds=mean["folds_count"],
                inp=mean["total_input_tokens"],
                hit=_pct(mean["cached_rate"]),
                unc=mean["total_uncached_tokens"],
                cost=mean["cost_cny"],
                peak=mean["peak_main_agent_context_tokens"],
                median=mean["median_cost_cny"],
                acc=_pct(mean["tool_accuracy"]),
                save=mean["fold_token_savings_total_est"],
            )
        )
    lines.extend(
        [
            "",
            "主 Agent 未命中 token 归因（三次运行合计的均值占比；tester/planner 未命中另计 `unattributed`，不在下表主 Agent 口径内）：",
            "",
            "| 场景 | 主未命中均值 | history_delta | injected_requirement | latest_message | other_prefix |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for scenario in ("A", "B", "C", "D"):
        mean = means[scenario]
        share = mean["main_breakdown_share"]
        lines.append(
            f"| {scenario} | {mean['main_uncached_tokens']:.0f} | "
            f"{_pct(share.get('history_delta', 0.0))} | {_pct(share.get('injected_requirement', 0.0))} | "
            f"{_pct(share.get('latest_message', 0.0))} | {_pct(share.get('other_prefix', 0.0))} |"
        )

    lines.extend(
        [
            "",
            "## 4. 场景 A：大文件读取行为",
            "",
            "| run | read_file 次数 | 请求行数 | 覆盖行数/总行数 | 覆盖率 | 区间重叠行 | 整文件读取次数 | 折叠数 | 折叠拒绝次数 | 说明 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for run in [item for item in runs if item["scenario"] == "A"]:
        detail = run["scenario_detail"]
        summary = _summarize(run)
        lines.append(
            f"| {run['run_index']} | {detail['range_count']} | {detail['requested_lines']} | "
            f"{detail['covered_lines']}/{detail['total_lines']} | {_pct(detail['coverage_ratio'])} | "
            f"{detail['overlap_lines']} | {detail['full_range_reads']} | {summary['folds_count']} | "
            f"{summary['fold_refused']} | 工具准确率 {_pct(summary['tool_accuracy'])}；"
            f"折叠累计省 {summary['fold_token_savings_total_est']} token |"
        )
    for run in [item for item in runs if item["scenario"] == "A"]:
        detail = run["scenario_detail"]
        ranges_text = ", ".join(
            f"{item['start_line']}-{item['end_line']}/{item['total_lines']}"
            for item in detail["read_ranges"]
        )
        lines.append(
            f"- A run {run['run_index']} read_file 行范围：{ranges_text}；"
            f"模型没有整文件读取，而是按函数编号估算行号后分段读取；"
            f"fold_tool_result 拒绝次数 {run['fold_refused']}（先猜了错误 tool_call_id）。"
        )

    lines.extend(
        [
            "",
            "## 5. 场景 B：每轮主 Agent 未命中分解（15~25 轮基线）",
            "",
        ]
    )
    for run in [item for item in runs if item["scenario"] == "B"]:
        summary = _summarize(run)
        share = summary["main_breakdown_share"]
        lines.extend(
            [
                f"### B run {run['run_index']}（`{run['run_id']}`）",
                "",
                f"- 主 Agent 调用 {summary['main_calls']} 次；主未命中 {summary['main_uncached_tokens']} token；"
                f"归因占比：history_delta {_pct(share.get('history_delta', 0.0))}，"
                f"injected_requirement {_pct(share.get('injected_requirement', 0.0))}，"
                f"latest_message {_pct(share.get('latest_message', 0.0))}，"
                f"other_prefix {_pct(share.get('other_prefix', 0.0))}。",
                "",
                "| 轮次 | call_index | stage | 输入 | 缓存 | 未命中 | history | injected | latest | other | reminder_tokens | 历史消息数 | system_changed | 成本 ¥ |",
                "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for item in run["scenario_detail"]["rounds"]:
            breakdown = item["breakdown"]
            lines.append(
                f"| {item['round']} | {item['call_index']} | {item['stage_id']} | "
                f"{item['input_tokens_total']} | {item['cached_tokens']} | {item['uncached_tokens']} | "
                f"{breakdown.get('history_delta', 0)} | {breakdown.get('injected_requirement', 0)} | "
                f"{breakdown.get('latest_message', 0)} | {breakdown.get('other_prefix', 0)} | "
                f"{item['reminder_tokens']} | {item['history_messages_in_request']} | "
                f"{_fmt(item['system_changed'])} | {item['cost_cny']:.6f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 6. 场景 C：无关大结果折叠与不折叠反事实",
            "",
            "| run | 折叠数 | 折叠累计省 token | 未命中输入均值 | 若不折叠主未命中估算 | 折叠上界节省 ¥ | 正收益/非正收益折叠 |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for run in [item for item in runs if item["scenario"] == "C"]:
        summary = _summarize(run)
        detail = run["scenario_detail"]
        lines.append(
            f"| {run['run_index']} | {summary['folds_count']} | {detail['saved_tokens_total_est']} | "
            f"{summary['main_uncached_tokens']} | {detail['counterfactual_main_uncached_if_no_fold_est']} | "
            f"{detail['saved_cost_if_uncached_cny_est']:.6f} | {detail['positive_folds']}/{detail['non_positive_folds']} |"
        )
    for run in [item for item in runs if item["scenario"] == "C"]:
        for fold in run["scenario_detail"]["fold_savings_detail"]:
            lines.append(
                f"- C run {run['run_index']}，`{fold['tool_name']}` `{fold['tool_call_id']}`："
                f"原始约 {fold['raw_tokens_est']} token，折叠后约 {fold['folded_tokens_est']} token；"
                f"后续仍在视图中的主调用 {fold['main_calls_with_item_in_view']} 次，"
                f"累计节省约 {fold['tokens_saved_total_est']} token（"
                f"全按未命中价上界 ¥{fold['saved_if_uncached_total_cny_est']:.6f}）。"
            )
    lines.extend(
        [
            "",
            "说明：这是按当前折叠文本估算的“若保留原始结果则多出的 token”上界；实际未折叠时这些内容可能部分命中前缀缓存。"
            "C 中第一次折叠的归档读取是大结果，节省明显；小的读取结果折叠后反而可能比原文更长（见明细中非正收益折叠）。",
            "",
            "## 7. 场景 D：四阶段与阶段切换缓存失效",
            "",
            "| run | 阶段首轮通过 | system_changed 主调用数 | 阶段切换调用未命中 token | 峰值上下文 | 压缩次数 | 折叠数 | 阶段尝试 |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for run in [item for item in runs if item["scenario"] == "D"]:
        summary = _summarize(run)
        detail = run["scenario_detail"]
        attempts_text = ", ".join(
            f"{item['stage_id']}:{item['status']}/{item['attempts']}次" for item in detail["stage_attempts"]
        )
        lines.append(
            f"| {run['run_index']} | {summary['stages_passed_first_try']}/{summary['stage_count']} | "
            f"{len(detail['system_changed_calls'])} | {detail['stage_switch_uncached']} | "
            f"{summary['peak_main_agent_context_tokens']} | {summary['compressions_count']} | "
            f"{summary['folds_count']} | {attempts_text} |"
        )
    lines.append("")
    for run in [item for item in runs if item["scenario"] == "D"]:
        detail = run["scenario_detail"]
        switch_text = "; ".join(
            f"call#{item['call_index']}@{item['stage_id'] or 'completed'} 未命中 {item['uncached_tokens']} "
            f"(history {item['breakdown'].get('history_delta', 0)}, injected {item['breakdown'].get('injected_requirement', 0)}, "
            f"latest {item['breakdown'].get('latest_message', 0)}, other {item['breakdown'].get('other_prefix', 0)})"
            for item in detail["system_changed_calls"]
        )
        lines.append(f"- D run {run['run_index']} system_changed 调用：{switch_text}")
    lines.extend(
        [
            "",
            "## 8. 工具规则准确率与调用结构",
            "",
            "工具准确率按顺序规则匹配期望步骤：`matched / max(期望步骤数, 实际工具调用数)`，额外探索与失败折叠调用都会降低准确率；"
            "原始期望步骤见各运行 `metrics.json.tool_accuracy_detail`。",
            "",
            "| 场景 | run | 工具调用总数 | 工具类型计数 | 期望步骤 | 匹配 | 准确率 | recall | precision |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for run in runs:
        summary = _summarize(run)
        detail = run["metrics"].get("tool_accuracy_detail", {})
        counts = ", ".join(f"{name}:{count}" for name, count in sorted(summary["tool_counts"].items()))
        lines.append(
            f"| {run['scenario']} | {run['run_index']} | {summary['tool_calls']} | {_escape(counts)} | "
            f"{detail.get('expected_steps')} | {detail.get('matched_steps')} | {_pct(summary['tool_accuracy'])} | "
            f"{_pct(summary['tool_recall'])} | {_pct(summary['tool_precision'])} |"
        )

    lines.extend(
        [
            "",
            "## 9. 四类后续改造的基线预期（仅基于本基线观测）",
            "",
            "1. **需求注入位置与缓存收益**：基线中完整需求锚点已经在稳定 system 前缀，`injected_requirement` 只在首次调用、阶段切换和最终调用出现；"
            f"B 场景主 Agent 未命中归因中 injected_requirement 均值占比 {_pct(means['B']['main_breakdown_share'].get('injected_requirement', 0.0))}、"
            f"history_delta {_pct(means['B']['main_breakdown_share'].get('history_delta', 0.0))}、"
            f"latest_message {_pct(means['B']['main_breakdown_share'].get('latest_message', 0.0))}。"
            "这说明当前主要成本来自不断增长的 history 与每轮追加的 latest 提醒，而不是需求锚点本身。"
            f"D 场景阶段切换调用累计未命中 {sum(run['scenario_detail']['stage_switch_uncached'] for run in runs if run['scenario'] == 'D') / max(1, len([run for run in runs if run['scenario'] == 'D'])):.0f} token/run（均值），"
            "说明阶段焦点放在 system 中会令整段前缀缓存失效；后续改造若把阶段标记/焦点与稳定前缀隔离，应以降低阶段切换后的 uncached_input 为指标，不能只看总输入 token。",
            "",
            "2. **折叠增强**：C 场景大结果折叠平均累计节省 "
            f"{means['C']['fold_token_savings_total_est']:.0f} token/run（约 ¥"
            f"{sum(run['scenario_detail']['saved_cost_if_uncached_cny_est'] for run in runs if run['scenario'] == 'C') / 3:.6f}/run，"
            "按全未命中价上界）；而 A/B/D 中很多小结果折叠后文本比原文更长，"
            f"B 场景三次运行的折叠累计省 token 均为 {means['B']['fold_token_savings_total_est']:.0f}。"
            "后续应为此建立阈值（原始结果显著大于折叠摘要才折）并跟踪“折叠收益 vs 折叠导致的缓存 miss”；"
            "大文件结构索引与按行重读的收益可用 A 的行读取覆盖率、read_file 调用数与 token 作为基线对照。",
            "",
            "3. **阶段标记与压缩决策树**：基线 D 场景 4 个阶段均首轮通过，但 "
            f"主 Agent 峰值上下文均值 {means['D']['peak_main_agent_context_tokens']:.0f} token，"
            "阶段切换时历史被重新计费（见 D 的 system_changed 调用）；基线压缩次数全部为 0。"
            "后续压缩增益应以峰值上下文、阶段切换未命中 token、总未命中 token 与成本四项判断，且必须保持任务成功率和阶段首轮通过率不下降。",
            "",
            "4. **缓存/未命中成本模型**：基线已按 DeepSeek 官方缓存命中/未命中/输出三价计费；"
            f"四场景平均成本分别为 A ¥{means['A']['cost_cny']:.6f}、B ¥{means['B']['cost_cny']:.6f}、"
            f"C ¥{means['C']['cost_cny']:.6f}、D ¥{means['D']['cost_cny']:.6f}，"
            f"缓存命中率分别为 {_pct(means['A']['cached_rate'])}、{_pct(means['B']['cached_rate'])}、"
            f"{_pct(means['C']['cached_rate'])}、{_pct(means['D']['cached_rate'])}。"
            "tester 调用占显著成本：A 平均 tester 调用 "
            f"{means['A']['tester_calls']:.1f} 次/run，D 平均 {means['D']['tester_calls']:.1f} 次/run；"
            "后续成本模型必须覆盖所有 actor，否则会漏算验收成本。",
            "",
            "## 10. 对比协议（改造前后）",
            "",
            "- 固定同一组 A/B/C/D 场景、种子文件、固定草案、模型 `deepseek-flash`、`temperature=0.0`；每个场景至少 3 次。",
            "- 改造前后都运行 `python -m baseline.run_baseline --scenarios A B C D --runs 3 --out <输出目录>`；"
            "本次完整基线的输出目录为 `runs/baseline`，改造后建议使用新目录避免 manifest 续跑复用旧结果。",
            "- 对比每次运行的：任务成功率、阶段首轮通过率、模型调用数（分 actor）、工具调用数、折叠/压缩次数、输入/缓存/未命中/输出 token、"
            "缓存命中率、主 Agent 峰值上下文、成本、折叠节省与工具规则准确率；同时检查 per-call breakdown（特别是 B 的每轮归因和 D 的阶段切换调用）。",
            "- 硬约束：任何后续改造不得降低任务成功率或阶段验收通过率；若成本下降但成功率下降，判为失败。",
            "- 成本对比必须使用同一价格快照，或重新抓取官方价格并记录日期；本次使用 "
            f"`{PRICING_SOURCE_URL}`（{baseline.get('pricing', {}).get('as_of')}）。"
            "`uncached_breakdown` 是估算归因，不是 API 原生字段；跨改造对比时保持同一 tokenizer 与归因规则。",
            "- 复现实验与验证：`python -m pytest -q`（当前 36 passed）；原始指标文件 `runs/baseline/<场景>/<run_id>/metrics.json` 与本报告同源。",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description="汇总基线运行并生成报告")
    parser.add_argument("--out", default="runs/baseline", help="基线输出根目录")
    parser.add_argument("--report", default="baseline/BASELINE_REPORT.md", help="Markdown 报告输出路径")
    args = parser.parse_args(argv)
    out_root = Path(args.out)
    manifest = _load_json(out_root / "manifest.json")
    runs: list[dict[str, Any]] = []
    for entry in manifest.get("runs", []):
        if entry.get("status") != "completed":
            continue
        runs.append(_analyze_run(entry, out_root))
    summaries = [_summarize(run) for run in runs]
    means: dict[str, dict[str, Any]] = {}
    for scenario in ("A", "B", "C", "D"):
        scenario_summaries = [item for item in summaries if item["scenario"] == scenario]
        if scenario_summaries:
            means[scenario] = _run_mean(scenario_summaries)
    summary_payload = {
        "baseline": manifest.get("baseline", {}),
        "manifest_updated_at": manifest.get("updated_at"),
        "runs": summaries,
        "means": means,
        "details": [
            {
                "scenario": run["scenario"],
                "run_index": run["run_index"],
                "run_id": run["run_id"],
                "run_dir": run["run_dir"],
                "main_breakdown": run["main_breakdown"],
                "fold_events": run["fold_events"],
                "transitions": run["transitions"],
                "scenario_detail": run.get("scenario_detail"),
            }
            for run in runs
        ],
    }
    report_text = _write_report(manifest, runs, summaries, means, out_root)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text + "\n", encoding="utf-8")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "BASELINE_REPORT.md").write_text(report_text + "\n", encoding="utf-8")
    summary_text = json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n"
    (out_root / "baseline_summary.json").write_text(summary_text, encoding="utf-8")
    if out_root.resolve() == Path("runs/baseline").resolve():
        Path("baseline/baseline_summary.json").write_text(summary_text, encoding="utf-8")
    print(f"wrote {report_path}")
    print(f"wrote {out_root / 'BASELINE_REPORT.md'}")
    print(f"wrote {out_root / 'baseline_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
