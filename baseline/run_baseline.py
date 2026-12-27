from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from devagent.llm import DEFAULT_MODEL, make_llm
from devagent.metrics import PRICING_AS_OF, PRICING_NOTE, PRICING_SOURCE_URL, PRICING_TABLE
from devagent.orchestrator import run_confirmed_draft
from baseline.scenarios import Scenario, build_scenarios


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _git(args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(_repo_root()),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except Exception:  # noqa: BLE001
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _devagent_tree_sha256() -> str:
    root = _repo_root() / "devagent"
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _baseline_metadata(model: str, temperature: float) -> dict[str, Any]:
    prompts_path = _repo_root() / "devagent" / "prompts.py"
    head = _git(["rev-parse", "HEAD"])
    status = _git(["status", "--porcelain"])
    return {
        "mechanism_baseline_commit": head or "unknown",
        "git_worktree_dirty": bool(status),
        "git_status_porcelain": status or "",
        "prompt_sha256": _sha256_bytes(prompts_path.read_bytes()) if prompts_path.exists() else "",
        "devagent_tree_sha256": _devagent_tree_sha256(),
        "model_requested": model,
        "temperature": temperature,
        "pricing": {
            "source_url": PRICING_SOURCE_URL,
            "as_of": PRICING_AS_OF,
            "note": PRICING_NOTE,
            "table_cny_per_million_tokens": PRICING_TABLE,
        },
    }


def _manifest_scenario(scenario: Scenario) -> dict[str, Any]:
    return {
        "scenario_id": scenario.scenario_id,
        "title": scenario.title,
        "description": scenario.description,
        "notes": scenario.notes,
        "draft": scenario.draft.model_dump(mode="json"),
        "seed_files": {
            path: {"chars": len(content), "sha256": _sha256_text(content)}
            for path, content in scenario.seed_files.items()
        },
        "tool_expectations": scenario.tool_expectations,
    }


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"created_at": _utc_now(), "runs": [], "scenarios": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description="运行上下文工程基线场景")
    parser.add_argument("--scenarios", nargs="+", default=["A", "B", "C", "D"], help="场景 ID 列表")
    parser.add_argument("--runs", type=int, default=3, help="每个场景的目标累计运行次数（含历史 manifest）")
    parser.add_argument("--out", default="runs/baseline", help="基线输出根目录")
    parser.add_argument("--model", default=None, help="模型名（默认 DEVAGENT_MODEL 或 deepseek-flash）")
    parser.add_argument("--temperature", type=float, default=0.0, help="模型温度（固定 0.0）")
    args = parser.parse_args(argv)

    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("未设置 DEEPSEEK_API_KEY，无法运行基线。", file=sys.stderr)
        return 2
    scenarios = build_scenarios()
    selected: list[Scenario] = []
    for raw in args.scenarios:
        key = str(raw).upper()
        if key not in scenarios:
            print(f"未知场景 {raw!r}，可选：{', '.join(sorted(scenarios))}", file=sys.stderr)
            return 2
        selected.append(scenarios[key])

    model = args.model or os.environ.get("DEVAGENT_MODEL", DEFAULT_MODEL)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.json"
    manifest = _load_manifest(manifest_path)
    manifest.setdefault("runs", [])
    manifest.setdefault("scenarios", {})
    manifest["updated_at"] = _utc_now()
    manifest["baseline"] = _baseline_metadata(model, args.temperature)
    for scenario in selected:
        manifest["scenarios"][scenario.scenario_id] = _manifest_scenario(scenario)
    _save_manifest(manifest_path, manifest)

    log_path = out_root / "runner.log"

    def say(text: str) -> None:
        line = f"[{_utc_now()}] {text}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    for scenario in selected:
        existing = [
            item
            for item in manifest["runs"]
            if item.get("scenario") == scenario.scenario_id and item.get("status") == "completed"
        ]
        needed = max(0, args.runs - len(existing))
        say(f"场景 {scenario.scenario_id}：已有 {len(existing)} 次完成运行，目标 {args.runs}，本次需补 {needed} 次")
        for _ in range(needed):
            run_index = 1 + sum(
                1 for item in manifest["runs"] if item.get("scenario") == scenario.scenario_id
            )
            started_at = _utc_now()
            say(f"开始 {scenario.scenario_id} 第 {run_index} 次运行")
            entry: dict[str, Any] = {
                "scenario": scenario.scenario_id,
                "run_index": run_index,
                "started_at": started_at,
                "status": "running",
                "model": model,
                "temperature": args.temperature,
            }
            try:
                llm = make_llm(model=model, temperature=args.temperature)
                result = run_confirmed_draft(
                    scenario.draft,
                    user_request=scenario.description,
                    llm=llm,
                    model=model,
                    out_root=out_root / scenario.scenario_id,
                    echo=None,
                    confirmation_mode="baseline",
                    scenario=scenario.scenario_id,
                    seed_files=scenario.seed_files,
                    tool_expectations=scenario.tool_expectations,
                )
                metrics = result.report.get("metrics") or {}
                entry.update(
                    {
                        "status": "completed",
                        "run_id": result.run_id,
                        "run_dir": _relative(result.run_dir, out_root),
                        "success": result.success,
                        "task_success": bool(metrics.get("task_success")),
                        "error": result.error,
                        "finished_at": _utc_now(),
                        "duration_seconds": result.report.get("duration_seconds"),
                        "model_actual": result.report.get("model"),
                        "cost_cny": metrics.get("cost_cny"),
                        "model_calls": metrics.get("model_calls"),
                        "tool_calls": metrics.get("tool_calls"),
                        "folds_count": metrics.get("folds_count"),
                        "tool_accuracy": metrics.get("tool_accuracy"),
                        "metrics_path": _relative(result.run_dir / "metrics.json", out_root),
                        "report_path": _relative(result.run_dir / "report.json", out_root),
                    }
                )
                say(
                    f"完成 {scenario.scenario_id} 第 {run_index} 次：success={result.success} "
                    f"cost={metrics.get('cost_cny')} calls={metrics.get('model_calls')} "
                    f"tools={metrics.get('tool_calls')} dir={entry['run_dir']}"
                )
            except Exception as exc:  # noqa: BLE001
                entry.update(
                    {
                        "status": "error",
                        "success": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "finished_at": _utc_now(),
                    }
                )
                say(f"失败 {scenario.scenario_id} 第 {run_index} 次：{entry['error']}")
            manifest["runs"].append(entry)
            manifest["updated_at"] = _utc_now()
            _save_manifest(manifest_path, manifest)
    say("全部选定场景执行结束")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
