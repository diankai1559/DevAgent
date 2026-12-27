# -*- coding: utf-8 -*-
"""Read-only OpenCode session usage/trace inspector (supports v1 & v2 tables).

Examples:
  python scripts/opencode_usage.py --list
  python scripts/opencode_usage.py --latest --timeline
  python scripts/opencode_usage.py --session ses_xxx --json --out usage.json
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


# USD per 1M tokens; rates for deepseek/deepseek-flash were verified exactly
# against OpenCode's per-message cost (max residual < 1e-15 USD across the run).
MODEL_PRICING_USD_PER_M: dict[str, dict[str, float]] = {
    "deepseek/deepseek-flash": {
        "uncached_input": 0.15,
        "output": 0.60,
        "reasoning": 0.60,
        "cache_read": 0.003,
        "cache_write": 0.0,
    },
}


def _cost_breakdown(model_name: str, tokens: dict[str, int]) -> dict[str, Any] | None:
    prices = MODEL_PRICING_USD_PER_M.get(model_name)
    if prices is None and "/" not in model_name:
        prices = MODEL_PRICING_USD_PER_M.get(f"deepseek/{model_name}")
    if prices is None:
        return None
    fields = {
        "uncached_input": int(tokens.get("input") or 0),
        "output": int(tokens.get("output") or 0),
        "reasoning": int(tokens.get("reasoning") or 0),
        "cache_read": int(tokens.get("cache_read") or 0),
        "cache_write": int(tokens.get("cache_write") or 0),
    }
    breakdown: dict[str, Any] = {}
    total = 0.0
    for key, count in fields.items():
        amount = count * prices[key] / 1_000_000.0
        breakdown[f"{key}_usd"] = round(amount, 10)
        total += amount
    breakdown["calculated_total_usd"] = round(total, 10)
    breakdown["pricing_usd_per_million"] = prices
    return breakdown


def _default_db() -> Path:
    candidates = []
    env = os.environ.get("OPENCODE_DB")
    if env:
        candidates.insert(0, Path(env))
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        candidates.append(Path(xdg) / "opencode" / "opencode.db")
    candidates.append(Path.home() / ".local" / "share" / "opencode" / "opencode.db")
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def _connect(db_path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _tables(con: sqlite3.Connection) -> set[str]:
    return {row["name"] for row in con.execute("select name from sqlite_master where type='table'")}


def _iso_time(ms: int | None) -> str | None:
    if not ms:
        return None
    return datetime.fromtimestamp(int(ms) / 1000).strftime("%Y-%m-%d %H:%M:%S")


def _parse_model(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, dict):
        provider = raw.get("providerID")
        model_id = raw.get("id") or raw.get("modelID")
        if provider and model_id:
            return f"{provider}/{model_id}"
        return str(model_id or raw)
    text = str(raw)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            provider = parsed.get("providerID")
            model_id = parsed.get("id") or parsed.get("modelID")
            if provider and model_id:
                return f"{provider}/{model_id}"
            return str(model_id or parsed)
    except Exception:  # noqa: BLE001
        pass
    return text


def _table_for_session(con: sqlite3.Connection, session_id: str, tables: set[str]) -> str | None:
    for table in ("session_v2", "session"):
        if table in tables:
            row = con.execute(f"select 1 from {table} where id = ?", (session_id,)).fetchone()
            if row is not None:
                return table
    return None


def _load_session(con: sqlite3.Connection, session_id: str, tables: set[str]) -> tuple[dict[str, Any], str]:
    table = _table_for_session(con, session_id, tables)
    if table is None:
        raise SystemExit(f"找不到会话: {session_id}")
    row = con.execute(f"select * from {table} where id = ?", (session_id,)).fetchone()
    return dict(row), table


def _children_ids(con: sqlite3.Connection, root_id: str, tables: set[str]) -> list[str]:
    result: list[str] = []
    queue = [root_id]
    seen: set[str] = set()
    while queue:
        parent = queue.pop(0)
        if parent in seen:
            continue
        seen.add(parent)
        for table in ("session_v2", "session"):
            if table not in tables:
                continue
            rows = con.execute(f"select id from {table} where parent_id = ?", (parent,)).fetchall()
            for row in rows:
                child = row["id"]
                if child not in seen:
                    result.append(child)
                    queue.append(child)
    return result


def _message_rows_v2(con: sqlite3.Connection, sid: str) -> list[dict[str, Any]]:
    rows = con.execute(
        "select id, type, time_created, data from session_message where session_id = ? order by seq",
        (sid,),
    ).fetchall()
    result = []
    for row in rows:
        try:
            data = json.loads(row["data"])
        except Exception:  # noqa: BLE001
            data = {}
        result.append(
            {
                "id": row["id"],
                "role": row["type"],
                "time_created": row["time_created"],
                "data": data,
            }
        )
    return result


def _message_rows_v1(con: sqlite3.Connection, sid: str) -> list[dict[str, Any]]:
    rows = con.execute(
        "select id, time_created, data from message where session_id = ? order by time_created",
        (sid,),
    ).fetchall()
    result = []
    for row in rows:
        try:
            data = json.loads(row["data"])
        except Exception:  # noqa: BLE001
            data = {}
        result.append(
            {
                "id": row["id"],
                "role": str(data.get("role") or "unknown"),
                "time_created": row["time_created"],
                "data": data,
            }
        )
    return result


def _part_rows_v2(con: sqlite3.Connection, sid: str) -> list[dict[str, Any]]:
    rows = con.execute(
        "select message_id, ordinal, type, time_created, time_updated, data from session_part "
        "where session_id = ? order by time_created, ordinal",
        (sid,),
    ).fetchall()
    result = []
    for row in rows:
        try:
            data = json.loads(row["data"])
        except Exception:  # noqa: BLE001
            data = {}
        result.append(
            {
                "id": f"{row['message_id']}:{row['ordinal']}",
                "type": str(data.get("type") or row["type"] or "unknown"),
                "time_created": row["time_created"],
                "data": data,
            }
        )
    return result


def _part_rows_v1(con: sqlite3.Connection, sid: str) -> list[dict[str, Any]]:
    rows = con.execute(
        "select id, time_created, data from part where session_id = ? order by time_created",
        (sid,),
    ).fetchall()
    result = []
    for row in rows:
        try:
            data = json.loads(row["data"])
        except Exception:  # noqa: BLE001
            data = {}
        result.append(
            {
                "id": row["id"],
                "type": str(data.get("type") or "unknown"),
                "time_created": row["time_created"],
                "data": data,
            }
        )
    return result


def _summarize_session(
    con: sqlite3.Connection,
    session: dict[str, Any],
    *,
    schema: str,
    timeline: bool = False,
) -> dict[str, Any]:
    sid = session["id"]
    if schema == "session_v2":
        raw_messages = _message_rows_v2(con, sid)
        raw_parts = _part_rows_v2(con, sid)
    else:
        raw_messages = _message_rows_v1(con, sid)
        raw_parts = _part_rows_v1(con, sid)

    role_counts: Counter[str] = Counter()
    model_costs: dict[str, float] = defaultdict(float)
    model_calls: Counter[str] = Counter()
    message_cost = 0.0
    message_tokens = Counter()
    for item in raw_messages:
        data = item["data"]
        role = str(item["role"] or "unknown")
        role_counts[role] += 1
        cost = float(data.get("cost") or 0.0)
        message_cost += cost
        model_raw = data.get("model")
        if isinstance(model_raw, dict):
            provider = model_raw.get("providerID") or data.get("providerID") or ""
            model_id = model_raw.get("id") or data.get("modelID") or ""
        else:
            provider = data.get("providerID") or ""
            model_id = data.get("modelID") or ""
        if provider or model_id:
            model_name = f"{provider}/{model_id}".strip("/")
            model_costs[model_name] += cost
            model_calls[model_name] += 1
        tokens = data.get("tokens") or {}
        if isinstance(tokens, dict):
            for key in ("total", "input", "output", "reasoning"):
                message_tokens[key] += int(tokens.get(key) or 0)
            cache = tokens.get("cache") or {}
            if isinstance(cache, dict):
                message_tokens["cache_read"] += int(cache.get("read") or 0)
                message_tokens["cache_write"] += int(cache.get("write") or 0)

    part_types: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    tool_statuses: Counter[str] = Counter()
    tool_status_by_name: dict[str, Counter[str]] = defaultdict(Counter)
    tool_errors: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    for row in raw_parts:
        data = row["data"]
        part_type = str(row["type"] or data.get("type") or "unknown")
        part_types[part_type] += 1
        if part_type != "tool":
            continue
        name = str(data.get("name") or data.get("tool") or "unknown")
        state = data.get("state") or {}
        if not isinstance(state, dict):
            state = {}
        status = str(state.get("status") or "unknown")
        tool_counts[name] += 1
        tool_statuses[status] += 1
        tool_status_by_name[name][status] += 1
        time_info = state.get("time") or data.get("time") or {}
        if not isinstance(time_info, dict):
            time_info = {}
        start_ms = time_info.get("ran") or time_info.get("start") or time_info.get("created")
        end_ms = time_info.get("completed") or time_info.get("end")
        duration_ms = (
            max(0, int(end_ms) - int(start_ms))
            if start_ms is not None and end_ms is not None
            else None
        )
        title = state.get("title")
        input_data = state.get("input") or {}
        input_summary = ""
        if isinstance(input_data, dict):
            for key in ("command", "filePath", "file_path", "path", "pattern", "query", "description"):
                if input_data.get(key):
                    input_summary = str(input_data[key])
                    break
            if not input_summary:
                input_summary = json.dumps(input_data, ensure_ascii=False)[:160]
        event = {
            "time": _iso_time(row["time_created"]),
            "session_id": sid,
            "session_title": session.get("title") or "",
            "tool": name,
            "status": status,
            "duration_ms": duration_ms,
            "title": str(title) if title else "",
            "input_summary": input_summary[:200],
        }
        if timeline:
            events.append(event)
        if status == "error":
            tool_errors.append(event)

    created = session.get("time_created")
    updated = session.get("time_updated")
    duration_s = (
        round(max(0, int(updated) - int(created)) / 1000.0, 2)
        if created and updated
        else None
    )
    model_display = _parse_model(session.get("model"))
    token_categories = {
        "input": int(message_tokens.get("input") or session.get("tokens_input") or 0),
        "output": int(message_tokens.get("output") or session.get("tokens_output") or 0),
        "reasoning": int(message_tokens.get("reasoning") or session.get("tokens_reasoning") or 0),
        "cache_read": int(
            message_tokens.get("cache_read") or session.get("tokens_cache_read") or 0
        ),
        "cache_write": int(
            message_tokens.get("cache_write") or session.get("tokens_cache_write") or 0
        ),
    }
    breakdown = _cost_breakdown(model_display or next(iter(model_calls), ""), token_categories)
    return {
        "id": sid,
        "schema": schema,
        "title": session.get("title") or "",
        "parent_id": session.get("parent_id"),
        "directory": session.get("directory") or "",
        "agent": session.get("agent") or "",
        "model": model_display,
        "created_at": _iso_time(created),
        "updated_at": _iso_time(updated),
        "duration_seconds": duration_s,
        "cost_usd": round(float(session.get("cost") or 0.0), 8),
        "message_cost_sum_usd": round(message_cost, 8),
        "cost_breakdown_usd": breakdown,
        "tokens_input": int(session.get("tokens_input") or 0),
        "tokens_output": int(session.get("tokens_output") or 0),
        "tokens_reasoning": int(session.get("tokens_reasoning") or 0),
        "tokens_cache_read": int(session.get("tokens_cache_read") or 0),
        "tokens_cache_write": int(session.get("tokens_cache_write") or 0),
        "message_tokens_sum": dict(message_tokens),
        "messages": {
            "total": len(raw_messages),
            "by_role": dict(role_counts),
            "prompts": role_counts.get("user", 0),
            "assistant": role_counts.get("assistant", 0),
        },
        "parts": {
            "total": len(raw_parts),
            "by_type": dict(part_types),
            "compactions": part_types.get("compaction", 0),
        },
        "models": {
            "calls": dict(model_calls),
            "cost_usd": {key: round(value, 8) for key, value in model_costs.items()},
        },
        "tools": {
            "total_calls": sum(tool_counts.values()),
            "by_name": dict(tool_counts),
            "by_status": dict(tool_statuses),
            "status_by_name": {key: dict(value) for key, value in tool_status_by_name.items()},
            "errors": tool_errors,
        },
        "timeline": events,
    }


def _collect_tree(
    con: sqlite3.Connection,
    root: dict[str, Any],
    root_schema: str,
    include_children: bool,
    tables: set[str],
) -> list[tuple[dict[str, Any], str]]:
    items: list[tuple[dict[str, Any], str]] = [(root, root_schema)]
    if include_children:
        for sid in _children_ids(con, root["id"], tables):
            row, schema = _load_session(con, sid, tables)
            items.append((row, schema))
    return items


def _rollup(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {
        "session_count": len(sessions),
        "child_session_count": max(0, len(sessions) - 1),
        "cost_usd": 0.0,
        "tokens_input": 0,
        "tokens_output": 0,
        "tokens_reasoning": 0,
        "tokens_cache_read": 0,
        "tokens_cache_write": 0,
        "messages": 0,
        "prompts": 0,
        "assistant_messages": 0,
        "tool_calls": 0,
        "tool_errors": 0,
        "compactions": 0,
        "cost_breakdown_usd": {
            "uncached_input_usd": 0.0,
            "output_usd": 0.0,
            "reasoning_usd": 0.0,
            "cache_read_usd": 0.0,
            "cache_write_usd": 0.0,
            "calculated_total_usd": 0.0,
            "unallocated_usd": 0.0,
        },
    }
    for item in sessions:
        declared = float(item.get("cost_usd") or 0.0)
        totals["cost_usd"] += declared
        breakdown = item.get("cost_breakdown_usd")
        if breakdown:
            for key in (
                "uncached_input_usd",
                "output_usd",
                "reasoning_usd",
                "cache_read_usd",
                "cache_write_usd",
                "calculated_total_usd",
            ):
                totals["cost_breakdown_usd"][key] += float(breakdown.get(key) or 0.0)
        else:
            totals["cost_breakdown_usd"]["unallocated_usd"] += declared
        for key in (
            "tokens_input",
            "tokens_output",
            "tokens_reasoning",
            "tokens_cache_read",
            "tokens_cache_write",
        ):
            totals[key] += int(item.get(key) or 0)
        totals["messages"] += int(item["messages"]["total"])
        totals["prompts"] += int(item["messages"]["prompts"])
        totals["assistant_messages"] += int(item["messages"]["assistant"])
        totals["tool_calls"] += int(item["tools"]["total_calls"])
        totals["tool_errors"] += len(item["tools"]["errors"])
        totals["compactions"] += int(item["parts"]["compactions"])
    totals["cost_usd"] = round(totals["cost_usd"], 8)
    totals["cost_breakdown_usd"] = {
        key: round(float(value), 8)
        for key, value in totals["cost_breakdown_usd"].items()
    }
    return totals


def _print_summary(report: dict[str, Any]) -> None:
    root = report["root"]
    print("OpenCode session report (cost currency: USD, matching `opencode stats`)")
    print(f"root: {root['id']} | {root['title']} | schema={root['schema']}")
    print(
        f"directory: {root['directory']} | agent: {root['agent']} | model: {root['model']} | "
        f"time: {root['created_at']} -> {root['updated_at']} ({root['duration_seconds']}s)"
    )
    totals = report["totals"]
    print(
        f"tree: {totals['session_count']} session(s), {totals['child_session_count']} child | "
        f"cost ${totals['cost_usd']:.6f} | tokens in={totals['tokens_input']} out={totals['tokens_output']} "
        f"reasoning={totals['tokens_reasoning']} cache_read={totals['tokens_cache_read']}"
    )
    print(
        f"process: messages={totals['messages']} prompts={totals['prompts']} assistant={totals['assistant_messages']} | "
        f"tool_calls={totals['tool_calls']} tool_errors={totals['tool_errors']} compactions={totals['compactions']}"
    )
    breakdown = totals.get("cost_breakdown_usd") or {}
    if breakdown and (breakdown.get("calculated_total_usd") or breakdown.get("unallocated_usd")):
        print(
            "cost breakdown: "
            f"uncached_input=${breakdown.get('uncached_input_usd', 0):.6f} | "
            f"output=${breakdown.get('output_usd', 0):.6f} | "
            f"reasoning=${breakdown.get('reasoning_usd', 0):.6f} | "
            f"cache_read=${breakdown.get('cache_read_usd', 0):.6f} | "
            f"cache_write=${breakdown.get('cache_write_usd', 0):.6f} | "
            f"unallocated=${breakdown.get('unallocated_usd', 0):.6f}"
        )
    for item in report["sessions"]:
        print("")
        print(
            f"- {item['id']} | {item['title']} | parent={item['parent_id']} | "
            f"${item['cost_usd']:.6f} | in={item['tokens_input']} out={item['tokens_output']} "
            f"reasoning={item['tokens_reasoning']}"
        )
        print(
            f"  messages={item['messages']['total']} prompts={item['messages']['prompts']} "
            f"assistant={item['messages']['assistant']} | "
            f"tools={item['tools']['total_calls']} {item['tools']['by_name']} "
            f"status={item['tools']['by_status']} | compactions={item['parts']['compactions']}"
        )
        models = item.get("models") or {}
        if models.get("calls"):
            print(f"  models={models['calls']} costs={models['cost_usd']}")
        bd = item.get("cost_breakdown_usd")
        if bd:
            print(
                "  cost breakdown: "
                f"input=${bd.get('uncached_input_usd', 0):.6f} "
                f"output=${bd.get('output_usd', 0):.6f} "
                f"reasoning=${bd.get('reasoning_usd', 0):.6f} "
                f"cache_read=${bd.get('cache_read_usd', 0):.6f} "
                f"calculated=${bd.get('calculated_total_usd', 0):.6f}"
            )
    if report.get("timeline"):
        print(f"\nTimeline ({len(report['timeline'])} tool calls):")
        for event in report["timeline"]:
            print(
                f"  {event['time']} [{event['session_id']}] {event['tool']} "
                f"{event['status']} {event['duration_ms']}ms | "
                f"{event['title'] or event['input_summary']}".rstrip()
            )


def _list_sessions(
    con: sqlite3.Connection,
    directory: str | None,
    limit: int,
    all_projects: bool,
    tables: set[str],
) -> None:
    normalized = (directory or "").replace("\\", "/").rstrip("/")
    items: list[dict[str, Any]] = []
    for table in ("session_v2", "session"):
        if table not in tables:
            continue
        columns = {
            row["name"] for row in con.execute(f"pragma table_info({table})").fetchall()
        }
        select = [
            "id",
            "title",
            "directory",
            "parent_id",
            "cost",
            "tokens_input",
            "tokens_output",
            "tokens_reasoning",
            "time_updated",
        ]
        if "agent" in columns:
            select.append("agent")
        if "model" in columns:
            select.append("model")
        rows = con.execute(
            f"select {', '.join(select)} from {table} where parent_id is null"
        ).fetchall()
        for row in rows:
            item = dict(row)
            item["schema"] = table
            item["children"] = len(_children_ids(con, item["id"], tables))
            if directory and not all_projects:
                if str(item.get("directory") or "").replace("\\", "/").rstrip("/") != normalized:
                    continue
            items.append(item)
    # deduplicate by id, keep newest copy
    by_id: dict[str, dict[str, Any]] = {}
    for item in items:
        previous = by_id.get(item["id"])
        if previous is None or int(item.get("time_updated") or 0) >= int(previous.get("time_updated") or 0):
            by_id[item["id"]] = item
    ordered = sorted(by_id.values(), key=lambda item: int(item.get("time_updated") or 0), reverse=True)
    for item in ordered[: max(0, limit)]:
        print(
            f"{item['id']} | {_iso_time(item['time_updated'])} | ${float(item['cost'] or 0):.6f} | "
            f"children={item['children']} | in={item['tokens_input']} out={item['tokens_output']} "
            f"reasoning={item['tokens_reasoning']} | {item['directory']} | {item['title']}"
        )


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description="Read-only OpenCode session process/cost/token statistics")
    parser.add_argument("--db", default=None, help="opencode.db 路径（默认自动发现）")
    parser.add_argument("--session", default=None, help="会话 ID（ses_...）")
    parser.add_argument("--latest", action="store_true", help="统计当前目录最近更新的顶层会话")
    parser.add_argument("--list", action="store_true", help="列出会话，不统计详情")
    parser.add_argument("--all-projects", action="store_true", help="--list 时不过滤当前目录")
    parser.add_argument("--directory", default=None, help="按项目目录过滤/选择最近会话，默认当前目录")
    parser.add_argument("--limit", type=int, default=20, help="--list 显示数量")
    parser.add_argument("--no-children", action="store_true", help="不聚合子会话（subagent）")
    parser.add_argument("--timeline", action="store_true", help="输出工具调用时间线")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--out", default=None, help="同时写入 JSON 文件")
    args = parser.parse_args(argv)

    db_path = Path(args.db) if args.db else _default_db()
    if not db_path.is_file():
        print(f"找不到 OpenCode 数据库: {db_path}", file=sys.stderr)
        return 2
    directory = args.directory or os.getcwd()
    con = _connect(db_path)
    tables = _tables(con)
    try:
        if args.list or (not args.session and not args.latest):
            _list_sessions(con, directory, args.limit, args.all_projects, tables)
            return 0

        if args.session:
            root_row, root_schema = _load_session(con, args.session, tables)
        else:
            normalized = directory.replace("\\", "/").rstrip("/")
            candidates: list[tuple[int, str]] = []
            for table in ("session_v2", "session"):
                if table not in tables:
                    continue
                rows = con.execute(
                    f"select id, time_updated from {table} where parent_id is null",
                ).fetchall()
                for row in rows:
                    current = con.execute(f"select directory from {table} where id = ?", (row["id"],)).fetchone()
                    if current and str(current["directory"] or "").replace("\\", "/").rstrip("/") == normalized:
                        candidates.append((int(row["time_updated"] or 0), row["id"]))
            if not candidates:
                print(f"当前目录没有会话: {directory}", file=sys.stderr)
                return 1
            candidates.sort(reverse=True)
            root_row, root_schema = _load_session(con, candidates[0][1], tables)

        tree_items = _collect_tree(con, root_row, root_schema, not args.no_children, tables)
        sessions = [
            _summarize_session(con, session, schema=schema, timeline=args.timeline)
            for session, schema in tree_items
        ]
        report = {
            "db": str(db_path),
            "currency": "USD",
            "root": sessions[0],
            "sessions": sessions,
            "totals": _rollup(sessions),
            "timeline": sorted(
                [event for item in sessions for event in item.get("timeline", [])],
                key=lambda event: event.get("time") or "",
            ),
        }
        payload = json.dumps(report, ensure_ascii=False, indent=2, default=str)
        if args.out:
            Path(args.out).write_text(payload + "\n", encoding="utf-8")
        if args.json:
            print(payload)
        else:
            _print_summary(report)
        return 0
    finally:
        con.close()


if __name__ == "__main__":
    raise SystemExit(main())
