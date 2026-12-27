from __future__ import annotations

from langchain.agents.middleware import wrap_model_call
from langchain_core.messages import SystemMessage

from .context import RunContext


def build_anchor_middleware(ctx: RunContext):
    @wrap_model_call(name="program_anchor_injection")
    def inject_program_state(request, handler):
        ctx.check_stop_loss()
        completed = ctx.machine.is_completed
        system_text, stable_prefix = ctx.compose_prompts()
        blocks = ctx.context_prefix_texts()
        messages = [
            SystemMessage(content=blocks["index"]),
            SystemMessage(content=blocks["stage"]),
        ]
        messages.extend(list(request.messages))
        if ctx.deferred_parallel_tool_calls:
            deferred = list(ctx.deferred_parallel_tool_calls)
            ctx.deferred_parallel_tool_calls = []
            messages.append(
                SystemMessage(
                    content=(
                        f"【并行工具调用限流】上一轮有 {len(deferred)} 个工具调用被推迟未执行："
                        + "；".join(deferred)
                        + "。如仍需执行请重新发起。"
                    )
                )
            )
        streak = ctx.read_only_streak()
        if streak >= 10:
            _, missing = ctx.stage_deliverable_status()
            missing_text = "、".join(missing[:6]) if missing else "无（请调用 request_stage_advance）"
            messages.append(
                SystemMessage(
                    content=(
                        f"【程序防循环提醒】已连续 {streak} 次只读工具调用且没有写入或执行命令。"
                        f"缺失交付物：{missing_text}。"
                        "不要重复读取相同文件或范围；立即用 write_file 创建缺失交付物，"
                        "若交付物已完整请调用 request_stage_advance 请求独立验收。"
                    )
                )
            )
        overrides = {
            "system_message": SystemMessage(content=system_text),
            "messages": messages,
        }
        if completed:
            overrides["tools"] = []
            overrides["tool_choice"] = None
        new_request = request.override(**overrides)
        ctx.remember_model_request(system_text=system_text, messages=messages)
        capture = ctx.log_model_injection(
            system_text=system_text,
            stable_prefix=stable_prefix,
            completed=completed,
            messages=messages,
            tools=getattr(new_request, "tools", None),
        )
        try:
            response = handler(new_request)
        except Exception as exc:  # noqa: BLE001
            ctx.record_call_metrics(capture, error=f"{type(exc).__name__}: {exc}")
            raise
        response = ctx.enforce_parallel_tool_limit(response)
        ctx.record_call_metrics(capture, response)
        return response

    return inject_program_state
