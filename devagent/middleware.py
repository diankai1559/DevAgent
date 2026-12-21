from __future__ import annotations

from langchain.agents.middleware import wrap_model_call
from langchain_core.messages import SystemMessage

from .context import RunContext


def build_anchor_middleware(ctx: RunContext):
    @wrap_model_call(name="program_anchor_and_folding")
    def inject_program_state(request, handler):
        completed = ctx.machine.is_completed
        system_text, stable_prefix, reminder = ctx.compose_prompts()
        projected_messages, folded_in_view = ctx.project_messages(list(request.messages))
        messages = [*projected_messages, SystemMessage(content=reminder)]
        overrides = {
            "system_message": SystemMessage(content=system_text),
            "messages": messages,
        }
        if completed:
            overrides["tools"] = []
            overrides["tool_choice"] = None
        new_request = request.override(**overrides)
        ctx.log_model_injection(
            system_text=system_text,
            stable_prefix=stable_prefix,
            reminder=reminder,
            folded_in_view=folded_in_view,
            completed=completed,
        )
        return handler(new_request)

    return inject_program_state
