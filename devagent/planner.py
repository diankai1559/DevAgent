from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from .logging_utils import to_json
from .models import ExecutionPlan, RequirementAnchor, RequirementDraft
from .prompts import PLANNER_REVISION_SYSTEM_PROMPT, PLANNER_SYSTEM_PROMPT
from .state_machine import RequirementValidationError, validate_plan


class PlannerError(RuntimeError):
    pass


def _short_error(exc: Exception, limit: int = 1500) -> str:
    message = f"{type(exc).__name__}: {exc}"
    return message if len(message) <= limit else message[:limit] + "…"


class Planner:
    def __init__(self, llm: Any, *, max_attempts: int = 3) -> None:
        self.llm = llm
        self.max_attempts = max_attempts

    def draft(self, user_request: str, feedback: str | None = None) -> RequirementDraft:
        request = user_request.strip()
        if not request:
            raise PlannerError("用户请求不能为空")
        human_parts = [f"<user_request>\n{request}\n</user_request>"]
        if feedback:
            human_parts.append(f"<feedback>\n{feedback.strip()}\n</feedback>")
        human_parts.append("请生成完整的需求草案（需求锚点 + 执行计划）。")
        messages: list[Any] = [SystemMessage(content=PLANNER_SYSTEM_PROMPT), HumanMessage(content="\n\n".join(human_parts))]
        structured = self.llm.with_structured_output(RequirementDraft, method="function_calling")
        last_error = "未知错误"
        for _ in range(self.max_attempts):
            try:
                draft = structured.invoke(messages)
                if draft is None:
                    raise RequirementValidationError("模型未返回结构化需求草案")
                plan = draft.plan.model_copy(update={"revision": 0, "revision_reason": ""})
                candidate = draft.model_copy(update={"plan": plan})
                validate_plan(candidate.anchor, candidate.plan)
                return candidate
            except Exception as exc:  # noqa: BLE001 - 需要把 API / 校验错误都反馈给模型重试
                last_error = _short_error(exc)
                messages.append(
                    HumanMessage(
                        content=(
                            "上一次输出未通过程序校验，请修正后重新输出完整的结构化需求草案。\n"
                            f"校验错误：{last_error}"
                        )
                    )
                )
        raise PlannerError(f"需求草案生成失败（已重试 {self.max_attempts} 次）：{last_error}")

    def revise_plan(
        self,
        anchor: RequirementAnchor,
        current_plan: ExecutionPlan,
        *,
        reason: str,
        target_stage_id: str,
        recent_failures: list[dict[str, Any]] | None = None,
    ) -> ExecutionPlan:
        payload = {
            "immutable_requirement_anchor": anchor.model_dump(mode="json"),
            "current_plan": current_plan.model_dump(mode="json"),
            "revision_reason": reason,
            "rollback_target_stage_id": target_stage_id,
            "recent_test_failures": recent_failures or [],
        }
        human = (
            "<revision_input>\n"
            + to_json(payload, indent=2)
            + "\n</revision_input>\n\n"
            "请只修订执行计划（结构总览、验收标准总览、阶段、任务、交付物、验收标准），"
            "返回完整的新 ExecutionPlan。需求锚点不可修改。"
        )
        messages: list[Any] = [SystemMessage(content=PLANNER_REVISION_SYSTEM_PROMPT), HumanMessage(content=human)]
        structured = self.llm.with_structured_output(ExecutionPlan, method="function_calling")
        last_error = "未知错误"
        for _ in range(self.max_attempts):
            try:
                revised = structured.invoke(messages)
                if revised is None:
                    raise RequirementValidationError("模型未返回结构化执行计划")
                validate_plan(anchor, revised)
                return revised
            except Exception as exc:  # noqa: BLE001
                last_error = _short_error(exc)
                messages.append(
                    HumanMessage(
                        content=(
                            "上一次输出未通过程序校验，请修正后重新输出完整的新 ExecutionPlan。\n"
                            f"校验错误：{last_error}"
                        )
                    )
                )
        raise PlannerError(f"计划修订失败（已重试 {self.max_attempts} 次）：{last_error}")
