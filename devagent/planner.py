from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from .logging_utils import to_json
from .models import AnchorDraft, ExecutionPlan, RequirementAnchor, RequirementDraft
from .prompts import (
    PLANNER_ANCHOR_SYSTEM_PROMPT,
    PLANNER_PLAN_SYSTEM_PROMPT,
    PLANNER_REVISION_SYSTEM_PROMPT,
    render_scenario_facts,
)
from .state_machine import RequirementValidationError, validate_anchor, validate_plan


class PlannerError(RuntimeError):
    pass


def _short_error(exc: Exception, limit: int = 1500) -> str:
    message = f"{type(exc).__name__}: {exc}"
    return message if len(message) <= limit else message[:limit] + "…"


class Planner:
    def __init__(
        self,
        llm: Any,
        *,
        max_attempts: int = 3,
        metrics: Any | None = None,
        scenario_facts: dict[str, Any] | None = None,
    ) -> None:
        self.llm = llm
        self.max_attempts = max_attempts
        self.metrics = metrics
        self.scenario_facts = scenario_facts

    def _invoke(
        self,
        schema: type[Any],
        messages: list[Any],
        *,
        actor: str,
        stage_id: str,
        plan_revision: int | None = None,
        attempt: int = 1,
    ) -> Any:
        tool_name = convert_to_openai_tool(schema)["function"]["name"]
        llm = self.llm
        if attempt > 1 and hasattr(llm, "model_copy"):
            try:
                llm = llm.model_copy(
                    update={"temperature": min(0.6, 0.2 * (attempt - 1))}
                )
            except Exception:  # noqa: BLE001
                llm = self.llm
        bound = llm.bind_tools([schema], tool_choice=tool_name, parallel_tool_calls=False)
        invoke_config: dict[str, Any] = {}
        if self.metrics is not None:
            invoke_config["callbacks"] = [
                self.metrics.callback(actor=actor, stage_id=stage_id, plan_revision=plan_revision)
            ]
        aggregated = None
        stream_chunks = 0
        raw_calls: dict[int, dict[str, str]] = {}
        content_parts: list[str] = []
        for chunk in bound.stream(messages, config=invoke_config or None):
            stream_chunks += 1
            aggregated = chunk if aggregated is None else aggregated + chunk
            for piece in getattr(chunk, "content", "") or []:
                if isinstance(piece, str):
                    content_parts.append(piece)
            for call_chunk in getattr(chunk, "tool_call_chunks", None) or []:
                if not isinstance(call_chunk, dict):
                    continue
                index = int(call_chunk.get("index") or 0)
                slot = raw_calls.setdefault(index, {"name": "", "args": "", "id": ""})
                name_part = call_chunk.get("name")
                if name_part:
                    slot["name"] += str(name_part)
                args_part = call_chunk.get("args")
                if args_part:
                    slot["args"] += str(args_part)
                id_part = call_chunk.get("id")
                if id_part:
                    slot["id"] = str(id_part)
        if aggregated is None:
            return None
        tool_calls = getattr(aggregated, "tool_calls", None) or []
        matched = next(
            (call for call in tool_calls if call.get("name") == tool_name),
            None,
        )
        raw_args: Any = None
        if matched is not None:
            raw_args = matched.get("args")
        else:
            # 流式聚合偶尔会丢失 tool_calls 视图，直接从原始 tool_call_chunks 重组参数字符串。
            for _index, slot in sorted(raw_calls.items()):
                if slot["name"] == tool_name:
                    raw_args = slot["args"]
                    break
        if raw_args is None:
            finish_reason = (getattr(aggregated, "response_metadata", None) or {}).get("finish_reason")
            content_preview = "".join(content_parts).strip().replace("\n", " ")[:200]
            names = [slot["name"] for slot in raw_calls.values() if slot["name"]]
            raise RequirementValidationError(
                f"模型未返回结构化输出工具调用：{tool_name}"
                f"（chunks={stream_chunks}, finish_reason={finish_reason}, "
                f"tool_names={names}, content={content_preview!r}）"
            )
        args = raw_args
        if isinstance(args, str):
            if not args.strip():
                args = {}
            else:
                try:
                    args = json.loads(args)
                except json.JSONDecodeError as exc:
                    preview_start = max(0, exc.pos - 80)
                    preview_end = min(len(args), exc.pos + 80)
                    raise RequirementValidationError(
                        f"结构化输出 {tool_name} 的 JSON 解析失败：{exc.msg}"
                        f"（pos={exc.pos}/{len(args)}，片段={args[preview_start:preview_end]!r}）"
                    ) from exc
        if not isinstance(args, dict):
            raise RequirementValidationError(f"结构化输出参数不是对象：{tool_name}")
        return schema.model_validate(args)

    def draft(self, user_request: str, feedback: str | None = None) -> RequirementDraft:
        request = user_request.strip()
        if not request:
            raise PlannerError("用户请求不能为空")
        # Step 1: anchor only (small output, easier to keep JSON complete)
        anchor_parts = [f"<user_request>\n{request}\n</user_request>"]
        if feedback:
            anchor_parts.append(f"<feedback>\n{feedback.strip()}\n</feedback>")
        facts_text = render_scenario_facts(self.scenario_facts)
        if facts_text:
            anchor_parts.append(facts_text)
        anchor_parts.append(
            "请只生成需求锚点草案 AnchorDraft（anchor + assumptions + open_questions），"
            "不要生成阶段计划；必须实际调用 AnchorDraft 工具。"
        )
        anchor_messages: list[Any] = [
            SystemMessage(content=PLANNER_ANCHOR_SYSTEM_PROMPT),
            HumanMessage(content="\n\n".join(anchor_parts)),
        ]
        anchor_draft: AnchorDraft | None = None
        last_error = "未知错误"
        for attempt in range(1, self.max_attempts + 1):
            try:
                anchor_draft = self._invoke(
                    AnchorDraft,
                    anchor_messages,
                    actor="planner_anchor",
                    stage_id="planning",
                    plan_revision=0,
                    attempt=attempt,
                )
                if anchor_draft is None:
                    raise RequirementValidationError("模型未返回结构化需求锚点")
                validate_anchor(anchor_draft.anchor)
                break
            except Exception as exc:  # noqa: BLE001
                last_error = _short_error(exc)
                anchor_draft = None
                anchor_messages.append(
                    HumanMessage(
                        content=(
                            "上一次输出未通过程序校验。请修正后重新生成完整的 AnchorDraft，"
                            "必须实际调用 AnchorDraft 工具并输出完整闭合的合法 JSON，不要只输出文本。\n"
                            f"校验错误：{last_error}"
                        )
                    )
                )
        if anchor_draft is None:
            raise PlannerError(
                f"需求锚点生成失败（已重试 {self.max_attempts} 次）：{last_error}"
            )
        # Step 2: execution plan from the frozen anchor (separate, smaller structured output)
        anchor_json = to_json(anchor_draft.anchor.model_dump(mode="json"), indent=2)
        facts_block = f"\n\n{facts_text}" if facts_text else ""
        plan_human = (
            f"<user_request>\n{request}\n</user_request>\n\n"
            f"<confirmed_anchor>\n{anchor_json}\n</confirmed_anchor>{facts_block}\n\n"
            "请基于以上不可变需求锚点生成完整 ExecutionPlan：结构总览、验收总览、1~5 个阶段"
            "（每阶段 1~5 条验收标准，覆盖全部 R 编号）。verification 保持精炼具体，"
            "确保输出为完整闭合的合法 JSON；必须实际调用 ExecutionPlan 工具。"
        )
        plan_messages: list[Any] = [
            SystemMessage(content=PLANNER_PLAN_SYSTEM_PROMPT),
            HumanMessage(content=plan_human),
        ]
        plan: ExecutionPlan | None = None
        last_error = "未知错误"
        for attempt in range(1, self.max_attempts + 1):
            try:
                plan = self._invoke(
                    ExecutionPlan,
                    plan_messages,
                    actor="planner_plan",
                    stage_id="planning",
                    plan_revision=0,
                    attempt=attempt,
                )
                if plan is None:
                    raise RequirementValidationError("模型未返回结构化执行计划")
                plan = plan.model_copy(update={"revision": 0, "revision_reason": ""})
                validate_plan(anchor_draft.anchor, plan)
                break
            except Exception as exc:  # noqa: BLE001
                last_error = _short_error(exc)
                plan = None
                plan_messages.append(
                    HumanMessage(
                        content=(
                            "上一次输出未通过程序校验。请修正后重新生成完整的 ExecutionPlan，"
                            "必须实际调用 ExecutionPlan 工具并输出完整闭合的合法 JSON；"
                            "如输出过长，请压缩每个 verification 的描述、避免大段内联脚本。\n"
                            f"校验错误：{last_error}"
                        )
                    )
                )
        if plan is None:
            raise PlannerError(
                f"阶段计划生成失败（已重试 {self.max_attempts} 次）：{last_error}"
            )
        return RequirementDraft(
            anchor=anchor_draft.anchor,
            plan=plan,
            assumptions=anchor_draft.assumptions,
            open_questions=anchor_draft.open_questions,
        )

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
        if self.scenario_facts:
            payload["fixed_scenario_facts"] = self.scenario_facts
        human = (
            "<revision_input>\n"
            + to_json(payload, indent=2)
            + "\n</revision_input>\n\n"
            "请只修订执行计划（结构总览、验收标准总览、阶段、任务、交付物、验收标准），"
            "返回完整的新 ExecutionPlan。需求锚点不可修改。"
        )
        messages: list[Any] = [SystemMessage(content=PLANNER_REVISION_SYSTEM_PROMPT), HumanMessage(content=human)]
        last_error = "未知错误"
        for attempt in range(1, self.max_attempts + 1):
            try:
                revised = self._invoke(
                    ExecutionPlan,
                    messages,
                    actor="planner_revision",
                    stage_id=target_stage_id,
                    plan_revision=current_plan.revision + 1,
                    attempt=attempt,
                )
                if revised is None:
                    raise RequirementValidationError("模型未返回结构化执行计划")
                validate_plan(anchor, revised)
                return revised
            except Exception as exc:  # noqa: BLE001
                last_error = _short_error(exc)
                messages.append(
                    HumanMessage(
                        content=(
                            "上一次输出未通过程序校验。请修正后重新生成完整的新 ExecutionPlan，"
                            "必须实际调用结构化输出工具 ExecutionPlan，不要只输出文本或解释。\n"
                            f"校验错误：{last_error}"
                        )
                    )
                )
        raise PlannerError(f"计划修订失败（已重试 {self.max_attempts} 次）：{last_error}")
