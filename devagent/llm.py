from __future__ import annotations

import os
from typing import Any

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"


class LLMConfigError(RuntimeError):
    pass


def _message_key_from_lc(message: Any) -> tuple[str, ...]:
    if isinstance(message, AIMessage):
        tool_ids = tuple(
            str(call.get("id") or "")
            for call in (getattr(message, "tool_calls", None) or [])
            if isinstance(call, dict)
        )
        content = getattr(message, "content", "")
        if isinstance(content, list):
            content = "".join(
                str(block.get("text", "")) if isinstance(block, dict) else str(block)
                for block in content
            )
        return (tool_ids, str(content or "").strip())
    return ()


def _message_key_from_payload(payload: dict[str, Any]) -> tuple[str, ...]:
    tool_ids = tuple(
        str(call.get("id") or "")
        for call in (payload.get("tool_calls") or [])
        if isinstance(call, dict)
    )
    content = payload.get("content")
    if content is None:
        content = ""
    if isinstance(content, list):
        content = "".join(
            str(block.get("text", "")) if isinstance(block, dict) else str(block)
            for block in content
        )
    return (tool_ids, str(content).strip())


class DeepSeekChatOpenAI(ChatOpenAI):
    """ChatOpenAI with DeepSeek thinking-mode reasoning_content round-tripping.

    LangChain's generic OpenAI adapter does not extract DeepSeek's
    `reasoning_content` delta field and does not serialize it on the next
    request.  DeepSeek rejects multi-turn tool calls in thinking mode when that
    field is missing, so we capture it from responses/chunks and re-attach it
    when building the next request payload.
    """

    @staticmethod
    def _extract_response_reasoning(response: Any) -> str | None:
        try:
            if isinstance(response, dict):
                choices = response.get("choices") or []
                if choices:
                    message = choices[0].get("message") or {}
                    value = message.get("reasoning_content")
                    if value is not None:
                        return str(value)
                return None
            choices = getattr(response, "choices", None) or []
            if not choices:
                return None
            message = getattr(choices[0], "message", None)
            if message is None:
                return None
            if hasattr(message, "model_dump"):
                try:
                    dumped = message.model_dump()
                    if isinstance(dumped, dict) and dumped.get("reasoning_content") is not None:
                        return str(dumped["reasoning_content"])
                except Exception:  # noqa: BLE001
                    pass
            value = getattr(message, "reasoning_content", None)
            if value is not None:
                return str(value)
            extra = getattr(message, "model_extra", None) or {}
            if isinstance(extra, dict) and extra.get("reasoning_content") is not None:
                return str(extra["reasoning_content"])
        except Exception:  # noqa: BLE001
            return None
        return None

    @staticmethod
    def _extract_chunk_reasoning(chunk: Any) -> str | None:
        try:
            if not isinstance(chunk, dict):
                if hasattr(chunk, "model_dump"):
                    chunk = chunk.model_dump()
                else:
                    return None
            choices = chunk.get("choices") or []
            if not choices:
                return None
            delta = choices[0].get("delta") or {}
            value = delta.get("reasoning_content")
            if value is None:
                return None
            return str(value)
        except Exception:  # noqa: BLE001
            return None

    def _create_chat_result(self, response: Any, generation_info: dict | None = None):  # noqa: ANN001
        result = super()._create_chat_result(response, generation_info)
        reasoning = self._extract_response_reasoning(response)
        if reasoning is not None:
            for generation in getattr(result, "generations", []) or []:
                message = getattr(generation, "message", None)
                if message is not None and hasattr(message, "additional_kwargs"):
                    message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ):
        result = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if result is None:
            return result
        reasoning = self._extract_chunk_reasoning(chunk)
        if reasoning:
            message = getattr(result, "message", None)
            if message is not None and hasattr(message, "additional_kwargs"):
                existing = str(message.additional_kwargs.get("reasoning_content") or "")
                message.additional_kwargs["reasoning_content"] = existing + reasoning
        return result

    def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict:
        input_messages: list[Any] = []
        try:
            if isinstance(input_, list):
                input_messages = list(input_)
            elif hasattr(input_, "to_messages"):
                input_messages = list(input_.to_messages())
            elif hasattr(self, "_convert_input"):
                converted = self._convert_input(input_)
                input_messages = list(converted.to_messages())
        except Exception:  # noqa: BLE001
            input_messages = []
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        reasoning_entries: list[tuple[tuple[str, ...], str]] = []
        for message in input_messages:
            if getattr(message, "type", None) == "ai":
                reasoning = (getattr(message, "additional_kwargs", None) or {}).get(
                    "reasoning_content"
                )
                if reasoning is not None:
                    reasoning_entries.append((_message_key_from_lc(message), str(reasoning)))
        if not reasoning_entries:
            return payload
        used: set[int] = set()
        for payload_message in payload.get("messages", []) or []:
            if not isinstance(payload_message, dict) or payload_message.get("role") != "assistant":
                continue
            key = _message_key_from_payload(payload_message)
            match_index = next(
                (
                    index
                    for index, (entry_key, _value) in enumerate(reasoning_entries)
                    if index not in used and entry_key == key
                ),
                None,
            )
            if match_index is None:
                match_index = next(
                    (index for index in range(len(reasoning_entries)) if index not in used),
                    None,
                )
            if match_index is not None:
                payload_message["reasoning_content"] = reasoning_entries[match_index][1]
                used.add(match_index)
        return payload


def make_llm(
    *,
    model: str | None = None,
    temperature: float = 0.0,
    timeout: float = 150.0,
    max_retries: int | None = None,
    thinking: str | None = None,
) -> ChatOpenAI:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError("未设置 DEEPSEEK_API_KEY，无法调用模型")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)
    resolved_model = model or os.environ.get("DEVAGENT_MODEL", DEFAULT_MODEL)
    resolved_thinking = thinking or os.environ.get("DEEPSEEK_THINKING")
    resolved_retries = (
        int(os.environ.get("DEEPSEEK_MAX_RETRIES", "2")) if max_retries is None else int(max_retries)
    )
    extra_body: dict[str, Any] | None = None
    if resolved_thinking:
        mode = "enabled" if str(resolved_thinking).lower() in {"1", "true", "on", "enabled"} else "disabled"
        extra_body = {"thinking": {"type": mode}}
    max_input_tokens = int(os.environ.get("DEEPSEEK_MAX_INPUT_TOKENS", "400000"))
    max_output_tokens = int(os.environ.get("DEEPSEEK_MAX_OUTPUT_TOKENS", "393216"))
    return DeepSeekChatOpenAI(
        model=resolved_model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        timeout=timeout,
        max_retries=resolved_retries,
        stream_usage=True,
        extra_body=extra_body,
        profile={
            "max_input_tokens": max_input_tokens,
            "max_output_tokens": max_output_tokens,
        },
    )
