from __future__ import annotations

import os

from langchain_openai import ChatOpenAI

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"


class LLMConfigError(RuntimeError):
    pass


def make_llm(
    *,
    model: str | None = None,
    temperature: float = 0.0,
    timeout: float = 150.0,
    max_retries: int = 0,
) -> ChatOpenAI:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError("未设置 DEEPSEEK_API_KEY，无法调用模型")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)
    resolved_model = model or os.environ.get("DEVAGENT_MODEL", DEFAULT_MODEL)
    return ChatOpenAI(
        model=resolved_model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
    )
