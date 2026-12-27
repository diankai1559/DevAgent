from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from devagent.llm import DeepSeekChatOpenAI


def _llm() -> DeepSeekChatOpenAI:
    return DeepSeekChatOpenAI(
        model="deepseek-flash",
        api_key="test-key",
        base_url="http://127.0.0.1:9",
    )


def test_reasoning_content_is_serialized_back_for_assistant_history():
    llm = _llm()
    ai = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "read_file",
                "args": {"path": "a.py"},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
        additional_kwargs={"reasoning_content": "think before reading"},
    )
    payload = llm._get_request_payload(
        [
            HumanMessage(content="hi"),
            ai,
            ToolMessage(content="ok", tool_call_id="call_1", name="read_file"),
            HumanMessage(content="next"),
        ]
    )
    assistant = next(message for message in payload["messages"] if message["role"] == "assistant")
    assert assistant["reasoning_content"] == "think before reading"
    assert assistant["tool_calls"][0]["id"] == "call_1"


def test_create_chat_result_captures_deepseek_reasoning_content():
    llm = _llm()
    response = {
        "id": "chatcmpl-test",
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "deepseek thinking",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": "{}"},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    result = llm._create_chat_result(response)
    message = result.generations[0].message
    assert message.additional_kwargs["reasoning_content"] == "deepseek thinking"
