"""Provider wire formats for messages and tools. Payloads omit tool fields when unused."""

from collections.abc import Sequence
import json

from miax.neural.text.messages import Message, ToolCall, ToolSpec


def tool_definitions(tools: Sequence[ToolSpec]) -> list[dict]:
    return [{"type": "function", "function": {
        "name": tool.name, "description": tool.description, "parameters": dict(tool.parameters),
    }} for tool in tools]


def ollama_message(message: Message) -> dict:
    wire = {"role": message.role, "content": message.content}
    if message.tool_calls:
        wire["tool_calls"] = [{"function": {"name": call.name, "arguments": dict(call.arguments)}}
                              for call in message.tool_calls]
    if message.role == "tool" and message.name:
        wire["tool_name"] = message.name
    return wire


def openai_message(message: Message) -> dict:
    wire = {"role": message.role, "content": message.content}
    if message.tool_calls:
        wire["tool_calls"] = [{"id": call.id, "type": "function", "function": {
            "name": call.name, "arguments": json.dumps(dict(call.arguments), ensure_ascii=False),
        }} for call in message.tool_calls]
    if message.role == "tool":
        wire["tool_call_id"] = message.tool_call_id
    return wire


def parse_arguments(value) -> dict:
    """Arguments arrive as an object (Ollama) or JSON text (OpenAI). Raise ValueError if invalid."""
    if isinstance(value, str):
        value = json.loads(value) if value.strip() else {}
    if not isinstance(value, dict):
        raise ValueError("Tool arguments must be an object")
    return value


def tool_call(identifier, name, arguments, index: int) -> ToolCall:
    if not isinstance(name, str) or not name:
        raise ValueError("Tool call without a name")
    return ToolCall(identifier if isinstance(identifier, str) and identifier else f"call_{index}", name,
                    parse_arguments(arguments))
