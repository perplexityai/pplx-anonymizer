"""Explicit adapters for canonical training documents and production request exports."""

from collections.abc import Mapping

import meteorjson as orjson
from pydantic import JsonValue, TypeAdapter

from pii_mask.models import Function, Message, ToolCall, Trajectory

JSON = TypeAdapter(JsonValue)


def mapping(value: JsonValue) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object")
    return value


def sequence(value: JsonValue) -> list[JsonValue]:
    if not isinstance(value, list):
        raise TypeError("Expected a JSON array")
    return value


def text(value: JsonValue) -> str:
    if not isinstance(value, str):
        raise TypeError("Expected text; binary/unknown blocks are unsupported")
    return value


def canonical(row: Mapping[str, JsonValue]) -> Trajectory:
    messages: list[Message] = []
    for raw in sequence(row.get("messages")):
        message = dict(mapping(raw))
        if "reasoning" in message:
            if "reasoning_content" in message:
                raise ValueError("Ambiguous reasoning fields")
            message["reasoning_content"] = "\n".join(
                text(item) for item in sequence(message.pop("reasoning"))
            )
        calls: list[ToolCall] = []
        for raw_call in sequence(message.pop("tool_calls", [])):
            call = mapping(raw_call)
            if "function" in call:
                calls.append(ToolCall.model_validate(call))
            else:
                calls.append(
                    ToolCall(
                        id=text(call.get("id")),
                        function=Function(
                            name=text(call.get("name")),
                            arguments=orjson.dumps(call.get("arguments")).decode(),
                        ),
                    )
                )
        parsed = Message.model_validate(message)
        messages.append(parsed.model_copy(update={"tool_calls": tuple(calls)}))
    return Trajectory(
        sample_id=text(row.get("sample_id", row.get("id"))),
        messages=tuple(messages),
        tools=tuple(mapping(tool) for tool in sequence(row.get("tools", []))),
    )


def production(row: Mapping[str, JsonValue]) -> Trajectory:
    conversation = mapping(row.get("conversation"))
    messages: list[Message] = []
    for block in sequence(conversation.get("system", [])):
        value = mapping(block)
        if value.get("type") != "text":
            raise ValueError("Unsupported production system block")
        messages.append(Message(role="system", content=text(value.get("text"))))
    raw_messages = list(sequence(conversation.get("messages", [])))
    answer = row.get("generated_answer")
    if answer:
        raw_messages.append({"role": "Assistant", "content": answer})
    for raw in raw_messages:
        message = mapping(raw)
        role = text(message.get("role")).lower()
        if role not in {"assistant", "user", "system", "developer"}:
            raise ValueError("Unsupported production role")
        content: list[str] = []
        reasoning: list[str] = []
        calls: list[ToolCall] = []
        for raw_block in sequence(message.get("content")):
            block = mapping(raw_block)
            kind = block.get("type")
            if kind == "text":
                value = text(block.get("text"))
                if role == "assistant":
                    content.append(value)
                else:
                    messages.append(
                        Message.model_validate({"role": role, "content": value})
                    )
            elif kind == "thinking" and role == "assistant":
                reasoning.append(
                    text(block.get("reasoning_content") or block.get("text"))
                )
            elif kind == "tool_use" and role == "assistant":
                arguments = text(block.get("input_json"))
                JSON.validate_json(arguments)
                calls.append(
                    ToolCall(
                        id=text(block.get("tool_use_id")),
                        function=Function(
                            name=text(block.get("name")), arguments=arguments
                        ),
                    )
                )
            elif kind == "tool_result" and role == "user":
                value = block.get("content") or block.get("text") or ""
                if isinstance(value, list):
                    parts: list[str] = []
                    for part in value:
                        item = mapping(part)
                        if item.get("type") != "text":
                            raise ValueError("Nontext tool result")
                        parts.append(text(item.get("text")))
                    value = "\n".join(parts)
                messages.append(
                    Message(
                        role="tool",
                        tool_call_id=text(block.get("tool_use_id")),
                        content=text(value),
                    )
                )
            else:
                raise ValueError("Unsupported production content block")
        if role == "assistant":
            messages.append(
                Message(
                    role="assistant",
                    content="\n\n".join(content) or None,
                    reasoning_content="\n".join(reasoning) or None,
                    tool_calls=tuple(calls),
                )
            )
    tools: list[dict[str, JsonValue]] = []
    for raw in sequence(row.get("tool_definitions", [])):
        tool = mapping(raw)
        parameters = tool.get("parameters_json") or "{}"
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": text(tool.get("name")),
                    "description": text(tool.get("description") or ""),
                    "parameters": JSON.validate_json(text(parameters)),
                },
            }
        )
    native = mapping(row.get("native_tool_args") or {}).get("tools")
    match native:
        case str():
            tools = native_tools(JSON.validate_json(native))
        case list():
            tools = native_tools(native)
        case None:
            pass
        case _:
            raise ValueError("Unsupported native tool schema")
    return Trajectory(
        sample_id=text(row.get("session_id", row.get("id"))),
        messages=tuple(messages),
        tools=tuple(tools),
    )


def native_tools(value: JsonValue) -> list[dict[str, JsonValue]]:
    tools: list[dict[str, JsonValue]] = []
    for raw in sequence(value):
        match mapping(raw):
            case {"type": "function", "function": dict()} as tool:
                tools.append(tool)
            case {"type": "function", "name": str() as name, **function}:
                tools.append(
                    {"type": "function", "function": {"name": name, **function}}
                )
            case {
                "name": str() as name,
                "input_schema": (str() | dict()) as schema,
                **function,
            }:
                match bool(function.keys() & {"parameters", "type", "function"}):
                    case True:
                        raise ValueError("Ambiguous native tool schema or discriminator")
                parameters: JsonValue = schema
                match schema:
                    case str():
                        parameters = mapping(JSON.validate_json(schema))
                tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": name,
                            "parameters": parameters,
                            **function,
                        },
                    }
                )
            case _:
                raise ValueError("Unsupported native tool schema")
    return tools
