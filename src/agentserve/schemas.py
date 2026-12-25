"""The part of the OpenAI chat API that this server understands."""

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentserve.chat import Message, Opening


class FunctionSpec(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class Tool(BaseModel):
    type: Literal["function"] = "function"
    function: FunctionSpec


class FunctionCall(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str = ""
    type: Literal["function"] = "function"
    function: FunctionCall


class Generation(BaseModel):
    """An extension: the exact tokens of a reply, to be sent back with the next turn."""

    opening: Opening
    token_ids: list[int]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    generation: Generation | None = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    """`prompt_cache_key` names the conversation, so a held cache can be matched to it.

    `generation` and `fixed_length` are extensions. The first returns token ids with the
    reply; the second ignores the end token and is meant for load tests.
    """

    model: str = ""
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = Field(default=0, ge=0, le=2**31)
    stream: bool = False
    stream_options: StreamOptions = StreamOptions()
    tools: list[Tool] = Field(default_factory=list)
    tool_choice: Literal["auto", "none", "required"] = "auto"
    prompt_cache_key: str | None = Field(default=None, max_length=200)
    return_generation: bool = False
    fixed_length: bool = False
    n: Literal[1] = 1
    stop: None = None
    logprobs: Literal[False] | None = None

    @property
    def opening(self) -> Opening:
        """The model has to be told whether to write a call or an answer.

        It was trained to call a tool after a request and to answer after a tool result.
        """
        if not self.tools or self.tool_choice == "none":
            return "<|answer|>"
        if self.tool_choice == "required" or self.messages[-1].role == "user":
            return "<|call|>"
        return "<|answer|>"

    def conversation(self) -> list[Message]:
        """Tool names go in front of the system text, where the model expects them."""
        names = " ".join(tool.function.name for tool in self.tools)
        messages = [_message(message) for message in self.messages]
        if names:
            first = messages[0]
            if first.role == "system":
                messages[0] = Message("system", f"{names} {first.text}".rstrip())
            else:
                messages.insert(0, Message("system", names))
        return messages


def _message(message: ChatMessage) -> Message:
    text = message.content or ""
    if message.role != "assistant":
        return Message(message.role, text)
    if message.generation is not None:
        given = message.generation
        return Message("assistant", text, tuple(given.token_ids), given.opening)
    if message.tool_calls:
        call = message.tool_calls[0].function
        return Message("assistant", call_text(call.name, call.arguments), opening="<|call|>")
    return Message("assistant", text)


def call_text(name: str, arguments: str) -> str:
    """The compact JSON form that the model writes itself."""
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        parsed = arguments
    return json.dumps({"name": name, "arguments": parsed}, separators=(",", ":"))


def parse_call(text: str, tools: list[Tool]) -> FunctionCall | None:
    """Read model output as a call to one of the offered tools, or return None."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("arguments"), dict):
        return None
    if data.get("name") not in {tool.function.name for tool in tools}:
        return None
    arguments = json.dumps(data["arguments"], separators=(",", ":"))
    return FunctionCall(name=data["name"], arguments=arguments)
