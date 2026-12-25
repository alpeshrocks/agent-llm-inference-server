"""Turn a conversation into token ids.

The layout is the one the 3.4M model was trained on:

    <|tools|>names<|user|>request<|call|>JSON<|end|><|result|>text<|answer|>reply<|end|>

A conversation only ever grows at the end, so every turn is a prefix of the next one.
That property is what makes prefix reuse possible at all.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from agentserve.tokenizer import BPETokenizer

Role = Literal["system", "user", "assistant", "tool"]
Opening = Literal["<|call|>", "<|answer|>"]

_MARKS: dict[Role, str] = {"system": "<|tools|>", "user": "<|user|>", "tool": "<|result|>"}


@dataclass(frozen=True)
class Message:
    """`token_ids` lets a client return a reply exactly as it was generated.

    Encoding the text of a reply again does not always give the same tokens, and one
    different token ends the reusable prefix.
    """

    role: Role
    text: str
    token_ids: tuple[int, ...] | None = None
    opening: Opening = "<|answer|>"


class ChatFormat:
    def __init__(self, tokenizer: BPETokenizer) -> None:
        self.tokenizer = tokenizer
        self.end = tokenizer.special_id("<|end|>")

    def message(self, message: Message) -> list[int]:
        """Text is encoded without control tokens, so a tool result cannot forge a turn."""
        if message.role == "assistant":
            body = message.token_ids
            ids = list(body) if body is not None else self.tokenizer.encode(message.text)
            return [self.tokenizer.special_id(message.opening), *ids, self.end]
        return [
            self.tokenizer.special_id(_MARKS[message.role]),
            *self.tokenizer.encode(message.text),
        ]

    def prompt(self, messages: Sequence[Message], opening: Opening) -> list[int]:
        """The whole conversation, ending where the model should continue."""
        ids = [token for message in messages for token in self.message(message)]
        return [*ids, self.tokenizer.special_id(opening)]

    def text(self, tokens: Sequence[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special=True)
