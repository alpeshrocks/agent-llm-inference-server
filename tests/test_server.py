import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentserve.backends.base import Slice
from agentserve.backends.fake import FakeBackend
from agentserve.chat import ChatFormat
from agentserve.config import EngineConfig
from agentserve.server import create_app

TOOLS = [{"type": "function", "function": {"name": "add", "parameters": {}}}]
URL = "/v1/chat/completions"


class ScriptedBackend(FakeBackend):
    """Says a fixed text, whatever the prompt is."""

    def __init__(self, reply: list[int]) -> None:
        super().__init__()
        self.reply = reply
        self.told: dict[int, int] = {}

    def forward(self, batch: Sequence[Slice]) -> list[int | None]:
        super().forward(batch)
        out: list[int | None] = []
        for part in batch:
            index = self.told.get(part.blocks[0], 0)
            out.append(None if part.choice is None else self.reply[index])
            self.told[part.blocks[0]] = index + 1
        return out


class BrokenBackend(FakeBackend):
    def forward(self, batch: Sequence[Slice]) -> list[int | None]:
        raise RuntimeError("the model fell over")


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    config = EngineConfig(num_blocks=64, hold_ms=60_000)
    with TestClient(create_app(FakeBackend(), config, tmp_path / "log.jsonl")) as started:
        yield started


def say(text: str, **extra: Any) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": text}], "max_tokens": 8, **extra}


def test_plain_reply_and_usage(client: TestClient) -> None:
    body = client.post(URL, json=say("Hello there", fixed_length=True)).json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["finish_reason"] == "length"
    usage = body["usage"]
    assert usage["completion_tokens"] == 8
    assert usage["total_tokens"] == usage["prompt_tokens"] + 8
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/v1/models").json()["data"][0]["id"] == "fake"


def test_streaming_gives_the_same_text(client: TestClient) -> None:
    request = say("Count the green boats", fixed_length=True, seed=3)
    whole = client.post(URL, json=request).json()["choices"][0]["message"]["content"]
    options = {"stream": True, "stream_options": {"include_usage": True}}
    text, usage = "", None
    with client.stream("POST", URL, json={**request, **options}) as response:
        lines = [line for line in response.iter_lines() if line]
    assert lines[-1] == "data: [DONE]"
    for line in lines[:-1]:
        event = json.loads(line.removeprefix("data: "))
        usage = event.get("usage", usage)
        for choice in event["choices"]:
            text += choice["delta"].get("content") or ""
    assert text == whole
    assert usage is not None
    assert usage["completion_tokens"] == 8


def test_next_turn_uses_the_held_cache(client: TestClient) -> None:
    first = say("Find the late order for Ann and refund it", fixed_length=True)
    first |= {"tools": TOOLS, "prompt_cache_key": "s1", "return_generation": True}
    answer = client.post(URL, json=first).json()["choices"][0]["message"]
    assert client.get("/stats").json()["holds"] == 1
    follow = [*first["messages"], answer, {"role": "tool", "content": "It is 14 days late."}]
    usage = client.post(URL, json={**first, "messages": follow}).json()["usage"]
    assert usage["prompt_tokens_details"]["cached_tokens"] >= 16
    assert client.get("/stats").json()["holds_used"] == 1


def test_tool_call_is_parsed(chat: ChatFormat) -> None:
    call = '{"name":"add","arguments":{"a":1}}'
    reply = [*chat.tokenizer.encode(call), chat.end]
    body = say("add one", tools=TOOLS, max_tokens=60)
    with TestClient(create_app(ScriptedBackend(reply), EngineConfig())) as client:
        choice = client.post(URL, json=body).json()["choices"][0]
        with client.stream("POST", URL, json={**say("again", tools=TOOLS), "stream": True}) as r:
            streamed = r.read().decode()
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"][0]["function"] == {"name": "add", "arguments": '{"a":1}'}
    assert "data: [DONE]" in streamed


def test_bad_requests(client: TestClient) -> None:
    long = client.post(URL, json=say("word " * 400))
    assert long.status_code == 400
    assert "context is 256" in long.json()["error"]["message"]
    assert client.post(URL, json={"messages": []}).status_code == 422
    assert client.post(URL, json=say("hi", n=2)).status_code == 422
    assert client.post(URL, json=say("hi", stop=["x"])).status_code == 422


def test_full_queue_asks_to_retry() -> None:
    config = EngineConfig(max_waiting=1)
    app = create_app(FakeBackend(), config)
    client = TestClient(app)
    # Without the lifespan the engine thread is not running, so nothing leaves the queue.
    from agentserve.engine import RejectedError

    @app.get("/refuse")
    async def refuse() -> None:
        raise RejectedError("the queue is full", retry=True)

    response = client.get("/refuse")
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "1"


def test_model_failure_is_reported() -> None:
    with TestClient(create_app(BrokenBackend(), EngineConfig())) as client:
        assert client.post(URL, json=say("hi")).status_code == 503
        assert client.get("/health").status_code == 503
        assert client.post(URL, json=say("hi")).status_code == 503


def test_abandoned_stream_frees_memory(client: TestClient) -> None:
    body = say("Tell me a long story", max_tokens=200, fixed_length=True, stream=True)
    with client.stream("POST", URL, json=body) as response:
        next(response.iter_lines())
    for _ in range(100):
        stats = client.get("/stats").json()
        if stats["running"] == 0:
            break
    assert stats["running"] == 0
    assert stats["blocks"]["in_use"] == 0


def test_log_is_written(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    with TestClient(create_app(FakeBackend(), EngineConfig(), path)) as client:
        client.post(URL, json=say("hi"))
    events = [json.loads(line)["event"] for line in path.read_text().splitlines()]
    assert events[:2] == ["arrive", "admit"]
    assert events[-2:] == ["finish", "pass"]
