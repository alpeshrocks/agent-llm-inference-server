"""An OpenAI-compatible HTTP server in front of the engine."""

import codecs
import json
import time
import uuid
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import aclosing, asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi import Request as HTTPRequest
from fastapi.responses import JSONResponse, StreamingResponse

from agentserve.backends.base import Backend, Choice
from agentserve.chat import ChatFormat
from agentserve.config import EngineConfig
from agentserve.engine import RejectedError
from agentserve.live import EngineDownError, LiveEngine
from agentserve.metrics import quantile
from agentserve.request import Job, Request
from agentserve.schemas import ChatRequest, parse_call
from agentserve.tokenizer import BPETokenizer

DEFAULT_REPLY = 64
LATENCY_WINDOW = 256


def _summarize_latency(ttft: deque[float], tpot: deque[float]) -> dict[str, Any] | None:
    if not ttft:
        return None
    return {
        "samples": len(ttft),
        "ttft_p50": round(quantile(list(ttft), 0.5), 3),
        "ttft_p95": round(quantile(list(ttft), 0.95), 3),
        "tpot_p50": round(quantile(list(tpot), 0.5), 3) if tpot else None,
        "tpot_p95": round(quantile(list(tpot), 0.95), 3) if tpot else None,
    }


def create_app(backend: Backend, config: EngineConfig, log_path: Path | None = None) -> FastAPI:
    chat = ChatFormat(BPETokenizer.load())
    live = LiveEngine(backend, config, log_path)
    ttft_samples: deque[float] = deque(maxlen=LATENCY_WINDOW)
    tpot_samples: deque[float] = deque(maxlen=LATENCY_WINDOW)

    def record_latency(job: Job) -> None:
        if (
            job.finish_reason == "cancelled"
            or job.first_token_at is None
            or job.finished_at is None
        ):
            return
        ttft_samples.append(max(0.0, job.first_token_at - job.arrived))
        if len(job.output) > 1:
            tpot_samples.append(
                max(0.0, (job.finished_at - job.first_token_at) / (len(job.output) - 1))
            )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        live.start()
        yield
        live.close()

    app = FastAPI(title="agent-serve", lifespan=lifespan)

    @app.exception_handler(RejectedError)
    async def rejected(_: HTTPRequest, error: RejectedError) -> JSONResponse:
        status = 429 if error.retry else 400
        headers = {"Retry-After": "1"} if error.retry else None
        kind = "rate_limit_error" if error.retry else "invalid_request_error"
        return JSONResponse({"error": {"message": str(error), "type": kind}}, status, headers)

    @app.exception_handler(EngineDownError)
    async def down(_: HTTPRequest, error: EngineDownError) -> JSONResponse:
        return JSONResponse({"error": {"message": str(error), "type": "server_error"}}, 503)

    @app.get("/health")
    async def health() -> dict[str, str]:
        if live.failure is not None:
            raise HTTPException(503, str(live.failure))
        return {"status": "ok", "model": backend.name}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": backend.name, "object": "model"}]}

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        engine = live.engine
        pool = engine.pool
        return {
            **asdict(engine.counters),
            "waiting": len(engine.waiting),
            "running": len(engine.running),
            "blocks": {"in_use": pool.in_use, "idle": pool.idle, "free": pool.free},
            "bytes_per_block": backend.bytes_per_block(),
            "kv_quant_mode": getattr(backend, "kv_quant_mode", "fp16"),
            "kv_bits": getattr(backend, "kv_bits", 16),
            "prompt_tokens_total": engine.counters.prompt_tokens,
            "decode_tokens_total": engine.counters.decoded,
            "latency_ms": _summarize_latency(ttft_samples, tpot_samples),
        }

    @app.post("/v1/chat/completions")
    async def complete(body: ChatRequest, http: HTTPRequest) -> Any:
        opening = body.opening
        prompt = chat.prompt(body.conversation(), opening)
        room = max(1, backend.max_context - len(prompt))
        asked = body.max_completion_tokens or body.max_tokens or min(DEFAULT_REPLY, room)
        request = Request(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            prompt=tuple(prompt),
            max_new_tokens=asked,
            choice=Choice(body.temperature, body.seed, text_only=body.fixed_length),
            stop_ids=frozenset() if body.fixed_length else frozenset({chat.end}),
            session=body.prompt_cache_key,
            returns=lambda _: opening == "<|call|>",
        )
        updates = live.stream(request)
        first = await anext(updates)  # a rejected request raises here, before any output
        reply = _Reply(body, backend.name, chat, request.id, on_finish=record_latency)
        if body.stream:
            events = reply.events(first, updates)
            return StreamingResponse(events, media_type="text/event-stream")
        async for _ in updates:
            if await http.is_disconnected():
                await updates.aclose()
                break
        record_latency(first[1])
        return reply.whole(first[1])

    return app


class _Reply:
    """Formats one finished or streaming answer."""

    def __init__(
        self,
        body: ChatRequest,
        model: str,
        chat: ChatFormat,
        name: str,
        on_finish: Callable[[Job], None] | None = None,
    ) -> None:
        self.body = body
        self.chat = chat
        self.base = {"id": name, "created": int(time.time()), "model": model}
        self.on_finish = on_finish

    def _message(self, job: Job) -> tuple[dict[str, Any], str]:
        tokens = [token for token in job.output if token not in job.request.stop_ids]
        text = self.chat.text(tokens)
        message: dict[str, Any] = {"role": "assistant", "content": text}
        reason = "stop" if job.finish_reason == "stop" else "length"
        if self.body.opening == "<|call|>":
            call = parse_call(text, self.body.tools)
            if call is not None:
                name = f"call_{uuid.uuid4().hex[:12]}"
                item = {"id": name, "type": "function", "function": call.model_dump()}
                message |= {"content": None, "tool_calls": [item]}
                reason = "tool_calls"
        if self.body.return_generation:
            message["generation"] = {"opening": self.body.opening, "token_ids": tokens}
        return message, reason

    @staticmethod
    def _usage(job: Job) -> dict[str, Any]:
        return {
            "prompt_tokens": job.prompt_length,
            "completion_tokens": len(job.output),
            "total_tokens": len(job.tokens),
            "prompt_tokens_details": {"cached_tokens": job.cached_tokens or 0},
        }

    def whole(self, job: Job) -> dict[str, Any]:
        message, reason = self._message(job)
        choice = {"index": 0, "message": message, "finish_reason": reason}
        return {
            **self.base,
            "object": "chat.completion",
            "choices": [choice],
            "usage": self._usage(job),
        }

    async def events(
        self, first: tuple[int | None, Job], rest: AsyncGenerator[tuple[int | None, Job]]
    ) -> AsyncIterator[str]:
        """Server-sent events. Text streams as it is made; a tool call is sent complete."""
        async with aclosing(rest):
            async for event in self._events(first, rest):
                yield event

    async def _events(
        self, first: tuple[int | None, Job], rest: AsyncGenerator[tuple[int | None, Job]]
    ) -> AsyncIterator[str]:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        calling = self.body.opening == "<|call|>"
        yield self._chunk({"role": "assistant", "content": None if calling else ""})
        token, job = first
        while token is not None:
            if not calling and not self.chat.tokenizer.is_special(token):
                text = decoder.decode(self.chat.tokenizer.token_bytes(token))
                if text:
                    yield self._chunk({"content": text})
            token, job = await anext(rest)
        if self.on_finish is not None:
            self.on_finish(job)
        message, reason = self._message(job)
        tail: dict[str, Any] = {}
        if calling:
            tail = {key: value for key, value in message.items() if key != "role"}
            for index, call in enumerate(tail.get("tool_calls", [])):
                call["index"] = index
        elif left := decoder.decode(b"", final=True):
            tail = {"content": left}
        if "generation" in message:
            tail["generation"] = message["generation"]
        if tail:
            yield self._chunk(tail)
        yield self._chunk({}, reason)
        if self.body.stream_options.include_usage:
            yield self._event([], usage=self._usage(job))
        yield "data: [DONE]\n\n"

    def _chunk(self, delta: dict[str, Any], reason: str | None = None) -> str:
        return self._event([{"index": 0, "delta": delta, "finish_reason": reason}])

    def _event(self, choices: Sequence[dict[str, Any]], **extra: Any) -> str:
        data = {**self.base, "object": "chat.completion.chunk", "choices": choices, **extra}
        return f"data: {json.dumps(data)}\n\n"
