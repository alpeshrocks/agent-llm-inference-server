"""Play the synthetic traffic over HTTP, in real time, against a running server."""

import asyncio
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from agentserve.chat import Message
from agentserve.traffic import AGENT_SYSTEMS, Session

URL = "/v1/chat/completions"


@dataclass
class LoadClient:
    """One task per session. A session sends its whole conversation on every turn."""

    http: httpx.AsyncClient
    done: list[dict[str, Any]] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    async def play(self, sessions: Sequence[Session]) -> None:
        start = time.perf_counter()

        async def later(session: Session) -> None:
            wait = session.start_ms / 1000 - (time.perf_counter() - start)
            await asyncio.sleep(max(0.0, wait))
            await self.session(session, [], [])

        await asyncio.gather(*(later(session) for session in sessions))

    async def session(
        self, script: Session, history: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> None:
        history = list(history)
        for index, turn in enumerate(script.turns):
            last = index == len(script.turns) - 1
            for message in turn.messages:
                text, names = _split_tools(message)
                tools = tools or [{"type": "function", "function": {"name": n}} for n in names]
                history.append({"role": message.role, "content": text})
            body = {
                "messages": history,
                "tools": tools,
                "tool_choice": "none" if last or not tools else "required",
                "max_tokens": turn.reply,
                "fixed_length": True,
                "return_generation": True,
                "prompt_cache_key": script.id,
            }
            started = time.perf_counter()
            response = await self.http.post(URL, json=body)
            if response.status_code != 200:
                self.failed.append(f"{script.id}/{index}: {response.text}")
                return
            data = response.json()
            history.append(data["choices"][0]["message"])
            self.done.append(
                {
                    "session": script.id,
                    "kind": script.kind,
                    "turn": index,
                    "seconds": round(time.perf_counter() - started, 4),
                    "prompt_tokens": data["usage"]["prompt_tokens"],
                    "cached_tokens": data["usage"]["prompt_tokens_details"]["cached_tokens"],
                }
            )
            if turn.children:
                await asyncio.gather(*(self.session(c, history, tools) for c in turn.children))
            elif not last:
                await asyncio.sleep(turn.pause_ms / 1000)


def _split_tools(message: Message) -> tuple[str, list[str]]:
    """The first four words of an agent's system prompt are its tool names."""
    if message.text not in AGENT_SYSTEMS:
        return message.text, []
    words = message.text.split(" ")
    return " ".join(words[4:]), words[:4]


async def _drive(base: str, sessions: Sequence[Session]) -> tuple[LoadClient, dict[str, Any]]:
    limits = httpx.Limits(max_connections=None)
    async with httpx.AsyncClient(base_url=base, timeout=120, limits=limits) as http:
        for _ in range(300):
            try:
                (await http.get("/health")).raise_for_status()
                break
            except httpx.HTTPError:
                await asyncio.sleep(0.1)
        client = LoadClient(http)
        await client.play(sessions)
        return client, (await http.get("/stats")).json()


def run_live(
    sessions: Sequence[Session], port: int, log: Path, options: Sequence[str]
) -> dict[str, Any]:
    """Start a server in its own process, play the sessions, and stop the server."""
    command = [sys.executable, "-m", "agentserve.cli", "serve", "--port", str(port)]
    server = subprocess.Popen([*command, "--log", str(log), *options])  # noqa: S603
    try:
        client, stats = asyncio.run(_drive(f"http://127.0.0.1:{port}", sessions))
    finally:
        server.terminate()
        server.wait(timeout=20)
    return {"requests": client.done, "failed": client.failed, "stats": stats}
