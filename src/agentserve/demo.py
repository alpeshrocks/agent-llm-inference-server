"""An offline tour: one agent over HTTP, then the policies on a few simulated seconds."""

import json
import subprocess
import sys
import time
from typing import Any

import httpx

from agentserve.backends.fake import FakeBackend
from agentserve.backends.load import load_backend
from agentserve.config import POLICIES, EngineConfig, policy
from agentserve.experiments import HOLD_MS, MEMORY, new_chat, play
from agentserve.simulate import CostModel
from agentserve.traffic import TrafficConfig, count_requests, generate

NAMES = ("calculate", "convert_currency", "list_files", "set_thermostat")
TOOLS = [{"type": "function", "function": {"name": name}} for name in NAMES]
CLOCK = CostModel(per_pass=5.0, per_token=0.05)


def talk(base: str, say: Any) -> None:
    """Wait for the server at `base`, then hold one conversation with it."""
    with httpx.Client(base_url=base, timeout=60) as http:
        for _ in range(200):
            try:
                model = http.get("/health").json()["model"]
                break
            except httpx.TransportError:
                time.sleep(0.1)
        say(f"Server: {base}, model: {model}")
        converse(http, say)


def converse(http: httpx.Client, say: Any) -> None:
    """A request, a tool call, the tool result and the answer."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Change 40 usd into eur."}]
    for turn in (1, 2):
        body = {
            "messages": messages,
            "tools": TOOLS,
            "max_tokens": 48,
            "prompt_cache_key": "demo",
            "return_generation": True,
        }
        data = http.post("/v1/chat/completions", json=body).json()
        message, usage = data["choices"][0]["message"], data["usage"]
        say(f"\nTurn {turn}: {messages[-1]['role']}: {messages[-1]['content']}")
        if message.get("tool_calls"):
            call = message["tool_calls"][0]["function"]
            say(f"  model calls {call['name']}({call['arguments']})")
        else:
            say(f"  model says {json.dumps(message['content'])}")
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        say(f"  prompt {usage['prompt_tokens']} tokens, {cached} from cache")
        messages += [message, {"role": "tool", "content": "36.8 eur"}]


def compare(say: Any) -> None:
    chat = new_chat()
    shape = TrafficConfig(minutes=0.25, agents_per_minute=60, chats_per_minute=60)
    sessions = generate(shape, 0, chat)
    say(
        f"\n{count_requests(sessions)} requests in 15 simulated seconds, "
        f"{MEMORY['tight']} cache blocks, fake model"
    )
    say(f"{'policy':<16}{'computed':>10}{'cached':>9}{'passes':>8}{'chat waits, p95':>18}")
    for name in POLICIES:
        config = policy(name, EngineConfig(num_blocks=MEMORY["tight"]), HOLD_MS)
        _, row = play(FakeBackend(), config, CLOCK, chat, sessions)
        say(
            f"{name:<16}{row['prompt_computed']:>10,}{row['hit_rate']:>9.0%}{row['passes']:>8,}"
            f"{row['waits']['chat']['ttft_ms_p95']:>15.0f} ms"
        )


def run(port: int, say: Any) -> None:
    backend = "gpt" if load_backend("auto").name != "fake" else "fake"
    if backend == "fake":
        say("The trained weights are not on this machine, so the model talks nonsense.")
    command = [sys.executable, "-m", "agentserve.cli", "serve", "--port", str(port)]
    server = subprocess.Popen([*command, "--backend", backend])  # noqa: S603
    try:
        talk(f"http://127.0.0.1:{port}", say)
    finally:
        server.terminate()
        server.wait(timeout=20)
    compare(say)
