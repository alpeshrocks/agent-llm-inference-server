"""The paged forward pass against the plain one, on random and on trained weights."""

import json

import pytest
import torch
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from agentserve.backends.base import Backend, Choice, Slice
from agentserve.backends.gpt import GPTBackend, GPTConfig
from agentserve.backends.load import SIBLING, checkpoint_path, load_backend
from agentserve.chat import ChatFormat, Message
from agentserve.config import POLICIES, EngineConfig, policy
from agentserve.demo import NAMES, converse
from agentserve.engine import Engine
from agentserve.exactness import logit_differences, mixed_requests, plain_reply, token_agreement
from agentserve.request import Request
from agentserve.server import create_app
from agentserve.tokenizer import BPETokenizer

TINY = GPTConfig(vocab_size=300, block_size=64, n_layer=2, n_head=2, d_model=16)
weights = pytest.mark.weights
trained = pytest.mark.skipif(not checkpoint_path().exists(), reason="no trained weights here")


def test_logits_agree_to_rounding() -> None:
    backend = GPTBackend.random(TINY, dtype=torch.float64)
    prompts = [list(range(3 * n, 3 * n + n + 2)) for n in range(1, 17)]
    report = logit_differences(backend, prompts)
    assert report["prompts"] == 16
    assert max(report["largest_difference"].values()) < 1e-10


def test_shared_blocks_out_of_order() -> None:
    backend = GPTBackend.random(TINY, dtype=torch.float64)
    backend.prepare(8, 4)
    tokens = tuple(range(20, 33))
    backend.forward([Slice(tokens[:8], 0, (6, 1), None)])
    a = Slice(tokens[8:], 8, (6, 1, 3, 0), Choice())
    b = Slice((99, 98), 8, (6, 1, 5), Choice())
    want = [backend.plain_logits(t)[-1] for t in (tokens, (*tokens[:8], 99, 98))]
    got = backend.paged_logits([a, b])
    assert torch.allclose(got, torch.stack(want), atol=1e-10)


mix = st.lists(
    st.tuples(st.lists(st.integers(0, 1), min_size=1, max_size=30), st.integers(1, 12)),
    min_size=1,
    max_size=8,
)


@settings(max_examples=25, deadline=None)
@given(mix, st.sampled_from(POLICIES))
def test_engine_gives_plain_tokens_on_a_real_network(
    requests: list[tuple[list[int], int]], name: str
) -> None:
    backend = GPTBackend.random(TINY, dtype=torch.float64)
    config = EngineConfig(num_blocks=16, block_size=4, max_batch=4, max_pass_tokens=24)
    engine = Engine(backend, policy(name, config, 1e9), lambda: 0.0)
    jobs = [
        engine.submit(Request(f"r{i}", tuple(prompt), count, session=f"s{i % 2}"))
        for i, (prompt, count) in enumerate(requests)
    ]
    while engine.busy:
        engine.step()
    for job, (prompt, count) in zip(jobs, requests, strict=True):
        assert job.output == plain_reply(backend, prompt, count, Choice())


def test_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_SERVE_WEIGHTS", "/nowhere/model.pt")
    assert load_backend("auto").name == "fake"
    with pytest.raises(FileNotFoundError):
        load_backend("gpt")
    with pytest.raises(ValueError, match="unknown back end"):
        load_backend("magic")
    custom: Backend = load_backend("agentserve.backends.fake:FakeBackend")
    assert custom.max_context == 256


@weights
@trained
def test_trained_model_gives_plain_tokens_under_pressure() -> None:
    backend = load_backend("gpt")
    requests = mixed_requests(backend, 4088, 10, seed=3)
    for name, row in token_agreement(backend, requests, blocks=30).items():
        assert row["requests_equal"] == row["requests"], name


@weights
@trained
def test_same_logits_as_the_original_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reference used everywhere else must itself be the original model."""
    source = SIBLING.parent / "src"
    if not source.exists():
        pytest.skip("gpt-from-scratch-toolcalling is not next to this repository")
    monkeypatch.syspath_prepend(str(source))
    from scratchgpt.train.checkpoint import load_model

    tokens = [(37 * n) % 4088 for n in range(200)]
    with torch.inference_mode():
        want = load_model(checkpoint_path())(torch.tensor([tokens]))[0]
    got = GPTBackend.load(checkpoint_path()).plain_logits(tokens)
    assert torch.allclose(got, want, atol=1e-4)


@weights
@trained
def test_trained_model_calls_the_right_tool() -> None:
    chat = ChatFormat(BPETokenizer.load())
    names = "list_files calculate convert_currency set_thermostat"
    talk = [Message("system", names), Message("user", "Change 1034 inr into eur.")]
    prompt = chat.prompt(talk, "<|call|>")
    text = chat.text(plain_reply(load_backend("gpt"), prompt, 40, Choice()))
    assert text.startswith('{"name":"convert_currency","arguments":{"amount":1034')


@weights
@trained
def test_mistake_in_the_demo_is_made_by_the_model() -> None:
    """The demo shows a wrong amount and a wrong answer. Plain decoding must make them too."""
    chat = ChatFormat(BPETokenizer.load())
    backend = load_backend("gpt")
    talk = [Message("system", " ".join(NAMES)), Message("user", "Change 40 usd into eur.")]
    call = plain_reply(backend, chat.prompt(talk, "<|call|>"), 48, Choice())
    call = call[: call.index(chat.end)]
    assert '"amount":400,' in chat.text(call)
    talk += [Message("assistant", "", tuple(call), "<|call|>"), Message("tool", "36.8 eur")]
    answer = plain_reply(backend, chat.prompt(talk, "<|answer|>"), 48, Choice())
    plain = chat.text(answer[: answer.index(chat.end)])

    said: list[str] = []
    with TestClient(create_app(backend, EngineConfig())) as client:
        converse(client, said.append)
    assert '"amount":400,' in "".join(said)
    assert f"model says {json.dumps(plain)}" in "".join(said)
