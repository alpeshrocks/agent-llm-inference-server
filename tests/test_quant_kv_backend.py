import math
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agentserve.backends.base import Backend, Choice
from agentserve.backends.fake import FakeBackend
from agentserve.backends.gpt import GPTBackend, GPTConfig
from agentserve.backends.quant_kv import (
    QuantizedKVBackend,
    dequantize_k_per_channel,
    dequantize_v_per_token,
    quantize_k_per_channel,
    quantize_v_per_token,
    quantized_kv_bytes,
)
from agentserve.config import EngineConfig
from agentserve.engine import Engine
from agentserve.exactness import plain_reply
from agentserve.request import Request
from agentserve.server import create_app

URL = "/v1/chat/completions"

LEGACY_STATS_KEYS = {
    "passes",
    "prompt_tokens",
    "cached_tokens",
    "prompt_computed",
    "recomputed",
    "decoded",
    "preemptions",
    "holds",
    "holds_used",
    "holds_expired",
    "holds_broken",
    "waiting",
    "running",
    "blocks",
    "bytes_per_block",
}


def _accepts_backend(backend: Backend) -> str:
    return backend.name


def test_conforms_to_backend_protocol() -> None:
    for bits, mode in ((16, "fp16"), (8, "kivi-int8"), (4, "kivi-int4")):
        wrapped = QuantizedKVBackend(FakeBackend(max_context=128), kv_bits=bits)
        assert _accepts_backend(wrapped) == wrapped.name
        assert wrapped.kv_bits == bits
        assert wrapped.kv_quant_mode == mode
        assert wrapped.max_context == 128
        wrapped.prepare(num_blocks=8, block_size=8)
        assert wrapped.bytes_per_block() > 0
        expected_name = "fake" if bits == 16 else f"fake-{mode}"
        assert wrapped.name == expected_name


def test_bytes_per_block_strictly_shrinks() -> None:
    for block_size in (8, 16):
        sizes: dict[int, int] = {}
        for bits in (16, 8, 4):
            backend = QuantizedKVBackend(FakeBackend(), kv_bits=bits, group_size=32)
            assert backend.bytes_per_block() == 0
            backend.prepare(num_blocks=16, block_size=block_size)
            sizes[bits] = backend.bytes_per_block()
        assert sizes[16] > sizes[8] > sizes[4]
        assert sizes[16] == 4 * block_size

    config = GPTConfig(vocab_size=64, block_size=32, n_layer=2, n_head=4, d_model=64)
    gpt_sizes: dict[int, int] = {}
    for bits in (16, 8, 4):
        gpt = GPTBackend.random(config, seed=0)
        base = QuantizedKVBackend(gpt, kv_bits=bits, group_size=32)
        base.prepare(num_blocks=8, block_size=8)
        gpt_sizes[bits] = base.bytes_per_block()
    assert gpt_sizes[16] > gpt_sizes[8] > gpt_sizes[4]
    assert gpt_sizes[8] == math.ceil(gpt_sizes[16] / 2) + math.ceil((gpt_sizes[16] // 2) / 32) * 4
    assert gpt_sizes[4] == math.ceil(gpt_sizes[16] / 4) + math.ceil((gpt_sizes[16] // 2) / 32) * 4


def test_invalid_quant_config_raises() -> None:
    with pytest.raises(ValueError, match="kv_bits"):
        QuantizedKVBackend(FakeBackend(), kv_bits=3)
    with pytest.raises(ValueError, match="group_size"):
        QuantizedKVBackend(FakeBackend(), kv_bits=8, group_size=0)
    with pytest.raises(ValueError, match="base_bytes"):
        quantized_kv_bytes(-1, kv_bits=8)


@pytest.mark.parametrize("shape", [(16, 32), (2, 4, 15, 17)])
def test_kv_quant_dequant_shape_and_error_ordering(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(42)
    k = rng.standard_normal(shape, dtype=np.float32)
    v = rng.standard_normal(shape, dtype=np.float32)

    qk8 = quantize_k_per_channel(k, bits=8)
    qk4 = quantize_k_per_channel(k, bits=4)
    rk8 = dequantize_k_per_channel(qk8)
    rk4 = dequantize_k_per_channel(qk4)

    qv8 = quantize_v_per_token(v, bits=8)
    qv4 = quantize_v_per_token(v, bits=4)
    rv8 = dequantize_v_per_token(qv8)
    rv4 = dequantize_v_per_token(qv4)

    assert rk8.shape == shape
    assert rk4.shape == shape
    assert rv8.shape == shape
    assert rv4.shape == shape
    assert qk4.codes.nbytes < qk8.codes.nbytes
    assert qv4.codes.nbytes < qv8.codes.nbytes

    k_err8 = float(np.sqrt(np.mean((k - rk8) ** 2)))
    k_err4 = float(np.sqrt(np.mean((k - rk4) ** 2)))
    v_err8 = float(np.sqrt(np.mean((v - rv8) ** 2)))
    v_err4 = float(np.sqrt(np.mean((v - rv4) ** 2)))
    assert k_err8 < k_err4
    assert v_err8 < v_err4


def test_kv_quant_constant_and_validation() -> None:
    const = np.full((4, 8), 3.25, dtype=np.float32)
    qk = quantize_k_per_channel(const, bits=4)
    qv = quantize_v_per_token(const, bits=8)
    assert np.allclose(dequantize_k_per_channel(qk), const, atol=1e-2)
    assert np.allclose(dequantize_v_per_token(qv), const, atol=1e-2)

    with pytest.raises(ValueError, match="axis=-2"):
        dequantize_k_per_channel(qv)
    with pytest.raises(ValueError, match="axis=-1"):
        dequantize_v_per_token(qk)
    with pytest.raises(ValueError, match="bits"):
        quantize_k_per_channel(const, bits=2)
    with pytest.raises(ValueError, match="2D"):
        quantize_v_per_token(np.array([1.0, 2.0], dtype=np.float32), bits=8)


def test_engine_runs_unchanged_with_quantized_kv_backend() -> None:
    now = 0.0
    backend = QuantizedKVBackend(FakeBackend(max_context=64), kv_bits=4)
    config = EngineConfig(num_blocks=16, block_size=4, max_batch=4, max_pass_tokens=16, hold_ms=50)
    engine = Engine(backend, config, lambda: now)

    shared = tuple(range(12))
    requests = [
        Request("a", (*shared, 1, 2), 6, session="s1", returns=lambda _: True),
        Request("b", (*shared, 3, 4), 6, session="s2"),
        Request("c", (*shared, 1, 2, 9, 10), 4, session="s1"),
    ]
    jobs = [engine.submit(req) for req in requests]

    for _ in range(500):
        if not engine.busy:
            break
        engine.step()
        users = [0] * engine.pool.num_blocks
        for owner in [job.blocks for job in engine.running] + [
            hold.blocks for hold in engine.holds.values()
        ]:
            for block in owner:
                users[block] += 1
        stored = {block for node in engine.tree.nodes() for block in node.blocks}
        for block, count in enumerate(users):
            assert engine.pool.refs(block) == count
            assert engine.pool.is_cached(block) == (block in stored)
        now += 1
    assert not engine.busy

    for job in jobs:
        want = plain_reply(backend, job.request.prompt, job.request.max_new_tokens, Choice())
        assert job.output == want

    now += 100
    engine._expire_holds()
    assert engine.pool.in_use == 0
    assert engine.counters.cached_tokens > 0


def _say(text: str, **extra: Any) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": text}], "max_tokens": 6, **extra}


def test_stats_includes_legacy_and_benchmark_fields() -> None:
    config = EngineConfig(num_blocks=64, block_size=8)
    plain_backend = FakeBackend()
    with TestClient(create_app(plain_backend, config)) as client:
        before = client.get("/stats").json()
        assert LEGACY_STATS_KEYS.issubset(before)
        assert before["kv_quant_mode"] == "fp16"
        assert before["kv_bits"] == 16
        assert before["prompt_tokens_total"] == before["prompt_tokens"]
        assert before["decode_tokens_total"] == before["decoded"]
        assert before["latency_ms"] is None
        fp16_bpb = before["bytes_per_block"]

        resp = client.post(URL, json=_say("Hello benchmark", fixed_length=True))
        assert resp.status_code == 200
        after_plain = client.get("/stats").json()
        assert LEGACY_STATS_KEYS.issubset(after_plain)
        assert after_plain["prompt_tokens_total"] == after_plain["prompt_tokens"] > 0
        assert after_plain["decode_tokens_total"] == after_plain["decoded"] == 5
        lat = after_plain["latency_ms"]
        assert lat is not None
        assert lat["samples"] == 1
        assert 0.0 <= lat["ttft_p50"] <= lat["ttft_p95"]
        assert lat["tpot_p50"] is not None
        assert lat["tpot_p95"] is not None
        assert 0.0 <= lat["tpot_p50"] <= lat["tpot_p95"]

        with client.stream(
            "POST", URL, json=_say("Stream check", fixed_length=True, stream=True)
        ) as stream_resp:
            stream_resp.read()
        after_stream = client.get("/stats").json()
        assert after_stream["latency_ms"]["samples"] == 2

    q_backend = QuantizedKVBackend(FakeBackend(), kv_bits=4)
    with TestClient(create_app(q_backend, config)) as client:
        resp = client.post(URL, json=_say("Quantized KV check", fixed_length=True))
        assert resp.status_code == 200
        q_stats = client.get("/stats").json()
        assert LEGACY_STATS_KEYS.issubset(q_stats)
        assert q_stats["kv_quant_mode"] == "kivi-int4"
        assert q_stats["kv_bits"] == 4
        assert q_stats["bytes_per_block"] < fp16_bpb
        assert q_stats["prompt_tokens_total"] == q_stats["prompt_tokens"] > 0
        assert q_stats["decode_tokens_total"] == q_stats["decoded"] == 5
        assert q_stats["latency_ms"] is not None
        assert q_stats["latency_ms"]["samples"] == 1
