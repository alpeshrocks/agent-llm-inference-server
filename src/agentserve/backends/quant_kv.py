"""KIVI-inspired quantized KV-cache wrapper conforming to the Backend protocol.

KIVI quantizes Keys per channel (across the token axis) and Values per token (across the
channel axis) to 8-bit or 4-bit unsigned codes with FP16 scale and zero-point metadata.
This module provides:

- Standalone NumPy quantize/dequantize helpers for Keys and Values.
- Exact per-block KV byte accounting (`quantized_kv_bytes`).
- `QuantizedKVBackend`, a wrapper over any `Backend` that delegates execution unchanged
  so `BlockPool`, `RadixTree`, and `Engine` invariants hold identically while exposing
  `kv_quant_mode`, `kv_bits`, and quantized `bytes_per_block()`.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from agentserve.backends.base import Backend, Choice, Slice

KVQuantMode = Literal["fp16", "kivi-int8", "kivi-int4"]

KV_BITS_TO_MODE: dict[int, KVQuantMode] = {
    16: "fp16",
    8: "kivi-int8",
    4: "kivi-int4",
}

type FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float32]]
type HalfArray = np.ndarray[tuple[int, ...], np.dtype[np.float16]]
type ByteArray = np.ndarray[tuple[int, ...], np.dtype[np.uint8]]


@dataclass(frozen=True)
class QuantizedTensor:
    """Asymmetric uniform quantized KV tensor with packed integer codes."""

    codes: ByteArray
    scales: HalfArray
    zeros: HalfArray
    bits: int
    axis: int
    original_shape: tuple[int, ...]

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.scales.nbytes + self.zeros.nbytes)


def _pack_int4(unpacked: ByteArray) -> ByteArray:
    flat = unpacked.reshape(-1)
    if flat.size % 2 == 1:
        flat = np.pad(flat, (0, 1))
    low = flat[0::2] & np.uint8(0x0F)
    high = (flat[1::2] & np.uint8(0x0F)) << np.uint8(4)
    return np.asarray(low | high, dtype=np.uint8)


def _unpack_int4(packed: ByteArray, shape: tuple[int, ...]) -> ByteArray:
    total = math.prod(shape)
    low = packed & np.uint8(0x0F)
    high = (packed >> np.uint8(4)) & np.uint8(0x0F)
    out = np.empty(packed.size * 2, dtype=np.uint8)
    out[0::2] = low
    out[1::2] = high
    return np.asarray(out[:total].reshape(shape), dtype=np.uint8)


def _quantize_along_axis(values: npt.ArrayLike, bits: int, axis: int) -> QuantizedTensor:
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8; got {bits}")
    x = np.asarray(values, dtype=np.float32)
    if x.ndim < 2:
        raise ValueError(f"expected at least a 2D array (..., tokens, channels); got {x.shape}")
    qmax = (1 << bits) - 1
    lo = np.min(x, axis=axis, keepdims=True)
    hi = np.max(x, axis=axis, keepdims=True)
    span = hi - lo
    safe_span = np.where(span > 0.0, span, 1.0)
    scale = safe_span / float(qmax)
    raw = np.where(span > 0.0, np.rint((x - lo) / scale), 0.0)
    unpacked = np.asarray(np.clip(raw, 0.0, float(qmax)), dtype=np.uint8)
    codes = _pack_int4(unpacked) if bits == 4 else unpacked
    return QuantizedTensor(
        codes=codes,
        scales=np.asarray(scale, dtype=np.float16),
        zeros=np.asarray(lo, dtype=np.float16),
        bits=bits,
        axis=axis,
        original_shape=tuple(int(dim) for dim in x.shape),
    )


def _dequantize(quantized: QuantizedTensor) -> FloatArray:
    if quantized.bits == 4:
        unpacked = _unpack_int4(quantized.codes, quantized.original_shape)
    elif quantized.bits == 8:
        unpacked = quantized.codes.reshape(quantized.original_shape)
    else:
        raise ValueError(f"unsupported quantized bit width: {quantized.bits}")
    scales = quantized.scales.astype(np.float32)
    zeros = quantized.zeros.astype(np.float32)
    return np.asarray(unpacked.astype(np.float32) * scales + zeros, dtype=np.float32)


def quantize_k_per_channel(k: npt.ArrayLike, bits: int = 8) -> QuantizedTensor:
    """Quantize key tensor per channel across the sequence axis (`axis=-2`)."""
    return _quantize_along_axis(k, bits=bits, axis=-2)


def dequantize_k_per_channel(quantized: QuantizedTensor) -> FloatArray:
    """Dequantize a tensor produced by `quantize_k_per_channel`."""
    if quantized.axis != -2:
        raise ValueError(f"expected per-channel key tensor (axis=-2); got axis={quantized.axis}")
    return _dequantize(quantized)


def quantize_v_per_token(v: npt.ArrayLike, bits: int = 8) -> QuantizedTensor:
    """Quantize value tensor per token across the channel axis (`axis=-1`)."""
    return _quantize_along_axis(v, bits=bits, axis=-1)


def dequantize_v_per_token(quantized: QuantizedTensor) -> FloatArray:
    """Dequantize a tensor produced by `quantize_v_per_token`."""
    if quantized.axis != -1:
        raise ValueError(f"expected per-token value tensor (axis=-1); got axis={quantized.axis}")
    return _dequantize(quantized)


def quantized_kv_bytes(base_bytes: int, kv_bits: int, group_size: int = 32) -> int:
    """Return packed bytes for one KV block relative to a 16-bit baseline.

    For 8-bit and 4-bit modes, code bytes scale with `kv_bits / 16` plus FP16 scale and
    zero-point metadata (4 bytes) per `group_size` elements.
    """
    if kv_bits not in KV_BITS_TO_MODE:
        raise ValueError(f"kv_bits must be one of 16, 8, 4; got {kv_bits}")
    if group_size < 1:
        raise ValueError(f"group_size must be positive; got {group_size}")
    if base_bytes < 0:
        raise ValueError(f"base_bytes must be non-negative; got {base_bytes}")
    if base_bytes == 0 or kv_bits == 16:
        return base_bytes
    elements = max(1, base_bytes // 2)
    code_bytes = math.ceil(base_bytes * kv_bits / 16)
    num_groups = math.ceil(elements / group_size)
    overhead_bytes = num_groups * 4  # FP16 scale (2 B) + FP16 zero (2 B)
    return code_bytes + overhead_bytes


class QuantizedKVBackend:
    """Wrapper backend reporting KIVI-quantized KV block sizes while delegating execution."""

    def __init__(self, inner: Backend, kv_bits: int = 8, group_size: int = 32) -> None:
        if kv_bits not in KV_BITS_TO_MODE:
            raise ValueError(f"kv_bits must be one of 16, 8, 4; got {kv_bits}")
        if group_size < 1:
            raise ValueError(f"group_size must be positive; got {group_size}")
        self.inner = inner
        self.kv_bits = kv_bits
        self.kv_quant_mode: KVQuantMode = KV_BITS_TO_MODE[kv_bits]
        self.group_size = group_size
        self.name = inner.name if kv_bits == 16 else f"{inner.name}-{self.kv_quant_mode}"
        self._num_blocks = 0
        self._block_size = 0

    @property
    def max_context(self) -> int:
        return self.inner.max_context

    def prepare(self, num_blocks: int, block_size: int) -> None:
        self._num_blocks = num_blocks
        self._block_size = block_size
        self.inner.prepare(num_blocks, block_size)

    def bytes_per_block(self) -> int:
        return quantized_kv_bytes(
            self.inner.bytes_per_block(),
            kv_bits=self.kv_bits,
            group_size=self.group_size,
        )

    def forward(self, batch: Sequence[Slice]) -> list[int | None]:
        return self.inner.forward(batch)

    def plain_next(self, tokens: Sequence[int], choice: Choice) -> int:
        return self.inner.plain_next(tokens, choice)
