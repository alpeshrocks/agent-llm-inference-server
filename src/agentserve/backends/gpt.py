"""The 3.4M-parameter GPT from gpt-from-scratch-toolcalling behind the paged interface.

The network (rotary positions, RMSNorm, GELU, tied output) and its checkpoints come from
that repository (same author, MIT). `plain_logits` is its ordinary forward pass.
`paged_logits` computes the same function for a batch of requests whose keys and values
are scattered over blocks.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from agentserve.backends.base import Choice, Slice

MAX_THREADS = 4


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 192
    rope_base: float = 10_000.0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


@dataclass(frozen=True)
class Layer:
    norm1: Tensor
    qkv: Tensor
    attn_out: Tensor
    norm2: Tensor
    mlp_in: Tensor
    mlp_out: Tensor


class GPTBackend:
    def __init__(
        self, config: GPTConfig, state: dict[str, Tensor], name: str, special: int = 8
    ) -> None:
        torch.set_num_threads(min(MAX_THREADS, torch.get_num_threads()))
        self.config = config
        self.name = name
        self.max_context = config.block_size
        self.first_special = config.vocab_size - special
        self.dtype = state["tok_emb.weight"].dtype
        self.embedding = state["tok_emb.weight"]
        self.final_norm = state["norm_f.weight"]
        self.layers = [
            Layer(
                norm1=state[f"blocks.{i}.norm1.weight"],
                qkv=state[f"blocks.{i}.attn.qkv.weight"],
                attn_out=state[f"blocks.{i}.attn.proj.weight"],
                norm2=state[f"blocks.{i}.norm2.weight"],
                mlp_in=state[f"blocks.{i}.mlp.fc.weight"],
                mlp_out=state[f"blocks.{i}.mlp.proj.weight"],
            )
            for i in range(config.n_layer)
        ]
        exponents = torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim
        angles = torch.outer(torch.arange(config.block_size).float(), config.rope_base**-exponents)
        self.cos, self.sin = angles.cos().to(self.dtype), angles.sin().to(self.dtype)
        self._size = 0
        self._keys: list[Tensor] = []
        self._values: list[Tensor] = []

    @classmethod
    def load(cls, path: Path, dtype: torch.dtype = torch.float32) -> "GPTBackend":
        """Read a checkpoint written by gpt-from-scratch-toolcalling."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        raw = payload["model_config"]
        if raw["pos"] != "rotary" or raw["norm"] != "rmsnorm" or not raw["tie_weights"]:
            raise ValueError(f"{path} uses a layout this back end does not implement")
        config = GPTConfig(
            raw["vocab_size"],
            raw["block_size"],
            raw["n_layer"],
            raw["n_head"],
            raw["d_model"],
            raw["rope_base"],
        )
        state = {name: tensor.to(dtype) for name, tensor in payload["model_state"].items()}
        return cls(config, state, f"gpt-{path.parent.name}-{path.stem}")

    @classmethod
    def random(
        cls, config: GPTConfig, seed: int = 0, dtype: torch.dtype = torch.float32
    ) -> "GPTBackend":
        """Untrained weights, so that the tensor code can be tested without a checkpoint."""
        rng = torch.Generator().manual_seed(seed)
        d = config.d_model

        def draw(*shape: int) -> Tensor:
            return (torch.randn(*shape, generator=rng) * 0.2).to(dtype)

        state = {"tok_emb.weight": draw(config.vocab_size, d), "norm_f.weight": torch.ones(d)}
        for i in range(config.n_layer):
            state |= {
                f"blocks.{i}.norm1.weight": torch.ones(d),
                f"blocks.{i}.attn.qkv.weight": draw(3 * d, d),
                f"blocks.{i}.attn.proj.weight": draw(d, d),
                f"blocks.{i}.norm2.weight": torch.ones(d),
                f"blocks.{i}.mlp.fc.weight": draw(4 * d, d),
                f"blocks.{i}.mlp.proj.weight": draw(d, 4 * d),
            }
        return cls(config, {k: v.to(dtype) for k, v in state.items()}, "gpt-random")

    # -------------------------------------------------------------------- storage

    def prepare(self, num_blocks: int, block_size: int) -> None:
        self._size = block_size
        shape = (num_blocks * block_size, self.config.n_head, self.config.head_dim)
        self._keys = [torch.zeros(shape, dtype=self.dtype) for _ in self.layers]
        self._values = [torch.zeros(shape, dtype=self.dtype) for _ in self.layers]

    def bytes_per_block(self) -> int:
        width = self.config.d_model * self.embedding.element_size()
        return 2 * self.config.n_layer * self._size * width

    # -------------------------------------------------------------------- forward

    @torch.inference_mode()
    def forward(self, batch: Sequence[Slice]) -> list[int | None]:
        chosen: list[int | None] = [None] * len(batch)
        # Single-token steps and prompt chunks run as two tensor batches, which keeps the
        # padding small. Every slice reads only blocks filled in earlier passes or its own.
        for group in (
            [i for i, part in enumerate(batch) if len(part.tokens) == 1],
            [i for i, part in enumerate(batch) if len(part.tokens) > 1],
        ):
            if group:
                logits = self.paged_logits([batch[i] for i in group])
                for row, i in enumerate(group):
                    choice = batch[i].choice
                    if choice is not None:
                        chosen[i] = self.pick(logits[row], choice, batch[i].end)
        return chosen

    @torch.inference_mode()
    def paged_logits(self, batch: Sequence[Slice]) -> Tensor:
        """Logits after the last token of every slice: `[len(batch), vocab]`."""
        longest = max(len(part.tokens) for part in batch)
        reach = max(part.end for part in batch)
        ids = torch.zeros(len(batch), longest, dtype=torch.long)
        positions = torch.zeros(len(batch), longest, dtype=torch.long)
        real = torch.zeros(len(batch), longest, dtype=torch.bool)
        slots = torch.zeros(len(batch), reach, dtype=torch.long)
        for row, part in enumerate(batch):
            count = len(part.tokens)
            ids[row, :count] = torch.tensor(part.tokens)
            positions[row, :count] = torch.arange(part.start, part.end)
            real[row, :count] = True
            table = torch.tensor(part.blocks) * self._size
            offsets = table[:, None] + torch.arange(self._size)
            slots[row, : part.end] = offsets.reshape(-1)[: part.end]
        write = slots.gather(1, positions)[real]
        # A query may look at every earlier position of its own request and at itself.
        allowed = torch.arange(reach) <= positions[:, :, None]
        cos, sin = self.cos[positions][:, None], self.sin[positions][:, None]

        x = self.embedding[ids]
        for index, layer in enumerate(self.layers):
            q, k, v = self._heads(rms_norm(x, layer.norm1), layer)
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
            self._keys[index][write] = k.transpose(1, 2)[real]
            self._values[index][write] = v.transpose(1, 2)[real]
            keys = self._keys[index][slots].transpose(1, 2)
            values = self._values[index][slots].transpose(1, 2)
            x = x + self._attend(q, keys, values, allowed[:, None], layer)
            x = x + mlp(rms_norm(x, layer.norm2), layer)
        last = torch.tensor([len(part.tokens) - 1 for part in batch])
        x = x[torch.arange(len(batch)), last]
        return rms_norm(x, self.final_norm) @ self.embedding.T

    @torch.inference_mode()
    def plain_logits(self, tokens: Sequence[int]) -> Tensor:
        """Logits after every token of one sequence, computed from scratch: `[T, vocab]`."""
        steps = len(tokens)
        allowed = torch.tril(torch.ones(steps, steps, dtype=torch.bool))
        cos, sin = self.cos[:steps], self.sin[:steps]
        x = self.embedding[torch.tensor([list(tokens)])]
        for layer in self.layers:
            q, k, v = self._heads(rms_norm(x, layer.norm1), layer)
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
            x = x + self._attend(q, k, v, allowed, layer)
            x = x + mlp(rms_norm(x, layer.norm2), layer)
        return (rms_norm(x, self.final_norm) @ self.embedding.T)[0]

    def plain_next(self, tokens: Sequence[int], choice: Choice) -> int:
        return self.pick(self.plain_logits(tokens)[-1], choice, len(tokens))

    def _heads(self, x: Tensor, layer: Layer) -> tuple[Tensor, Tensor, Tensor]:
        batch, steps, _ = x.shape
        parts = F.linear(x, layer.qkv).chunk(3, dim=-1)
        shape = (batch, steps, self.config.n_head, self.config.head_dim)
        q, k, v = (part.view(shape).transpose(1, 2) for part in parts)
        return q, k, v

    def _attend(self, q: Tensor, k: Tensor, v: Tensor, allowed: Tensor, layer: Layer) -> Tensor:
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.config.head_dim)
        weights = F.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
        out = (weights @ v).transpose(1, 2).flatten(2)
        return F.linear(out, layer.attn_out)

    # ------------------------------------------------------------------- sampling

    def pick(self, logits: Tensor, choice: Choice, position: int) -> int:
        if choice.text_only:
            logits = logits[: self.first_special]
        if choice.temperature == 0:
            return int(logits.argmax())
        rng = torch.Generator().manual_seed(choice.seed * 1_000_003 + position)
        probabilities = F.softmax(logits / choice.temperature, dim=-1)
        return int(torch.multinomial(probabilities, 1, generator=rng))


def rms_norm(x: Tensor, weight: Tensor) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * weight


def mlp(x: Tensor, layer: Layer) -> Tensor:
    return F.linear(F.gelu(F.linear(x, layer.mlp_in)), layer.mlp_out)


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
