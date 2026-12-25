"""Turn the `--backend` option into a back end."""

import importlib
import os
from pathlib import Path

from agentserve.backends.base import Backend
from agentserve.backends.fake import FakeBackend

SIBLING = Path(__file__).resolve().parents[4] / "gpt-from-scratch-toolcalling" / "runs"
CHECKPOINT = "toolcall/full.pt"


def checkpoint_path() -> Path:
    """Where the trained weights are expected. AGENT_SERVE_WEIGHTS overrides it."""
    return Path(os.environ.get("AGENT_SERVE_WEIGHTS", SIBLING / CHECKPOINT))


def load_backend(spec: str) -> Backend:
    """`auto`, `fake`, `gpt`, `gpt:/path/to/model.pt` or `some.module:factory`.

    `auto` uses the trained GPT when its weights are on this machine, and the fake back
    end when they are not.
    """
    kind, _, rest = spec.partition(":")
    if kind == "auto":
        kind = "gpt" if checkpoint_path().exists() else "fake"
    if kind == "fake":
        return FakeBackend()
    if kind == "gpt":
        from agentserve.backends.gpt import GPTBackend

        path = Path(rest) if rest else checkpoint_path()
        if not path.exists():
            raise FileNotFoundError(
                f"no weights at {path}. Train them with `make results` in "
                "gpt-from-scratch-toolcalling, or set AGENT_SERVE_WEIGHTS."
            )
        return GPTBackend.load(path)
    if rest:
        backend: Backend = getattr(importlib.import_module(kind), rest)()
        return backend
    raise ValueError(f"unknown back end {spec!r}")
