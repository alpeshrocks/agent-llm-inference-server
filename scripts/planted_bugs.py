"""Plant one bug at a time in the scheduler and check that the tests notice.

A test suite that passes says little unless it also fails when the code is wrong. Every
bug below is a mistake that is easy to make in a cache with shared blocks.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
BUGS = [
    (
        "the last prompt token is taken from the cache, so nothing is left to compute",
        "engine.py",
        "cached = self.tree.match(job.tokens[:-1])",
        "cached = self.tree.match(job.tokens)",
    ),
    (
        "cached blocks are not protected while room is made for the rest",
        "engine.py",
        "            self.pool.acquire(cached)\n        need =",
        "        need =",
    ),
    (
        "a job keeps its own duplicate blocks after storing them",
        "engine.py",
        "        job.blocks[:full] = shared\n",
        "",
    ),
    (
        "a preempted job does not give its blocks back",
        "engine.py",
        "        self.pool.release(job.blocks)\n        job.blocks, job.computed",
        "        job.blocks, job.computed",
    ),
    (
        "a hold is never given back",
        "engine.py",
        "self.pool.release(self.holds.pop(session).blocks)",
        "self.holds.pop(session)",
    ),
    (
        "one block too few is reserved when a reply crosses a block border",
        "blocks.py",
        "return -(-tokens // self.block_size)",
        "return max(1, tokens // self.block_size)",
    ),
    (
        "eviction ignores that a block is in use",
        "radix.py",
        "while node.blocks and freed < count and self.pool.refs(node.blocks[-1]) == 0:",
        "while node.blocks and freed < count:",
    ),
    (
        "splitting an edge leaves the blocks on the wrong half",
        "radix.py",
        "node.tokens[length:], node.blocks[count:], upper",
        "node.tokens[length:], node.blocks[:count], upper",
    ),
    (
        "the match runs one block past the shared part",
        "radix.py",
        "            position += matched\n",
        "            position += matched + self.size\n",
    ),
]


def tests_fail(source: Path) -> bool:
    command = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"]
    command += ["tests/test_engine.py", "tests/test_blocks_radix.py"]
    env = {**os.environ, "PYTHONPATH": str(source)}
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, timeout=240)  # noqa: S603
    return done.returncode == 1


def main() -> None:
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "src"
        shutil.copytree(ROOT / "src", source)
        rows.append({"bug": "none", "caught": tests_fail(source)})
        for name, file, old, new in BUGS:
            path = source / "agentserve" / file
            text = path.read_text(encoding="utf-8")
            if text.count(old) != 1:
                raise SystemExit(f"cannot plant: {name}")
            path.write_text(text.replace(old, new), encoding="utf-8")
            rows.append({"bug": name, "caught": tests_fail(source)})
            path.write_text(text, encoding="utf-8")
    (ROOT / "results" / "planted_bugs.json").write_text(json.dumps(rows, indent=1) + "\n")
    for row in rows:
        print("caught" if row["caught"] else "not caught", "-", row["bug"])  # noqa: T201


if __name__ == "__main__":
    main()
