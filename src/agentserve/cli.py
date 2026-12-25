"""Command line: serve, demo and the experiments."""

import argparse
import gzip
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentserve.config import POLICIES
from agentserve.machine import describe

RESULTS = Path("results")


def write(name: str, data: dict[str, Any]) -> None:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def run_calibrate(_: argparse.Namespace) -> None:
    from agentserve.backends.load import load_backend
    from agentserve.calibrate import calibrate

    write("cost_model.json", {**calibrate(load_backend("gpt")), "measured_on": describe()})


def run_exactness(_: argparse.Namespace) -> None:
    import torch

    from agentserve.backends.gpt import GPTBackend
    from agentserve.backends.load import checkpoint_path
    from agentserve.exactness import measure

    single = GPTBackend.load(checkpoint_path())
    double = GPTBackend.load(checkpoint_path(), dtype=torch.float64)
    write("exactness.json", {**measure(single, double), "measured_on": describe()})


def run_real(_: argparse.Namespace) -> None:
    from agentserve.backends.load import load_backend
    from agentserve.experiments import load_cost, real_model

    data = real_model(load_backend("gpt"), load_cost(RESULTS))
    write("real_model.json", {**data, "measured_on": describe()})


def run_shapes(_: argparse.Namespace) -> None:
    import torch

    from agentserve.exactness import shape_effect

    torch.set_num_threads(4)
    write("shape_effect.json", {**shape_effect(), "measured_on": describe()})


def run_sweeps(_: argparse.Namespace) -> None:
    from agentserve import experiments

    cost = experiments.load_cost(RESULTS)
    for name, cells in (
        ("policies", experiments.policy_cells()),
        ("hold", experiments.hold_cells()),
        ("blocks", experiments.block_cells()),
        ("fan_out", experiments.fan_out_cells()),
    ):
        path = RESULTS / f"{name}.jsonl"
        print(f"{path}: {experiments.run_sweep(cells, path, cost)} new rows")


def run_replay(args: argparse.Namespace) -> None:
    """Uses the stored shapes, so the sibling repositories are only needed with --extract."""
    from agentserve.experiments import load_cost
    from agentserve.experiments import run_replay as replay
    from agentserve.replay import extract

    source = RESULTS / "replay_source.json"
    if args.extract:
        write(source.name, {"runs": extract(args.extract)})
    runs = json.loads(source.read_text(encoding="utf-8"))["runs"]
    write("replay.json", replay(runs, load_cost(RESULTS)))


def run_live(args: argparse.Namespace) -> None:
    from agentserve.experiments import HOLD_MS, MEMORY, new_chat
    from agentserve.loadtest import run_live as play
    from agentserve.traffic import TrafficConfig, generate

    shape = TrafficConfig(minutes=1.0, agents_per_minute=60, chats_per_minute=30)
    sessions = generate(shape, 200, new_chat())
    folder = RESULTS / "live"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("continuous", "soft hold"):
        slug = name.replace(" ", "-")
        options = ["--backend", args.backend, "--policy", name, "--blocks", str(MEMORY["medium"])]
        options += ["--hold-ms", str(HOLD_MS)]
        log = folder / f"{slug}.jsonl"
        data = play(sessions, args.port, log, options)
        with gzip.GzipFile(f"{log}.gz", "wb", mtime=0) as packed:
            packed.write(log.read_bytes())
        log.unlink()
        settings = {"policy": name, "blocks": MEMORY["medium"], "hold_ms": HOLD_MS, "seed": 200}
        write(f"live/{slug}.json", {**settings, **data, "measured_on": describe()})


def run_timeline(args: argparse.Namespace) -> None:
    from agentserve.timeline import read_log, render

    title = "One busy minute on a small inference server"
    note = (
        "Agents and people share a 3.4M-parameter model on a laptop. Drawn from the server's own "
        "log. Agents call simulated tools and start subagents; all text is made up."
    )
    args.out.write_text(render(read_log(args.log), title, note), encoding="utf-8")
    print(f"wrote {args.out}")


def run_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from agentserve.backends.load import load_backend
    from agentserve.config import EngineConfig, policy
    from agentserve.server import create_app

    base = EngineConfig(num_blocks=args.blocks, max_batch=args.max_batch)
    app = create_app(load_backend(args.backend), policy(args.policy, base, args.hold_ms), args.log)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def run_demo(args: argparse.Namespace) -> None:
    from agentserve.demo import run

    run(args.port, print)


def run_report(_: argparse.Namespace) -> None:
    from agentserve.report import update_readme, write_results

    write_results(RESULTS)
    update_readme(RESULTS, Path("README.md"))
    print(f"wrote {RESULTS / 'RESULTS.md'} and the tables in README.md")


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent-serve", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def add(name: str, run: Callable[[argparse.Namespace], None], text: str) -> Any:
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(run=run)
        return command

    add("calibrate", run_calibrate, "time passes of the real model for the simulated clock")
    add("exactness", run_exactness, "compare engine tokens and logits with plain decoding")
    add("real", run_real, "run every policy on the trained model")

    add("shapes", run_shapes, "show that the shape of a matrix product changes its last bits")
    add("sweeps", run_sweeps, "simulated minutes over policies, memory, hold time and block size")
    replay = add("replay", run_replay, "replay recorded coding-agent runs at full length")
    replay.add_argument("--extract", type=Path, help="folder that holds the sibling repositories")

    live = add("live", run_live, "play one minute of traffic over HTTP in real time")
    live.add_argument("--port", type=int, default=8756)
    live.add_argument("--backend", default="gpt")

    timeline = add("timeline", run_timeline, "draw a server log as a static HTML page")
    timeline.add_argument("--log", type=Path, default=RESULTS / "live" / "soft-hold.jsonl.gz")
    timeline.add_argument("--out", type=Path, default=Path("docs") / "timeline.html")

    serve = add("serve", run_serve, "start the OpenAI-compatible server")
    serve.add_argument("--backend", default="auto", help="auto, fake, gpt[:path] or module:factory")
    serve.add_argument("--policy", default="soft hold", choices=POLICIES)
    serve.add_argument("--host", default="127.0.0.1", help="there is no sign-in; keep it local")
    serve.add_argument("--port", type=int, default=8755)
    serve.add_argument("--blocks", type=int, default=192)
    serve.add_argument("--max-batch", type=int, default=8)
    serve.add_argument("--hold-ms", type=float, default=4000.0)
    serve.add_argument("--log", type=Path, default=None)

    demo = add("demo", run_demo, "one agent over HTTP, then a comparison of the policies")
    demo.add_argument("--port", type=int, default=8757)
    add("report", run_report, "rebuild results/RESULTS.md and the README tables from raw files")

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
