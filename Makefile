.PHONY: setup lint typecheck test check demo serve results exactness live report

setup:  ## install Python and the packages in uv.lock
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

demo:  ## offline: one agent over HTTP, then the policies side by side
	uv run agent-serve demo

serve:  ## http://127.0.0.1:8755/v1/chat/completions
	uv run agent-serve serve

results:  ## everything that needs no weights, then the tables (about 10 minutes)
	uv run agent-serve shapes
	uv run agent-serve sweeps
	uv run agent-serve replay
	uv run python scripts/planted_bugs.py
	uv run agent-serve report

exactness:  ## needs the trained weights
	uv run agent-serve exactness
	uv run agent-serve real

live:  ## needs the trained weights: two real minutes over HTTP, then the timeline
	uv run agent-serve live
	uv run agent-serve timeline

report:
	uv run agent-serve report
