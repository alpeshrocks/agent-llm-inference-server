FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8755
# Mount a checkpoint and set AGENT_SERVE_WEIGHTS to use the real model.
CMD ["uv", "run", "--no-sync", "agent-serve", "serve", "--host", "0.0.0.0"]
