"""Run the engine in its own thread and hand tokens to asyncio callers."""

import asyncio
import contextlib
import json
import logging
import queue
import threading
import time
from collections.abc import AsyncGenerator, Callable
from pathlib import Path

from agentserve.backends.base import Backend
from agentserve.config import EngineConfig
from agentserve.engine import Engine, Event, RejectedError
from agentserve.request import Job, Request

logger = logging.getLogger(__name__)


class EngineDownError(Exception):
    """The model failed and the engine stopped."""


Update = tuple[int | None, Job] | Exception


class LiveEngine:
    """The engine has one owner, this thread. Everyone else sends it small functions."""

    def __init__(self, backend: Backend, config: EngineConfig, log_path: Path | None = None):
        self._log_file = log_path.open("w", encoding="utf-8") if log_path else None
        start = time.perf_counter()
        self.engine = Engine(
            backend,
            config,
            lambda: (time.perf_counter() - start) * 1000,
            self._write if self._log_file else None,
        )
        self._inbox: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._listeners: dict[Job, Callable[[Update], None]] = {}
        self._stop = False
        self.failure: Exception | None = None
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop = True
        self._inbox.put(lambda: None)
        self._thread.join(timeout=10)
        if self._log_file:
            self._log_file.close()

    async def stream(self, request: Request) -> AsyncGenerator[tuple[int | None, Job]]:
        """Yield `(token, job)` as tokens appear, then `(None, job)` once it is finished.

        Leaving the loop early cancels the request, so a client that goes away does not
        keep memory.
        """
        if self.failure is not None:
            raise EngineDownError(str(self.failure))
        loop = asyncio.get_running_loop()
        updates: asyncio.Queue[Update] = asyncio.Queue()

        def notify(update: Update) -> None:
            with contextlib.suppress(RuntimeError):  # the loop is gone, nobody is listening
                loop.call_soon_threadsafe(updates.put_nowait, update)

        jobs: list[Job] = []

        def submit() -> None:
            try:
                job = self.engine.submit(request)
            except RejectedError as error:
                notify(error)
                return
            jobs.append(job)
            self._listeners[job] = notify

        self._inbox.put(submit)
        try:
            while True:
                update = await updates.get()
                if isinstance(update, Exception):
                    raise update
                yield update
                if update[0] is None:
                    return
        finally:
            self._inbox.put(lambda: self._drop(jobs))

    def _drop(self, jobs: list[Job]) -> None:
        for job in jobs:
            self._listeners.pop(job, None)
            self.engine.cancel(job)

    def _run(self) -> None:
        try:
            while not self._stop:
                self._take_messages()
                report = self.engine.step()
                if report is None:
                    continue
                for job, token in report.emitted:
                    if job in self._listeners:
                        self._listeners[job]((token, job))
                for job in report.finished:
                    listener = self._listeners.pop(job, None)
                    if listener is not None:
                        listener((None, job))
        except Exception as error:
            logger.exception("the engine stopped")
            self.failure = error
            for listener in self._listeners.values():
                listener(EngineDownError(str(error)))

    def _take_messages(self) -> None:
        """Run what callers sent. With no work left, sleep until the next message or hold end."""
        timeout = 0.0
        if not self.engine.busy:
            wakeup = self.engine.next_wakeup()
            timeout = 1.0 if wakeup is None else (wakeup - self.engine.clock()) / 1000
        with contextlib.suppress(queue.Empty):
            if timeout > 0:
                self._inbox.get(timeout=min(timeout, 1.0))()
            while True:
                self._inbox.get_nowait()()

    def _write(self, event: Event) -> None:
        assert self._log_file is not None
        self._log_file.write(json.dumps(event) + "\n")
