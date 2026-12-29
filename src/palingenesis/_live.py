"""One line at the bottom of the terminal that shows the work in progress, under everything else that is printed.

While a line is shown, what the process writes to the terminal through Python (logs, warnings, print, the progress bars of
other libraries) goes through `_Stream`, which removes the line first and puts it back after the last line break: a bar
that another library redraws without one has the bottom line for itself until it is done. The cursor is never hidden and
no other terminal mode is set, so a process that is killed leaves nothing to repair. Output of other processes is not
seen; it overwrites the line, which the next redraw puts back below it.

Never used for a log: palingenesis.terminal asks for it only where lines can be redrawn.
"""

import logging
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import IO

INTERVAL_S = 0.1
ERASE = "\r\x1b[2K"


class _Stream:
    """A terminal stream that makes room for what is written to it."""

    def __init__(self, file: IO[str]):
        self._file = file

    def write(self, text: str) -> int:
        return _screen.write(self._file, text)

    def writelines(self, lines) -> None:
        self.write("".join(lines))

    def __getattr__(self, name: str):
        return getattr(self._file, name)


class _Screen:
    def __init__(self):
        self.renders = []
        self._reset()

    def _reset(self) -> None:
        self.under_a_line = bool(self.renders)  # in a forked worker: the line that its parent goes on drawing
        self.lock = threading.RLock()
        self.renders: list[Callable[[], str]] = []  # the last one is shown
        self.file: IO[str] | None = None  # where the line is drawn
        self.line = ""  # as last rendered
        self.drawn = False
        self.fresh = True  # the last write ended a line
        self.stop = threading.Event()

    def write(self, file: IO[str], text: str) -> int:
        if not text:  # rich writes nothing at the end of a capture
            return 0
        if not self.renders:
            if self.under_a_line and self.fresh:
                file.write(ERASE)
            self.fresh = text[-1] in "\r\n"
            return file.write(text)
        with self.lock:
            self._erase()
            written = file.write(text)
            file.flush()
            self.fresh = text[-1] in "\r\n"
            self._draw()
            return written

    def tick(self) -> None:
        # rendered outside the lock: rich takes a lock of its own there, and holds it when it writes to a _Stream
        renders = self.renders[-1:]
        line = renders[0]() if renders else ""
        with self.lock:
            if renders == self.renders[-1:] and line != self.line:
                self._erase()
                self.line = line
                self._draw()

    def _erase(self) -> None:
        if self.drawn:
            self.file.write(ERASE)
            self.drawn = False

    def _draw(self) -> None:
        if self.fresh and self.renders and self.line:
            self.file.write(f"{self.line}\r")
            self.file.flush()
            self.drawn = True

    def push(self, render: Callable[[], str], file: IO[str]) -> None:
        with self.lock:
            first = not self.renders
            self.renders.append(render)
            if first:
                self.file, self.fresh, self.stop = file, True, threading.Event()
        if first:
            threading.Thread(target=self._run, args=(self.stop,), name="live-line", daemon=True).start()
        self.tick()

    def pop(self, render: Callable[[], str]) -> None:
        with self.lock:
            if render not in self.renders:  # in a forked worker
                return
            self.renders.remove(render)
            self._erase()
            self.line = ""
            if not self.renders:
                self.stop.set()
                self.file.flush()
        self.tick()

    def _run(self, stop: threading.Event) -> None:
        while not stop.wait(INTERVAL_S):
            self.tick()


_screen = _Screen()
# A forked worker (a DataLoader's) has no thread to redraw, and must not wait for a lock its parent's thread held
os.register_at_fork(after_in_child=_screen._reset)


def stream(file: IO[str]) -> IO[str]:
    """`file`, making room for the line whenever there is one. Consoles that print next to it need this."""
    return file if isinstance(file, _Stream) or not file.isatty() else _Stream(file)


@contextmanager
def line(render: Callable[[], str], file: IO[str]) -> Iterator[None]:
    """Show what `render` returns, asked ten times a second from another thread, below everything that is printed."""
    raw = file._file if isinstance(file, _Stream) else file
    render = _guarded(render)
    with _redirected():
        _screen.push(render, raw)
        try:
            yield
        finally:
            _screen.pop(render)


def _guarded(render: Callable[[], str]) -> Callable[[], str]:
    """An error in what a line shows is not worth the run it describes."""

    def safe() -> str:
        try:
            return render()
        except Exception as error:  # noqa: BLE001
            return f"  ({type(error).__name__} in the status line)"

    return safe


@contextmanager
def _redirected() -> Iterator[None]:
    """sys.stdout, sys.stderr and the log handlers that hold them write through a _Stream."""
    before = sys.stdout, sys.stderr
    through = {id(file): stream(file) for file in before}
    sys.stdout, sys.stderr = (through[id(file)] for file in before)
    handlers = [
        handler
        for log in [logging.root, *logging.root.manager.loggerDict.values()]
        for handler in getattr(log, "handlers", [])
        if isinstance(handler, logging.StreamHandler) and id(handler.stream) in through
    ]
    for handler in handlers:
        handler.setStream(through[id(handler.stream)])
    try:
        yield
    finally:
        sys.stdout, sys.stderr = before
        for handler in handlers:
            if isinstance(handler.stream, _Stream):
                handler.setStream(handler.stream._file)
