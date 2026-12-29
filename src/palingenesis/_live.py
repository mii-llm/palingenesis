"""One line at the bottom of the terminal that shows the work in progress, under everything else that is printed.

While a line is shown, what the process writes to the terminal through Python (logs, warnings, print, the progress bars of
other libraries) goes through `_Stream`, which removes the line first and puts it back after the last line break: a bar
that another library redraws without one has the bottom line for itself until it is done. The cursor is never hidden and
no other terminal mode is set, so a process that is killed leaves nothing to repair. Output of other processes is not
seen; it overwrites the line, which the next redraw puts back below it.

It leaves the bottom of the terminal alone while someone is asked something there (input(), breakpoint(), a password) and
while the process runs in the background of its shell.

Never used for a log: palingenesis.terminal asks for it only where lines can be redrawn.
"""

import functools
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import IO

try:
    import termios
except ImportError:  # Windows
    termios = None

INTERVAL_S = 0.1
DELAY_S = 0.3  # work that is done before leaves no trace: a line that flashes says nothing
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
        self.asking: tuple[int, object, int] | None = None  # (thread, frame, lasti) while input() waits for an answer
        self.stop = threading.Event()
        self.since = 0.0  # when the first of the lines was asked for
        self.seen = 0.0  # when a line was last on the screen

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
        now = time.monotonic()
        if now - self.since < DELAY_S and now - self.seen > DELAY_S:  # between two lines there is no gap
            return
        # rendered outside the lock: rich takes a lock of its own there, and holds it when it writes to a _Stream
        renders = self.renders[-1:]
        line = renders[0]() if renders else ""
        with self.lock:
            if renders == self.renders[-1:] and line != self.line:
                if self.drawn and not self._is_free():  # the prompt, or the shell, is where the line was
                    self.drawn = False
                self._erase()
                self.line = line
                self._draw()

    def _erase(self) -> None:
        if self.drawn:
            self.drawn = False
            self._put(ERASE)

    def _draw(self) -> None:
        if self.fresh and self.renders and self.line and self._is_free():
            self.drawn = self._put(f"{self.line}\r")
            self.seen = time.monotonic()

    def _put(self, text: str) -> bool:
        """Never an error: the terminal of a run that goes on without it (disown) may be closed."""
        try:
            self.file.write(text)
            self.file.flush()
            return True
        except (OSError, ValueError):
            return False

    def _is_free(self) -> bool:
        """Whether nobody else needs the bottom of the terminal now: a prompt, or the shell this process left."""
        if self.asking is not None:
            tid, frame, lasti = self.asking
            if frame is not None:
                # input() only emits builtins.input/result on normal return, not on EOFError / KeyboardInterrupt
                cur = sys._current_frames().get(tid)
                if cur is not frame or cur.f_lasti != lasti:
                    self.asking = None
            if self.asking is not None:
                return False
        try:
            fd = self.file.fileno()
            # readline and getpass switch the echo off while they wait
            return os.tcgetpgrp(fd) == os.getpgrp() and bool(termios.tcgetattr(fd)[3] & termios.ECHO)
        except (OSError, AttributeError, *([termios.error] if termios else [])):  # not this process's own terminal
            return True

    def on_event(self, event: str, _args) -> None:
        if event == "builtins.input" and self.renders:
            try:
                frame = sys._getframe(1)
                where = (threading.get_ident(), frame, frame.f_lasti)
            except ValueError:
                where = (threading.get_ident(), None, -1)
            with self.lock:
                self._erase()
                self.asking = where
        elif event == "builtins.input/result":
            self.asking = None

    def push(self, render: Callable[[], str], file: IO[str]) -> None:
        with self.lock:
            first = not self.renders
            self.renders.append(render)
            if first:
                self.since = time.monotonic()
                self.file, self.fresh, self.asking, self.stop = file, True, None, threading.Event()
        if first:
            _watch_input()
            threading.Thread(target=self._run, args=(self.stop,), name="live-line", daemon=True).start()
        self.tick()

    def pop(self, render: Callable[[], str]) -> None:
        with self.lock:
            if render not in self.renders:  # in a forked worker
                return
            self.renders.remove(render)
            if self.drawn:
                self.seen = time.monotonic()
            self._erase()
            self.line = ""
            if not self.renders:
                self.stop.set()
        self.tick()

    def _run(self, stop: threading.Event) -> None:
        while not stop.wait(INTERVAL_S):
            self.tick()


_screen = _Screen()
# A forked worker (a DataLoader's) has no thread to redraw, and must not wait for a lock its parent's thread held
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_screen._reset)


@functools.cache
def _watch_input() -> None:
    """input() may write its prompt from C, past any _Stream; the interpreter announces every call to audit hooks."""
    sys.addaudithook(_screen.on_event)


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
    saved = [
        (handler, handler.stream)
        for log in [logging.root, *logging.root.manager.loggerDict.values()]
        for handler in getattr(log, "handlers", [])
        if isinstance(handler, logging.StreamHandler) and id(handler.stream) in through
    ]
    for handler, orig in saved:
        handler.setStream(through[id(orig)])
    try:
        yield
    finally:
        sys.stdout, sys.stderr = before
        for handler, orig in saved:
            if handler.stream is through[id(orig)]:
                handler.setStream(orig)
