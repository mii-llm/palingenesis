"""The lines that make the log of a long run (`pgs train`, `pgs rl`, `pgs distill`) readable afterwards.

They come on top of the step lines and share four prefixes, so that

    grep -E ' (run|startup|progress|end): |WARNING|ERROR' train.log

tells the story of a run in one screen: `run:` what it is, `startup:` what it is loading or waiting for, `progress:`
where it is and how long it still takes, `end:` how it ended. The prefix of a log line has no date, so these lines
carry it where days matter. None of them contains `step=N`, `step N |` or `loss=N`: those are the step lines, which
`pgs monitor` and `pgs loss` read.
"""

import ctypes
import logging
import math
import os
import re
import signal
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta

from palingenesis import __version__, terminal
from palingenesis.terminal import duration

RECENT = 20  # steps whose pace gives the time left
_MARKS = re.compile(r"(run|startup|progress|end):|(step|eval)[= ]\d+")
_LEVELS = {logging.WARNING: "\x1b[33m", logging.ERROR: "\x1b[1;31m", logging.CRITICAL: "\x1b[1;31m"}
_phases: list[str] = []  # the open `phase`s, the inner one last


class TerminalFormatter(logging.Formatter):
    """The log of a run on a colour terminal: the same characters as in a file, with what repeats on every line (rank,
    time, level) dim, the `run:` / `startup:` / `progress:` / `end:` prefixes and the step in bold, warnings yellow and
    errors red. Only for a handler whose stream is a terminal: a file never gets an escape code."""

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        head, bar, message = line.partition(f"| {record.levelname} | ")
        if not bar:
            return line
        if colour := next((c for level, c in reversed(_LEVELS.items()) if record.levelno >= level), None):
            first, newline, rest = message.partition("\n")  # a traceback below the message stays as it is
            return f"\x1b[2m{head}|\x1b[0m {colour}{record.levelname}\x1b[0m \x1b[2m|\x1b[0m {colour}{first}\x1b[0m{newline}{rest}"
        if mark := _MARKS.match(message):
            message = f"\x1b[1m{mark[0]}\x1b[0m{message[mark.end() :]}"
        return f"\x1b[2m{head}{bar.rstrip()}\x1b[0m {message}"


def now() -> str:
    return f"{datetime.now():%Y-%m-%d %H:%M:%S}"


def summary(logger: logging.Logger, prefix: str, rows: Sequence[tuple[str, str]]) -> None:
    """Aligned `prefix: label  value` lines, one log record each."""
    width = max((len(label) for label, _ in rows), default=0)
    for label, value in rows:
        logger.info(f"{prefix}: {label:<{width}}  {value}")


def launched(logger: logging.Logger, command: str | None, *more: tuple[str, str]) -> None:
    """The first lines of a run, before anything is loaded: when, where, which version, what was typed. A run that dies
    while it loads has at least these."""
    typed = [("command", command)] if command else []
    summary(logger, "run", [("launched", f"{terminal.job_fact()[1]}, pgs {__version__}"), *typed, *more])


@contextmanager
def phase(logger: logging.Logger, what: str, prefix: str = "startup") -> Iterator[None]:
    """`startup: what` when slow work starts and how long it took when it is done, so that a log that stops says where.
    prefix: "progress" for work in the middle of the run."""
    logger.info(f"{prefix}: {what}")
    start = time.monotonic()
    _phases.append(what)
    try:
        yield
    finally:
        _phases.remove(what)
    logger.info(f"{prefix}: done in {duration(time.monotonic() - start)}: {what}")


class Pace:
    """The time a run still takes, from the wall time between its last steps: evaluations and checkpoints between them
    count, the first step (compilation) does not. recent: over how many steps; where evaluations and checkpoints are
    rare and long, enough to hold several of them, or the time left jumps after each."""

    def __init__(self, total: int, recent: int = RECENT):
        self.total = total
        self._ends: deque[tuple[int, float]] = deque(maxlen=recent + 1)

    def step(self, step: int) -> None:
        """To be called at the end of every step, with the number of steps done."""
        self._ends.append((step, time.monotonic()))

    def left(self) -> float | None:
        """Seconds, or None while it cannot be known."""
        if len(self._ends) < 2:
            return None
        (first, start), (last, end) = self._ends[0], self._ends[-1]
        if last <= first or last >= self.total:
            return None
        return (end - start) / (last - first) * (self.total - last)

    def describe(self) -> str:
        """`step 40 of 500 (8%), 10h 05m left, ends about 2026-12-30 01:02`."""
        done = self._ends[-1][0] if self._ends else 0
        text = f"step {done:,} of {self.total:,} ({done / max(self.total, 1):.0%})"
        left = self.left()
        if left is None:
            return text
        return f"{text}, {duration(left)} left, ends about {datetime.now() + timedelta(seconds=left):%Y-%m-%d %H:%M}"


@dataclass
class State:
    """Where a run is, for `status`."""

    doing: str = ""
    step: int = 0
    total: int = 0
    left: float | None = None
    figures: str = ""  # of the last logged step


@contextmanager
def status(read: Callable[[], State]) -> Iterator[None]:
    """Under the log of a run on an interactive terminal, its bottom line: the step, the time left, what goes on now and
    for how long. A first step that compiles, an evaluation, a checkpoint: work without a log line for minutes is seen to
    be alive. Nothing in a log. `read` is called from another thread and must not touch the GPU."""
    console = terminal.make_console(sys.stderr)
    now, since = None, time.monotonic()

    def parts() -> list[terminal.Part]:
        nonlocal now, since
        state = read()
        doing = _phases[-1] if _phases else state.doing
        if now != (doing, state.step):
            now, since = (doing, state.step), time.monotonic()
        spent = time.monotonic() - since
        shown: list[terminal.Part] = []
        if state.total:
            share = state.step / state.total
            shown = [(f"step {state.step:,}/{state.total:,}", "bold", 0), (terminal.bar(share, console), "", 5),
                     (f"{share:.0%}", "", 6)]  # fmt: skip
            if state.left is not None:
                shown.append((f"{duration(state.left)} left", "cyan", 3))
            shown.append((state.figures, "", 4))
        return [*shown, (doing, "", 1), (duration(spent) if spent >= 2 else "", "cyan", 2)]

    with terminal.status(console, parts):
        yield


class Course:
    """A figure with its course so far, for `State.figures`: `loss 1.234 █▆▅▃▂▂▁▁`."""

    def __init__(self, name: str = "", digits: str = ".3g"):
        self.name, self.digits = name, digits
        self._values: deque[float] = deque(maxlen=2000)

    def add(self, value: float) -> str:
        self._values.append(float(value))
        curve = terminal.sparkline(list(self._values), width=12) if len(self._values) > 1 else ""
        return f"{self.name} {value:{self.digits}} {curve}".strip()


def metric_line(metrics: Mapping[str, float], first: tuple[str, ...] = ()) -> str:
    """`key=value` of every metric: those of `first` in that order (`kl/` and `pass@` stand for all with this start),
    then the others by name, so that what decides is at the start of a line of a hundred numbers."""
    names = sorted(metrics)
    head = [n for f in first for n in names if n == f or (f.endswith(("/", "@")) and n.startswith(f))]
    order = list(dict.fromkeys([*head, *names]))
    return " ".join(f"{name}={number(metrics[name])}" for name in order)


def number(value: float) -> str:
    """Four digits; a count, and what is above 10,000, in full: `1.235e+06` tokens cannot be added up."""
    value = float(value)
    if math.isfinite(value) and abs(value) < 1e15 and (value.is_integer() or abs(value) >= 1e4):
        return f"{value:.0f}"
    return f"{value:.4g}"


class Alarms:
    """Warns once when the mean of a metric over its last values goes above its limit, and says when it is back below.
    limits: {metric: (limit, what it means and what to do)}. lowest: {metric that should fall: (factor, what it means)}:
    warns when that mean is more than `factor` times the lowest it has been. finite: metrics that warn at once when they
    are not a number, for which no mean is needed."""

    def __init__(
        self,
        logger: logging.Logger,
        limits: Mapping[str, tuple[float, str]],
        window: int = 10,
        lowest: Mapping[str, tuple[float, str]] | None = None,
        finite: tuple[str, ...] = (),
    ):
        self.logger, self.limits, self.window, self.lowest, self.finite = logger, limits, window, lowest or {}, finite
        self._least: dict[str, tuple[float, int]] = {}  # metric -> its lowest mean and the step of it
        self.raised: dict[str, int] = {}  # metric -> step at which its alarm was raised, while it lasts
        self.history: list[str] = []  # for the end of the run: "truncated (steps 60 to 74)"
        self._values = {name: deque(maxlen=window) for name in (*limits, *self.lowest)}

    def _broken(self, step: int, metrics: Mapping[str, float]) -> None:
        for name in self.finite:
            if name not in metrics:
                continue
            key, bad = f"{name} not finite", not math.isfinite(metrics[name])
            if bad and key not in self.raised:
                self.raised[key] = step
                self.logger.warning(
                    f"alarm at step {step}: {name} is {metrics[name]}: the weights may be broken from this step on; "
                    "go back to a checkpoint before it, and lower the learning rate or look at the batch"
                )
            elif not bad and key in self.raised:
                self.history.append(f"{key} (steps {self.raised.pop(key)} to {step})")
                self.logger.info(f"progress: alarm cleared at step {step}: {name} {metrics[name]:.3g}")

    def _risen(self, step: int, metrics: Mapping[str, float]) -> None:
        for name, (factor, meaning) in self.lowest.items():
            values = self._values[name]
            if name not in metrics or not math.isfinite(metrics[name]):
                continue
            values.append(float(metrics[name]))
            if len(values) < self.window:
                continue
            mean = sum(values) / len(values)
            least, at = self._least.get(name, (math.inf, step))
            if mean < least:
                least, at = self._least[name] = mean, step
            over = least > 0 and mean > factor * least
            if over and name not in self.raised:
                self.raised[name] = step
                self.logger.warning(
                    f"alarm at step {step}: {name} {mean:.3g} is {mean / least:.1f}x its lowest ({least:.3g} at step "
                    f"{at}, means of {len(values)}; limit {factor:g}x): {meaning}"
                )
            elif not over and name in self.raised:
                self.history.append(f"{name} (steps {self.raised.pop(name)} to {step})")
                self.logger.info(f"progress: alarm cleared at step {step}: {name} {mean:.3g}")

    def check(self, step: int, metrics: Mapping[str, float]) -> None:
        self._broken(step, metrics)
        self._risen(step, metrics)
        for name, (limit, meaning) in self.limits.items():
            values = self._values[name]
            if name not in metrics or metrics[name] != metrics[name]:  # absent, or NaN: nothing was measured
                continue
            values.append(float(metrics[name]))
            if len(values) < self.window:
                continue
            mean = sum(values) / len(values)
            if mean > limit and name not in self.raised:
                self.raised[name] = step
                self.logger.warning(
                    f"alarm at step {step}: {name} {mean:.3g} > {limit:g} (mean of {len(values)}): {meaning}"
                )
            elif mean <= limit and name in self.raised:
                self.history.append(f"{name} (steps {self.raised.pop(name)} to {step})")
                self.logger.info(f"progress: alarm cleared at step {step}: {name} {mean:.3g}")

    def seen(self) -> str:
        """Every alarm of the run, or `none`."""
        return ", ".join([*self.history, *(f"{name} (since step {at})" for name, at in self.raised.items())]) or "none"


def failed(logger: logging.Logger, error: BaseException, where: str, checkpoint: str | None) -> None:
    """One line that says why a run ends, before the teardown and the traceback, which may come minutes later. where:
    "in evaluation after step 3120"; checkpoint: the last complete one of this run."""
    reason = next(iter(str(error).strip().splitlines()), "")
    kind = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
    kept = f"last complete checkpoint: {checkpoint}" if checkpoint else "no checkpoint written by this process"
    cause = type(error).__name__ + (f": {reason}" if reason else "")
    if error.__cause__ is not None:  # `raise ... from`: a worker thread's own error says more than its re-raise
        first = next(iter(str(error.__cause__).strip().splitlines()), "")
        cause += f", from {type(error.__cause__).__name__}" + (f": {first}" if first else "")
    logger.error(f"end: {kind}  {now()}, {where}: {cause} ({kept})")
    error.in_log = True  # palingenesis._entry does not say it again


def on_sigterm(logger: logging.Logger, where: Callable[[], str], checkpoint: Callable[[], str | None]) -> None:
    """Log one line when SIGTERM (a Slurm time limit, scancel, torchrun stopping its workers) ends this process, which
    otherwise leaves no trace. Does nothing when a handler is installed already, or off the main thread.

    The process still dies from the signal, at once: a handler in Python would only run when the main thread leaves the
    call it is in, and a rank stuck in a collective would survive. So the interpreter's C handler wakes a thread, which
    logs, puts the default action back and sends the signal again. The Python handler does the same, in case a library
    has replaced the wakeup descriptor since: the signal must never be swallowed."""
    if os.name != "posix":
        return
    if threading.current_thread() is not threading.main_thread() or signal.getsignal(signal.SIGTERM) != signal.SIG_DFL:
        return
    read, write = os.pipe()
    os.set_blocking(write, False)
    if (previous := signal.set_wakeup_fd(write, warn_on_full_buffer=False)) != -1:  # someone else listens there
        signal.set_wakeup_fd(previous)
        os.close(read)
        os.close(write)
        return
    first = threading.Lock()

    def end():
        if not first.acquire(blocking=False):
            return
        try:
            kept = checkpoint()
            kept = f"last complete checkpoint: {kept}" if kept else "no checkpoint written by this process"
            logger.error(f"end: terminated  {now()}, {where()}: SIGTERM received ({kept})")
        finally:
            ctypes.pythonapi.PyOS_setsig(signal.SIGTERM, None)  # signal.signal() works in the main thread only
            os.kill(os.getpid(), signal.SIGTERM)

    def listen():
        while signal.SIGTERM not in os.read(read, 64):  # other signals arrive here too
            pass
        end()

    signal.signal(signal.SIGTERM, lambda *_: end())

    def forget():  # a forked worker shares the pipe: its own SIGTERM is not this process's
        if signal.getsignal(signal.SIGTERM) not in (signal.SIG_DFL, None):
            signal.set_wakeup_fd(-1)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)

    os.register_at_fork(after_in_child=forget)
    threading.Thread(target=listen, name="sigterm-log", daemon=True).start()
