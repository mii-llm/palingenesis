"""The lines that make the log of a long run (`pgs train`, `pgs rl`, `pgs distill`) readable afterwards.

They come on top of the step lines and share four prefixes, so that

    grep -E ' (run|startup|progress|end): |WARNING|ERROR' train.log

tells the story of a run in one screen: `run:` what it is, `startup:` what it is loading or waiting for, `progress:`
where it is and how long it still takes, `end:` how it ended. The prefix of a log line has no date, so these lines
carry it where days matter. None of them contains `step=N`, `step N |` or `loss=N`: those are the step lines, which
`pgs monitor` and `pgs loss` read.
"""

import logging
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta

from palingenesis.terminal import duration

RECENT = 20  # steps whose pace gives the time left


def now() -> str:
    return f"{datetime.now():%Y-%m-%d %H:%M:%S}"


def summary(logger: logging.Logger, prefix: str, rows: Sequence[tuple[str, str]]) -> None:
    """Aligned `prefix: label  value` lines, one log record each."""
    width = max((len(label) for label, _ in rows), default=0)
    for label, value in rows:
        logger.info(f"{prefix}: {label:<{width}}  {value}")


@contextmanager
def phase(logger: logging.Logger, what: str) -> Iterator[None]:
    """`startup: what` when slow work starts and how long it took when it is done, so that a log that stops says where."""
    logger.info(f"startup: {what}")
    start = time.monotonic()
    yield
    logger.info(f"startup: done in {duration(time.monotonic() - start)}: {what}")


class Pace:
    """The time a run still takes, from the wall time between its last steps: evaluations and checkpoints between them
    count, the first step (compilation) does not."""

    def __init__(self, total: int):
        self.total = total
        self._ends: deque[tuple[int, float]] = deque(maxlen=RECENT + 1)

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


class Alarms:
    """Warns once when the mean of a metric over its last values goes above its limit, and says when it is back below.
    limits: {metric: (limit, what it means and what to do)}."""

    def __init__(self, logger: logging.Logger, limits: Mapping[str, tuple[float, str]], window: int = 10):
        self.logger, self.limits, self.window = logger, limits, window
        self.raised: dict[str, int] = {}  # metric -> step at which its alarm was raised, while it lasts
        self.history: list[str] = []  # for the end of the run: "truncated (steps 60 to 74)"
        self._values = {name: deque(maxlen=window) for name in limits}

    def check(self, step: int, metrics: Mapping[str, float]) -> None:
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
    logger.error(f"end: {kind}  {now()}, {where}: {cause} ({kept})")
