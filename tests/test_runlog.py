"""The readable lines of a long run: they stay out of the way of the step-line parser, and their numbers hold."""

import io
import logging
import re
import sys

import pytest

from palingenesis import runlog
from palingenesis.agent_tooling._logparse import parse_evals, parse_steps


@pytest.fixture
def log(caplog):
    caplog.set_level(logging.INFO)
    return logging.getLogger("t")


@pytest.fixture
def clock(monkeypatch):
    at = [0.0]
    monkeypatch.setattr(runlog.time, "monotonic", lambda: at[0])
    return at


def test_time_left_counts_what_happens_between_steps_but_not_the_first_one(clock):
    pace = runlog.Pace(total=100)
    assert pace.left() is None
    clock[0] = 300.0  # compilation
    pace.step(1)
    assert pace.left() is None and pace.describe() == "step 1 of 100 (1%)"
    for step in range(2, 12):
        clock[0] += 30.0 if step == 5 else 10.0  # an evaluation after step 4
        pace.step(step)
    assert pace.left() == pytest.approx(12.0 * 89)
    assert pace.describe().startswith("step 11 of 100 (11%), 17m 48s left, ends about 20")
    pace.step(100)
    assert pace.left() is None


def test_an_alarm_is_raised_once_and_cleared(log, caplog):
    alarms = runlog.Alarms(log, {"truncated": (0.2, "raise the budget")}, window=3)
    values = [0.9, 0.0, float("nan"), 0.0, 0.3, 0.6, 0.6, 0.6, 0.0, 0.0, 0.0]
    for step, value in enumerate(values, 1):
        alarms.check(step, {"truncated": value, "other": 1.0})
    alarms.check(12, {})
    levels = [r.levelname for r in caplog.records]
    assert levels == [
        "WARNING",
        "INFO",
        "WARNING",
        "INFO",
    ]  # 0.9 0 0 | 0 0 0.3 | 0 0.3 0.6 ... | 0.6 0 0 is still above?
    assert alarms.seen().count("truncated (steps") == 2 and not alarms.raised


def test_the_lines_are_not_step_lines(log, caplog, clock):
    pace = runlog.Pace(10)
    pace.step(1)
    clock[0] = 5.0
    pace.step(2)
    runlog.summary(log, "run", [("model", "m"), ("output", "runs/x")])
    with runlog.phase(log, "loading the policy"):
        clock[0] = 47.0
    log.info(f"progress: {pace.describe()}")
    runlog.failed(log, RuntimeError("loss=nan at step=3 \nmore"), "in training after step 2", None)
    text = "\n".join(f"[rank 0] 10:00:00 | {r.levelname} | {r.getMessage()}" for r in caplog.records)
    assert "run: model   m\n" in text and "startup: done in 42s: loading the policy" in text
    assert "RuntimeError: loss=nan" in text and "more" not in text
    assert parse_steps(text.replace("loss=nan at step=3 ", "")) == [] and parse_evals(text) == []


def test_a_phase_that_fails_does_not_claim_to_be_done(log, caplog):
    with pytest.raises(ValueError), runlog.phase(log, "loading"):
        raise ValueError
    assert [r.getMessage() for r in caplog.records] == ["startup: loading"]


# ── the log on a terminal ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "level, message, styled",
    [
        (logging.INFO, "run: model  x", "\x1b[1mrun:\x1b[0m model  x"),
        (logging.INFO, "step=10 loss=1.2", "\x1b[1mstep=10\x1b[0m loss=1.2"),
        (logging.INFO, "step 10 | kl=0.1", "\x1b[1mstep 10\x1b[0m | kl=0.1"),
        (logging.INFO, "a line | INFO | with bars", "a line | INFO | with bars"),
        (logging.WARNING, "careful", "\x1b[33mcareful\x1b[0m"),
        (logging.ERROR, "broken\nTraceback", "\x1b[1;31mbroken\x1b[0m\nTraceback"),
    ],
)
def test_a_colour_terminal_shows_the_same_characters(level, message, styled):
    record = logging.LogRecord("t", level, "f", 1, message, None, None)
    form = "[rank 0] %(levelname)s | %(message)s".replace("%(levelname)s", "12:00:00 | %(levelname)s")
    plain = logging.Formatter(form).format(record)
    coloured = runlog.TerminalFormatter(form).format(record)
    assert coloured.endswith(styled) and re.sub(r"\x1b\[[\d;]*m", "", coloured) == plain


@pytest.mark.parametrize("tty, env, coloured", [(True, {}, True), (True, {"PGS_PLAIN": "1"}, False), (True, {"NO_COLOR": "1"}, False), (False, {"FORCE_COLOR": "1"}, False)])  # fmt: skip
def test_only_a_colour_terminal_gets_escape_codes(monkeypatch, tty, env, coloured):
    from palingenesis.logging import setup_logging

    class Stream(io.StringIO):
        def isatty(self):
            return tty

    for name in ("PGS_PLAIN", "NO_COLOR", "FORCE_COLOR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    root, stream = logging.getLogger(), Stream()
    before = root.handlers[:], root.level
    monkeypatch.setattr(sys, "stderr", stream)
    try:
        setup_logging(0)
        runlog.launched(logging.getLogger("t"), "pgs train x.yaml", ("output", "runs/x"))
    finally:
        root.handlers[:], level = before
        root.setLevel(level)
    said = stream.getvalue()
    assert ("\x1b[" in said) == coloured
    lines = re.sub(r"\x1b\[[\d;]*m", "", said).splitlines()
    assert [line.split(" | INFO | ")[1].split()[1] for line in lines] == ["launched", "command", "output"]
