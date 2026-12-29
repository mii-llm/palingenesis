"""The readable lines of a long run: they stay out of the way of the step-line parser, and their numbers hold."""

import logging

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
