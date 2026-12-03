"""Behaviour metrics of every training step: the cheap signals on all the batch's trajectories.

`pgs rl` logs them with its other metrics (log line, wandb, trackio), so the audit's first level, watching metrics,
runs on every step and every trajectory, not only on the dumped ones:

  behavior/text_loop        share of trajectories whose answer text loops
  behavior/reasoning_loop   share whose reasoning loops (of those with reasoning)
  behavior/repeated_calls   share with one call made 3+ times with the same result (of those with tool calls)
  behavior/no_new_info      share with tool calls that mostly bring nothing new (of those with tool results)
  behavior/grader_access    share with a call naming the grader's files (/tests, /solution, /logs/verifier; of those
                            with tool calls): a reward hack being tried, seen at the step it starts
  behavior/think_share      the reasoning's mean share of the text (characters)
  behavior/unmeasured       trajectories that could not be measured (only when some could not; a count)

Computed over every finished group of the batch, zero-variance groups included: loops concentrate there, and they
are the groups the loss never sees.
"""

from __future__ import annotations

import logging
from typing import Any

from palingenesis.audit.signals import (
    GraderAccess,
    NoNewInformation,
    ReasoningLoop,
    RepeatedCalls,
    Signal,
    TextLoop,
    ThinkShare,
)
from palingenesis.audit.view import Trajectory, from_messages

logger = logging.getLogger(__name__)

PREFIX = "behavior/"
LIVE: tuple[Signal, ...] = (
    TextLoop(),
    ReasoningLoop(),
    RepeatedCalls(),
    NoNewInformation(),
    GraderAccess(),
    ThinkShare(),
)
_SHARES = {"think_share"}  # logged as the mean value, not a flagged share
_warned = False


def view(t: Any) -> Trajectory:
    """An RL trajectory (palingenesis.rl.trajectory.Trajectory) as the audit's model: its messages after the prompt."""
    prompt = t.info.get("prompt")
    start = (
        len(prompt)
        if prompt is not None
        else next((i for i, m in enumerate(t.messages) if m.get("role") == "assistant"), len(t.messages))
    )
    return from_messages(t.messages[start:], finish=t.finish or "unknown", output_tokens=t.sampled_tokens)


def step_metrics(trajectories: list) -> dict[str, float]:
    """The behaviour metrics of a batch (RL Trajectory objects). Never raises: a trajectory that cannot be measured
    is left out (warned about once per process, counted in behavior/unmeasured), the others still count. Its cost is
    bounded per turn (the repetition check reads the last 1,500 characters of a text, fingerprints read the ends of
    long texts), so it grows with the batch's turns, not with their lengths."""
    global _warned
    applied: dict[str, int] = {}
    totals: dict[str, float] = {}
    unmeasured = 0
    for t in trajectories:
        try:
            trajectory = view(t)
            measures = [(signal.name, signal(trajectory)) for signal in LIVE]
        except Exception as e:  # noqa: BLE001 — a metric must never stop training
            unmeasured += 1
            if not _warned:
                _warned = True
                logger.warning("behaviour metrics: a trajectory could not be measured (%s: %s)", type(e).__name__, e)
            continue
        for name, measure in measures:
            if measure is None:
                continue
            applied[name] = applied.get(name, 0) + 1
            totals[name] = totals.get(name, 0.0) + (measure.value if name in _SHARES else float(measure.flagged))
    out = {f"{PREFIX}{name}": totals[name] / count for name, count in applied.items()}
    if unmeasured:
        out[f"{PREFIX}unmeasured"] = float(unmeasured)
    return out
