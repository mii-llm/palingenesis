"""Behaviour metrics of every training step: the cheap signals on all the batch's trajectories.

`pgs rl` logs them with its other metrics (log line, wandb, trackio), so the audit's first level, watching metrics,
runs on every step and every trajectory, not only on the dumped ones:

  behavior/text_loop        share of trajectories whose answer text loops
  behavior/reasoning_loop   share whose reasoning loops (of those with reasoning)
  behavior/repeated_calls   share with one call made 3+ times with the same result (of those with tool calls)
  behavior/no_new_info      share with tool calls that mostly bring nothing new (of those with tool results)
  behavior/think_share      the reasoning's mean share of the text (characters)

Computed over every finished group of the batch, zero-variance groups included: loops concentrate there, and they
are the groups the loss never sees.
"""

from __future__ import annotations

import logging
from typing import Any

from palingenesis.audit.signals import NoNewInformation, ReasoningLoop, RepeatedCalls, Signal, TextLoop, ThinkShare
from palingenesis.audit.view import Trajectory, from_messages

logger = logging.getLogger(__name__)

PREFIX = "behavior/"
LIVE: tuple[Signal, ...] = (TextLoop(), ReasoningLoop(), RepeatedCalls(), NoNewInformation(), ThinkShare())
_SHARES = {"think_share"}  # logged as the mean value, not a flagged share
_failed = False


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
    """The behaviour metrics of a batch (RL Trajectory objects). Never raises: a failure is logged once."""
    global _failed
    if not trajectories or _failed:
        return {}
    try:
        applied: dict[str, int] = {}
        totals: dict[str, float] = {}
        for t in trajectories:
            trajectory = view(t)
            for signal in LIVE:
                measure = signal(trajectory)
                if measure is None:
                    continue
                applied[signal.name] = applied.get(signal.name, 0) + 1
                value = measure.value if signal.name in _SHARES else float(measure.flagged)
                totals[signal.name] = totals.get(signal.name, 0.0) + value
        return {f"{PREFIX}{name}": totals[name] / count for name, count in applied.items()}
    except Exception as e:  # noqa: BLE001 — a metric must never stop training
        if not _failed:
            _failed = True
            logger.warning("behaviour metrics failed (%s: %s); not logged from now on", type(e).__name__, e)
        return {}
