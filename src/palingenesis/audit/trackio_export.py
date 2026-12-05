"""The audit in trackio: one audit run whose Traces page holds the cases, next to the training run's project.

  traces      one per trajectory the cases show, under audit/traces, at the trajectory's training step: its
              OpenAI-style messages (palingenesis.audit.messages.to_messages: the prompt, every turn with its
              reasoning and tool calls, each result; a failed call's result is marked) and, as metadata, why the audit
              picked it and what it found (reason, title, why, flags, evidence, reward and its components, step,
              checkpoint, task, group, finish, tokens, the source and a Harbor trial's folder). The two trajectories
              of a before / after pair are two traces that name each other (side, pair)
  metrics     the per-step series as audit/<kind>/<metric>, at the training step
  tables      audit/cases (the index: one row per case), audit/hypotheses, audit/trends

Long texts are clipped as in the Markdown cases and a long session is bounded
(palingenesis.audit.export.TRAJECTORY_BUDGET). The run is local unless trackio itself is pointed elsewhere
(TRACKIO_SPACE_ID, TRACKIO_SERVER_URL): `trackio show --project <project>` opens it, `trackio list traces --project
<project>` lists the cases. trackio is imported only here; `pip install trackio`.
"""

from __future__ import annotations

import contextlib
import inspect
import sys
import time
import warnings
from collections import Counter
from typing import Any

from palingenesis.audit import export as shared
from palingenesis.audit.messages import to_messages
from palingenesis.audit.render import LIMITS
from palingenesis.audit.report import to_dict

# what trackio says, as a warning, when it drops data instead of raising (Run.log, Run.finish)
_DATA_LOSS = ("trackio.log()", "Could not flush")


def export(
    result,
    *,
    project: str,
    name: str | None = None,
    group: str | None = None,
    trajectories: dict | None = None,
) -> str:
    """Log the audit to a new trackio run; returns the run's name (by default audit-<group>-<date>-<time>: trackio
    looks runs up by name, so two audits of one directory must not share theirs). `trajectories` are the cases'
    trajectories when the caller has read them already (palingenesis.audit.export.selected_trajectories); without
    them the sources are read once more. Raises RuntimeError when trackio is missing, too old for traces, or reports
    that it dropped data.
    """
    try:
        import trackio
    except ImportError as e:
        raise RuntimeError("the trackio export needs trackio: pip install trackio") from e
    if not hasattr(trackio, "Trace"):
        raise RuntimeError("the trackio export needs trackio's traces (trackio 0.25 or later): pip install -U trackio")

    name = name or f"audit-{group or 'run'}-{time.strftime('%Y%m%d-%H%M%S')}"
    report = to_dict(result)
    exported = shared.exported_cases(result, trajectories)
    by_step: dict[int, dict[str, Any]] = {}
    for step, values in shared.series_points(result):
        by_step.setdefault(step, {}).update(values)
    for item in exported:
        for side in item.sides:
            if side.trajectory is None:
                continue
            trace = trackio.Trace(
                messages=to_messages(side.trajectory, LIMITS), metadata=shared.trace_metadata(item, side)
            )
            step = side.trajectory.step if side.trajectory.step is not None else 0
            # one key for every reason: trackio numbers a step's traces within their key, and its trace list shows
            # <log entry>:<index>, so per-reason keys would show several traces under the same short id
            by_step.setdefault(step, {}).setdefault("audit/traces", []).append(trace)
    tables = {
        "audit/cases": (shared.CASE_COLUMNS, [shared.case_row(item) for item in exported]),
        "audit/hypotheses": (shared.HYPOTHESIS_COLUMNS, shared.hypothesis_rows(result)),
        "audit/trends": (shared.TREND_COLUMNS, shared.trend_rows(result)),
    }
    config = {
        "job_type": "trajectory-audit",
        "sources": report["sources"],
        "per_kind": result.options.per_kind,
        "seed": result.options.seed,
        "status": report["status"],
        "cases": dict(Counter(case.kind for case in result.cases)),
    }
    # an audit is not a training process: no system metrics, no notebook embed; options this trackio lacks are left out
    optional = {"group": group, "auto_log_gpu": False, "auto_log_cpu": False, "embed": False}
    accepted = inspect.signature(trackio.init).parameters
    # trackio prints its banner to stdout: it must not land in `pgs audit --json`
    with contextlib.redirect_stdout(sys.stderr), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = trackio.init(
            project=project,
            name=name,
            config=config,
            **{key: value for key, value in optional.items() if key in accepted},
        )
        try:
            for step in sorted(by_step):
                trackio.log(by_step[step], step=step)
            filled = {key: trackio.Table(columns=columns, data=rows) for key, (columns, rows) in tables.items() if rows}
            if filled:  # at the last step, so the tables sit at the end of the run
                trackio.log(filled, step=max(by_step, default=0))
        finally:
            trackio.finish()
    lost = [str(w.message) for w in caught if any(mark in str(w.message) for mark in _DATA_LOSS)]
    for w in caught:  # the others are the user's to see, as they would have been
        if str(w.message) not in lost:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if lost:
        raise RuntimeError(f"trackio dropped part of the audit: {lost[0]}")
    return str(getattr(run, "name", None) or name)
