"""The audit in wandb: an audit run (job_type "trajectory-audit") next to the training run.

  metrics     the per-step series as audit/<kind>/<metric>, against train/global_step (the training runs' x-axis)
  tables      audit/cases: one row per case (kind, title, why, trajectories, step, checkpoint, task, reward, finish,
              tokens, flags, evidence) with the trajectory itself as an HTML cell to read in place: the prompt and
              every turn, each flag marked where its evidence is; a before / after pair has both (trajectory, after)
              audit/hypotheses, audit/trends
  artifact    the audit packet (type "trajectory-audit"): its Markdown cases open in the wandb UI
  summary     audit/status and the number of cases per kind

The HTML cells are the packet's Markdown cases translated (palingenesis.audit.html), with long texts clipped the same
way and a long session bounded (palingenesis.audit.export.TRAJECTORY_BUDGET). The run's group is `--wandb-group`, by
default the audited directory's name. Training runs set no wandb group, so to see the audit next to its training run,
filter by that name, or give the training run the same group. The artifact is named audit-<group>-<audit run id>, so
audits of different runs never overwrite each other. wandb is imported only here; `pip install wandb`.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from palingenesis.audit import export as shared
from palingenesis.audit.html import page
from palingenesis.audit.render import render_trajectory
from palingenesis.audit.report import to_dict


def _trajectory_cell(wandb, side: shared.Side):
    """The trajectory as a wandb.Html cell (None when the sources no longer have it)."""
    if side.trajectory is None:
        return None
    # inject=False: the page carries its own style and fetches nothing
    return wandb.Html(page(render_trajectory(side.trajectory, side.row), side.id), inject=False)


def export(
    result,
    packet: Path | None,
    *,
    project: str,
    name: str | None = None,
    group: str | None = None,
    entity: str | None = None,
    mode: str | None = None,
    trajectories: dict | None = None,
) -> str:
    """Log the audit to a new wandb run; returns its URL (or its id offline). `trajectories` are the cases'
    trajectories when the caller has read them already (palingenesis.audit.export.selected_trajectories); without
    them the sources are read once more."""
    try:
        import wandb
    except ImportError as e:
        raise RuntimeError("the wandb export needs wandb: pip install wandb") from e

    from palingenesis.logging import wandb_define_step_axis, wandb_row

    report = to_dict(result)
    exported = shared.exported_cases(result, trajectories)
    run = wandb.init(
        project=project,
        entity=entity,
        name=name,
        group=group,
        job_type="trajectory-audit",
        mode=mode,
        config={"sources": report["sources"], "per_kind": result.options.per_kind, "seed": result.options.seed},
    )
    try:
        wandb_define_step_axis(run)
        for step, values in shared.series_points(result):
            run.log(wandb_row(values, step))
        cases = wandb.Table(columns=[*shared.CASE_COLUMNS, "trajectory", "after"])
        for item in exported:
            cells = [_trajectory_cell(wandb, side) for side in item.sides]
            cases.add_data(*shared.case_row(item), cells[0], cells[1] if len(cells) == 2 else None)
        hypotheses = wandb.Table(columns=shared.HYPOTHESIS_COLUMNS)
        for row in shared.hypothesis_rows(result):
            hypotheses.add_data(*row)
        trends = wandb.Table(columns=shared.TREND_COLUMNS)
        for row in shared.trend_rows(result):
            trends.add_data(*row)
        run.log({"audit/cases": cases, "audit/hypotheses": hypotheses, "audit/trends": trends})
        run.summary["audit/status"] = report["status"]
        for kind, count in Counter(case.kind for case in result.cases).items():
            run.summary[f"audit/cases/{kind}"] = count
        if packet is not None and Path(packet).is_dir():
            artifact = wandb.Artifact(
                re.sub(r"[^A-Za-z0-9_.-]+", "-", f"audit-{group or name or 'run'}")[:100] + f"-{run.id}",
                type="trajectory-audit",
            )
            artifact.add_dir(str(packet))
            run.log_artifact(artifact)
        return getattr(run, "url", None) or run.id
    finally:
        run.finish()
