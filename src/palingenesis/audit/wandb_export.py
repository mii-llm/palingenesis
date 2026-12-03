"""The audit in wandb: an audit run (job_type "trajectory-audit") next to the training run.

  metrics     the per-step series as audit/<kind>/<metric>, against train/global_step (the training runs' x-axis)
  tables      audit/cases (kind, trajectories, step, task, reward, finish, tokens, flags, why),
              audit/hypotheses, audit/trends
  artifact    the audit packet (type "trajectory-audit"): its Markdown cases open in the wandb UI
  summary     audit/status and the number of cases per kind

The run's group is `--wandb-group`, by default the audited directory's name. Training runs set no wandb group, so to
see the audit next to its training run, filter by that name, or give the training run the same group. The artifact is
named audit-<group>-<audit run id>, so audits of different runs never overwrite each other. wandb is imported only
here; `pip install wandb`.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from palingenesis.audit.report import to_dict


def export(
    result,
    packet: Path | None,
    *,
    project: str,
    name: str | None = None,
    group: str | None = None,
    entity: str | None = None,
    mode: str | None = None,
) -> str:
    """Log the audit to a new wandb run; returns its URL (or its id offline)."""
    try:
        import wandb
    except ImportError as e:
        raise RuntimeError("the wandb export needs wandb: pip install wandb") from e

    from palingenesis.logging import wandb_define_step_axis, wandb_row

    report = to_dict(result)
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
        for kind, points in result.series.items():
            for point in points:
                values = {
                    f"audit/{kind}/{key}": value
                    for key, value in point.to_dict().items()
                    if key != "step" and isinstance(value, int | float)
                }
                run.log(wandb_row(values, point.step))
        rows = result.by_id()
        cases = wandb.Table(
            columns=["kind", "trajectories", "step", "task", "reward", "finish", "tokens", "flags", "title", "why"]
        )
        for case in result.cases:
            first = rows.get(case.ids[0])
            cases.add_data(
                case.kind,
                " -> ".join(case.ids),
                None if first is None else first.step,
                None if first is None else first.task,
                None if first is None else first.reward,
                None if first is None else first.finish,
                None if first is None else first.tokens,
                "" if first is None else ", ".join(first.flags),
                case.title,
                case.why,
            )
        hypotheses = wandb.Table(columns=["rule", "area", "symptom", "statement", "checks", "evidence"])
        for h in result.hypotheses:
            hypotheses.add_data(h.rule, h.area, h.symptom, h.statement, " | ".join(h.checks), ", ".join(h.evidence))
        trends = wandb.Table(columns=["kind", "metric", "early", "late", "direction", "p", "flagged"])
        for t in result.trends:
            trends.add_data(t.kind, t.metric, t.early, t.late, t.direction, t.p, t.flagged)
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
