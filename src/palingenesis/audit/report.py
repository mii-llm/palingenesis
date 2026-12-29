"""The audit's result as JSON (for agents and scripts) and as text (for the terminal)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis.audit.trends import ALPHA, MIN_CLUSTERS, MIN_STEPS


def to_dict(result) -> dict[str, Any]:
    kinds = result.kinds()
    overview = {}
    for kind in kinds:
        rows = [r for r in result.rows if r.kind == kind]
        rewards = [r.reward for r in rows if r.reward is not None and r.scored]
        steps = sorted({r.step for r in rows if r.step is not None})
        overview[kind] = {
            "trajectories": len(rows),
            "steps": [steps[0], steps[-1]] if steps else None,
            "dumped_steps": len(steps),
            "reward_mean": sum(rewards) / len(rewards) if rewards else None,
            "tokens_mean": sum(r.tokens for r in rows) / len(rows),
            "finish": {k: v / len(rows) for k, v in Counter(r.finish for r in rows).most_common()},
            "flagged": dict(sorted(result.flag_shares(kind).items())),
            "tasks_seen_at_several_steps": _recurring(rows),
        }
    status = "ISSUES" if result.hypotheses or any(t.flagged for t in result.trends) else "HEALTHY"
    return {
        "status": status if result.rows else "NO_DATA",
        "sources": [{"label": s.label, "kind": s.kind, "controlled": s.controlled} for s in result.sources],
        "overview": overview,
        "trends": [t.to_dict() for t in result.trends if t.flagged or t.direction != "flat"],
        "trends_tested": [t.to_dict() for t in result.trends],  # also those that did not change by more than chance
        "hypotheses": [h.to_dict() for h in result.hypotheses],
        "cases": [c.to_dict() for c in result.cases],
        "found": dict(getattr(result, "found", {}) or {}),  # candidates per selector (cases show a few of them)
        "notes": result.notes,
    }


def _recurring(rows) -> int:
    steps_of: dict[str, set] = {}
    for row in rows:
        if row.task is not None and row.step is not None:
            steps_of.setdefault(row.task, set()).add(row.step)
    return sum(len(s) >= 2 for s in steps_of.values())


def print_report(
    report: dict[str, Any],
    packet: str | None = None,
    console: Console | None = None,
    result=None,
    subject: str = "",
    titled: bool = False,
) -> None:
    """The report as text. `result` (the AuditResult it was made from) adds what the JSON does not hold: the counts
    behind the shares, the reward by step, why there are no trends. `subject`: the paths as the user gave them. `titled`: the title is printed already."""
    console = console or terminal.make_console()
    if not titled:
        terminal.title(console, "pgs audit", subject or ", ".join(s["label"] for s in report.get("sources") or []))
    if report["status"] == "NO_DATA":
        _notes_and_outputs(console, report, packet)
        terminal.result(console, ["WARNING: no trajectories found"])
        return
    for kind, overview in report["overview"].items():
        terminal.heading(console, f"Source {kind}")
        terminal.facts(console, _overview(report, kind, overview, result))
    if report["trends"]:
        _print_trends(console, report["trends"])
    if report["hypotheses"]:
        _print_hypotheses(console, report["hypotheses"], result)
    if report["cases"]:
        _print_cases(console, report["cases"], report.get("found", {}))
    _notes_and_outputs(console, report, packet)
    terminal.result(console, [_verdict(report)])
    if report["cases"] and not packet:
        command = f"pgs audit {subject or '<the same paths>'} --out DIR"
        terminal.next_steps(console, [("the cases as Markdown, their flags marked:", command)])


def _overview(report: dict[str, Any], kind: str, o: dict[str, Any], result) -> list[tuple[str, str]]:
    labels = [s["label"] for s in report["sources"] if s["kind"] == kind]
    steps, unit = o["steps"], "step"
    if result is not None and any(s.ordinal for s in result.sources if s.kind == kind):
        unit = "checkpoint"  # the position on the command line
        labels = [f"{s.step} = {s.label}" for s in result.sources if s.kind == kind]
    elif len(labels) > 2:
        labels = [f"{len(labels):,} sources, {labels[0]} to {labels[-1]}"]
    span = f"{unit}s {steps[0]:,} to {steps[1]:,} ({o['dumped_steps']} with data)" if steps else "no steps"
    reward = f"{o['reward_mean']:.3f} on average" if o["reward_mean"] is not None else "-"
    course = [p.reward_mean for p in result.series.get(kind, []) if p.reward_mean is not None] if result else []
    if len(course) > 1:
        reward += f"; by {unit} {course[0]:.3f} {terminal.sparkline(course)} {course[-1]:.3f}"
    rows = [("Source", ", ".join(labels))] if labels else []
    rows += [
        ("Trajectories", f"{o['trajectories']:,}, {span}"),
        ("Reward", reward),
        ("Length", f"{o['tokens_mean']:,.0f} tokens on average"),
        ("Finish", ", ".join(f"{k} {v:.1%}" for k, v in o["finish"].items())),
    ]
    flagged = [k for k, v in o["flagged"].items() if v > 0]
    if flagged:
        counts = _counts(result, kind)
        rows.append(("Flagged", ", ".join(f"{k} {o['flagged'][k]:.1%}{counts.get(k, '')}" for k in flagged)))
    if o["tasks_seen_at_several_steps"]:
        seen = terminal.count(o["tasks_seen_at_several_steps"], "task")
        rows.append(("Recurring", f"{seen} seen at 2 or more {unit}s"))
    if result is not None and steps:
        rows.append(("Trends", _trends_fact([t for t in result.trends if t.kind == kind], o["dumped_steps"], unit)))
    return rows


def _counts(result, kind: str) -> dict[str, str]:
    """Per signal ` (6 of the 6 it applies to)`: 100% of the few episodes with tool calls is not 100% of the run."""
    if result is None:
        return {}
    total = sum(row.kind == kind for row in result.rows)
    return {
        name: f" ({flagged:,} of {applied:,})"
        if applied == total
        else f" ({flagged:,} of the {applied:,} it applies to)"
        for name, (flagged, applied) in result.flag_counts(kind).items()
    }


def _trends_fact(trends: list, steps: int, unit: str) -> str:
    if steps < MIN_STEPS:
        return f"not tested: {steps} {unit}{'s' if steps > 1 else ''} with data, {MIN_STEPS} needed"
    if not any(t.p is not None for t in trends):
        return f"not tested: fewer than {MIN_CLUSTERS} groups in the earliest or the latest third of the {unit}s"
    a, b, c, d = trends[0].steps
    flagged = sum(t.flagged for t in trends)
    moved = sum(t.direction != "flat" and not t.flagged for t in trends)
    found = f"{flagged} flagged, {moved} changed without a flag" if flagged or moved else f"none with p < {ALPHA:g}"
    tested = {t.metric: t for t in trends if t.p is not None}
    numbers = [
        f"{said} {t.early:{spec}} -> {t.late:{spec}} (p {terminal.pvalue(t.p)})"
        for said, name, spec in (("reward", "reward_mean", ".3f"), ("tokens", "tokens_mean", ",.0f"))
        if (t := tested.get(name))
    ]
    first = next(iter(tested.values()))
    size = f"{first.n[0]:,} against {first.n[1]:,} groups"
    return f"{found}, {unit}s {a:,} to {b:,} against {c:,} to {d:,}, {size}: {', '.join(numbers) or 'no reward'}"


def _print_trends(console: Console, trends: list[dict[str, Any]]) -> None:
    def shown(metric: str, value: float) -> str:
        if metric.startswith("flagged/"):
            return f"{100 * value:.3g}%"
        return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"

    terminal.heading(console, "Trends, from the earliest third of the steps to the latest third")
    rows = [
        [Text("flagged", terminal.WARN) if t["flagged"] else "", f"{t['kind']} {t['metric']}",
         shown(t["metric"], t["early"]), shown(t["metric"], t["late"]), t["direction"],
         terminal.pvalue(t["p"]) if t.get("p") is not None else "-", f"{t['n'][0]}/{t['n'][1]}", t.get("note", "")]
        for t in trends
    ]  # fmt: skip
    columns = [("", "left"), ("signal", "left"), ("early", "right"), ("late", "right"), ("change", "left"),
               ("p", "right"), ("groups", "right"), ("", "left")]  # fmt: skip
    terminal.table(console, columns, rows)


def _print_hypotheses(console: Console, hypotheses: list[dict[str, Any]], result) -> None:
    terminal.heading(console, "Hypotheses: where to look, to confirm on the cited trajectories")
    width = len(str(len(hypotheses)))
    lines = terminal.Rows(console, [("", width, "left"), ("", 5, "left"), ("", None, "left")])
    for n, h in enumerate(hypotheses, 1):
        if n > 1:
            console.print()
        terminal.paragraph(console, Text.assemble(f"{n:>{width}}  {h['rule']}  ", (h["area"], terminal.WARN)))
        terminal.paragraph(console, terminal.visible(h["symptom"]), indent=width + 4, style=terminal.NAME)
        metrics = h.get("metrics") or {}
        rows = [("why", h["statement"])]
        if shares := metrics.get("shares"):  # the symptom has the shares without what they are shares of
            counts = _counts(result, h["symptom"].partition(": ")[0])
            rows += [("count", f"{name}{counts[name]}") for name in shares if name in counts]
        messages = metrics.get("messages")
        if messages and metrics.get("steps"):
            rows.append(("steps", ", ".join(f"{step:,}" for step in metrics["steps"])))
        for message, count in (messages or {}).items():
            rows.append(("error", f"{count:,}x {terminal.visible(message) or '(no message)'}"))
        rows += [("check", check) for check in h["checks"]]
        if h["evidence"]:
            rows.append(("read", ", ".join(h["evidence"])))
        for label, text in rows:
            lines.row("", Text(label, terminal.QUIET), text)


def _print_cases(console: Console, cases: list[dict[str, Any]], found: dict[str, int]) -> None:
    """Every case, those of one reason with the same title together."""
    counts = Counter(c["kind"] for c in cases)
    shares = [f"{k} {v}" + (f" of {found[k]}" if found.get(k, v) > v else "") for k, v in counts.items()]
    shares += [f"{k} 0 of {v} (all shown under earlier reasons)" for k, v in found.items() if v and k not in counts]
    terminal.heading(console, "To read: " + ", ".join(shares))
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for case in cases:
        groups.setdefault((case["kind"], case["title"]), []).append(case)
    folded = terminal.is_terminal(console)
    rows = []
    for (kind, title), group in groups.items():
        why = ("" if len({c["why"] for c in group}) == 1 else "for example ") + group[0]["why"]
        also = list(dict.fromkeys(reason for c in group for reason in c["also"]))
        every = all(len(c["also"]) == len(also) for c in group)
        why += f" ({'' if every else 'some '}also {', '.join(also)})" if also else ""
        ids = ", ".join(" -> ".join(c["ids"]) for c in group)
        title, why = terminal.visible(title), Text(terminal.visible(why), terminal.QUIET)
        rows.append((kind, Text.assemble(title, "\n", why, "\n", ids)) if folded else (kind, ids, title, why))
    if folded:
        columns = [("reason", "left"), ("what, why, trajectories", "left")]
    else:  # one line per case, what one copies first
        columns = [("reason", "left"), ("trajectories", "left"), ("what", "left"), ("why", "left")]
    terminal.table(console, columns, rows)


def _notes_and_outputs(console: Console, report: dict[str, Any], packet: str | None) -> None:
    lines = [f"note: {note}" for note in report.get("notes") or []]
    if packet:
        lines.append(f"Audit packet: {packet} (index.md; AGENT_AUDIT.md to hand it to an agent)")
    lines += [f"{tracker}: {report[tracker]}" for tracker in ("wandb", "trackio") if report.get(tracker)]
    if lines:
        console.print()
    for line in lines:
        terminal.paragraph(console, line)


def _verdict(report: dict[str, Any]) -> str:
    def count(n: int, one: str, many: str) -> str:
        return f"{n or 'no'} {one if n == 1 else many}"

    parts = [
        count(len(report["hypotheses"]), "hypothesis to confirm", "hypotheses to confirm"),
        count(sum(t["flagged"] for t in report["trends"]), "flagged trend", "flagged trends"),
        count(len(report["cases"]), "case to read", "cases to read"),
    ]
    return ("OK: " if report["status"] == "HEALTHY" else "WARNING: ") + ", ".join(parts) + "."
