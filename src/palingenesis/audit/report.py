"""The audit's result as JSON (for agents and scripts) and as text (for the terminal)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from rich.console import Console
from rich.text import Text

from palingenesis import terminal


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


def print_report(report: dict[str, Any], packet: str | None = None, console: Console | None = None) -> None:
    console = console or terminal.make_console()
    terminal.title(console, "pgs audit", ", ".join(s["label"] for s in report.get("sources") or []))
    if report["status"] == "NO_DATA":
        terminal.issues(console, ["WARNING: no trajectories found"])
        for note in report.get("notes") or []:
            terminal.paragraph(console, f"note: {note}")
        return
    for kind, o in report["overview"].items():
        steps = o["steps"]
        span = f"steps {steps[0]:,} to {steps[1]:,} ({o['dumped_steps']} with data)" if steps else "no steps"
        rows = [
            ("Trajectories", f"{o['trajectories']:,}, {span}"),
            ("Reward", f"{o['reward_mean']:.3f} on average" if o["reward_mean"] is not None else "-"),
            ("Length", f"{o['tokens_mean']:,.0f} tokens on average"),
            ("Finish", ", ".join(f"{k} {v:.1%}" for k, v in o["finish"].items())),
        ]
        flagged = {k: v for k, v in o["flagged"].items() if v > 0}
        if flagged:
            rows.append(("Flagged", ", ".join(f"{k} {v:.1%}" for k, v in flagged.items())))
        if o["tasks_seen_at_several_steps"]:
            rows.append(("Recurring", f"{o['tasks_seen_at_several_steps']:,} tasks seen at 2 or more steps"))
        terminal.heading(console, kind)
        terminal.facts(console, rows)
    if report["trends"]:
        terminal.heading(console, "Trends, from the earliest third of the steps to the latest third")
        rows = [
            [Text("flagged", terminal.WARN) if t["flagged"] else "", f"{t['kind']} {t['metric']}",
             f"{t['early']:.3g}", f"{t['late']:.3g}", t["direction"],
             f"{t['p']:.3g}" if t.get("p") is not None else "-", f"{t['n'][0]}/{t['n'][1]}"]
            for t in report["trends"]
        ]  # fmt: skip
        columns = [("", "left"), ("signal", "left"), ("early", "right"), ("late", "right"), ("", "left"),
                   ("p", "right"), ("n", "right")]  # fmt: skip
        terminal.table(console, columns, rows)
    if report["hypotheses"]:
        terminal.heading(console, "Hypotheses: where to look, to confirm on the cited trajectories")
        for h in report["hypotheses"]:
            terminal.paragraph(console, Text.assemble((h["area"], terminal.WARN), "  ", (h["symptom"], terminal.NAME)))
            terminal.paragraph(console, h["statement"], indent=4)
            for check in h["checks"]:
                terminal.paragraph(console, f"check: {check}", indent=4)
            if h["evidence"]:
                terminal.paragraph(console, f"read: {', '.join(h['evidence'][:4])}", indent=4, style=terminal.QUIET)
    if report["cases"]:
        counts = Counter(c["kind"] for c in report["cases"])
        found = report.get("found", {})
        for kind, count in found.items():
            if count and kind not in counts:
                counts[kind] = 0  # found, but every candidate was shown under an earlier reason
        shares = (f"{k} {v}" + (f" of {found[k]}" if found.get(k, v) > v else "") for k, v in counts.items())
        terminal.heading(console, "To read: " + ", ".join(shares))
        rows = [(c["kind"], " -> ".join(c["ids"]), c["title"]) for c in report["cases"][:12]]
        terminal.table(console, [("reason", "left"), ("trajectories", "left"), ("", "left")], rows)
        if len(report["cases"]) > 12:
            terminal.paragraph(console, f"... {len(report['cases']) - 12} more in the packet (--out DIR) and in --json")
    if report["notes"]:
        console.print()
        for note in report["notes"]:
            terminal.paragraph(console, f"note: {note}")
    if packet:
        console.print()
        terminal.paragraph(console, f"Audit packet: {packet} (index.md; AGENT_AUDIT.md to hand it to an agent)")
    console.print()
    healthy = report["status"] == "HEALTHY"
    terminal.issues(console, ["OK: Nothing flagged." if healthy else "WARNING: Issues to look at, listed above."])
