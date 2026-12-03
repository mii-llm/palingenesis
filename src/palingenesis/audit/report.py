"""The audit's result as JSON (for agents and scripts) and as text (for the terminal)."""

from __future__ import annotations

from collections import Counter
from typing import Any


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


def print_report(report: dict[str, Any], packet: str | None = None) -> None:
    print("=" * 70)
    print("TRAJECTORY AUDIT")
    print("=" * 70)
    if report["status"] == "NO_DATA":
        print("  no trajectories found")
        for note in report.get("notes") or []:
            print(f"  note: {note}")
        print()
        return
    for kind, o in report["overview"].items():
        span = f"steps {o['steps'][0]}..{o['steps'][1]} ({o['dumped_steps']} with data)" if o["steps"] else "no steps"
        reward = f", reward {o['reward_mean']:.3f}" if o["reward_mean"] is not None else ""
        print(f"  {kind}: {o['trajectories']} trajectories, {span}{reward}, {o['tokens_mean']:.0f} tokens on average")
        print("    finish: " + "  ".join(f"{k} {v:.1%}" for k, v in o["finish"].items()))
        flagged = {k: v for k, v in o["flagged"].items() if v > 0}
        if flagged:
            print("    flagged: " + "  ".join(f"{k} {v:.1%}" for k, v in flagged.items()))
        if o["tasks_seen_at_several_steps"]:
            print(f"    tasks seen at 2+ steps: {o['tasks_seen_at_several_steps']}")
    if report["trends"]:
        print("\n  Trends (earliest third of the steps -> latest third):")
        for t in report["trends"]:
            p = f"  p={t['p']:.3g}" if t.get("p") is not None else ""
            mark = "⚠" if t["flagged"] else " "
            n = f"n={t['n'][0]}/{t['n'][1]}"
            change = f"{t['early']:.3g} -> {t['late']:.3g}"
            print(f"   {mark} {t['kind']} {t['metric']}: {change} ({t['direction']}{p}, {n})")
    if report["hypotheses"]:
        print("\n  Hypotheses (where to look; confirm on the cited trajectories):")
        for h in report["hypotheses"]:
            print(f"   - [{h['area']}] {h['symptom']}")
            print(f"       {h['statement']}")
            for check in h["checks"]:
                print(f"       check: {check}")
            if h["evidence"]:
                print(f"       read: {', '.join(h['evidence'][:4])}")
    if report["cases"]:
        print("\n  To read:")
        counts = Counter(c["kind"] for c in report["cases"])
        found = report.get("found", {})
        for kind, count in found.items():
            if count and kind not in counts:
                counts[kind] = 0  # found, but every candidate was shown under an earlier reason
        print(
            "    " + "  ".join(f"{k} {v}" + (f"/{found[k]}" if found.get(k, v) > v else "") for k, v in counts.items())
        )
        for c in report["cases"][:12]:
            print(f"    {c['kind']:<18} {' -> '.join(c['ids'])}  {c['title']}")
    for note in report["notes"]:
        print(f"\n  note: {note}")
    if packet:
        print(f"\n  Audit packet: {packet} (index.md; AGENT_AUDIT.md to hand it to an agent)")
    print()
