"""The audit packet: everything needed to read a run's trajectories, by hand or with an agent.

    <out>/index.md          the overview, trends, hypotheses and the cases to read, linked
    <out>/report.json       the same, as data
    <out>/cases.jsonl       one line per case (kind, ids, title, why) for scripts and agents
    <out>/cases/<kind>/NN_<id>.md   each case as Markdown: the trajectory (or before / after) with its flags marked
    <out>/series.csv        the per-step series (reward, length, finish shares, flagged shares) for plotting
    <out>/AGENT_AUDIT.md    instructions for an agent: a hypothesis-driven pass and an open-ended one, every claim
                            tied to a trajectory id and a turn

Files of an earlier packet in <out> are replaced, not deleted: a case file that no case uses any more stays.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from palingenesis.audit.core import load
from palingenesis.audit.render import render_case
from palingenesis.audit.report import to_dict

AGENT_AUDIT = """# Auditing these trajectories

You are reviewing the trajectories an RL (or distillation) run produced. Rewards say what changed in the outcome;
the trajectories say what the policy did. Your job is to find what the policy actually does, not to confirm what we
expect.

## Files

- `index.md`: the overview, the trends over steps, the hypotheses and the cases.
- `cases/<kind>/*.md`: one trajectory per file (or a before / after pair for `flip` and `regression`). Flags are
  marked with ⚑ where their evidence is. A flag is a reason to read, not a verdict.
- `cases.jsonl`, `report.json`, `series.csv`: the same as data.

## Two passes

1. **Hypotheses.** For each hypothesis in `index.md`, read the trajectories it cites and say whether they support it,
   contradict it, or are unrelated. Check, in particular:
   - repeated tool calls, and whether each call brings new information;
   - whether edits and retries change after a failure, or repeat it;
   - reasoning that repeats or goes nowhere;
   - high rewards that the answer does not deserve (reward hacking, a verifier that cannot tell right from wrong);
   - for before / after pairs: whether the later trajectory uses a different strategy, or got an easier draw.
2. **Open-ended.** Read the `control` cases and a few others without the list above. Compare trajectories with each
   other. Report behaviour that none of the signals looks for. Leading questions find what they ask about: this pass
   is where the unexpected shows up.

## How to report

Write `findings.jsonl` next to this file, one finding per line:

    {"claim": "...", "area": "training | data | environment / verifier | policy / prompt / tools | infrastructure",
     "evidence": [{"trajectory": "<id>", "turn": 3, "quote": "<the exact text>"}],
     "pass": "hypothesis | open", "confidence": "high | medium | low"}

Every claim needs at least one quote from a trajectory, with its id and turn. A cause is a hypothesis until the
evidence shows it; say so when it is a guess. Do not generalise from one trajectory: count how many of the cases show
the behaviour.
"""


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:80].strip("_")


def write_series(result, path: Path) -> None:
    rows = [{"kind": kind, **point.to_dict()} for kind, points in result.series.items() for point in points]
    if not rows:
        path.unlink(missing_ok=True)  # no series: none from an earlier packet either
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)


def _remove_previous_cases(out: Path) -> None:
    """The case files an earlier packet in `out` listed in its cases.jsonl: only those, so nothing else is touched."""
    listing = out / "cases.jsonl"
    if not listing.is_file():
        return
    for line in listing.read_text(encoding="utf-8").splitlines():
        try:
            relative = json.loads(line).get("file", "")
        except (ValueError, AttributeError):
            continue
        if not isinstance(relative, str):
            continue
        path = (out / relative).resolve()
        if relative.startswith("cases/") and path.suffix == ".md" and (out / "cases").resolve() in path.parents:
            path.unlink(missing_ok=True)


def write_packet(result, out: str | Path) -> Path:
    out = Path(out)
    _remove_previous_cases(out)  # a packet written again into its folder leaves no stale case behind
    (out / "cases").mkdir(parents=True, exist_ok=True)
    report = to_dict(result)
    rows = result.by_id()
    wanted = {i for case in result.cases for i in case.ids}
    trajectories = load(result.sources, wanted, result.options) if wanted else {}
    links = []
    with open(out / "cases.jsonl", "w", encoding="utf-8") as cases_file:
        for n, case in enumerate(result.cases):
            folder = out / "cases" / _slug(case.kind)
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{n:03d}_{_slug('__'.join(case.ids))}.md"
            (folder / name).write_text(render_case(case, trajectories, rows), encoding="utf-8")
            path = f"cases/{_slug(case.kind)}/{name}"
            links.append((case, path))
            cases_file.write(json.dumps({**case.to_dict(), "file": path}, ensure_ascii=False) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    write_series(result, out / "series.csv")
    (out / "AGENT_AUDIT.md").write_text(AGENT_AUDIT, encoding="utf-8")
    (out / "index.md").write_text(_index(report, links), encoding="utf-8")
    return out


def _index(report: dict, links: list) -> str:
    lines = ["# Trajectory audit", ""]
    lines += [
        "Sources: "
        + "; ".join(
            f"{s['label']}" + (" (same items each step)" if s["controlled"] else "") for s in report["sources"]
        ),
        "",
    ]
    for kind, o in report["overview"].items():
        lines += [f"## {kind}: {o['trajectories']} trajectories", ""]
        lines += ["| | |", "|---|---|"]
        if o["steps"]:
            lines.append(f"| steps | {o['steps'][0]}..{o['steps'][1]} ({o['dumped_steps']} with data) |")
        if o["reward_mean"] is not None:
            lines.append(f"| mean reward | {o['reward_mean']:.3f} |")
        lines.append(f"| mean sampled tokens | {o['tokens_mean']:.0f} |")
        lines.append("| finish | " + ", ".join(f"{k} {v:.1%}" for k, v in o["finish"].items()) + " |")
        flagged = ", ".join(f"{k} {v:.1%}" for k, v in o["flagged"].items() if v > 0)
        if flagged:
            lines.append(f"| flagged | {flagged} |")
        lines.append("")
    if report["trends"]:
        lines += ["## Trends", "", "Earliest third of the steps against the latest third.", ""]
        lines += ["| | metric | early | late | direction | p | n |", "|---|---|---|---|---|---|---|"]
        for t in report["trends"]:
            p = f"{t['p']:.3g}" if t.get("p") is not None else "-"
            lines.append(
                f"| {'⚠' if t['flagged'] else ''} | {t['kind']} {t['metric']} | {t['early']:.3g} | {t['late']:.3g} | "
                f"{t['direction']} | {p} | {t['n'][0]}/{t['n'][1]} |"
            )
        lines.append("")
    if report["hypotheses"]:
        lines += [
            "## Hypotheses",
            "",
            "Where to look, not conclusions: confirm or reject each on the trajectories it cites.",
            "",
        ]
        for h in report["hypotheses"]:
            lines += [f"### {h['rule']} ({h['area']})", "", f"**{h['symptom']}**", "", h["statement"], ""]
            lines += [f"- check: {c}" for c in h["checks"]]
            if h["evidence"]:
                lines.append("- read: " + ", ".join(f"`{i}`" for i in h["evidence"]))
            lines.append("")
    lines += ["## Cases", ""]
    found = report.get("found", {})
    unshown = [kind for kind, count in found.items() if count and not any(c.kind == kind for c, _ in links)]
    if unshown:  # every candidate of these was already shown under an earlier reason
        lines += ["Also found, all shown under earlier reasons: " + ", ".join(f"{k} ({found[k]})" for k in unshown), ""]
    current = None
    for case, path in links:
        if case.kind != current:
            current = case.kind
            shown = sum(c.kind == current for c, _ in links)
            total = found.get(current, shown)
            lines += ["", f"### {current}" + (f" ({shown} of {total})" if total > shown else ""), ""]
        also = f" (also {', '.join(case.also)})" if case.also else ""
        title = case.title.replace("[", "\\[").replace("]", "\\]")
        lines.append(f"- [{title}]({path}){also}: {case.why}")
    for note in report["notes"]:
        lines += ["", f"_Note: {note}_"]
    return "\n".join(lines) + "\n"
