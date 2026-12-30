"""The report of a `pgs eval` run: a terminal table, Markdown, the Hub.

    print(table(report["results"]))            # one line per task and mode, and the run's means
    Path("report.md").write_text(markdown(report))
    push_to_hub("eval/sft", "me/eval-results")  # the run's directory as a (private) dataset repository

A result's score column is the mean over items with its standard error, next to the 95% bootstrap interval;
speed is items and generated tokens per second of the task's own wall-clock (engine start excluded).
"""

from __future__ import annotations

import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from palingenesis import terminal

COLUMNS = (
    "task",
    "mode",
    "items",
    "score",
    "95% CI",
    "pass@k",
    "tokens",
    "trunc",
    "loops",
    "think loops",
    "items/s",
    "tok/s",
    "time",
)
MANY_TRUNCATED, MANY_LOOPS = 0.2, 0.1  # shares worth a warning, those of `pgs rollouts`


def _fmt_thinking_loops(summary: dict) -> str:
    value = summary.get("thinking_loop_share")
    return "not measured" if value is None else f"{value:.1%}"


def _cells(summary: dict) -> list[str]:
    mean = summary.get("mean_score")
    k = summary.get("k", 1)
    passk = summary.get(f"pass@{k}") if k > 1 else None
    seconds = summary.get("seconds") or 0.0
    return [
        str(summary["task"]),
        str(summary["mode"]),
        str(summary["items"]),
        f"{mean['estimate']:.4f} ± {summary.get('stderr', 0.0):.4f}" if mean else "unscored",
        f"[{mean['lo']:.4f}, {mean['hi']:.4f}]" if mean else "",
        f"{passk['estimate']:.4f} (k={k})" if passk else "",
        f"{summary['completion_tokens']['mean']:,.0f}",
        f"{summary['truncated_share']:.1%}",
        f"{summary['loop_share']:.1%}",
        _fmt_thinking_loops(summary),
        terminal.rate(summary.get("items_per_second", 0.0)),
        terminal.rate(summary.get("tokens_per_second", 0.0)),
        terminal.took(seconds)
        + (" (cached)" if summary.get("cache_hits") and not summary.get("engine_requests") else ""),
    ]


def overall(results: list[dict]) -> dict[str, Any]:
    """The run's totals: the macro mean of the tasks' scores per mode, items, seconds, tokens per second."""
    scored = [r for r in results if r.get("mean_score")]
    seconds = sum(r.get("seconds") or 0.0 for r in results)
    out: dict[str, Any] = {
        "results": len(results),
        "items": sum(r["items"] for r in results),
        "seconds": seconds,
        "generated_tokens": sum(r.get("generated_tokens") or 0 for r in results),
        "macro_mean": {},
        "macro_stderr": {},  # items resampled within the tasks, which are the ones there are
    }
    out["tokens_per_second"] = out["generated_tokens"] / seconds if seconds > 0 else 0.0
    out["items_per_second"] = sum(r.get("items") or 0 for r in results) / seconds if seconds > 0 else 0.0
    for mode in dict.fromkeys(r["mode"] for r in scored):
        values = [r["mean_score"]["estimate"] for r in scored if r["mode"] == mode]
        out["macro_mean"][mode] = sum(values) / len(values)
        errors = [r.get("stderr") for r in scored if r["mode"] == mode]
        if all(e is not None for e in errors):
            out["macro_stderr"][mode] = math.sqrt(sum(e * e for e in errors)) / len(errors)
    firsts = [r["time_to_first_result"] for r in results if r.get("time_to_first_result") is not None]
    if firsts:
        out["time_to_first_result"] = firsts[0]
    utils = [r["gpu_util_mean"] for r in results if "gpu_util_mean" in r]
    if utils:
        out["gpu_util_mean"] = sum(utils) / len(utils)
    return out


def table(results: list[dict], categories: bool = False, confidence: float = 0.95) -> str:
    """The results as aligned text: the scores, with a line of means per mode, the samples, the run's totals."""
    return terminal.rendered(lambda console: print_results(console, results, categories, confidence))


def print_results(console: Console, results: list[dict], categories: bool = False, confidence: float = 0.95) -> None:
    """Two tables, each narrow enough for 80 columns: the scores (a line per task and mode, and per category; the mean
    of the tasks per mode), then how the samples ended and how fast they came. Last, the run's totals."""
    scores: list[list[str | Text]] = []
    samples, marked = [], False
    for r in results:
        task, mode, items, score, interval, passk, tokens, truncated, loops, think_loops, *speed = _cells(r)
        if r.get("mean_score") and r.get("k", 1) > 1 and not passk:
            passk = f"n/a (k={r['k']})"
        scores.append([task, mode, items, score, interval, passk])
        unscored = r.get("unscored_samples", 0)
        think_val = r.get("thinking_loop_share")
        cells = [
            (f"{unscored:,}/{r['samples']:,}" if unscored else "0", bool(unscored)),
            (truncated, r["truncated_share"] > MANY_TRUNCATED),
            (loops, r["loop_share"] > MANY_LOOPS),
            (think_loops, think_val is not None and think_val > MANY_LOOPS),
        ]
        marked = marked or any(bad for _, bad in cells)
        samples.append([task, mode, *(_marked(*cell) for cell in cells), tokens, *speed])
        for name, c in (r.get("categories") or {}).items() if categories else ():
            scores.append(["  " + name, "", str(c["items"]), f"{c['score']:.4f} ± {c['stderr']:.4f}", "", ""])
    total = overall(results)
    for mode, value in total["macro_mean"].items():
        error = total["macro_stderr"].get(mode)
        z = NormalDist().inv_cdf(0.5 + confidence / 2)
        interval = f"[{value - z * error:.4f}, {value + z * error:.4f}]" if error is not None else ""
        mean = Text(f"{value:.4f}", terminal.NAME)
        scores.append([Text("mean of tasks", terminal.NAME), mode, "", mean, interval, ""])
    names = ("task", "mode", "items", "score", f"{100 * confidence:g}% CI", "pass@k")
    terminal.table(console, _columns(names), scores)
    console.print()
    if results:
        width = max(cell_len(str(row[0])) for row in scores)  # both tables' columns start at the same place
        names = (
            "task".ljust(width),
            "mode",
            "unscored",
            "truncated",
            "loops",
            "think loops",
            "tokens",
            "items/s",
            "tok/s",
            "time",
        )
        terminal.table(console, _columns(names), samples)
        if marked:
            terminal.note(console, "! see the warnings below")
        console.print()
    several = f"{len(results)} results, " if len(results) > 1 else ""
    facts = [("Total", f"{terminal.count(total['items'], 'item')} in {several}{terminal.took(total['seconds'])}")]
    if reused := sum(_reused_items(r) for r in results):
        facts.append(("Earlier", f"{terminal.count(reused, 'item')} kept from an earlier run, not in the time"))
    speed = [f"{terminal.rate(total['tokens_per_second'])} generated tokens/s"] if total["generated_tokens"] else []
    if "time_to_first_result" in total:
        speed.append(f"first result after {total['time_to_first_result']:.2f}s")
    if speed:
        facts.append(("Speed", ", ".join(speed)))
    if "gpu_util_mean" in total:
        facts.append(("GPU", f"{total['gpu_util_mean']:.0f}% busy"))
    terminal.facts(console, facts)


def _marked(value: str, bad: bool) -> str | Text:
    """A cell that a warning is about: the mark is there without colours too."""
    return Text(f"{value} !", terminal.WARN) if bad else value


def _columns(names: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(name, "left" if i < 2 else "right") for i, name in enumerate(names)]


def _reused_items(r: dict) -> int:
    """The items --resume found in the result file: those the task's own time does not cover."""
    evaluated = round(r.get("items_per_second", 0.0) * (r.get("seconds") or 0.0))
    return max(0, r["items"] + r.get("unscored_items", 0) - evaluated)


def run_facts(report: dict) -> list[tuple[str, str]]:
    """How the results were made: the engine, the sampling, where the time went."""
    results, engine = report["results"], report["engine"]
    count = engine["engines"]
    backend = f"{engine['backend']}, {count} engine{'s' if count > 1 else ''}"
    memory = [r["gpu_memory_max_gb"] for r in results if "gpu_memory_max_gb" in r]
    if memory:
        backend += f", at most {max(memory):.1f} GB of GPU memory in use"
    facts = [("Engine", backend)]
    used: dict[str, list[str]] = {}
    for r in results:
        used.setdefault(_sampling(r), []).append(f"{r['task']} [{r['mode']}]")
    for sampling, names in used.items():
        facts.append(("Sampling", sampling + (f": {', '.join(names)}" if len(used) > 1 else "")))
    seconds = (report["wall_seconds"], report["prepare_seconds"], engine["start_seconds"], report["overall"]["seconds"])
    whole, data, start, evaluation = map(terminal.duration, seconds)
    facts.append(("Time", f"{whole} in all: data {data}, engine start {start}, evaluation {evaluation}"))
    return facts


def _sampling(r: dict) -> str:
    if r["output"] == "choices":
        return f"loglikelihood of the choices, {r['template']} prompts"
    s = r["sampling"]
    penalty = f", presence_penalty {s['presence_penalty']}" if s["presence_penalty"] else ""
    return (
        f"k={r['k']}, temperature {s['temperature']} ({s['temperature_source']}), top_p {s['top_p']}, "
        f"top_k {s['top_k']}{penalty}, max_tokens {s['max_tokens']}, {r['template']} prompts"
    )


def print_details(console: Console, results: list[dict]) -> None:
    """What only some runs have: the parts of a score, the check of a judge, the overlap with the training data."""
    parts = [
        [r["task"], r["mode"], name, str(m["items"]), f"{m['mean']:.4f} ± {m['stderr']:.4f}"]
        for r in results
        for name, m in (r.get("metrics") or {}).items()
    ]
    if parts:
        terminal.heading(console, "Metrics")
        columns = [("task", "left"), ("mode", "left"), ("metric", "left"), ("items", "right"), ("mean", "right")]
        terminal.table(console, columns, parts)
    judges = {r["task"]: r["judge_validation"] for r in results if r.get("judge_validation")}
    if judges:
        terminal.heading(console, "Judge against human labels")
        terminal.facts(console, [(task, _judge(j)) for task, j in judges.items()])
    checked = [(r, r["contamination"]) for r in results if r.get("contamination")]
    if checked:
        c = checked[0][1]
        files = f"{c['files']} file{'s' if c['files'] != 1 else ''}"
        terminal.heading(console, f"Prompts that share {c['ngram']} words in a row with the training data ({files})")
        rows = [
            [r["task"], r["mode"], f"{c['flagged']}/{c['items']}", _score(c["flagged_score"]), _score(c["clean_score"]),
             str(c["too_short"])]
            for r, c in checked
        ]  # fmt: skip
        terminal.table(
            console,
            _columns(("task", "mode", "shared", "their score", "score of the others", "too short to check")),
            rows,
        )


def print_verdict(console: Console, results: list[dict]) -> None:
    """What to know before the scores are used, or that there is nothing."""
    found = [f"WARNING: {w}" for w in warnings(results)]
    scored = [r for r in results if r.get("mean_score")]
    if scored:
        what = f"{len(scored)} of {terminal.count(len(results), 'result')} scored"
        if len(scored) == 1:
            mean, r = scored[0]["mean_score"], scored[0]
            what = f"{r['task']} [{r['mode']}] {mean['estimate']:.4f}, CI [{mean['lo']:.4f}, {mean['hi']:.4f}]"
        elif means := overall(results)["macro_mean"]:
            errors = overall(results)["macro_stderr"]
            shown = ", ".join(
                f"{value:.4f}" + (f" ± {errors[mode]:.4f}" if mode in errors else "") + f" [{mode}]"
                for mode, value in means.items()
            )
            what = f"mean of tasks {shown}; {what}"
        found.append(f"OK: {what}" + ("" if found else ", no warning"))
    else:
        found.insert(0, "CRITICAL: no result could be scored")
    terminal.result(console, found)


def _score(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


def _judge(j: dict) -> str:
    if not j["validated"]:
        return "not checked (judge_validation.skip)"
    return (
        f"agrees on {j['agreement']:.1%} of {j['examples']} examples (at least {j['min_agreement']:.0%} asked), "
        f"kappa {j['kappa']:.2f}, mean absolute error {j['mean_absolute_error']:.3f}"
    )


def warnings(results: list[dict]) -> list[str]:
    """What makes a score, or the comparison of two, less than it seems."""
    out = []
    for r in results:
        name, k = f"{r['task']} [{r['mode']}]", r["k"]
        if r["unscored_samples"]:
            text = f"{name}: {r['unscored_samples']} of {r['samples']} samples could not be scored"
            text += f" (items without any score: {r['unscored_items']})"
            if r.get("mean_score") and f"pass@{k}" not in r:
                text += f"; no pass@{k}: some item has only {r['samples_min']} scored of {k}"
            if r.get("samples_file"):
                text += f". See `error` and `rewards` in {r['samples_file']}"
            out.append(text)
        if r["error_share"]:
            out.append(f"{name}: {r['error_share']:.1%} of the samples ended in an error")
        if r["turn_limit_share"]:
            out.append(f"{name}: {r['turn_limit_share']:.1%} of the samples ended at the turn limit (env.max_turns)")
        if r["truncated_share"] > MANY_TRUNCATED:
            limit = f"max_tokens {r['sampling']['max_tokens']}, or the engine's context"
            out.append(f"{name}: {r['truncated_share']:.1%} of the samples were cut at the token limit ({limit})")
        if r["loop_share"] > MANY_LOOPS:
            out.append(f"{name}: {r['loop_share']:.1%} of the samples repeat themselves in a loop")
        if r.get("thinking_loop_share") is not None and r["thinking_loop_share"] > MANY_LOOPS:
            out.append(f"{name}: {r['thinking_loop_share']:.1%} of the samples repeat themselves while thinking")
    tasks = list(dict.fromkeys(r["task"] for r in results))
    for mode in dict.fromkeys(r["mode"] for r in results if r.get("mean_score")):
        scored = {r["task"] for r in results if r["mode"] == mode and r.get("mean_score")}
        if without := [t for t in tasks if t not in scored]:
            out.append(
                f"mean of tasks [{mode}] is over {len(scored)} of {len(tasks)} tasks: no score in this mode for "
                f"{', '.join(without)}"
            )
    return out


def markdown(report: dict) -> str:
    """The run as a Markdown document: the table, per-task details (sampling, metrics, categories), contamination."""
    results = report["results"]
    lines = [f"# Evaluation of `{report['model']}`", ""]
    lines += ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join(" --- " for _ in COLUMNS) + "|"]
    lines += ["| " + " | ".join(_cells(r)) + " |" for r in results]
    total = overall(results)
    for mode, value in total["macro_mean"].items():
        lines.append(f"| **mean of tasks** | {mode} | | **{value:.4f}** |" + " |" * (len(COLUMNS) - 4))
    lines += ["", f"{total['items']} items, {total['seconds']:.1f} s of evaluation, "
              f"{total['tokens_per_second']:.0f} generated tokens/s.", ""]  # fmt: skip
    for r in results:
        s = r["sampling"]
        lines += [
            f"## {r['task']} [{r['mode']}]",
            "",
            f"- {r.get('output', 'generate')}, {r.get('template', 'chat')} prompts"
            + (f", task version {r['version']}" if r.get("version") else "")
            + f"; k = {r['k']}, temperature {s['temperature']} ({s['temperature_source']}), top_p {s['top_p']}, "
            f"top_k {s['top_k']}, max_tokens {s['max_tokens']}",
            f"- items {r['items']} (unscored {r['unscored_items']}), samples {r['samples']}",
        ]
        if "wilson" in r:
            w = r["wilson"]
            lines.append(f"- first sample: {w['successes']} / {w['n']} pass, Wilson 95% [{w['lo']:.4f}, {w['hi']:.4f}]")
        for name, m in (r.get("metrics") or {}).items():
            lines.append(f"- {name}: {m['mean']:.4f} ± {m['stderr']:.4f}")
        if r.get("categories"):
            lines += ["", "| category | items | score | stderr |", "| --- | ---: | ---: | ---: |"]
            lines += [
                f"| {n} | {c['items']} | {c['score']:.4f} | {c['stderr']:.4f} |" for n, c in r["categories"].items()
            ]
        if r.get("contamination"):
            c = r["contamination"]
            lines.append(
                f"- contamination: {c['flagged']} of {c['items']} prompts share a {c['ngram']}-gram with the training "
                f"data; score on the clean items {c.get('clean_score')}"
            )
        lines.append("")
    return "\n".join(lines)


def push_to_hub(output_dir: str | Path, repo: str, private: bool = True, samples: bool = False) -> str:
    """Upload a run's directory (summaries, the report, result rows; sample files only when asked) to a dataset
    repository on the Hugging Face Hub, created private unless told otherwise. Returns the repository's URL."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(output_dir),
        repo_id=repo,
        repo_type="dataset",
        allow_patterns=["*.json", "*.md", "*.jsonl"],
        ignore_patterns=[] if samples else ["*.samples.jsonl"],
        commit_message="pgs eval results",
    )
    return f"https://huggingface.co/datasets/{repo}"
