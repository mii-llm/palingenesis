#!/usr/bin/env python3
"""Score one evaluation with intervals, or compare two checkpoints on the same items with paired tests.

Input: JSONL result files, one row per evaluated item (any harness can write them):
    {"id": "gsm8k/17", "scores": [1, 0, 1, 1]}        # k samples of the item (0 / 1 or any reward)
    {"id": "gsm8k/18", "correct": true}                # one sample: correct, score, reward or scores
    {"id": "ifeval/3", "score": 0.5, "cluster": "q3"}  # cluster: items that are not independent (paraphrases,
                                                       # translations, one task's variants) resample together
Reported per file: items, samples per item, the mean score (per item first, then over items) and pass@k for every
k up to the smallest sample count (unbiased, Chen et al. 2021), each with a bootstrap interval over items (clusters).
Given two files (A then B), the items both have are paired: the difference B - A of each metric with a paired
bootstrap interval and p-value, a sign-flip permutation p-value, and the exact McNemar test when both have one 0 / 1
sample per item. Items in only one file are reported and left out (--strict: an error).

Exit code 0, or 1 when --require is not met (or on bad input):
    --require better       B's mean score is above A's: the interval of B - A is above 0
    --require not_worse    the interval's lower end is above -margin (--margin, default 0.01)

Usage:
    pgs compare results_a.jsonl                                # one evaluation, with intervals
    pgs compare base.jsonl candidate.jsonl --k 1,4,8 --json
    pgs compare base.jsonl candidate.jsonl --require not_worse --margin 0.02
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections.abc import Callable
from statistics import NormalDist

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis._entry import describe
from palingenesis._help import Parser
from palingenesis.evalstats import (
    bootstrap_ci,
    mcnemar_exact,
    paired_bootstrap,
    paired_permutation,
    pass_at_k,
)

SCORE_KEYS = ("scores", "correct", "score", "reward", "rewards")
SAMPLE_KEYS = ("finish", "tokens", "loop")


def _number(value, where: str) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    raise ValueError(f"{where}: a score must be a finite number or a boolean, got {value!r}")


def load_results(path: str, id_field: str = "id", cluster_field: str = "cluster") -> dict[str, dict]:
    """{item id: {"scores": [float, ...], "cluster": label or None}} from a JSONL result file. Each row needs an id
    and one of scores / correct / score / reward / rewards (a number, a boolean or a list of them)."""
    return _read(path, id_field, cluster_field)[0]


def _read(path: str, id_field: str, cluster_field: str) -> tuple[dict[str, dict], dict[str, list]]:
    """load_results' items, and what the rows of `pgs eval` say of their samples: {"finish" | "tokens" | "loop": one
    value per sample}, empty lists for a file that does not say."""
    items: dict[str, dict] = {}
    samples: dict[str, list] = {key: [] for key in SAMPLE_KEYS}
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{path}:{line_no}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{where}: not JSON ({e})") from None
            if not isinstance(row, dict):
                raise ValueError(f"{where}: a row must be a JSON object")
            if row.get(id_field) is None:
                raise ValueError(f"{where}: no {id_field!r} (every row names its item, so files can be paired)")
            key = next((k for k in SCORE_KEYS if k in row), None)
            if key is None:
                raise ValueError(f"{where}: no score; give one of {', '.join(SCORE_KEYS)}")
            value = row[key]
            scores = [_number(v, where) for v in value] if isinstance(value, list) else [_number(value, where)]
            if not scores:
                raise ValueError(f"{where}: {key!r} is empty")
            item = str(row[id_field])
            if item in items:
                raise ValueError(f"{where}: item {item!r} appears twice (one row per item: put its samples in a list)")
            items[item] = {"scores": scores, "cluster": row.get(cluster_field)}
            for key, values in samples.items():
                if isinstance(row.get(key), list):
                    values += row[key]
    if not items:
        raise ValueError(f"{path}: no rows")
    return items, samples


def _per_item(items: list[dict], k: int | None, threshold: float) -> list[float]:
    """Each item's mean score (k None) or unbiased pass@k at the threshold."""
    if k is None:
        return [sum(i["scores"]) / len(i["scores"]) for i in items]
    return [pass_at_k(len(i["scores"]), sum(s >= threshold for s in i["scores"]), k) for i in items]


def _clusters(items: list[dict]) -> list | None:
    labels = [i["cluster"] for i in items]
    if all(label is None for label in labels):
        return None
    return [json.dumps(label) if label is not None else f"__item{n}" for n, label in enumerate(labels)]


def _ks(requested: list[int], samples: int) -> list[int]:
    return [k for k in requested if 1 <= k <= samples]


def _fewest_samples(*files: dict[str, dict]) -> int:
    return min(len(i["scores"]) for items in files for i in items.values())


def _common(a: dict[str, dict], b: dict[str, dict]) -> list[str]:
    common = [item for item in a if item in b]
    if not common:
        raise ValueError("the two files have no item in common (compare matches rows by id)")
    return common


def summarize(items: dict[str, dict], ks: list[int], threshold: float, resamples: int, confidence: float, seed: int,
              done: Callable[[], None] | None = None) -> dict:  # fmt: skip
    """The report of one file. `done` is called after each interval."""
    done = done or (lambda: None)
    rows = list(items.values())
    counts = [len(i["scores"]) for i in rows]
    clusters = _clusters(rows)
    out = {
        "items": len(rows),
        "samples_min": min(counts),
        "samples_max": max(counts),
        "clusters": len(set(clusters)) if clusters else len(rows),
        "mean_score": bootstrap_ci(_per_item(rows, None, threshold), resamples, confidence, seed, clusters),
    }
    done()
    for k in _ks(ks, min(counts)):
        out[f"pass@{k}"] = bootstrap_ci(_per_item(rows, k, threshold), resamples, confidence, seed, clusters)
        done()
    return out


def compare(a: dict[str, dict], b: dict[str, dict], ks: list[int], threshold: float, resamples: int,
            confidence: float, seed: int, done: Callable[[], None] | None = None) -> dict:  # fmt: skip
    """The paired tests of B - A. `done` is called after each bootstrap and each permutation test."""
    done = done or (lambda: None)
    common = _common(a, b)
    rows_a, rows_b = [a[i] for i in common], [b[i] for i in common]
    # an item's cluster as either file names it (the baseline's first): results written by another tool may lack it
    clusters = _clusters([x if x["cluster"] is not None else {"cluster": y["cluster"]} for x, y in zip(rows_a, rows_b)])
    samples = min(len(i["scores"]) for i in rows_a + rows_b)
    out: dict = {"paired_items": len(common), "only_a": len(a) - len(common), "only_b": len(b) - len(common)}
    metrics = [("mean_score", None)] + [(f"pass@{k}", k) for k in _ks(ks, samples)]
    for name, k in metrics:
        va, vb = _per_item(rows_a, k, threshold), _per_item(rows_b, k, threshold)
        boot = paired_bootstrap(va, vb, resamples, confidence, seed, clusters)
        done()
        perm = paired_permutation(va, vb, resamples, seed, clusters)
        done()
        out[name] = {
            "a": sum(va) / len(va),
            "b": sum(vb) / len(vb),
            "diff": boot["diff"],
            "lo": boot["lo"],
            "hi": boot["hi"],
            "p_bootstrap": boot["p"],
            "p_permutation": perm["p"],
        }
    changes = [y - x for x, y in zip(_per_item(rows_a, None, threshold), _per_item(rows_b, None, threshold))]
    out["flips"] = {"higher": sum(d > 0 for d in changes), "lower": sum(d < 0 for d in changes),
                    "equal": sum(d == 0 for d in changes)}  # fmt: skip
    boot = out["mean_score"]
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    error = (boot["hi"] - boot["lo"]) / (2 * z)  # of the paired difference
    out["detectable_diff"] = (z + NormalDist().inv_cdf(0.8)) * error
    single = all(len(i["scores"]) == 1 for i in rows_a + rows_b)
    binary = all(s in (0.0, 1.0) for i in rows_a + rows_b for s in i["scores"])
    if single and binary:
        out["mcnemar"] = mcnemar_exact([i["scores"][0] == 1.0 for i in rows_a], [i["scores"][0] == 1.0 for i in rows_b])
    return out


def _steps(a: dict[str, dict], b: dict[str, dict] | None, ks: list[int]) -> int:
    """How often summarize and compare call `done`."""
    steps = 1 + len(_ks(ks, _fewest_samples(a)))
    if b is not None:
        paired = [{item: x[item] for item in _common(a, b)} for x in (a, b)]
        steps += 1 + len(_ks(ks, _fewest_samples(b))) + 2 * (1 + len(_ks(ks, _fewest_samples(*paired))))
    return steps


def _size(items: dict[str, dict]) -> str:
    rows = list(items.values())
    counts = [len(i["scores"]) for i in rows]
    clusters = len(set(_clusters(rows) or range(len(rows))))
    grouped = f", {clusters:,} clusters" if clusters < len(rows) else " (each its own cluster)"
    samples = f"{min(counts)}" if min(counts) == max(counts) else f"{min(counts)}-{max(counts)}"
    return f"{len(rows):,} items{grouped}, {samples} sample{'' if samples == '1' else 's'} per item"


def _sample_facts(samples: dict[str, list]) -> str:
    """How the samples of a `pgs eval` file ended; empty for a file that does not say."""
    finish, tokens, loop = (samples[key] for key in SAMPLE_KEYS)
    tokens = [t for t in tokens if isinstance(t, (int, float))]
    parts = []
    if finish:
        parts.append(f"{finish.count('length') / len(finish):.1%} cut by the token limit")
    if loop:
        parts.append(f"{sum(map(bool, loop)) / len(loop):.1%} with loops")
    if tokens:
        parts.append(f"{sum(tokens) / len(tokens):,.0f} tokens on average")
    return f"samples: {', '.join(parts)}" if parts else ""


def print_inputs(
    files: dict[str, tuple[str, dict[str, dict], dict[str, list]]], args: argparse.Namespace, console: Console
) -> None:
    """What is compared and how: files is {"A": (path, items, samples), ...}."""
    rows = terminal.log_facts(console)
    clustered = False
    for name, (path, items, samples) in files.items():
        rows += [(name, path), ("", _size(items))]
        if ends := _sample_facts(samples):
            rows.append(("", ends))
        clustered |= _clusters(list(items.values())) is not None
    unit = "clusters" if clustered else "items"
    method = (
        f"{args.resamples:,} resamples of the {unit}, seed {args.seed}; a sample passes at score >= {args.threshold}"
    )
    terminal.facts(console, [*rows, ("Method", method)])


def _print_scores(report: dict, interval: str, console: Console) -> None:
    """Each file's own metrics, two files side by side."""
    files = [(name.upper(), report[name]) for name in ("a", "b") if name in report]
    metrics = dict.fromkeys(key for _, s in files for key, v in s.items() if isinstance(v, dict))
    rows = []
    for key in metrics:
        row = [key]
        for _, s in files:
            v = s.get(key)  # a file with fewer samples has fewer pass@k
            row += [f"{v['estimate']:.4f}", f"[{v['lo']:.4f}, {v['hi']:.4f}]"] if v else ["-", "-"]
        rows.append(row)
    columns = [("metric", "left")]
    for name, _ in files:
        columns += [(name if len(files) > 1 else "score", "right"), (interval, "left")]
    terminal.table(console, columns, rows)


def _print_comparison(c: dict, interval: str, resamples: int, console: Console) -> None:
    metrics = {key: v for key, v in c.items() if isinstance(v, dict) and "diff" in v}
    terminal.heading(console, f"B - A over {c['paired_items']:,} paired items")
    terminal.note(console, f"left out: {c['only_a']:,} items only in A, {c['only_b']:,} only in B")
    flips = c["flips"]
    terminal.note(console, f"{flips['higher']:,} items higher in B, {flips['lower']:,} lower, {flips['equal']:,} equal")
    higher = [key for key, v in metrics.items() if v["lo"] > 0]
    lower = [key for key, v in metrics.items() if v["hi"] < 0]
    unclear = [key for key in metrics if key not in higher and key not in lower]
    if higher:
        terminal.paragraph(console, Text.assemble(("B scores higher than A", terminal.GOOD), f": {', '.join(higher)}"))
    if lower:
        terminal.paragraph(console, Text.assemble(("B scores lower than A", terminal.BAD), f": {', '.join(lower)}"))
    if unclear:
        why = "the interval contains 0, which does not show that they are equal"
        terminal.paragraph(console, f"No clear difference: {', '.join(unclear)} ({why})")
    if (seen := c["detectable_diff"]) > 0:
        shown = f"a true difference of {seen:.4f} in mean_score would be found 8 times out of 10 with these items"
        needed = c["paired_items"] * (seen / 0.01) ** 2
        more = f"; one of 0.01 needs about {float(f'{needed:.2g}'):,.0f} items" if seen > 0.01 else ""
        terminal.paragraph(console, f"What this can show: {shown}{more}")
    if len(metrics) > 2:
        note = f"{len(metrics)} metrics tested on the same items: decide on the one chosen before the comparison"
        terminal.note(console, note)
    console.print()

    def diff(key: str, v: dict) -> Text:
        return Text(f"{v['diff']:+.4f}", terminal.GOOD if key in higher else terminal.BAD if key in lower else "")

    rows = [
        (key, f"{v['a']:.4f}", f"{v['b']:.4f}", diff(key, v), f"[{v['lo']:+.4f}, {v['hi']:+.4f}]",
         terminal.pvalue(v["p_bootstrap"]), terminal.pvalue(v["p_permutation"]))
        for key, v in metrics.items()
    ]  # fmt: skip
    columns = [("metric", "left"), ("A", "right"), ("B", "right"), ("diff", "right"), (interval, "left"),
               ("p_boot", "right"), ("p_perm", "right")]  # fmt: skip
    terminal.table(console, columns, rows)
    floors = [("p_boot", "p_bootstrap", 2 / resamples), ("p_perm", "p_permutation", 1 / (resamples + 1))]
    reached = [f"{name} {p:.4f}" for name, key, p in floors if p < 1 and any(v[key] == p for v in metrics.values())]
    if reached:
        terminal.note(console, f"smallest value {resamples:,} resamples can give: {', '.join(reached)}")
    if "mcnemar" in c:
        m = c["mcnemar"]
        only = f"solved only by B {m['b_only']:.0f}, only by A {m['a_only']:.0f}, p {terminal.pvalue(m['p'])}"
        terminal.paragraph(console, f"McNemar: {only}")


def print_report(report: dict, args: argparse.Namespace, console: Console) -> None:
    interval = f"{100 * args.confidence:g}% CI"
    c = report.get("comparison")
    if c:
        _print_comparison(c, interval, args.resamples, console)
        terminal.heading(console, "Each file on all its items")
    else:
        console.print()
    _print_scores(report, interval, console)
    if "requirement" in report:
        met, diff = report["requirement"]["met"], c["mean_score"]
        limit = 0 if args.require == "better" else -args.margin or 0
        reason = f"lower end {diff['lo']:+.4f}, must be above {limit}"
        if not met and diff["hi"] > limit:
            reason += (
                f"; inconclusive, the upper end {diff['hi']:+.4f} is above it: more items would narrow the interval"
            )
        level, word = ("OK", "met") if met else ("CRITICAL", "NOT met")
        terminal.result(console, [f"{level}: --require {args.require}: {word} ({reason})"])
    elif c:
        terminal.result(console, [_answer(c["mean_score"])])


def _answer(diff: dict) -> str:
    """Which file has the higher mean score, where nothing was required."""
    change = f"mean score {diff['a']:.4f} -> {diff['b']:.4f}, {diff['diff']:+.4f} [{diff['lo']:+.4f}, {diff['hi']:+.4f}]"
    if diff["lo"] > 0:
        return f"OK: B scores higher than A: {change}."
    if diff["hi"] < 0:
        return f"WARNING: B scores lower than A: {change}."
    return f"INFO: no clear difference: {change}; the interval contains 0."


def main(argv: list[str] | None = None) -> int:
    parser = Parser(
        prog="pgs compare",
        description="Intervals for one evaluation, or paired tests between two (JSONL rows: id + scores).",
    )
    parser.add_argument("a", help="results JSONL (the baseline when two are given)")
    parser.add_argument("b", nargs="?", help="results JSONL of the candidate (paired with A by id)")
    parser.add_argument("--k", default="1,2,4,8,16,32,64", help="pass@k values (those above the samples are skipped)")
    parser.add_argument("--threshold", type=float, default=0.5, help="a sample succeeds at or above this score")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--id_field", default="id")
    parser.add_argument("--cluster_field", default="cluster")
    parser.add_argument("--strict", action="store_true", help="items present in only one file are an error")
    parser.add_argument("--require", choices=("better", "not_worse"), help="exit 1 unless B meets it (mean score)")
    parser.add_argument("--margin", type=float, default=0.01, help="--require not_worse: the tolerated drop")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        ks = sorted({int(x) for x in args.k.split(",") if x.strip()})
        if not ks or ks[0] < 1:
            raise ValueError("--k takes positive integers, e.g. 1,4,8")
        if args.resamples < 1 or not 0 < args.confidence < 1:
            raise ValueError("--resamples must be >= 1 and --confidence in (0, 1)")
        if args.require and not args.b:
            raise ValueError("--require compares two files: give B")
        if args.margin < 0:
            raise ValueError("--margin must be >= 0")
        options = (ks, args.threshold, args.resamples, args.confidence, args.seed)
        a, samples = _read(args.a, args.id_field, args.cluster_field)
        files = {"A": (args.a, a, samples)}
        b = None
        if args.b:
            b, samples = _read(args.b, args.id_field, args.cluster_field)
            files["B"] = (args.b, b, samples)
            common = len(_common(a, b))
            if args.strict and (len(a) > common or len(b) > common):
                raise ValueError(f"--strict: {len(a) - common} item(s) only in A, {len(b) - common} only in B")
    except (OSError, ValueError) as e:
        print(f"pgs compare: error: {describe(e)}", file=sys.stderr)
        return 1
    console = terminal.make_console(sys.stderr if args.json else None)
    if not args.json:
        terminal.title(console, "pgs compare", args.a + (f" and {args.b}" if args.b else ""))
        print_inputs(files, args, console)
        console.print()
    what = "intervals" if b is None else "intervals and p-values"
    with terminal.progress(console, what, _steps(a, b, ks), "steps") as update:
        count = itertools.count(1)
        update(0)

        def done() -> None:
            update(next(count))

        report: dict = {"files": {"a": args.a}, "a": summarize(a, *options, done)}
        if b is not None:
            report["files"]["b"] = args.b
            report["b"] = summarize(b, *options, done)
            report["comparison"] = compare(a, b, *options, done)
    code = 0
    if args.require:
        diff = report["comparison"]["mean_score"]
        if args.require == "better":
            met, reason = diff["lo"] > 0, f"lower end {diff['lo']:+.4f} > 0"
        else:
            met, reason = diff["lo"] > -args.margin, f"lower end {diff['lo']:+.4f} > -{args.margin}"
        report["requirement"] = {"require": args.require, "met": met, "reason": reason}
        code = 0 if met else 1
    if args.json:
        print(terminal.strict_json_dumps(report, indent=2))
    else:
        print_report(report, args, console)
    return code


if __name__ == "__main__":
    sys.exit(main())
