"""Closed-loop regression diff & DPO pair exporter (`pgs diff-run`).

Compares two checkpoint evaluation / rollout dumps (`before` vs `after`), isolating:
  - Paired statistical comparison (`evalstats.paired_bootstrap`, McNemar exact p-value)
  - Exact flipped episodes: `regressions` (pass -> fail) and `improvements` (fail -> pass)
  - For multi-turn conversations: the exact first diverging assistant turn & tool call
  - With `--mine-out`: exports length-checked regression-repair DPO pairs directly ready for
    `pgs train` with `dpo.length_norm: true` (chosen = `before`'s passing trajectory, rejected = `after`'s regressed one).

    pgs diff-run eval/v4/items.jsonl eval/v5/items.jsonl --mine-out fixes.jsonl --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console

from palingenesis import terminal
from palingenesis._entry import describe
from palingenesis._help import Parser
from palingenesis.evalstats import mcnemar_exact, paired_bootstrap
from palingenesis.pairs import _expand_jsonl_inputs, _load, text_of


def _item_id(row: dict[str, Any], idx: int) -> str:
    scope = str(row.get("set") or row.get("task") or "").strip()
    for key in ("id", "item_id", "task_id", "prompt_id", "uid"):
        if row.get(key) is not None and str(row[key]).strip():
            raw_id = str(row[key]).strip()
            return f"{scope}:{raw_id}" if scope and not raw_id.startswith(f"{scope}:") else raw_id
    p = row.get("prompt")
    if p is None and isinstance(row.get("messages"), list):
        cut = next((i for i, m in enumerate(row["messages"]) if m.get("role") == "assistant"), len(row["messages"]))
        p = row["messages"][:cut]
    txt = text_of(p).strip()
    if txt:
        base = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
    else:
        base = f"row_{idx}"
    return f"{scope}:{base}" if scope else base


def _item_score(row: dict[str, Any], score_field: str) -> float | None:
    val = row.get(score_field)
    if val is None:
        for alt in ("score", "reward", "correct_bool", "pass", "passed", "correct", "success", "strict"):
            if row.get(alt) is not None:
                val = row[alt]
                break
    if val is None and isinstance(row.get("scores"), list) and row["scores"]:
        return sum(float(x) for x in row["scores"]) / len(row["scores"])
    if val is None:
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _split_prompt_response(row: dict[str, Any]) -> tuple[Any, Any]:
    if isinstance(row.get("messages"), list) and row["messages"]:
        msgs = row["messages"]
        cut = next((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), len(msgs))
        if cut < len(msgs):
            return msgs[:cut], msgs[cut:]
        resp = row.get("response") or row.get("completion") or row.get("output") or ""
        if isinstance(resp, str) and resp:
            return msgs, [{"role": "assistant", "content": resp}]
        return msgs, resp if isinstance(resp, list) else []
    prompt = row.get("prompt") or row.get("question") or row.get("problem") or ""
    resp = row.get("response") or row.get("completion") or row.get("output") or ""
    if isinstance(resp, str):
        resp = [{"role": "assistant", "content": resp}] if resp else []
    return prompt, resp


def _first_diverging_turn(resp_a: Any, resp_b: Any) -> dict[str, Any] | None:
    """Locate the earliest assistant turn index where two trajectories diverge."""
    if not isinstance(resp_a, list) or not isinstance(resp_b, list):
        return None
    asst_a = [m for m in resp_a if isinstance(m, dict) and m.get("role") == "assistant"]
    asst_b = [m for m in resp_b if isinstance(m, dict) and m.get("role") == "assistant"]
    for idx in range(max(len(asst_a), len(asst_b))):
        ma = asst_a[idx] if idx < len(asst_a) else None
        mb = asst_b[idx] if idx < len(asst_b) else None
        ta = text_of(ma) if ma is not None else ""
        tb = text_of(mb) if mb is not None else ""
        if ta.strip() != tb.strip():
            ca = [((tc.get("function") or tc).get("name")) for tc in (ma.get("tool_calls") or [])] if ma else []
            cb = [((tc.get("function") or tc).get("name")) for tc in (mb.get("tool_calls") or [])] if mb else []
            return {
                "turn": idx,
                "before_tools": ca,
                "after_tools": cb,
                "before_preview": ta[:240],
                "after_preview": tb[:240],
            }
    return None


def _samples(rows: list[dict[str, Any]], score_field: str) -> list[float]:
    """Every sample's score of one item: a row each, or a list in one row."""
    out: list[float] = []
    for row in rows:
        if isinstance(row.get("scores"), list) and row["scores"] and row.get(score_field) is None:
            out += [float(x) for x in row["scores"]]
        elif (score := _item_score(row, score_field)) is not None:
            out.append(score)
    return out


def _chance_of_flip(before: list[float], after: list[float], threshold: float) -> float | None:
    """How likely the item flips when both runs are the same model: its samples dealt out again at random. None when
    that cannot be told: one sample a side, or scores that are not 0 / 1."""
    a, b, both = len(before), len(after), [*before, *after]
    if min(a, b) < 2 or any(s not in (0.0, 1.0) for s in both):
        return None
    solved = int(sum(both))
    ways = sum(
        math.comb(a, x) * math.comb(b, solved - x)
        for x in range(max(0, solved - b), min(a, solved) + 1)
        if (x / a >= threshold) != ((solved - x) / b >= threshold)
    )
    return ways / math.comb(a + b, solved)


@dataclass
class _Details:
    """What the printed report shows and the JSON does not hold."""

    items: tuple[int, int] = (0, 0)  # before, after
    unscored_rows: tuple[int, int] = (0, 0)
    shared: int = 0  # items in both runs, with a score or not
    mcnemar_p: float = 1.0  # not rounded: a small one is 0.0 in the report
    regressions: list[dict[str, Any]] = field(default_factory=list)  # all of them, in file order
    improvements: list[dict[str, Any]] = field(default_factory=list)
    with_text: set[str] = field(default_factory=set)  # ids of the flipped items with an answer in either run


def diff_runs(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    score_field: str = "score",
    threshold: float = 0.5,
    max_len_ratio: float = 0.0,
    seed: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare two sets of per-item eval/rollout rows and build regression-repair DPO pairs."""
    report, pairs, _ = _diff(rows_a, rows_b, score_field, threshold, max_len_ratio, seed)
    return report, pairs


def _diff(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    score_field: str,
    threshold: float,
    max_len_ratio: float,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], _Details]:
    grouped_a: dict[str, list[dict[str, Any]]] = {}
    for i, r in enumerate(rows_a):
        grouped_a.setdefault(_item_id(r, i), []).append(r)
    grouped_b: dict[str, list[dict[str, Any]]] = {}
    for i, r in enumerate(rows_b):
        grouped_b.setdefault(_item_id(r, i), []).append(r)
    common_ids = [k for k in grouped_a if k in grouped_b]

    scores_a: list[float] = []
    scores_b: list[float] = []
    chances: list[float | None] = []
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    with_text: set[str] = set()
    n_both_pass = 0
    n_both_fail = 0
    skipped_len = 0

    for iid in common_ids:
        scored_a = [(r, s) for r in grouped_a[iid] if (s := _item_score(r, score_field)) is not None]
        scored_b = [(r, s) for r in grouped_b[iid] if (s := _item_score(r, score_field)) is not None]
        if not scored_a or not scored_b:
            continue
        sa = sum(s for _, s in scored_a) / len(scored_a)
        sb = sum(s for _, s in scored_b) / len(scored_b)
        ra = max(scored_a, key=lambda x: x[1])[0]
        rb = min(scored_b, key=lambda x: x[1])[0]
        scores_a.append(sa)
        scores_b.append(sb)
        chances.append(
            _chance_of_flip(_samples(grouped_a[iid], score_field), _samples(grouped_b[iid], score_field), threshold)
        )
        pa = sa >= threshold
        pb = sb >= threshold
        if pa and pb:
            n_both_pass += 1
        elif not pa and not pb:
            n_both_fail += 1
        elif pa and not pb:
            prompt, resp_a = _split_prompt_response(ra)
            _, resp_b = _split_prompt_response(rb)
            div = _first_diverging_turn(resp_a, resp_b)
            if resp_a or resp_b:
                with_text.add(iid)
            regressions.append({"id": iid, "before_score": sa, "after_score": sb, "divergence": div})
            la, lb = len(text_of(resp_a)), len(text_of(resp_b))
            ratio = max(la, lb) / max(1, min(la, lb))
            if max_len_ratio > 0 and ratio > max_len_ratio:
                skipped_len += 1
            elif resp_a and resp_b and text_of(resp_a).strip() != text_of(resp_b).strip():
                pair: dict[str, Any] = {
                    "id": iid,
                    "prompt": prompt,
                    "chosen": resp_a,
                    "rejected": resp_b,
                    "chosen_reward": sa,
                    "rejected_reward": sb,
                    "chosen_len": la,
                    "rejected_len": lb,
                    "source": "diff_run_regression",
                }
                for k in ("tools", "chat_template_kwargs", "task", "family"):
                    if ra.get(k) is not None:
                        pair[k] = ra[k]
                dpo_pairs.append(pair)
        else:
            _, resp_a = _split_prompt_response(ra)
            _, resp_b = _split_prompt_response(rb)
            div = _first_diverging_turn(resp_a, resp_b)
            if resp_a or resp_b:
                with_text.add(iid)
            improvements.append({"id": iid, "before_score": sa, "after_score": sb, "divergence": div})

    paired = paired_bootstrap(scores_a, scores_b, seed=seed) if scores_a else None
    mcnemar = (
        mcnemar_exact([s >= threshold for s in scores_a], [s >= threshold for s in scores_b])
        if scores_a
        else {"b_only": 0.0, "a_only": 0.0, "p": 1.0}
    )
    mcnemar_p = float(mcnemar["p"])
    report = {
        "matched_items": len(scores_a),
        "before_mean": round(sum(scores_a) / len(scores_a), 4) if scores_a else None,
        "after_mean": round(sum(scores_b) / len(scores_b), 4) if scores_b else None,
        "delta": round((sum(scores_b) - sum(scores_a)) / len(scores_a), 4) if scores_a else None,
        "both_pass": n_both_pass,
        "both_fail": n_both_fail,
        "improvements": len(improvements),
        "regressions": len(regressions),
        "mcnemar_p": round(mcnemar_p, 6),
        "flips_expected_by_chance": round(sum(chances), 2) if chances and None not in chances else None,
        "paired_bootstrap": paired,
        "mined_regression_pairs": len(dpo_pairs),
        "skipped_len_ratio": skipped_len,
        "regression_examples": regressions[:20],
        "improvement_examples": improvements[:20],
    }
    details = _Details(
        items=(len(grouped_a), len(grouped_b)),
        unscored_rows=tuple(sum(_item_score(r, score_field) is None for r in rows) for rows in (rows_a, rows_b)),
        shared=len(common_ids),
        mcnemar_p=mcnemar_p,
        regressions=regressions,
        improvements=improvements,
        with_text=with_text,
    )
    return report, dpo_pairs, details


def _read(path: str) -> tuple[list[dict[str, Any]], int]:
    """The rows of a file or a directory, and the number of files."""
    files = _expand_jsonl_inputs([path])
    return [r for p in files for r in _load(p)], len(files)


def _warnings(
    args: argparse.Namespace, rows: list[dict[str, Any]], report: dict[str, Any], pairs: list, details: _Details
) -> list[str]:
    found = []
    if args.score_field != "score" and all(r.get(args.score_field) is None for r in rows):
        found.append(
            f"WARNING: no row has the field {args.score_field} (--score-field): the scores are those of the usual "
            "fields (score, reward, passed, scores, ...), where a row has one"
        )
    if not details.shared:
        found.append("WARNING: no item is in both runs: nothing was compared")
    elif not report["matched_items"]:
        found.append(f"WARNING: none of the {details.shared} shared items has a score in both runs: nothing compared")
    if args.mine_out and not pairs:
        found.append(f"WARNING: no pair was mined: {args.mine_out} is empty")
    if args.mine_out and (bare := sum(not p["prompt"] for p in pairs)):
        found.append(
            f"WARNING: {bare} of the {len(pairs)} mined pairs have an empty prompt, because the row of the passing "
            "sample has none (pgs eval stores it apart from the turns of an episode, and with an item's first sample "
            "only): add the prompts before training on them"
        )
    return found


def _tools(names: list[Any]) -> str:
    return ", ".join(terminal.visible(str(n)) for n in names) or "none"


def _excerpts(before: str, after: str) -> tuple[str, str]:
    """The starts of two turns, without most of what they have in common."""
    same = len(os.path.commonprefix([before, after]))
    if before == after:
        return tuple(f"{terminal.visible(t)} (the turns differ further on)" for t in (before, after))
    cut = same - 20 if same > 40 else 0
    return tuple(("... " if cut else "") + terminal.visible(t[cut:]) or "(no text)" for t in (before, after))


def _show_flips(console: Console, name: str, order: str, flips: list[dict[str, Any]], details: _Details, show: int):
    """The items that changed side, the largest change first."""
    if not flips:
        return
    flips = sorted(flips, key=lambda e: -abs(e["after_score"] - e["before_score"]))
    shown = flips[:show] if show else flips
    count = f"{len(shown)} of {len(flips)}" if len(shown) < len(flips) else f"all {len(flips)}"
    terminal.heading(console, f"{name}, {count}, largest {order} first")
    columns = [("item", "left"), ("before", "right"), ("after", "right"), ("change", "right")]
    if details.with_text:
        columns += [("turn", "right"), ("tools", "left")]
    rows = []
    for e in shown:
        before, after, div = e["before_score"], e["after_score"], e["divergence"]
        row = [terminal.visible(e["id"]), f"{before:.4f}", f"{after:.4f}", f"{after - before:+.4f}"]
        if div:
            row += [str(div["turn"] + 1), f"{_tools(div['before_tools'])} -> {_tools(div['after_tools'])}"]
        elif details.with_text:
            row += ["-", "same text" if e["id"] in details.with_text else "no text"]
        rows.append(row)
    terminal.table(console, columns, rows)


def _show(
    console: Console, args: argparse.Namespace, report: dict[str, Any], details: _Details, sources: list[str]
) -> None:
    matched, better, worse = report["matched_items"], report["improvements"], report["regressions"]
    only_before, only_after = (n - details.shared for n in details.items)
    left_out = f"{only_before} only in before, {only_after} only in after, {details.shared - matched} without a score"
    rows = [("Before", sources[0]), ("After", sources[1]), ("Matched", f"{matched} items; left out: {left_out}")]
    if matched:
        test, both = report["paired_bootstrap"], report["both_pass"]
        rows += [
            (
                "Score",
                f"{report['before_mean']:.4f} -> {report['after_mean']:.4f}, diff {report['delta']:+.4f}, "
                f"95% CI [{test['lo']:+.4f}, {test['hi']:+.4f}] over items, p {terminal.pvalue(test['p'])}",
            ),
            (
                "Pass",
                f"{both + worse} -> {both + better} of {matched} (item mean >= {args.threshold:g}); "
                f"{both} in both, {report['both_fail']} in neither",
            ),
            (
                "Flipped",
                f"{better} better (fail -> pass), {worse} worse (pass -> fail), McNemar p {terminal.pvalue(details.mcnemar_p)}",
            ),
        ]
        if (expected := report["flips_expected_by_chance"]) is not None:
            rows.append(("", f"{better + worse} flips; about {expected:.3g} would come from sampling alone, were both one model"))
        elif better or worse:
            rows.append(("", "how many are sampling noise is not known: it takes 2 or more 0 / 1 samples an item (--k 4)"))
    if args.mine_out:
        mined, long = report["mined_regression_pairs"], report["skipped_len_ratio"]
        rows.append(("Mined", f"{mined} regression-repair DPO pairs -> {args.mine_out}"))
        if mined < worse:
            reasons = [f"{long} over --max-len-ratio {args.max_len_ratio:g}"] if long else []
            if rest := worse - mined - long:
                reasons.append(f"{rest} without text in both runs or with the same text")
            rows.append(("", f"{worse - mined} of {worse} regressions left out: {', '.join(reasons)}"))
    terminal.facts(console, rows)

    if (better or worse) and not details.with_text:
        note = "INFO: the flipped items have scores but no text: no diverging turn to show, no pair to mine. "
        terminal.issues(console, [note + "pgs eval writes the texts to <task>.<mode>.samples.jsonl"])
    _show_flips(console, "Regressions", "drop", details.regressions, details, args.show)
    _show_flips(console, "Improvements", "gain", details.improvements, details, args.show)
    if details.with_text:
        console.print()
        for note in (
            "turn: the first assistant turn whose text or tool calls differ, counted from 1",
            "of an item with several samples, the best one before is compared with the worst one after",
        ):
            terminal.note(console, note)
    worst = min(details.regressions, key=lambda e: e["after_score"] - e["before_score"], default=None)
    if worst and (div := worst["divergence"]):
        terminal.heading(console, f"{terminal.visible(worst['id'])}, turn {div['turn'] + 1}")
        before, after = _excerpts(div["before_preview"], div["after_preview"])
        terminal.facts(console, [("before", before), ("after", after)])
    if args.show and max(better, worse) > args.show:
        console.print()
        terminal.note(console, "--show N lists more items, --show 0 all of them")


def _answer(report: dict[str, Any]) -> list[str]:
    """Whether the run after is better, in one sentence."""
    if not report["matched_items"]:
        return []
    test, better, worse = report["paired_bootstrap"], report["improvements"], report["regressions"]
    flips = f"{better} better, {worse} worse"
    change = f"score {report['delta']:+.4f} [{test['lo']:+.4f}, {test['hi']:+.4f}]"
    if test["lo"] > 0:
        return [f"OK: after scores higher than before: {change}; {flips}."]
    if test["hi"] < 0:
        return [f"WARNING: after scores lower than before: {change}; {flips}."]
    return [f"INFO: no clear difference: {change}, the interval contains 0; {flips}."]


def main(argv: list[str] | None = None) -> int:
    parser = Parser(
        prog="pgs diff-run",
        description="Compare two checkpoint eval/rollout dumps, isolate flipped episodes, and optionally export regression-repair DPO pairs.",
    )
    parser.add_argument("before", help="baseline JSONL file or directory")
    parser.add_argument("after", help="candidate JSONL file or directory")
    parser.add_argument("--score-field", default="score", help="per-item score/reward column")
    parser.add_argument("--threshold", type=float, default=0.5, help="pass threshold")
    parser.add_argument("--mine-out", default="", help="optional output JSONL of regression-repair DPO pairs")
    parser.add_argument(
        "--max-len-ratio", type=float, default=0.0, help="max chosen/rejected char length ratio (0 = off)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--show", type=int, default=5, help="flipped items to list in each direction, 0 = all (not with --json)"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.show < 0:
        parser.error("--show must be 0 or more")
    console = terminal.make_console(sys.stderr if args.json else sys.stdout)
    if not args.json:
        terminal.title(console, "pgs diff-run")
        if started := terminal.log_facts(console):
            terminal.facts(console, started)
        console.print()

    def name(path: str) -> str:
        return terminal.shorten(path, 45) if terminal.is_live(console) else path  # the live line does not wrap

    try:
        with terminal.activity(console, "1/3", f"loading {name(args.before)}"):
            rows_a, files_a = _read(args.before)
        with terminal.activity(console, "2/3", f"loading {name(args.after)}"):
            rows_b, files_b = _read(args.after)
        with terminal.activity(console, "3/3", f"comparing {len(rows_a):,} and {len(rows_b):,} rows, paired bootstrap"):
            report, pairs, details = _diff(
                rows_a, rows_b, args.score_field, args.threshold, args.max_len_ratio, args.seed
            )
        if args.mine_out:
            out_path = Path(args.mine_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w") as f:
                for p in pairs:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
            report["mine_out"] = str(out_path)
    except (OSError, ValueError) as e:
        print(f"pgs diff-run: error: {describe(e)}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        inputs = zip(
            (args.before, args.after), (files_a, files_b), (rows_a, rows_b), details.items, details.unscored_rows
        )
        sources = [
            f"{path}  "
            + (f"{files} files, " if files > 1 else "")
            + f"{len(rows)} rows, {items} items"
            + (f", {unscored} without a score" if unscored else "")
            for path, files, rows, items, unscored in inputs
        ]
        if not terminal.is_live(console):
            console.print()
        _show(console, args, report, details, sources)
    found = _warnings(args, [*rows_a, *rows_b], report, pairs, details)
    if args.json:
        terminal.issues(console, found)
    else:
        terminal.result(console, [*_answer(report), *found])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
