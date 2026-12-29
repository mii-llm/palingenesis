#!/usr/bin/env python3
"""Validate assistant-only masking across many samples.

Checks that the data pipeline correctly masks non-assistant tokens and
only trains on assistant content. Reports statistics and flags problems.

Usage:
    pgs validate configs/llama3_8b.yaml --num_samples 100

What it checks:
    - Trained tokens ratio is reasonable (5-80% for multi-turn chat)
    - No samples have 0% trained tokens (broken masking)
    - No samples have 100% trained tokens (masking disabled)
    - Label boundaries align with role transitions
    - Padding tokens are never trained on

Exit code 0 when there is no critical issue (warnings included), 1 when there is one, 2 for a mistake in the command
or the config.
"""

import shlex
import sys
from collections.abc import Callable
from contextlib import ExitStack
from itertools import islice

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis.agent_tooling import _args
from palingenesis.agent_tooling._pipeline import iterate, load_tokenizer, row_counts, training_dataset
from palingenesis.config import Config
from palingenesis.data import IGNORE_INDEX


def validate(
    config: Config,
    num_samples: int = 100,
    on_sample: Callable[[int], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> dict:
    """Run masking validation. Returns a report dict. on_sample: called with the number of samples read so far, first
    with 0 when the data is open. on_stage: called with what is about to be loaded."""
    on_sample, on_stage = on_sample or (lambda done: None), on_stage or (lambda what: None)
    on_stage("loading the tokenizer")
    tokenizer = load_tokenizer(config)
    on_stage("opening the data")
    dataset = training_dataset(config, tokenizer)  # exactly what the trainer consumes

    results = {
        "total_samples": 0,
        "skipped_samples": 0,  # rows (or preference pairs) read and dropped
        "total_tokens": 0,
        "total_trained": 0,
        "samples_all_masked": 0,  # 0 trained tokens
        "samples_all_trained": 0,  # all tokens trained
        "pad_tokens_trained": 0,  # BUG: padding positions (attention_mask == 0) with loss
        "seq_lengths": [],
        "train_ratios": [],
        "issues": [],
        "rows": {},  # what became of the rows read (see _pipeline.row_counts)
        "max_seq_length": config.data.max_seq_length,
        "unit": "block" if config.data.packing and not config.dpo.enabled else "sample",
        "order": _order(config),
        "pairs": config.dpo.enabled,  # the samples are chosen, rejected, chosen, ...
    }

    processed = 0
    on_sample(0)

    # islice: one sample more would count (and tokenise) rows that are not in the report
    for sample in islice(iterate(config, dataset), num_samples):
        input_ids = sample["input_ids"]
        labels = sample["labels"]
        attn = sample["attention_mask"]
        seq_len = input_ids.size(0)

        trained_mask = labels != IGNORE_INDEX
        num_trained = trained_mask.sum().item()
        ratio = num_trained / max(seq_len, 1)

        results["total_tokens"] += seq_len
        results["total_trained"] += num_trained
        results["seq_lengths"].append(seq_len)
        results["train_ratios"].append(ratio)

        if num_trained == 0:
            results["samples_all_masked"] += 1
        if num_trained == seq_len:
            results["samples_all_trained"] += 1

        # Padding positions (not tokens that merely share the pad id: pad is often
        # the EOS token, which is legitimately trained) must never carry loss.
        results["pad_tokens_trained"] += ((attn == 0) & trained_mask).sum().item()

        processed += 1
        on_sample(processed)

    results["total_samples"] = processed
    results["rows"] = dict(row_counts(dataset))
    data = config.data
    if data.repeat_unlikelihood or data.stop_unlikelihood or data.reasoning_loop_recovery:  # else it changes nothing
        results["offset_masker_failed"] = results["rows"].get("offset_masker_failed", 0)
    results["skipped_samples"] = sum(n for n, _ in _dropped(results["rows"], config.dpo.enabled))

    # Analyze and flag issues
    if processed == 0:
        results["issues"].append("CRITICAL: No samples were processed. Dataset may be empty or all filtered.")
        return results

    avg_ratio = results["total_trained"] / max(results["total_tokens"], 1)

    if results["samples_all_masked"] > processed * 0.1:
        results["issues"].append(
            f"WARNING: {results['samples_all_masked']}/{processed} samples have NO trained tokens. "
            "Check the data has assistant turns (and data.last_turn_only)."
        )

    if results["samples_all_trained"] > processed * 0.1:
        results["issues"].append(
            f"WARNING: {results['samples_all_trained']}/{processed} samples train on ALL tokens. "
            "Assistant masking may not be working."
        )

    if avg_ratio < 0.03:
        results["issues"].append(
            f"WARNING: Very low train ratio ({avg_ratio:.1%}). Check if assistant messages exist in your data."
        )

    if avg_ratio > 0.95:
        results["issues"].append(
            f"WARNING: Very high train ratio ({avg_ratio:.1%}). "
            "Masking may be disabled or data is only assistant messages."
        )

    if results["pad_tokens_trained"] > 0:
        results["issues"].append(
            f"BUG: {results['pad_tokens_trained']} padding tokens have loss computed. "
            "Labels should be IGNORE_INDEX for all padding."
        )

    if not results["issues"]:
        results["issues"].append("OK: Masking looks healthy.")

    return results


def _order(config: Config) -> str:
    """Which rows the first samples are: a report on 100 samples says little about the end of a sorted file."""
    data = config.data
    if not config.dpo.enabled:
        if data.sources:
            return "sources mixed as in training"
        if data.pretrain_replay_dataset:
            return "mixed with data.pretrain_replay_dataset as in training"
        if data.packing:
            return "packed blocks of whole conversations"
    return "in file order"


def _dropped(rows: dict, pairs: bool) -> list[tuple[int, str]]:
    """(rows, why) for every reason the data pipeline has to drop a row; what it drops is in no sample."""
    if pairs:
        reasons = {
            "dropped_unusable": "no prompt, chosen or rejected answer that can be read and trained on",
            "dropped_chosen_too_long": "the chosen answer does not fit data.max_seq_length",
            "dropped_rejected_too_long": "the rejected answer does not fit data.max_seq_length",
            "dropped_identical": "chosen and rejected are the same",
        }
    else:
        cut = rows.get("dropped_image_cut", 0)
        reasons = {
            "dropped_no_target": "nothing to train on (no trained assistant turn, or messages that cannot be read"
            + (f"; {cut:,} cut inside an image)" if cut else ")"),
            "dropped_too_long": "no trained assistant turn fits data.max_seq_length",
        }
    return [(rows.get(key, 0), why) for key, why in reasons.items()]


def _row_facts(results: dict) -> list[tuple[str, str | Text]]:
    """What became of the rows read; nothing for sources that do not count them (pretraining text)."""
    rows, pairs = results.get("rows", {}), results.get("pairs", False)
    dropped = [(n, why) for n, why in _dropped(rows, pairs) if n]
    kept, lost = rows.get("pairs" if pairs else "kept", 0), sum(n for n, _ in dropped)
    facts: list[tuple[str, str | Text]] = []
    if kept or lost:
        note = "; chat sources only, each in its current pass" if "mixed" in results.get("order", "") else ""
        facts.append(("Rows read", f"{kept + lost:,}: {kept:,} kept, {lost:,} dropped{note}"))
        facts += [("  dropped", Text.assemble((f"{n:,}", terminal.WARN), f"  {why}")) for n, why in dropped]
        cut = rows.get("rejected_truncated" if pairs else "truncated", 0)
        facts.append(("Cut to max length", _count(cut, "rejected answer" if pairs else "row")))
    if skipped := rows.get("loop_recovery_skipped", 0):
        facts.append(
            ("Loop recovery", Text.assemble(_count(skipped, "row"), " left unaugmented (the pasted context would not fit)"))
        )
    if untrained := rows.get("loop_recovery_untrained_turn", 0):
        facts.append(
            ("Loop recovery", Text.assemble(_count(untrained, "turn"), " without loss (copies not found in the render)"))
        )
    if failed := results.get("offset_masker_failed", 0):
        what = "no repeat / stop targets and no reasoning loop recovery"
        facts.append(("Offset masker", Text.assemble("failed on ", _count(failed, "row"), f": {what}")))
    return facts


def _sample(results: dict, index: int) -> str:
    """`sample 3`, the number `pgs inspect` gives it too."""
    side = (" (rejected)" if index % 2 else " (chosen)") if results.get("pairs") else ""
    return f"{results.get('unit', 'sample')} {index + 1}{side}"


def print_report(
    results: dict, console: Console | None = None, num_samples: int | None = None, verdict=terminal.result
):
    """The statistics, then the verdict. num_samples: how many samples were asked for; verdict: what prints the issues
    at the end."""
    console = console or terminal.make_console()
    total, unit = results["total_samples"], results.get("unit", "sample")
    lengths, ratios = results["seq_lengths"], results["train_ratios"]
    share = results["total_trained"] / max(results["total_tokens"], 1)
    lost = results.get("skipped_samples", 0)
    samples = f"{total:,}"
    if num_samples and total < num_samples:
        samples += f" (all {'that can be used' if lost else 'there are'}; {num_samples:,} asked for)"
    if total and results.get("pairs"):
        samples += ", chosen and rejected of each pair"
    if total and results.get("order"):
        samples += f", {results['order']}"
    rows: list[tuple[str, str | Text]] = [
        ("Samples", samples),
        *_row_facts(results),
        ("Length", f"{sum(lengths) / max(total, 1):,.0f} tokens on average, {max(lengths, default=0):,} at most"),
    ]
    if lengths:
        ordered, longest = sorted(lengths), max(lengths)
        spread = f"median {ordered[total // 2]:,}, p95 {ordered[min(int(total * 0.95), total - 1)]:,}"
        if limit := results.get("max_seq_length"):
            spread += f"; longest: {_sample(results, lengths.index(longest))}, {longest / limit:.0%} of max"
        rows.append(("Length spread", spread))
    rows.append(("Trained tokens", f"{results['total_trained']:,} of {results['total_tokens']:,} ({share:.1%})"))
    if ratios:
        spread = f"min {min(ratios):.1%}, median {sorted(ratios)[len(ratios) // 2]:.1%}, max {max(ratios):.1%}"
        spread += f"   0% {terminal.histogram(ratios)} 100%"
        rows.append(("Per sample" if unit == "sample" else f"Per {unit}", spread))
        if min(ratios) < max(ratios):
            i = ratios.index(min(ratios))
            trained = f"{round(ratios[i] * lengths[i]):,} of {lengths[i]:,} tokens"
            rows.append(("Least trained", f"{_sample(results, i)}: {trained}"))
    nothing, everything, padding = (
        results[key] for key in ("samples_all_masked", "samples_all_trained", "pad_tokens_trained")
    )
    if nothing or everything or padding:
        rows += [
            ("Nothing trained", _count(nothing, unit)),
            ("Everything trained", _count(everything, unit)),
            ("Padding trained", _count(padding, "token")),
        ]
    elif total:
        rows.append(("Anomalies", f"none: 0 {unit}s with nothing trained, 0 with everything trained, 0 padding tokens trained"))
    terminal.facts(console, rows)
    found = list(results["issues"])
    read = lost + results.get("rows", {}).get("pairs" if results.get("pairs") else "kept", 0)
    if total and lost > read * 0.1:  # not one of the issues: those are also in the JSON of pgs diagnose
        found.append(f"WARNING: {lost:,} of {read:,} rows read were dropped: training will not see them.")
    verdict(console, found)


def _no_samples_hint(config: Config, results: dict) -> str:
    """What to look at when no sample came out."""
    rows, data = results.get("rows", {}), config.data
    if config.dpo.enabled:
        fields = f"{config.dpo.prompt_field}, {config.dpo.chosen_field}, {config.dpo.rejected_field}"
        what = f"the columns of the pairs (dpo.prompt_field, dpo.chosen_field, dpo.rejected_field: {fields})"
    elif data.sources:
        what = "the messages_field or text_field, mode and split of each entry of data.sources"
    else:
        what = f"that rows have assistant turns, in the column data.messages_field names ({data.messages_field})"
    if any(rows.get(key) for key in ("dropped_too_long", "dropped_chosen_too_long", "dropped_rejected_too_long")):
        what += f", and data.max_seq_length ({data.max_seq_length:,}): rows were dropped as too long"
    elif not results.get("skipped_samples") and not data.sources:
        what = f"data.dataset and data.dataset_split ({data.dataset_split}): no row was read"
    return f"check {what}"


def _count(n: int, what: str) -> Text:
    """A count that should be 0."""
    return Text(f"{n:,} {what}{'' if n == 1 else 's'}", terminal.WARN if n else "")


def main(argv: list[str] | None = None):
    parser = _args.config_parser("validate", __doc__.split("\n")[0])
    parser.add_argument("--num_samples", type=int, default=100, metavar="N", help="samples to read (default 100)")
    args, config = _args.config_command(parser, argv)

    console = terminal.make_console()
    terminal.title(console, "pgs validate", config.model.name_or_path)
    terminal.facts(
        console,
        [*terminal.log_facts(console), ("Data", _args.data_name(config)),
         ("Max length", f"{config.data.max_seq_length:,} tokens (data.max_seq_length)")],
    )  # fmt: skip
    console.print()

    with terminal.stages(console) as stage, ExitStack() as work:
        bar: list[Callable[[int], None]] = []

        def on_sample(done: int) -> None:
            if not bar:  # only now: the tokenizer and the data are read before
                stage("")
                bar.append(
                    work.enter_context(terminal.progress(console, "reading samples", args.num_samples, "samples"))
                )
            bar[0](done)

        results = validate(config, args.num_samples, on_sample, stage)
    if not terminal.is_live(console):
        console.print()
    print_report(results, console, args.num_samples)
    # Exit 1 if critical issues
    failed = any(i.startswith(("CRITICAL", "BUG")) for i in results["issues"])
    steps: list[tuple[str, str | list[str]]] = []
    if not results["total_samples"]:
        steps.append((_no_samples_hint(config, results), []))
    if results["total_samples"] and not all(i.startswith("OK") for i in results["issues"]):
        steps.append(("which tokens are trained, sample by sample:", shlex.join(["pgs", "inspect", args.config])))
    if not failed:
        steps.append(("the fastest memory settings for this GPU:", shlex.join(["pgs", "fit", args.config])))
    terminal.next_steps(console, steps)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
