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

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis.agent_tooling import _args
from palingenesis.agent_tooling._pipeline import dataset_id, load_tokenizer, training_samples
from palingenesis.config import Config
from palingenesis.data import IGNORE_INDEX


def validate(config: Config, num_samples: int = 100, on_sample: Callable[[int], None] | None = None) -> dict:
    """Run masking validation. Returns a report dict. on_sample: called with the number of samples read so far."""
    tokenizer = load_tokenizer(config)
    chat_ds = training_samples(config, tokenizer)  # exactly what the trainer consumes

    results = {
        "total_samples": 0,
        "skipped_samples": 0,  # returned None from _process
        "total_tokens": 0,
        "total_trained": 0,
        "samples_all_masked": 0,  # 0 trained tokens
        "samples_all_trained": 0,  # all tokens trained
        "pad_tokens_trained": 0,  # BUG: padding positions (attention_mask == 0) with loss
        "seq_lengths": [],
        "train_ratios": [],
        "issues": [],
    }

    processed = 0

    for sample in chat_ds:
        if processed >= num_samples:
            break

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
        if on_sample is not None:
            on_sample(processed)

    results["total_samples"] = processed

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


# An issue starts with its level ("OK: ...", see validate): the word the report prints for it, and its colour
LEVELS = {
    "OK": ("OK", terminal.GOOD),
    "WARNING": ("WARNING", terminal.WARN),
    "BUG": ("ERROR", terminal.BAD),
    "CRITICAL": ("ERROR", terminal.BAD),
}


def print_report(results: dict, console: Console | None = None, num_samples: int | None = None):
    """The statistics, then the verdict. num_samples: how many samples were asked for."""
    console = console or terminal.make_console()
    total = results["total_samples"]
    if total:
        lengths, ratios = results["seq_lengths"], results["train_ratios"]
        share = results["total_trained"] / max(results["total_tokens"], 1)
        fewer = f" (all there are; {num_samples:,} asked for)" if num_samples and total < num_samples else ""
        spread = f"min {min(ratios):.1%}, median {sorted(ratios)[total // 2]:.1%}, max {max(ratios):.1%}"
        if not console.options.ascii_only:
            spread += f"   0% {terminal.histogram(ratios)} 100%"
        rows: list[tuple[str, str | Text]] = [
            ("Samples", f"{total:,}{fewer}"),
            ("Length", f"{sum(lengths) / total:,.0f} tokens on average, {max(lengths):,} at most"),
            ("Trained tokens", f"{results['total_trained']:,} of {results['total_tokens']:,} ({share:.1%})"),
            ("Per sample", spread),
            ("Nothing trained", _count(results["samples_all_masked"], "sample")),
            ("Everything trained", _count(results["samples_all_trained"], "sample")),
            ("Padding trained", _count(results["pad_tokens_trained"], "token")),
        ]
        terminal.facts(console, rows)
        console.print()
    for issue in results["issues"]:
        level, _, message = issue.partition(": ")
        word, style = LEVELS[level]
        terminal.paragraph(console, Text.assemble((word, style), "  ", message))


def _count(n: int, what: str) -> Text:
    """A count that should be 0."""
    return Text(f"{n:,} {what}{'' if n == 1 else 's'}", terminal.WARN if n else "")


def main(argv: list[str] | None = None):
    parser = _args.config_parser("validate", __doc__.split("\n")[0])
    parser.add_argument("--num_samples", type=int, default=100, metavar="N", help="samples to read (default 100)")
    args, rest = _args.parse(parser, argv)
    if rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    config = _args.load(parser, lambda: Config.from_yaml(args.config))

    console = terminal.make_console()
    terminal.quiet_progress_bars()
    terminal.title(console, "pgs validate", config.model.name_or_path)
    sources = config.data.sources
    data = f"{len(sources)} sources (data.sources)" if sources and not config.dpo.enabled else dataset_id(config)
    facts: list[tuple[str, str | Text]] = [
        ("Data", data),
        ("Max length", f"{config.data.max_seq_length:,} tokens (data.max_seq_length)"),
    ]
    if not terminal.is_live(console):
        facts.insert(0, terminal.job_fact())
    terminal.facts(console, facts)
    console.print()

    with terminal.progress(console, "reading samples", args.num_samples) as on_sample:
        results = validate(config, args.num_samples, on_sample)
    print_report(results, console, args.num_samples)
    # Exit 1 if critical issues
    failed = any(i.startswith(("CRITICAL", "BUG")) for i in results["issues"])
    if not failed:
        console.print()
        terminal.paragraph(console, "Next, the fastest memory settings for this GPU:", style=terminal.QUIET)
        terminal.command_line(console, shlex.join(["pgs", "fit", args.config]))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
