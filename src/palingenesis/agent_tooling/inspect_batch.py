#!/usr/bin/env python3
"""Show what the model is trained on: the tokens of a few samples, split where the loss starts and stops.

Run this to verify that:
  1. The chat template is applied correctly
  2. Only assistant tokens have labels (non-IGNORE_INDEX), the end-of-turn token included
  3. Sequence lengths are reasonable

Usage:
    pgs inspect sft.yaml --num_samples 3
    pgs inspect sft.yaml --full          # every segment, its whole text

Each row is a run of tokens that are all trained on ("trained") or all left out of the loss ("masked"), in words and
not only in colour, so it reads the same in a log. Exit code 1 when nothing is trained on.
"""

import sys
from itertools import groupby, islice

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis.agent_tooling import _args
from palingenesis.agent_tooling._pipeline import load_tokenizer, training_samples
from palingenesis.config import Config
from palingenesis.data import IGNORE_INDEX

WHOLE, SEGMENTS, CHARACTERS = 500, 24, 320  # without --full: the first 500 tokens whole, then segments cut short


def segments(labels: list[int]) -> list[tuple[int, int, bool]]:
    """(first token, one past the last, trained) of every run of tokens with the same state."""
    out, start = [], 0
    for trained, run in groupby(labels, key=lambda label: label != IGNORE_INDEX):
        end = start + sum(1 for _ in run)
        out.append((start, end, trained))
        start = end
    return out


def inspect(config: Config, num_samples: int = 3, console: Console | None = None, full: bool = False) -> list[str]:
    """Print the samples and the summary; returns the issues found (empty = healthy)."""
    console = console or terminal.make_console()
    tokenizer = load_tokenizer(config)
    count = total = total_trained = 0
    for sample in islice(training_samples(config, tokenizer), num_samples):  # exactly what the trainer consumes
        ids, labels = sample["input_ids"].tolist(), sample["labels"].tolist()
        trained = sum(label != IGNORE_INDEX for label in labels)
        count, total, total_trained = count + 1, total + len(ids), total_trained + trained
        side = f" ({sample['side']})" if "side" in sample else ""
        share = f"{trained / max(len(ids), 1):.1%}"
        terminal.heading(console, f"Sample {count}{side}: {len(ids):,} tokens, {trained:,} trained ({share})")
        _print_segments(console, tokenizer, ids, segments(labels), full)

    terminal.heading(console, "Summary")
    share = total_trained / max(total, 1)
    terminal.facts(
        console,
        [
            ("Samples", f"{count:,}" + (f" (all there are; {num_samples:,} asked for)" if count < num_samples else "")),
            ("Trained tokens", f"{total_trained:,} of {total:,} ({share:.1%})"),
            ("Masked tokens", f"{total - total_trained:,} of {total:,} ({1 - share if total else 0:.1%})"),
            ("Length", f"{total / max(count, 1):,.0f} tokens on average"),
        ],
    )
    issues = []
    if not count:
        issues.append("CRITICAL: The dataset gave no samples.")
    if total_trained == 0:
        issues.append("CRITICAL: No tokens are being trained on! Check chat template masking.")
    elif total_trained == total:
        issues.append("WARNING: ALL tokens are trained on — assistant masking may not be working.")
    if share < 0.05:
        issues.append(f"WARNING: Only {share:.1%} of tokens trained — very low ratio.")
    console.print()
    terminal.issues(console, issues or ["OK: Masking looks healthy in these samples."])
    return issues


def _print_segments(console: Console, tokenizer, ids: list[int], runs: list[tuple[int, int, bool]], full: bool):
    width = max(len(f"{len(ids):,}") * 2 + 1, len("tokens"))
    rows = terminal.Rows(console, [("tokens", width, "right"), ("loss", 7, "left"), ("text", None, "left")])
    rows.header()
    shown = runs if full or len(runs) <= SEGMENTS else runs[: SEGMENTS - 1]
    for start, end, trained in shown:
        text = _text(tokenizer, ids[start:end])
        if not full and end > WHOLE:
            head = _text(tokenizer, ids[start:WHOLE]) if start < WHOLE else ""
            text = head + terminal.shorten(text[len(head) :], CHARACTERS)
        style = terminal.GOOD if trained else terminal.QUIET
        rows.row(
            Text(f"{start:,}-{end - 1:,}", terminal.QUIET),
            Text("trained" if trained else "masked", style),
            Text(text, style),
        )
    if len(shown) < len(runs):
        terminal.paragraph(console, f"... {len(runs) - len(shown)} more segments (--full shows all)", style="dim")


def _text(tokenizer, ids: list[int]) -> str:
    return terminal.visible(tokenizer.decode(ids, skip_special_tokens=False))


def main(argv: list[str] | None = None):
    parser = _args.config_parser("inspect", __doc__.split("\n")[0])
    parser.add_argument("--num_samples", type=int, default=3, metavar="N", help="samples to show (default 3)")
    parser.add_argument("--full", action="store_true", help="every segment of a sample, with its whole text")
    args, config = _args.config_command(parser, argv)

    console = terminal.make_console()
    terminal.title(console, "pgs inspect", config.model.name_or_path)
    terminal.facts(
        console,
        [*terminal.log_facts(console), ("Data", _args.data_name(config)),
         ("Max length", f"{config.data.max_seq_length:,} tokens (data.max_seq_length)")],
    )  # fmt: skip
    issues = inspect(config, args.num_samples, console, args.full)
    sys.exit(1 if any("CRITICAL" in issue for issue in issues) else 0)


if __name__ == "__main__":
    main()
