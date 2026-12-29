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
not only in colour, so it reads the same in a log. "x0.42" is the weight of each token's loss, "tool" is tool output
with a loss of its own (data.include_observations). Exit code 1 when nothing is trained on.
"""

import shlex
import sys
from collections import Counter
from collections.abc import Collection, Sequence
from itertools import groupby, islice

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis.agent_tooling import _args
from palingenesis.agent_tooling._pipeline import iterate, load_tokenizer, row_counts, training_dataset
from palingenesis.config import Config
from palingenesis.data import IGNORE_INDEX, OBSERVATION_FIELD

# Without --full: the first 500 tokens whole, then the first and the last segments of a sample, each cut short
WHOLE, FIRST, LAST, CHARACTERS = 500, 21, 6, 320

DROPPED = {  # the counts of _pipeline.row_counts, in words
    "dropped_no_target": "nothing to train on",
    "dropped_too_long": "no trained assistant turn fits in data.max_seq_length",
    "dropped_image_cut": "the cut to data.max_seq_length falls inside an image",
}
DROPPED_PAIRS = {
    "dropped_unusable": "not a pair, or a side has nothing to train on",
    "dropped_chosen_too_long": "the chosen side is longer than data.max_seq_length",
    "dropped_rejected_too_long": "the rejected side is longer than data.max_seq_length",
    "dropped_identical": "both sides are the same",
}


def segments(labels: list[int], states: Sequence[str] = ()) -> list[tuple[int, int, bool]]:
    """(first token, one past the last, trained) of every run of tokens with the same state (default: trained or not)."""
    out, start = [], 0
    for _, run in groupby(states or [label != IGNORE_INDEX for label in labels]):
        end = start + sum(1 for _ in run)
        out.append((start, end, labels[start] != IGNORE_INDEX))
        start = end
    return out


def loss_states(sample: dict) -> list[str]:
    """What the loss does with each token: masked, trained, trained x0.42 (its weight), tool x0.05 (tool output)."""
    labels = sample["labels"].tolist()
    weights = sample["loss_weights"].tolist() if "loss_weights" in sample else [1.0] * len(labels)
    observed = sample[OBSERVATION_FIELD].tolist() if OBSERVATION_FIELD in sample else [False] * len(labels)
    return [
        "masked"
        if label == IGNORE_INDEX
        else ("tool" if tool else "trained") + (f" x{weight:.3g}" if f"{weight:.3g}" != "1" else "")
        for label, weight, tool in zip(labels, weights, observed)
    ]


def inspect(config: Config, num_samples: int = 3, console: Console | None = None, full: bool = False) -> list[str]:
    """Print the samples and the summary; returns the issues found (empty = healthy)."""
    console = console or terminal.make_console()
    with terminal.activity(console, "", "loading the tokenizer and the data"):
        tokenizer = load_tokenizer(config)
        added = {*tokenizer.all_special_ids, *tokenizer.get_added_vocab().values()}
        dataset = training_dataset(config, tokenizer)  # exactly what the trainer consumes
    samples = islice(iterate(config, dataset), max(num_samples, 0))
    note = "packing reads rows ahead" if config.data.packing and not config.dpo.enabled else ""
    with terminal.activity(console, "", "reading the first sample", note):
        sample = next(samples, None)

    count = total = total_trained = total_tool = 0
    starts, ends, chosen, side, weighted = Counter(), Counter(), [], "", False
    while sample is not None:
        ids, labels, states = sample["input_ids"].tolist(), sample["labels"].tolist(), loss_states(sample)
        runs = segments(labels, states)
        trained = sum(label != IGNORE_INDEX for label in labels)
        tool = sum(state.startswith("tool") for state in states)
        count, total, total_trained = count + 1, total + len(ids), total_trained + trained
        total_tool, weighted = total_tool + tool, weighted or any(" x" in state for state in set(states))
        side = sample.get("side", "")
        name = f"Sample {count}" + (f" ({side}, pair {(count + 1) // 2})" if side else "")
        share = f"{trained / max(len(ids), 1):.1%}"
        terminal.heading(console, f"{name}: {len(ids):,} tokens, {trained:,} trained ({share})")

        answers = [(start, end) for start, end, on in runs if on and not states[start].startswith("tool")]
        before = Counter(_text(tokenizer, ids[max(start - 2, 0) : start], added) for start, _ in answers)
        last = Counter(_text(tokenizer, [ids[end - 1]], added) for _, end in answers)
        starts, ends = starts + before, ends + last
        facts = _edges(before, last)
        if "position_ids" in sample:  # they restart at each document
            facts.append(("Packed", _count(int((sample["position_ids"] == 0).sum()), "document")))
        if "image_grid_thw" in sample:
            facts.append(("Images", f"{len(sample['image_grid_thw']):,}"))
        if tool:
            facts.append(("Tool output", f"{tool:,} of the trained tokens"))
        if side == "rejected":
            same = next((i for i, (a, b) in enumerate(zip(chosen, ids)) if a != b), min(len(chosen), len(ids)))
            facts.append(("Same as chosen", f"the first {_count(same, 'token')}"))
        chosen = ids if side == "chosen" else []
        if facts:
            terminal.facts(console, facts)
        _print_segments(console, tokenizer, ids, runs, states, full, added)
        sample = next(samples, None)

    terminal.heading(console, "Summary")
    share = total_trained / max(total, 1)
    shown = f"{count:,}" + (f" (the data gave no more; {num_samples:,} asked for)" if count < num_samples else "")
    if side == "chosen":
        shown += " (the last pair without its rejected side: an even --num_samples shows whole pairs)"
    rows = [
        ("Samples", shown),
        *_rows_read(row_counts(dataset), config),
        ("Trained tokens", f"{total_trained:,} of {total:,} ({share:.1%})"),
        ("Masked tokens", f"{total - total_trained:,} of {total:,} ({1 - share if total else 0:.1%})"),
    ]
    if total_tool:
        rows.append(("Tool output", f"{total_tool:,} of the trained tokens"))
    if weighted:
        rows.append(("Loss weights", "x0.5 in the loss column: the loss of each of these tokens counts half"))
    rows.append(("Length", f"{total / max(count, 1):,.0f} tokens on average"))
    terminal.facts(console, rows + (_edges(starts, ends) if count > 1 else []))

    issues = []
    if num_samples < 1:
        issues.append(f"CRITICAL: No samples were asked for (--num_samples {num_samples}).")
    elif not count:
        issues.append("CRITICAL: The dataset gave no samples.")
    if total_trained == 0:
        issues.append("CRITICAL: No tokens are being trained on! Check chat template masking.")
    elif total_trained == total:
        issues.append("WARNING: ALL tokens are trained on — assistant masking may not be working.")
    if share < 0.05:
        issues.append(f"WARNING: Only {share:.1%} of tokens trained — very low ratio.")
    healthy = f"OK: Masking looks healthy in these samples ({share:.1%} of the tokens trained, the others masked)."
    terminal.result(console, issues or [healthy])
    return issues


def _edges(starts: Counter, ends: Counter) -> list[tuple[str, str]]:
    """Where the loss starts and stops, over all runs of trained tokens: shows whether the end-of-turn token is in."""
    if not ends:
        return []

    def listed(texts: Counter) -> str:
        top = texts.most_common(4)
        others = texts.total() - sum(n for _, n in top)
        return ", ".join(
            [f"{text or '(start of the sample)'} ({n:,})" for text, n in top] + [f"others ({others:,})"] * (others > 0)
        )

    return [("Trained runs", f"{ends.total():,}"), ("Start after", listed(starts)), ("End with", listed(ends))]


def _rows_read(counts: Counter, config: Config) -> list[tuple[str, str]]:
    """What became of the rows read for these samples; nothing for data that is not counted (raw text)."""
    pairs = config.dpo.enabled
    reasons = DROPPED_PAIRS if pairs else DROPPED
    if not pairs:  # ChatDataset counts a row cut inside an image under both
        counts = counts - Counter(dropped_no_target=counts["dropped_image_cut"])
    kept, cut = (counts["pairs"], counts["rejected_truncated"]) if pairs else (counts["kept"], counts["truncated"])
    read = kept + sum(counts[key] for key in reasons)
    if not read:
        return []
    parts = [f"{kept:,} kept" + (f" ({cut:,} cut to fit data.max_seq_length)" if cut else "")]
    parts += [f"{counts[key]:,} dropped ({reason})" for key, reason in reasons.items() if counts[key]]
    return [("Pairs read" if pairs else "Chat rows read", f"{read:,}: {', '.join(parts)}")]


def _count(n: int, what: str) -> str:
    return f"{n:,} {what}{'' if n == 1 else 's'}"


def _print_segments(
    console: Console,
    tokenizer,
    ids: list[int],
    runs: list[tuple[int, int, bool]],
    states: list[str],
    full: bool,
    added: Collection[int],
):
    width = max(len(f"{len(ids):,}") * 2 + 1, len("tokens"))
    loss = max(map(len, {*states, "trained"}))
    rows = terminal.Rows(console, [("tokens", width, "right"), ("loss", loss, "left"), ("text", None, "left")])
    rows.header()
    first = max(FIRST, sum(start < WHOLE for start, _, _ in runs))
    hidden = [] if full else runs[first : len(runs) - LAST]
    for i, (start, end, trained) in enumerate(runs):
        if hidden and first <= i < first + len(hidden):
            if i == first:
                tokens = sum(e - s for s, e, _ in hidden)
                on = sum(e - s for s, e, trained in hidden if trained)
                more = f"{_count(len(hidden), 'more segment')}: {_count(tokens, 'token')}, {on:,} trained"
                terminal.paragraph(console, f"... {more} (--full shows all)", style=terminal.QUIET)
            continue
        text = _text(tokenizer, ids[start:end], added)
        if not full and end > WHOLE:
            whole = max(start, WHOLE)
            rest = _text(tokenizer, ids[whole:end], added)
            if len(rest) > CHARACTERS:
                text = _text(tokenizer, ids[start:whole], added) + _cut(rest)
        style = terminal.GOOD if trained else terminal.QUIET
        rows.row(Text(f"{start:,}-{end - 1:,}", terminal.QUIET), Text(states[start], style), Text(text, style))


def _cut(text: str) -> str:
    half = CHARACTERS // 2
    return f"{text[:half]} ... [{len(text) - 2 * half:,} characters cut] ... {text[-half:]}"


def _text(tokenizer, ids: list[int], added: Collection[int]) -> str:
    """The text of the tokens on one line. A special token repeated in a row (the placeholders of an image) is written
    once, with its count."""
    parts, plain = [], []
    for token, run in groupby(ids):
        n = sum(1 for _ in run)
        if n > 3 and token in added:
            parts += [tokenizer.decode(plain, skip_special_tokens=False)] if plain else []
            parts.append(f"{tokenizer.decode([token], skip_special_tokens=False)} x{n:,} ")
            plain = []
        else:
            plain += [token] * n
    return terminal.visible("".join(parts) + tokenizer.decode(plain, skip_special_tokens=False))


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
    console.print()
    issues = inspect(config, args.num_samples, console, args.full)
    if args.num_samples > 0:
        why = "the same check on more samples, with what was dropped and why:"
        terminal.next_steps(console, [(why, shlex.join(["pgs", "validate", args.config]))])
    sys.exit(1 if any("CRITICAL" in issue for issue in issues) else 0)


if __name__ == "__main__":
    main()
