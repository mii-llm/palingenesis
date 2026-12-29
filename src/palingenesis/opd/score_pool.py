"""Score an mcqa prompt pool with the teacher — one forward per row, no decoding.

Reverse-KL distillation faithfully transfers the teacher's *errors* along with
its knowledge: on a pool where the teacher is right 50% of the time, half the
supervision pulls the student toward wrong answers, and the teacher's accuracy
becomes a hard ceiling. Annotating every row with the teacher's own answer
lets the pool be filtered or reweighted *before* training (the same
score-then-select philosophy as `pgs prepare` on the SFT side).

This module only annotates — each row is written back with two extra fields:

    teacher_answer:  the option letter the teacher assigns the highest logit
    teacher_correct: teacher_answer == row["answer"]

What to do with them (drop incorrect rows, downweight them, rebalance
categories) is downstream policy, decided by the experiment or config.

Method: rows are rendered with the fast-mode template and the benchmark's
reference shots (the teacher at its best, matching the training distribution),
and the teacher's answer is read from the logits of the option-letter tokens
at the final prompt position — in fast mode the first completion token IS the
letter. One batched forward per row: no generation loop, no format parsing,
no unparseable outputs.

Usage (any --section.option override works, same as pgs distill):
    python -m palingenesis.opd.score_pool --config configs/distill_opd.yaml \
        --out data/prompts_scored.jsonl
    pgs distill-score --config configs/distill_opd.yaml --out scored.jsonl --source italic
"""

import json
import logging
import time
from collections import defaultdict

import torch
from transformers import AutoTokenizer

from palingenesis import terminal
from palingenesis._help import Parser
from palingenesis.logits import final_hidden_states, output_head
from palingenesis.opd.config import OPDConfig
from palingenesis.opd.formatting import build_messages, encode_prompt, letter_token_ids, load_reference_shots
from palingenesis.opd.pool import load_pool
from palingenesis.opd.teachers import load_causal_lm, pick_device, right_pad

logger = logging.getLogger(__name__)


@torch.no_grad()
def score_rows(
    model,
    tok,
    rows,
    shots,
    letter_ids,
    batch_size: int,
    device: str,
    system_message: str | None = None,
    template: str | None = None,
    chat_template_kwargs: dict | None = None,
    log_every: int = 50,
):
    """Yield rows annotated with teacher_answer / teacher_correct."""
    head = output_head(model)
    t0 = logged = time.time()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        prompts = [
            encode_prompt(
                tok,
                build_messages(r, few_shots=shots, fast=True, system_message=system_message, template=template),
                chat_template_kwargs,
            )
            for r in chunk
        ]
        # logits at the last prompt position = distribution over the first completion token
        ids, mask = right_pad(prompts, 0, device)
        last = torch.tensor([len(p) - 1 for p in prompts], device=device)
        hidden = final_hidden_states(model, ids, mask)[torch.arange(len(prompts), device=device), last]
        logits = head(hidden).float()
        for row, row_logits in zip(chunk, logits):
            candidates = [letter for letter, _ in row["options"] if letter in letter_ids]
            scores = {letter: row_logits[letter_ids[letter]].item() for letter in candidates}
            answer = max(scores, key=scores.get)
            yield {
                **row,
                "options": [list(o) for o in row["options"]],
                "teacher_answer": answer,
                "teacher_correct": answer == row["answer"],
            }
        now = time.time()
        if (start // batch_size) % log_every == 0 or now - logged > 30:
            logged = now
            done = start + len(chunk)
            rate = done / max(now - t0, 1e-9)
            logger.info(
                "scored %d/%d rows (%.1f rows/s, ETA %.0f min)", done, len(rows), rate, (len(rows) - done) / rate / 60
            )


def report_accuracy(console: terminal.Console, counts: dict[str, list[float]]) -> None:
    """The teacher's accuracy per category, next to what guessing gets. counts: category -> [rows, correct, the sum
    over the rows of 1 / options]."""
    rows = [(name, *_accuracy_cells(count)) for name, count in sorted(counts.items(), key=lambda c: -c[1][0])]
    total = [sum(column) for column in zip(*counts.values())]
    if len(rows) != 1:
        rows.append(("all", *_accuracy_cells(total or [0, 0, 0])))
    terminal.heading(console, "Teacher accuracy")
    terminal.table(
        console, [("category", "left"), *((h, "right") for h in ("rows", "correct", "accuracy", "chance"))], rows
    )


def _accuracy_cells(count: list[float]) -> tuple[str, str, str, str]:
    n, correct, chance = count
    return f"{n:,}", f"{correct:,}", f"{correct / max(n, 1):.1%}", f"{chance / max(n, 1):.1%}"


def main():
    from palingenesis.logging import setup_logging

    setup_logging(rank=0)
    ap = Parser(
        prog="pgs distill-score",
        description="Annotate an mcqa prompt pool with the teacher's answers",
        epilog="Any OPDConfig override is accepted too, e.g. --teachers.big.model X --sources.pool.path Y",
    )
    ap.add_argument(
        "--config", required=True, help="OPD config (the source's pool, shots and teacher are read from it)"
    )
    ap.add_argument("--out", required=True, help="Output JSONL (pool rows + teacher_answer/teacher_correct)")
    ap.add_argument("--source", default="", help="mcqa source to score (default: the first mcqa source)")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0, help="Score only the first N rows (0 = all)")
    args, override_args = ap.parse_known_args()

    config = OPDConfig.from_cli(["--config", args.config, *override_args])
    mcqa = [name for name, s in config.sources.items() if s.format == "mcqa"]
    name = args.source or (mcqa[0] if mcqa else "")
    if name not in mcqa:
        raise SystemExit(f"pgs distill-score: error: no mcqa source {name!r} in {args.config} (mcqa sources: {mcqa})")
    source, teacher = config.sources[name], config.teachers[config.teacher_of(name)]
    device = pick_device()
    console = terminal.make_console()
    terminal.title(console, "pgs distill-score", source.path)
    facts = [("Teacher", teacher.model), ("Pool", f"{source.path} (source {name})"), ("Output", args.out)]
    terminal.facts(console, [*terminal.log_facts(console), *facts])

    logger.info("Loading teacher %s (bf16) on %s", teacher.model, device)
    tok = AutoTokenizer.from_pretrained(teacher.tokenizer or teacher.model, trust_remote_code=teacher.trust_remote_code)
    model = (
        load_causal_lm(teacher.model, torch.bfloat16, trust_remote_code=teacher.trust_remote_code)
        .to(device)
        .eval()
        .requires_grad_(False)
    )

    rows = load_pool(source.path)
    if args.limit:
        rows = rows[: args.limit]
    shots = load_reference_shots(source.shots_path) if source.shots_path else []
    letter_ids = letter_token_ids(tok)
    logger.info("Scoring %d rows (%d-shot fast mode, batch %d)", len(rows), len(shots), args.batch_size)

    n_correct = 0
    counts: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0.0])
    with open(args.out, "w") as f:
        for i, scored in enumerate(
            score_rows(
                model,
                tok,
                rows,
                shots,
                letter_ids,
                args.batch_size,
                device,
                system_message=source.system_message or None,
                template=source.fast_template or None,
                chat_template_kwargs=config.model.chat_template_kwargs,
            )
        ):
            n_correct += scored["teacher_correct"]
            count = counts[str(scored.get("category") or "(none)")]
            count[0] += 1
            count[1] += scored["teacher_correct"]
            count[2] += 1 / len(scored["options"])
            f.write(json.dumps(scored, ensure_ascii=False) + "\n")
            if (i + 1) % 10000 == 0:
                f.flush()

    logger.info(
        "Done: teacher correct on %d/%d rows (%.1f%%) -> %s",
        n_correct,
        len(rows),
        100 * n_correct / max(1, len(rows)),
        args.out,
    )
    report_accuracy(console, counts)
    guessed = sum(count[2] for count in counts.values())
    above = n_correct > guessed
    share, chance = (terminal.share(n, len(rows)) for n in (n_correct, guessed))
    text = f"the teacher is right on {share} of {terminal.count(len(rows), 'row')}; guessing gets {chance}"
    terminal.result(console, [f"{'OK' if above else 'WARNING'}: {text}"])
    why = (
        "no row was removed and pgs distill does not read teacher_correct: filter or reweight the rows, then point the "
        "source at the result:"
    )
    terminal.next_steps(console, [(why, f"sources.{name}.path: <the filtered {args.out}>")])


if __name__ == "__main__":
    main()
