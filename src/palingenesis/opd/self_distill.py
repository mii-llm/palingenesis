"""Verified self-distillation pool builder (Think -> Plain & Best-of-K -> Pass@1 via OPSD).

Turns verified passing rollouts or evaluation samples from a model (e.g. its Think-mode or Best-of-K
solutions) into an OPSD-ready JSONL (`messages`, `privileged`, `answer`) for `pgs distill` with
`teachers.self: {model: self}` — zero external teacher model required.

    pgs distill-self runs/eval/think_items.jsonl -o self_kd.jsonl --mode think_to_plain --json
    pgs distill-self runs/rl/rollouts -o self_kd.jsonl --mode compress_think --max-reasoning-chars 2000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from palingenesis import terminal
from palingenesis._help import Parser
from palingenesis.pairs import _expand_jsonl_inputs, _load, text_of

MODES = ("think_to_plain", "compress_think", "best_of_k")


def _split_think(text: str) -> tuple[str, str]:
    if "</think>" in text:
        a, b = text.rsplit("</think>", 1)
        a = a.split("<think>", 1)[-1] if "<think>" in a else a
        return a.strip(), b.strip()
    return "", text.strip()


def _extract_prompt_and_response(row: dict[str, Any]) -> tuple[list[dict[str, Any]], str, str]:
    """Return (prompt_messages, reasoning, visible_answer) from any rollout/eval row."""
    if isinstance(row.get("messages"), list) and row["messages"]:
        msgs = row["messages"]
        # Cut at the LAST assistant turn so multi-turn chats keep the full prior conversation as the prompt
        # instead of pairing the first user turn with the final assistant turn.
        last_asst = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "assistant"), None)
        if last_asst is not None:
            prompt = [dict(m) for m in msgs[:last_asst]]
            asst = msgs[last_asst]
            reasoning = str(asst.get("reasoning_content") or asst.get("reasoning") or "").strip()
            content = str(asst.get("content") or "")
            if not reasoning and "</think>" in content:
                reasoning, content = _split_think(content)
            return prompt, reasoning, content.strip()
        # Prompt-only `messages` paired with a separate `response` / `completion` / `output` / `content` field
        prompt = [dict(m) for m in msgs]
        reasoning = str(row.get("reasoning") or row.get("reasoning_content") or "").strip()
        raw_resp = row.get("response") or row.get("completion") or row.get("output") or row.get("content") or ""
        content = str(raw_resp)
        if not reasoning and "</think>" in content:
            reasoning, content = _split_think(content)
        return prompt, reasoning, content.strip()

    raw_p = row.get("prompt") or row.get("question") or row.get("problem")
    if isinstance(raw_p, list):
        prompt = [dict(m) for m in raw_p]
    elif raw_p is not None:
        prompt = [{"role": "user", "content": str(raw_p)}]
    else:
        prompt = []

    reasoning = str(row.get("reasoning") or row.get("reasoning_content") or "").strip()
    raw_resp = (
        row.get("response") or row.get("completion") or row.get("output") or row.get("content") or row.get("turns") or ""
    )
    if isinstance(raw_resp, list) and raw_resp:
        asst = next(
            (m for m in reversed(raw_resp) if isinstance(m, dict) and m.get("role") == "assistant"), raw_resp[-1]
        )
        if isinstance(asst, dict):
            reasoning = reasoning or str(asst.get("reasoning_content") or asst.get("reasoning") or "").strip()
            raw_resp = str(asst.get("content") or "")
    content = str(raw_resp)
    if not reasoning and "</think>" in content:
        reasoning, content = _split_think(content)
    return prompt, reasoning, content.strip()


def _row_score(row: dict[str, Any], reward_field: str) -> float | None:
    val = row.get(reward_field)
    if val is None:
        for alt in ("reward", "score", "correct_bool", "strict", "correct", "passed", "pass"):
            if row.get(alt) is not None:
                val = row[alt]
                break
    if val is None:
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def build_self_distill_rows(
    rows: list[dict[str, Any]],
    *,
    mode: str = "think_to_plain",
    reward_field: str = "reward",
    min_reward: float = 0.5,
    max_reasoning_chars: int = 0,
    prefer_shortest: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter verified passing traces and format OPSD privileged self-distillation rows.

    When multiple passing traces exist for the same prompt (Best-of-K), selects the highest-reward
    (breaking ties by shortest reasoning/answer when `prefer_shortest=True`) so the self-teacher
    conditions on the cleanest verified derivation.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped_unscored = 0
    skipped_failed = 0
    skipped_no_reasoning = 0
    skipped_too_long = 0

    # pgs eval sample files omit `prompt` on samples 1..k-1 for the same `id`; carry it forward by `id`.
    prompt_by_id: dict[Any, Any] = {}
    for row in rows:
        rid = row.get("id")
        if rid is not None and row.get("prompt") is not None and rid not in prompt_by_id:
            prompt_by_id[rid] = row["prompt"]

    for row in rows:
        if row.get("prompt") is None and row.get("messages") is None and row.get("id") in prompt_by_id:
            row = {**row, "prompt": prompt_by_id[row["id"]]}
        score = _row_score(row, reward_field)
        if score is None:
            skipped_unscored += 1
            continue
        if score < min_reward:
            skipped_failed += 1
            continue
        prompt, reasoning, answer = _extract_prompt_and_response(row)
        if not prompt or not answer:
            skipped_unscored += 1
            continue
        if mode in ("think_to_plain", "compress_think") and not reasoning:
            skipped_no_reasoning += 1
            continue
        if max_reasoning_chars > 0 and len(reasoning) > max_reasoning_chars:
            skipped_too_long += 1
            continue
        key = text_of(prompt)
        by_prompt[key].append(
            {
                "prompt": prompt,
                "reasoning": reasoning,
                "answer": answer,
                "score": score,
                "row": row,
            }
        )

    out: list[dict[str, Any]] = []
    reasoning_lens: list[int] = []
    answer_lens: list[int] = []
    for _key, cands in by_prompt.items():
        cands.sort(key=lambda c: (-c["score"], len(c["reasoning"]) + len(c["answer"]) if prefer_shortest else 0))
        best = cands[0]
        if best["reasoning"]:
            priv = f"Verified reasoning:\n{best['reasoning']}\n\nVerified final answer:\n{best['answer']}"
        else:
            priv = f"Verified final answer:\n{best['answer']}"
        rec: dict[str, Any] = {
            "messages": best["prompt"],
            "privileged": priv,
            "verified_reasoning": best["reasoning"],
            "answer": best["answer"],
            "score": best["score"],
            "self_distill_mode": mode,
            "chat_template_kwargs": {"enable_thinking": mode != "think_to_plain"},
        }
        for carry in ("tools", "task", "family", "source"):
            if best["row"].get(carry) is not None:
                rec[carry] = best["row"][carry]
        out.append(rec)
        reasoning_lens.append(len(best["reasoning"]))
        answer_lens.append(len(best["answer"]))

    report = {
        "rows_in": len(rows),
        "prompts_kept": len(out),
        "mode": mode,
        "skipped_unscored": skipped_unscored,
        "skipped_failed": skipped_failed,
        "skipped_no_reasoning": skipped_no_reasoning,
        "skipped_too_long": skipped_too_long,
        "mean_reasoning_chars": round(sum(reasoning_lens) / len(reasoning_lens), 1) if reasoning_lens else 0.0,
        "mean_answer_chars": round(sum(answer_lens) / len(answer_lens), 1) if answer_lens else 0.0,
    }
    return out, report


def _print_report(console: terminal.Console, report: dict[str, Any], args: argparse.Namespace) -> None:
    read, kept = report["rows_in"], report["prompts_kept"]
    limit = args.max_reasoning_chars
    drops = [  # the key of the report, in words, the option that changes it
        ("skipped_unscored", "no score, prompt or answer", "--reward-field"),
        ("skipped_failed", f"score below {args.min_reward:g}", "--min-reward"),
        ("skipped_no_reasoning", "no reasoning", "--mode best_of_k, which does not need it"),
        ("skipped_too_long", f"reasoning over {limit:,} characters" if limit else "reasoning over the limit (none is set)", "--max-reasoning-chars"),
    ]
    passed = read - sum(report[key] for key, _, _ in drops)
    counts = [(why, report[key]) for key, why, _ in drops]
    counts.append(("another row of the prompt is better", passed - kept))
    terminal.title(console, "pgs distill-self", " ".join(args.inputs))
    if facts := terminal.log_facts(console):
        terminal.facts(console, facts)
    lengths = f"reasoning {report['mean_reasoning_chars']:,.0f}, answer {report['mean_answer_chars']:,.0f} characters"
    terminal.facts(console, [("Mode", report["mode"]), ("Output", report["output"])])
    terminal.heading(console, "Rows")
    terminal.accounting(console, "rows", read, counts, kept, "written, one per prompt")
    if kept:
        console.print()
        terminal.facts(console, [("Mean length", lengths)])
        terminal.result(console, [f"OK: {terminal.count(kept, 'row')} written, one per prompt"])
        lines = [
            "teachers.self.model: self",
            f"sources.<name>: {{format: messages, path: {report['output']}, privileged_field: privileged}}",
        ]
        terminal.next_steps(console, [("pgs distill --config <distill.yaml> with:", lines)])
        return
    if not read:
        terminal.result(console, ["CRITICAL: No row kept, the output file is empty: the input has no rows."])
        return
    key, reason, option = max(drops, key=lambda drop: report[drop[0]])
    why = f"the most common reason is {reason} ({report[key]:,} of {read:,} rows)"
    terminal.result(console, [f"CRITICAL: No row kept, the output file is empty: {why}. See {option}."])


def main(argv: list[str] | None = None) -> int:
    parser = Parser(
        prog="pgs distill-self",
        description="Build a verified self-distillation (OPSD) JSONL from Think or Best-of-K rollouts/evals.",
    )
    parser.add_argument("inputs", nargs="+", help="one or more rollout / eval JSONL files or directories")
    parser.add_argument("-o", "--output", required=True, help="output OPSD JSONL path")
    parser.add_argument("--mode", choices=MODES, default="think_to_plain", help="teach plain answers from thinking ones, shorter thinking, or the best of k answers")
    parser.add_argument("--reward-field", default="reward", help="the field of the reward")
    parser.add_argument("--min-reward", type=float, default=0.5, help="rows below it are left out")
    parser.add_argument("--max-reasoning-chars", type=int, default=0, help="longer reasoning is left out (0 = no limit)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        rows = [r for path in _expand_jsonl_inputs(args.inputs) for r in _load(path)]
        out, report = build_self_distill_rows(
            rows,
            mode=args.mode,
            reward_field=args.reward_field,
            min_reward=args.min_reward,
            max_reasoning_chars=args.max_reasoning_chars,
        )
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            for rec in out:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        report["output"] = str(out_path)
    except (OSError, ValueError) as e:
        print(f"pgs distill-self: error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_report(terminal.make_console(), report, args)
    return 0 if out else 1


if __name__ == "__main__":
    raise SystemExit(main())
