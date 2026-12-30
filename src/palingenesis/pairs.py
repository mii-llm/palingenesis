"""Contrastive twin pairs for preference training: build them, and check a pair file for them.

Twins are prompts that differ by a small edit and need different answers: "the store closes at 18:00" / "the store
closes at 17:00", a negated condition, a swapped unit, a constraint added. A model that misreads one twin as the other
gives the sibling's answer, so the most informative rejected answer for a prompt is its twin's correct answer: the pair
then differs in the answer exactly where the prompt differs, and nothing else separates chosen from rejected (no
length, style or fluency cue to learn instead). Every twin pair is written in both directions (P: A over A', and
P': A' over A), so the preference is about reading the prompt, not about preferring one answer.

    pgs pairs build twins.jsonl -o pairs.jsonl          # rows {twin, prompt, answer}: rows sharing `twin` are siblings
    pgs pairs check pairs.jsonl                         # any DPO file: twins, direction balance, contradictions

build: input rows carry a group id (--twin_field, default "twin"), a prompt (string or chat messages) and the correct
answer (string, assistant message or list of messages). Every ordered pair of siblings becomes one DPO row
{prompt, chosen: own answer, rejected: sibling's answer, twin, direction}, plus tools / chat_template_kwargs when the
row has them. A pair is dropped (and counted) when the answers are the same after normalisation (no preference), when
the prompts are identical, or when the prompts differ by more than --max_edit (the share of changed words, 0.5) or
--max_edit_words. With --prediction_field (the model's own answer to the prompt), each pair records misread: true when
the model's answer to this prompt is the sibling's answer, and --only_misread keeps those pairs only: the on-policy
twin pairs, where the model's own error is the rejected side.

check: reads a DPO file (prompt / chosen / rejected, implicit prompts included), and reports
    identical      rows whose chosen and rejected are the same text (no preference; an error)
    contradictions a (prompt, chosen, rejected) whose reverse (prompt, rejected, chosen) is also in the file (an error)
    duplicates     identical rows
    twin pairs     rows whose rejected answer is the chosen answer of another row with a near-identical prompt (the
                   misread signature), with the edit size of the prompts. A twin is seen only when its sibling's
                   answer is the chosen side of some row of the file
    unbalanced     twin pairs without their reverse direction (P': A' over A); --require_balanced makes it an error
Exit code 1 on errors.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import random
import re
import shlex
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from itertools import permutations
from pathlib import Path
from typing import Any

from palingenesis import terminal
from palingenesis._entry import describe
from palingenesis._help import Parser

_WORD = re.compile(r"\w+|[^\w\s]")
# check: rows whose chosen answer equals a row's rejected one, compared with it for a near-identical prompt (a common
# short answer, "Yes" or "4", can be the chosen side of thousands of rows: the scan stops after these many)
MAX_CANDIDATES = 1000


def text_of(value: Any, reasoning: bool = False) -> str:
    """The text of an answer or a prompt: a string, a message, or a list of messages (role-tagged when there are
    several roles). `reasoning`: include an assistant turn's reasoning (reasoning / reasoning_content)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        text = "" if content is None else str(content)
        calls = value.get("tool_calls")
        if calls:
            text += "\n" + json.dumps(calls, sort_keys=True, ensure_ascii=False)
        if reasoning:
            trace = value.get("reasoning") or value.get("reasoning_content") or ""
            text = f"{trace}\n{text}" if trace else text
        return text
    if isinstance(value, list):
        roles = {m.get("role") for m in value if isinstance(m, dict)}
        parts = [text_of(m, reasoning) for m in value]
        if len(roles) > 1:
            parts = [f"{m.get('role', '?')}: {p}" for m, p in zip(value, parts)]
        return "\n".join(parts)
    return str(value)


def normalize(text: str) -> str:
    """Whitespace collapsed, case folded: what two answers must differ by to be a preference."""
    return " ".join(text.split()).casefold()


def edit_stats(a: str, b: str) -> dict[str, float]:
    """How far apart two prompts are, on words and punctuation marks: the changed tokens (inserted, deleted or
    replaced, counted on the longer side of each change) and their share of the longer prompt."""
    x, y = _WORD.findall(a), _WORD.findall(b)

    def changed(u, v) -> int:
        ops = difflib.SequenceMatcher(a=u, b=v, autojunk=False).get_opcodes()
        return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in ops if tag != "equal")

    n = min(changed(x, y), changed(y, x))  # the matcher's alignment is greedy, not symmetric
    return {"changed_words": float(n), "edit": n / max(1, len(x), len(y))}


def _dump_dir(path: Path) -> Path | None:
    from palingenesis.rollouts import dump_files

    for candidate in (path / "rollouts", path):
        if candidate.is_dir() and dump_files(candidate):
            return candidate
    return None


def _expand_jsonl_inputs(paths: list[str]) -> list[str]:
    files: list[str] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            dump = _dump_dir(p)
            if dump is not None:
                from palingenesis.rollouts import dump_files

                files.extend(str(f) for _, _, f in dump_files(dump))
                continue
            found = sorted(
                str(f)
                for f in p.iterdir()
                if f.is_file() and (f.name.endswith(".jsonl") or f.name.endswith(".jsonl.gz"))
            )
            if not found:
                raise ValueError(f"{raw}: no *.jsonl or *.jsonl.gz files in directory")
            files.extend(found)
        else:
            files.append(raw)
    return files


def _load_mine_inputs(inputs: list[str]) -> tuple[list[dict], int]:
    """Read rows for `pgs pairs mine` / `pgs dpo mine`: rollout dump directories via `read_records`
    (deduplicating redone steps and keeping trajectory records), other files and directories via `_load`."""
    from palingenesis.rollouts import dump_files, read_records

    rows: list[dict] = []
    file_count = 0
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            dump = _dump_dir(p)
            if dump is not None:
                file_count += len(dump_files(dump))
                rows.extend(read_records(dump, kind="trajectory"))
                continue
            found = sorted(
                str(f)
                for f in p.iterdir()
                if f.is_file() and (f.name.endswith(".jsonl") or f.name.endswith(".jsonl.gz"))
            )
            if not found:
                raise ValueError(f"{raw}: no *.jsonl or *.jsonl.gz files in directory")
            file_count += len(found)
            for f in found:
                rows.extend(_load(f))
        else:
            file_count += 1
            rows.extend(_load(raw))
    return rows, file_count


def _load(path: str) -> list[dict]:
    import gzip

    rows = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{n}: not JSON ({e})") from None
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{n}: a row must be a JSON object")
                rows.append(row)
    return rows


def build_twin_pairs(
    rows: list[dict],
    twin_field: str = "twin",
    prompt_field: str = "prompt",
    answer_field: str = "answer",
    prediction_field: str = "",
    max_edit: float = 0.5,
    max_edit_words: int = 0,
    only_misread: bool = False,
) -> tuple[list[dict], dict[str, Any]]:
    """(DPO rows, report) from twin rows: every ordered pair of siblings (same twin_field) is a pair whose chosen side
    is the row's own answer and whose rejected side is the sibling's. See the module docstring for the drops."""
    groups: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for i, row in enumerate(rows):
        for key in (twin_field, prompt_field, answer_field):
            if row.get(key) is None:
                raise ValueError(f"row {i}: no {key!r} (twin rows need {twin_field}, {prompt_field}, {answer_field})")
        groups[json.dumps(row[twin_field], sort_keys=True)].append((i, row))
    dropped: Counter = Counter()
    pairs: list[dict] = []
    misread = 0
    edits: list[float] = []
    for twin, members in groups.items():
        if len(members) < 2:
            dropped["no_sibling"] += 1
            continue
        for (i, a), (j, b) in permutations(members, 2):
            prompt_a, prompt_b = text_of(a[prompt_field]), text_of(b[prompt_field])
            if normalize(prompt_a) == normalize(prompt_b):
                dropped["same_prompt"] += 1
                continue
            if normalize(text_of(a[answer_field])) == normalize(text_of(b[answer_field])):
                dropped["same_answer"] += 1
                continue
            stats = edit_stats(prompt_a, prompt_b)
            if stats["edit"] > max_edit or (max_edit_words and stats["changed_words"] > max_edit_words):
                dropped["prompts_too_different"] += 1
                continue
            pair: dict[str, Any] = {
                "prompt": a[prompt_field],
                "chosen": a[answer_field],
                "rejected": b[answer_field],
                "twin": a[twin_field],
                "direction": f"{i}>{j}",
                "prompt_edit_words": int(stats["changed_words"]),
            }
            for key in ("tools", "chat_template_kwargs", "sft_weight"):
                if key in a:
                    pair[key] = a[key]
            if prediction_field:
                prediction = a.get(prediction_field)
                hit = prediction is not None and normalize(text_of(prediction)) == normalize(text_of(b[answer_field]))
                pair["misread"] = hit
                misread += hit
                if only_misread and not hit:
                    dropped["not_misread"] += 1
                    continue
            edits.append(stats["changed_words"])
            pairs.append(pair)
    report: dict[str, Any] = {
        "rows": len(rows),
        "twin_groups": len(groups),
        "pairs": len(pairs),
        "dropped": dict(dropped),
        "prompt_edit_words_mean": sum(edits) / len(edits) if edits else None,
    }
    if prediction_field:
        report["misread_pairs"] = misread
    return pairs, report


def _dpo_sides(row: dict, prompt_field: str, chosen_field: str, rejected_field: str) -> tuple[str, str, str]:
    """(prompt, chosen, rejected) texts of a DPO row; an implicit prompt is the conversation before the last
    assistant turn the two sides share."""
    chosen, rejected = row.get(chosen_field), row.get(rejected_field)
    if chosen is None or rejected is None:
        raise ValueError(f"no {chosen_field!r} / {rejected_field!r}")
    prompt = row.get(prompt_field)
    if prompt is None and isinstance(chosen, list) and isinstance(rejected, list):
        shared = 0
        while shared < min(len(chosen), len(rejected)) and chosen[shared] == rejected[shared]:
            shared += 1
        while shared and isinstance(chosen[shared - 1], dict) and chosen[shared - 1].get("role") == "assistant":
            shared -= 1
        prompt, chosen, rejected = chosen[:shared], chosen[shared:], rejected[shared:]
    return text_of(prompt), text_of(chosen), text_of(rejected)


def check_pairs(
    rows: list[dict],
    prompt_field: str = "prompt",
    chosen_field: str = "chosen",
    rejected_field: str = "rejected",
    max_edit: float = 0.5,
    on_row: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Report on a DPO file (see the module docstring). Each list holds at most 20 example row indices. `on_row`:
    called with the number of rows whose twin search is done."""
    sides = []
    for i, row in enumerate(rows):
        try:
            p, c, r = _dpo_sides(row, prompt_field, chosen_field, rejected_field)
        except ValueError as e:
            raise ValueError(f"row {i}: {e}") from None
        sides.append((normalize(p), normalize(c), normalize(r)))
    identical = [i for i, (_, c, r) in enumerate(sides) if c == r]
    seen: dict[tuple, int] = {}
    duplicates = []
    for i, key in enumerate(sides):
        if key in seen:
            duplicates.append(i)
        else:
            seen[key] = i
    contradictions = [i for i, (p, c, r) in enumerate(sides) if c != r and (p, r, c) in seen]
    by_chosen: dict[str, list[int]] = defaultdict(list)
    for i, (_, c, _) in enumerate(sides):
        by_chosen[c].append(i)
    twins, unbalanced, edits = [], [], []
    for i, (p, c, r) in enumerate(sides):
        if on_row:
            on_row(i)
        if c == r:
            continue
        partner = None
        for j in by_chosen.get(r, ())[:MAX_CANDIDATES]:
            if j != i and sides[j][0] != p:
                stats = edit_stats(p, sides[j][0])
                if stats["edit"] <= max_edit:
                    partner = (j, stats)
                    break
        if partner is None:
            continue
        j, stats = partner
        twins.append(i)
        edits.append(stats["changed_words"])
        if (sides[j][0], r, c) not in seen:  # the sibling's prompt with the reverse preference
            unbalanced.append(i)
    return {
        "rows": len(rows),
        "identical": len(identical),
        "contradictions": len(contradictions),
        "duplicates": len(duplicates),
        "twin_pairs": len(twins),
        "twin_share": len(twins) / len(rows) if rows else 0.0,
        "unbalanced_twin_pairs": len(unbalanced),
        "prompt_edit_words_mean": sum(edits) / len(edits) if edits else None,
        "examples": {
            "identical": identical[:20],
            "contradictions": contradictions[:20],
            "duplicates": duplicates[:20],
            "twin_pairs": twins[:20],
            "unbalanced_twin_pairs": unbalanced[:20],
        },
    }


MINE_STRATEGIES = ("length_matched", "max_margin", "shortest_chosen")


def _extract_prompt_and_response(
    row: dict[str, Any],
    prompt_field: str = "prompt",
    response_field: str = "",
) -> tuple[Any, Any] | None:
    """Extract (prompt, response) from a rollout dump row, eval sample row, or generic scored row."""
    if response_field and response_field in row:
        prompt = row.get(prompt_field)
        if prompt is None and isinstance(row.get("row"), dict):
            prompt = row["row"].get("messages") or row["row"].get("prompt")
        return (prompt, row[response_field]) if prompt is not None else None

    # Format 1: explicit prompt + completion / response / assistant_messages
    for rkey in ("response", "completion", "output", "chosen"):
        if rkey in row and row[rkey] is not None:
            prompt = row.get(prompt_field)
            if prompt is None and isinstance(row.get("row"), dict):
                prompt = row["row"].get("messages") or row["row"].get("prompt")
            if prompt is not None:
                resp = row[rkey]
                if isinstance(resp, str):
                    msg: dict[str, Any] = {"role": "assistant", "content": resp}
                    rc = row.get("reasoning") or row.get("reasoning_content")
                    if rc:
                        msg["reasoning"] = rc
                    resp = [msg]
                return prompt, resp

    # Format 2: full conversation in `messages` (legacy RL dumps & `pgs eval --samples`)
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        # Find where generated continuation starts (explicit prompt length, or first assistant message)
        prompt = row.get(prompt_field)
        if isinstance(prompt, list) and len(prompt) < len(msgs):
            return prompt, msgs[len(prompt) :]
        for idx, m in enumerate(msgs):
            if isinstance(m, dict) and m.get("role") == "assistant":
                if idx > 0:
                    return msgs[:idx], msgs[idx:]
                return None

    # Format 3: current RL / OPD rollout dumps (schema_version 1: `prompt` + `turns` list)
    turns = row.get("turns")
    if isinstance(turns, list) and turns:
        prompt = row.get(prompt_field)
        if prompt is not None:
            from palingenesis.rollouts import turn_messages

            info = row.get("info") if isinstance(row.get("info"), dict) else {}
            tools = info.get("tools") if isinstance(info.get("tools"), list) else row.get("tools")
            resp = [m for turn in turns if isinstance(turn, dict) for m in turn_messages(turn, tools=tools)]
            if resp:
                return prompt, resp
    return None


def _response_length(resp: Any) -> int:
    """Character length (including reasoning & tool calls) used for length-matched pair selection."""
    return len(text_of(resp, reasoning=True))


def _row_reward(row: dict[str, Any], reward_field: str) -> float | None:
    val = row.get(reward_field)
    if val is None and reward_field == "reward":
        val = row.get("score")
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def mine_preference_pairs(
    rows: list[dict[str, Any]],
    *,
    strategy: str = "length_matched",
    reward_field: str = "reward",
    prompt_field: str = "prompt",
    response_field: str = "",
    group_field: str = "",
    min_margin: float = 0.5,
    min_chosen_reward: float | None = None,
    max_rejected_reward: float | None = None,
    max_len_ratio: float = 0.0,
    max_per_prompt: int = 1,
    balance_by: str = "",
    drop_truncated: bool = True,
    seed: int = 0,
    on_buckets: Callable[[dict[str, int]], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mine verified on-policy DPO preference pairs from scored rollout / eval sample rows.

    Groups candidates by prompt (`group_field`, else normalized prompt text), filters out errored /
    truncated rows, and selects (chosen, rejected) pairs with reward gap >= `min_margin`.
    `strategy`:
      - "length_matched" (default): pairs each prompt's best candidate with the passing/failing partner
        minimizing |len(chosen) - len(rejected)|, avoiding brevity/verbosity bias in DPO.
      - "max_margin": maximizes reward_chosen - reward_rejected (breaking ties by closest length).
      - "shortest_chosen": picks the shortest passing winner against a failing loser.
    `on_buckets`: called with the pairs per `balance_by` value before they are downsampled to equal counts.
    """
    if strategy not in MINE_STRATEGIES:
        raise ValueError(f"strategy must be one of {MINE_STRATEGIES}, got {strategy!r}")
    if max_per_prompt < 1:
        raise ValueError(f"max_per_prompt must be >= 1, got {max_per_prompt}")

    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped_unusable = 0
    skipped_finish = 0
    for row in rows:
        if row.get("kind") not in (None, "trajectory"):
            continue
        finish = row.get("finish") or row.get("finish_reason") or ""
        if finish == "error" or (drop_truncated and finish in ("length", "turns")):
            skipped_finish += 1
            continue
        rew = _row_reward(row, reward_field)
        extracted = _extract_prompt_and_response(row, prompt_field=prompt_field, response_field=response_field)
        if rew is None or extracted is None:
            skipped_unusable += 1
            continue
        prompt, resp = extracted
        rlen = _response_length(resp)
        if rlen == 0:
            skipped_unusable += 1
            continue
        gkey = (
            str(row[group_field]) if (group_field and row.get(group_field) is not None) else normalize(text_of(prompt))
        )
        by_prompt[gkey].append(
            {
                "prompt": prompt,
                "response": resp,
                "reward": rew,
                "length": rlen,
                "norm": normalize(text_of(resp, reasoning=True)),
                "row": row,
            }
        )

    pairs: list[dict[str, Any]] = []
    skipped_no_gap = 0
    skipped_len_ratio = 0
    for gkey, cands in by_prompt.items():
        if len(cands) < 2:
            skipped_no_gap += 1
            continue
        valid_pairs: list[tuple[tuple, dict, dict]] = []
        for w in cands:
            if min_chosen_reward is not None and w["reward"] < min_chosen_reward:
                continue
            for lo in cands:
                if max_rejected_reward is not None and lo["reward"] > max_rejected_reward:
                    continue
                gap = w["reward"] - lo["reward"]
                if gap < min_margin or w["norm"] == lo["norm"]:
                    continue
                ratio = max(w["length"], lo["length"]) / max(1, min(w["length"], lo["length"]))
                if max_len_ratio > 0 and ratio > max_len_ratio:
                    skipped_len_ratio += 1
                    continue
                ldiff = abs(w["length"] - lo["length"])
                if strategy == "length_matched":
                    key = (ldiff, -gap, w["length"])
                elif strategy == "max_margin":
                    key = (-gap, ldiff, w["length"])
                else:  # shortest_chosen
                    key = (w["length"], -gap, ldiff)
                valid_pairs.append((key, w, lo))
        if not valid_pairs:
            skipped_no_gap += 1
            continue
        valid_pairs.sort(key=lambda item: item[0])
        used_w: set[str] = set()
        used_l: set[str] = set()
        emitted = 0
        for _, w, lo in valid_pairs:
            if emitted >= max_per_prompt:
                break
            if w["norm"] in used_w or lo["norm"] in used_l:
                continue
            used_w.add(w["norm"])
            used_l.add(lo["norm"])
            meta_row = w["row"]
            out_row: dict[str, Any] = {
                "prompt": w["prompt"],
                "chosen": w["response"],
                "rejected": lo["response"],
                "chosen_reward": w["reward"],
                "rejected_reward": lo["reward"],
                "reward_margin": round(w["reward"] - lo["reward"], 6),
                "chosen_len": w["length"],
                "rejected_len": lo["length"],
                "prompt_key": hashlib.sha1(gkey.encode("utf-8")).hexdigest()[:12],
            }
            info = meta_row.get("info") if isinstance(meta_row.get("info"), dict) else {}
            for carry in ("tools", "chat_template_kwargs", "task", "category", "family"):
                if carry in meta_row and meta_row[carry] is not None:
                    out_row[carry] = meta_row[carry]
                elif isinstance(meta_row.get("row"), dict) and meta_row["row"].get(carry) is not None:
                    out_row[carry] = meta_row["row"][carry]
                elif info.get(carry) is not None:
                    out_row[carry] = info[carry]
            if balance_by and balance_by not in out_row:
                val = meta_row.get(balance_by)
                if val is None and isinstance(meta_row.get("row"), dict):
                    val = meta_row["row"].get(balance_by)
                if val is None:
                    val = info.get(balance_by)
                if val is not None:
                    out_row[balance_by] = val
            pairs.append(out_row)
            emitted += 1

    if balance_by and pairs:
        rng = random.Random(seed)
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in pairs:
            buckets[str(p.get(balance_by, "other"))].append(p)
        if on_buckets:
            on_buckets({k: len(v) for k, v in buckets.items()})
        cap = min(len(v) for v in buckets.values())
        balanced: list[dict[str, Any]] = []
        for k in sorted(buckets):
            items = list(buckets[k])
            rng.shuffle(items)
            balanced.extend(items[:cap])
        rng.shuffle(balanced)
        pairs = balanced

    mean_c = sum(p["chosen_len"] for p in pairs) / len(pairs) if pairs else 0.0
    mean_r = sum(p["rejected_len"] for p in pairs) / len(pairs) if pairs else 0.0
    by_bal = Counter(str(p.get(balance_by, "other")) for p in pairs) if balance_by else {}
    report: dict[str, Any] = {
        "rows_in": len(rows),
        "prompt_groups": len(by_prompt),
        "pairs": len(pairs),
        "strategy": strategy,
        "skipped_finish": skipped_finish,
        "skipped_unusable": skipped_unusable,
        "skipped_no_gap": skipped_no_gap,
        "skipped_len_ratio": skipped_len_ratio,
        "mean_len_chosen": round(mean_c, 1),
        "mean_len_rejected": round(mean_r, 1),
        "mean_len_diff": round(mean_c - mean_r, 1),
        "len_ratio": round(mean_c / max(mean_r, 1.0), 4) if pairs else None,
    }
    if by_bal:
        report["by_bucket"] = dict(sorted(by_bal.items()))
    return pairs, report


def _n(count: int, noun: str) -> str:
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


# build's drop reasons: what is counted, and why it was dropped
_DROPS = {
    "no_sibling": ("twin group", "only one row in the group"),
    "same_prompt": ("pair", "the two prompts are the same text"),
    "same_answer": ("pair", "the two answers are the same text"),
    "prompts_too_different": ("pair", "the prompts differ by more than the limit"),
    "not_misread": ("pair", "the model did not give the sibling's answer (--only_misread)"),
}


def _print_build(console: terminal.Console, report: dict[str, Any], args: argparse.Namespace) -> None:
    limit = f"at most {args.max_edit * 100:.4g}% of the prompt's words changed (--max_edit)"
    if args.max_edit_words:
        limit += f", at most {_n(args.max_edit_words, 'word')} (--max_edit_words)"
    facts = [
        ("Limit", limit),
        ("Rows", f"{report['rows']:,} in {_n(report['twin_groups'], 'twin group')}"),
        *_dropped((_n(count, _DROPS[reason][0]), _DROPS[reason][1]) for reason, count in report["dropped"].items()),
        ("Pairs", f"{report['pairs']:,} (each direction of a twin is one pair)"),
    ]
    if report["prompt_edit_words_mean"] is not None:
        facts.append(("Prompt edit", f"{report['prompt_edit_words_mean']:.4g} words changed on average"))
    if "misread_pairs" in report:
        facts.append(("Misread", f"{_n(report['misread_pairs'], 'pair')}: the model gave the sibling's answer"))
    terminal.facts(console, [*facts, ("Output", report["output"])])
    _print_written(console, report["pairs"], report["output"])


def _print_header(console: terminal.Console, command: str, subject: str) -> None:
    terminal.title(console, f"pgs pairs {command}", subject)
    if facts := terminal.log_facts(console):
        terminal.facts(console, facts)


def _dropped(counts: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """What was left out and why, a fact each; the reasons that took nothing share the last one."""
    counts = list(counts)
    facts = [("Dropped", f"{number}: {why}") for number, why in counts if not number.startswith("0 ")]
    if none := [f"{number}: {why}" for number, why in counts if number.startswith("0 ")]:
        facts.append(("Not dropped" if facts else "Dropped", "; ".join(none)))
    return facts


def _print_written(console: terminal.Console, pairs: int, path: str) -> None:
    written = f"OK: {_n(pairs, 'pair')} written."
    terminal.result(console, [written if pairs else "CRITICAL: No pairs: the output file is empty."])
    if pairs:
        steps = [("look for duplicates and contradictions:", f"pgs pairs check {shlex.quote(path)}")]
        train = f"pgs train --config <dpo.yaml> --data.dataset {shlex.quote(path)}"
        terminal.next_steps(console, [*steps, ("train on them (dpo.enabled: true):", train)])


def _print_mine(
    console: terminal.Console, report: dict[str, Any], args: argparse.Namespace, buckets: dict[str, int]
) -> None:
    """`buckets`: the pairs per --balance-by value before downsampling."""
    limits = [f"reward margin at least {args.min_margin:g}"]
    if args.min_chosen_reward is not None:
        limits.append(f"chosen reward at least {args.min_chosen_reward:g}")
    if args.max_rejected_reward is not None:
        limits.append(f"rejected reward at most {args.max_rejected_reward:g}")
    if args.max_len_ratio > 0:
        limits.append(f"length ratio at most {args.max_len_ratio:g}")
    failed = "failed" if args.keep_truncated else "failed or cut off (--keep-truncated keeps the cut off ones)"
    facts = [
        ("Strategy", f"{report['strategy']}, at most {_n(args.max_per_prompt, 'pair')} per prompt"),
        ("Limits", ", ".join(limits)),
        ("Rows", f"{report['rows_in']:,}"),
        *_dropped(
            [
                (_n(report["skipped_finish"], "row"), failed),
                (_n(report["skipped_unusable"], "row"), "no reward, prompt or response"),
            ]
        ),
        ("Prompts", f"{report['prompt_groups']:,} with a usable row"),
        ("Without pair", f"{_n(report['skipped_no_gap'], 'prompt')}: one usable row, or no two within the limits"),
    ]
    if args.max_len_ratio > 0:
        skipped = _n(report["skipped_len_ratio"], "candidate pair")
        facts.append(("Too uneven", f"{skipped} over the length ratio (--max-len-ratio)"))
    if buckets:
        found = sum(buckets.values())
        facts.append(("Pairs", f"{report['pairs']:,} of {found:,} found, after balancing by {args.balance_by}"))
    else:
        facts.append(("Pairs", f"{report['pairs']:,}"))
    if report["pairs"]:
        lengths = (
            f"chosen {report['mean_len_chosen']:,.1f}, rejected {report['mean_len_rejected']:,.1f} characters "
            f"(difference {report['mean_len_diff']:+,.1f}, ratio {report['len_ratio']}), "
            "with reasoning and tool calls"
        )
        facts.append(("Mean length", lengths))
    facts.append(("Output", f"{report['output']} ({_n(report['train_pairs'], 'pair')})"))
    if "eval_output" in report:
        held_out = f"{_n(report['eval_pairs'], 'pair')}, none of their prompts in the output"
        facts.append(("Eval output", f"{report['eval_output']} ({held_out})"))
    terminal.facts(console, facts)
    if "by_bucket" in report:
        console.print()
        rows = [(name, f"{buckets[name]:,}", f"{kept:,}") for name, kept in report["by_bucket"].items()]
        terminal.table(console, [(args.balance_by, "left"), ("found", "right"), ("kept", "right")], rows)
    if report["pairs"] and not report["train_pairs"]:
        terminal.result(console, ["WARNING: Every pair went to the eval split: the output file is empty."])
    else:
        _print_written(console, report["pairs"], report["output"])


def _mean_lengths(rows: list[dict], args: argparse.Namespace) -> str:
    sides = [_dpo_sides(row, args.prompt_field, args.chosen_field, args.rejected_field) for row in rows]
    chosen, rejected = (sum(len(side[k]) for side in sides) / len(sides) for k in (1, 2))
    ratio = f", ratio {chosen / rejected:.2f}" if rejected else ""
    return (
        f"chosen {chosen:,.1f}, rejected {rejected:,.1f} characters "
        f"(difference {chosen - rejected:+,.1f}{ratio}), without the reasoning field"
    )


LONGER = 0.65  # from this share of pairs on, length alone tells the chosen answer from the rejected one too well


def _longer_side(rows: list[dict], args: argparse.Namespace) -> tuple[float, int]:
    """The share of the pairs whose chosen answer is the longer one, and the pairs with a longer one."""
    sides = [_dpo_sides(row, args.prompt_field, args.chosen_field, args.rejected_field) for row in rows]
    uneven = [len(chosen) > len(rejected) for _, chosen, rejected in sides if len(chosen) != len(rejected)]
    return (sum(uneven) / len(uneven) if uneven else 0.5), len(uneven)


def _print_check(console: terminal.Console, report: dict[str, Any], args: argparse.Namespace, rows: list[dict]) -> None:
    def found(key: str, meaning: str) -> str:
        count, examples = report[key], report["examples"][key]
        if not count:
            return f"0 rows {meaning}"
        first = f"the first {len(examples)}: " if count > len(examples) else ""
        listed = ", ".join(map(str, examples))
        return f"{_n(count, 'row')} ({count / len(rows):.1%}) {meaning}: {first}{listed}"

    facts = [("Pairs", f"{report['rows']:,}")]
    if rows:
        facts.append(("Mean length", _mean_lengths(rows, args)))
        longer, uneven = _longer_side(rows, args)
        said = f"the chosen answer in {longer:.0%} of the {uneven:,} pairs with a longer one (50%: no signal in length)"
        facts.append(("Longer side", said if uneven else "none: every pair has two answers of one length"))
    facts += [
        ("Identical", found("identical", "with the same chosen and rejected text")),
        ("Contradictions", found("contradictions", "whose reversed pair is in the file too")),
        ("Duplicates", found("duplicates", "equal to an earlier one")),
        ("Twins", found("twin_pairs", "whose rejected answer is the chosen one of a similar prompt")),
    ]
    if report["twin_pairs"]:
        edit = f"{report['prompt_edit_words_mean']:.4g} words changed between the prompts of twins, on average"
        facts += [
            ("Twin edit", edit),
            ("Unbalanced", found("unbalanced_twin_pairs", "of a twin without the reverse direction")),
        ]
    terminal.facts(console, facts)
    if any(report["examples"].values()):
        terminal.note(console, "row numbers count from 0, without blank lines")
    issues = _check_issues(report, args.require_balanced)
    if rows and uneven >= 20 and max(longer, 1 - longer) >= LONGER:
        which, learnt = ("longer", "to write more") if longer > 0.5 else ("shorter", "to write less")
        issues = [i for i in issues if not i.startswith("OK")]
        issues.append(
            f"WARNING: the chosen answer is the {which} one in {max(longer, 1 - longer):.0%} of the pairs: DPO can "
            f"learn {learnt} instead of what is better (limit {LONGER:.0%}; dpo.length_norm, or pairs of closer lengths)."
        )
    terminal.result(console, issues)


def _check_issues(report: dict[str, Any], require_balanced: bool) -> list[str]:
    """The verdict: CRITICAL is what makes the exit code 1."""
    if not report["rows"]:
        return ["WARNING: The file has no pairs."]
    issues = []
    if n := report["identical"]:
        issues.append(f"CRITICAL: {_n(n, 'row')} with the same chosen and rejected text: no preference to learn.")
    if n := report["contradictions"]:
        issues.append(f"CRITICAL: {_n(n, 'row')} whose reversed pair, on the same prompt, is in the file too.")
    if n := report["unbalanced_twin_pairs"]:
        level, note = ("CRITICAL", "") if require_balanced else ("WARNING", " (an error with --require_balanced)")
        issues.append(f"{level}: {_n(n, 'twin pair')} without the reverse direction{note}.")
    if n := report["duplicates"]:
        issues.append(f"WARNING: {_n(n, 'duplicate row')}.")
    return issues or ["OK: No identical, contradictory, duplicate or unbalanced pairs."]


def main(argv: list[str] | None = None) -> int:
    parser = Parser(
        prog="pgs pairs", description="Preference pair tools: build contrastive twins, mine rollouts, check files."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="twin rows -> DPO pairs (both directions)")
    b.add_argument("input")
    b.add_argument("-o", "--output", required=True, help="the pairs, JSONL")
    b.add_argument("--twin_field", default="twin", help="the field that rows of one twin share")
    b.add_argument("--prompt_field", default="prompt", help="the field of the prompt")
    b.add_argument("--answer_field", default="answer", help="the field of the right answer")
    b.add_argument("--prediction_field", default="", help="the model's own answer: marks misread pairs")
    b.add_argument("--only_misread", action="store_true", help="keep the pairs the model misread only")
    b.add_argument("--max_edit", type=float, default=0.5, help="max share of changed prompt words")
    b.add_argument("--max_edit_words", type=int, default=0, help="max changed prompt words (0 = no limit)")
    m = sub.add_parser("mine", help="mine length-matched verified DPO pairs from RL rollouts or eval samples")
    m.add_argument("inputs", nargs="+", help="one or more rollout / sample JSONL files or directories")
    m.add_argument("-o", "--output", required=True, help="output pairs JSONL")
    m.add_argument("--eval-out", default="", help="optional held-out eval pairs JSONL (requires --eval-frac > 0)")
    m.add_argument("--eval-frac", type=float, default=0.0, help="prompt-disjoint eval split fraction in [0, 0.5]")
    m.add_argument(
        "--strategy",
        choices=MINE_STRATEGIES,
        default="length_matched",
        help="which pair of a prompt: the closest lengths, the largest reward gap, or the shortest winner",
    )
    m.add_argument("--reward-field", default="reward", help="the field of the reward")
    m.add_argument("--prompt-field", default="prompt", help="the field of the prompt")
    m.add_argument("--response-field", default="", help="the field of the response (default: found in the row)")
    m.add_argument(
        "--group-field", default="", help="row field grouping samples of the same prompt (default: prompt text)"
    )
    m.add_argument("--min-margin", type=float, default=0.5, help="the least reward gap between chosen and rejected")
    m.add_argument("--min-chosen-reward", type=float, default=None, help="the least reward of a chosen response")
    m.add_argument("--max-rejected-reward", type=float, default=None, help="the largest reward of a rejected response")
    m.add_argument(
        "--max-len-ratio", type=float, default=0.0, help="drop pairs with max/min length above this (0 = off)"
    )
    m.add_argument("--max-per-prompt", type=int, default=1, help="pairs of one prompt, at most")
    m.add_argument("--balance-by", default="", help="downsample buckets of this field to equal count")
    m.add_argument("--keep-truncated", action="store_true", help="allow length/turns-truncated candidates")
    m.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("check", help="report twins, direction balance, contradictions in a DPO file")
    c.add_argument("input")
    c.add_argument("--prompt_field", default="prompt", help="the field of the prompt")
    c.add_argument("--chosen_field", default="chosen", help="the field of the chosen answer")
    c.add_argument("--rejected_field", default="rejected", help="the field of the rejected answer")
    c.add_argument("--max_edit", type=float, default=0.5, help="prompts within this edit share are twins")
    c.add_argument("--require_balanced", action="store_true", help="unbalanced twin pairs are an error")
    for p in (b, m, c):
        p.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    console = terminal.make_console(sys.stderr if args.json else sys.stdout)
    buckets: dict[str, int] = {}
    try:
        if args.command == "mine":
            if not 0.0 <= args.eval_frac <= 0.5:
                raise ValueError("--eval-frac must be in [0, 0.5]")
            if args.eval_frac > 0 and not args.eval_out:
                raise ValueError("--eval-frac requires --eval-out so the held-out eval pairs are not discarded")
            paths = _expand_jsonl_inputs(args.inputs)
            if not args.json:
                files = f" ({_n(len(paths), 'file')})" if paths != args.inputs else ""
                _print_header(console, "mine", ", ".join(args.inputs) + files)
            with terminal.activity(console, "", f"reading {_n(len(paths), 'file')}"):
                rows, _ = _load_mine_inputs(args.inputs)
            pairs, report = mine_preference_pairs(
                rows,
                strategy=args.strategy,
                reward_field=args.reward_field,
                prompt_field=args.prompt_field,
                response_field=args.response_field,
                group_field=args.group_field,
                min_margin=args.min_margin,
                min_chosen_reward=args.min_chosen_reward,
                max_rejected_reward=args.max_rejected_reward,
                max_len_ratio=args.max_len_ratio,
                max_per_prompt=args.max_per_prompt,
                balance_by=args.balance_by,
                drop_truncated=not args.keep_truncated,
                seed=args.seed,
                on_buckets=buckets.update,
            )
            train_pairs, eval_pairs = pairs, []
            if args.eval_frac > 0 and pairs:
                prompt_keys = sorted({p["prompt_key"] for p in pairs})
                rng = random.Random(args.seed)
                rng.shuffle(prompt_keys)
                n_eval = max(1, int(round(len(prompt_keys) * args.eval_frac)))
                eval_keys = set(prompt_keys[:n_eval])
                eval_pairs = [p for p in pairs if p["prompt_key"] in eval_keys]
                train_pairs = [p for p in pairs if p["prompt_key"] not in eval_keys]
            with open(args.output, "w") as f:
                for pair in train_pairs:
                    f.write(json.dumps(pair, ensure_ascii=False) + "\n")
            report["output"] = args.output
            report["train_pairs"] = len(train_pairs)
            if eval_pairs and args.eval_out:
                with open(args.eval_out, "w") as f:
                    for pair in eval_pairs:
                        f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                report["eval_output"] = args.eval_out
                report["eval_pairs"] = len(eval_pairs)
            code = 0 if pairs else 1
        else:
            if not 0 < args.max_edit <= 1:
                raise ValueError("--max_edit must be in (0, 1]")
            if args.command == "build" and args.only_misread and not args.prediction_field:
                raise ValueError("--only_misread needs --prediction_field")
            if not args.json:
                _print_header(console, args.command, args.input)
            with terminal.activity(console, "", "reading the file"):
                rows = _load(args.input)
            if args.command == "build":
                pairs, report = build_twin_pairs(
                    rows,
                    args.twin_field,
                    args.prompt_field,
                    args.answer_field,
                    args.prediction_field,
                    args.max_edit,
                    args.max_edit_words,
                    args.only_misread,
                )
                with open(args.output, "w") as f:
                    for pair in pairs:
                        f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                report["output"] = args.output
                code = 0 if pairs else 1
            else:
                fields = (args.prompt_field, args.chosen_field, args.rejected_field)
                with terminal.progress(console, "looking for twins", len(rows), "rows") as on_row:
                    report = check_pairs(rows, *fields, args.max_edit, on_row=on_row)
                errors = report["identical"] + report["contradictions"]
                if args.require_balanced:
                    errors += report["unbalanced_twin_pairs"]
                code = 1 if errors else 0
    except (OSError, ValueError) as e:
        print(f"pgs pairs: error: {describe(e)}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        console.print()
        if args.command == "mine":
            _print_mine(console, report, args, buckets)
        elif args.command == "build":
            _print_build(console, report, args)
        else:
            _print_check(console, report, args, rows)
    return code


if __name__ == "__main__":
    sys.exit(main())
