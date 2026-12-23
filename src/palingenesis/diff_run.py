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
import json
import sys
from pathlib import Path
from typing import Any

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
    base = txt[:200] if txt else f"row_{idx}"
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
    map_a = {_item_id(r, i): r for i, r in enumerate(rows_a)}
    map_b = {_item_id(r, i): r for i, r in enumerate(rows_b)}
    common_ids = [k for k in map_a if k in map_b]

    scores_a: list[float] = []
    scores_b: list[float] = []
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    n_both_pass = 0
    n_both_fail = 0
    skipped_len = 0

    for iid in common_ids:
        ra, rb = map_a[iid], map_b[iid]
        sa = _item_score(ra, score_field)
        sb = _item_score(rb, score_field)
        if sa is None or sb is None:
            continue
        scores_a.append(sa)
        scores_b.append(sb)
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
        "paired_bootstrap": paired,
        "mined_regression_pairs": len(dpo_pairs),
        "skipped_len_ratio": skipped_len,
        "regression_examples": regressions[:20],
        "improvement_examples": improvements[:20],
    }
    return report, dpo_pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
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
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        rows_a = [r for p in _expand_jsonl_inputs([args.before]) for r in _load(p)]
        rows_b = [r for p in _expand_jsonl_inputs([args.after]) for r in _load(p)]
        report, pairs = diff_runs(
            rows_a,
            rows_b,
            score_field=args.score_field,
            threshold=args.threshold,
            max_len_ratio=args.max_len_ratio,
            seed=args.seed,
        )
        if args.mine_out:
            out_path = Path(args.mine_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w") as f:
                for p in pairs:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
            report["mine_out"] = str(out_path)
    except (OSError, ValueError) as e:
        print(f"pgs diff-run: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(
            f"matched={report['matched_items']} before={report['before_mean']} after={report['after_mean']} "
            f"delta={report['delta']} (+{report['improvements']} / -{report['regressions']}, mcnemar_p={report['mcnemar_p']})"
        )
        if args.mine_out:
            print(f"mined {report['mined_regression_pairs']} regression-repair DPO pairs -> {args.mine_out}")
        for ex in report["regression_examples"][:5]:
            div = ex.get("divergence") or {}
            print(f"  REGRESSION {ex['id']}: {ex['before_score']} -> {ex['after_score']} (turn={div.get('turn')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
