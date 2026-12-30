"""CIPS: Correct-Incorrect Prefix Score as a prefix-dependent baseline for RLVR (arXiv:2612.36549v1).

Replaces GRPO's constant group-mean baseline with a leave-one-out, prefix-dependent baseline:

    A_i^+(k) = {a*} ⊎ {a_j : j != i, R_j >= threshold}
    A_i^-(k) = {a_j : j != i, R_j <  threshold}
    Phi_i(k) = LME_{a in A_i^+} l_phi(a | s_{i,k}) - LME_{a in A_i^-} l_phi(a | s_{i,k})
    A_{i,k}  = R_i - c_{g-1} * Phi_i(k)

where l_phi(a | s_{i,k}) = (1 / |a|) log pi_phi(a | x, s_{i,k}), LME is log-mean-exp over the
multiset bank, and c_g is an online-fitted lagged EMA coefficient:

    c_hat_g = clip(sum(Phi * R) / (sum(Phi^2) + eps), 0, 1)
    c_g     = beta * c_{g-1} + (1 - beta) * c_hat_g

Key properties (Weers et al., 2026):
  - Admissible unbiased baseline under independent on-policy sampling (leave-one-out + lagged c).
  - Contrasting correct and incorrect banks cancels spurious answer-readiness / format cues.
  - Provides directional prefix-level credit even on all-incorrect groups (where GRPO gives 0).
  - Zero extra model copy with LoRA (disabling the adapter recovers the exact frozen initial scorer).
"""

from __future__ import annotations

import copy
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any


def log_mean_exp(values: Sequence[float], weights: Sequence[float] | None = None) -> float:
    """Numerically stable multiset log-mean-exp: log(sum_i w_i exp(z_i) / sum_i w_i)."""
    if not values:
        raise ValueError("log_mean_exp requires at least one value")
    if weights is None:
        m = max(values)
        total = sum(math.exp(v - m) for v in values)
        return m + math.log(total / len(values))
    total_w = float(sum(weights))
    if total_w <= 0.0:
        raise ValueError("log_mean_exp requires positive total weight")
    m = max(values)
    total = sum(w * math.exp(v - m) for v, w in zip(values, weights) if w > 0.0)
    return m + math.log(total / total_w)


def _last_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} expression (handling nested braces)."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    n = len(text)
    while pos < n and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
        pos += 1
    return None


def extract_answer(text: str, *, mode: str = "auto") -> str:
    """Extract the committed final answer from a completion for CIPS answer-bank construction.

    mode:
      - "boxed":       content of the last \\boxed{...} (empty string if none)
      - "after_think": stripped text after </think> (or last non-empty line)
      - "auto":        last \\boxed{...} if present, else text after </think>, else last non-empty line
    """
    s = (text or "").strip()
    if not s:
        return ""
    if mode in ("auto", "boxed"):
        boxed = _last_boxed(s)
        if boxed is not None:
            return boxed
        if mode == "boxed":
            return ""
    close = "</think>"
    if close in s:
        tail = s.rsplit(close, 1)[-1].strip()
        if tail:
            lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
            return lines[-1] if len(lines) > 1 and len(tail) > 120 else tail
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def find_prefix_boundaries(
    token_ids: Sequence[int],
    tokenizer: Any,
    *,
    max_boundaries: int = 16,
    stop_at_answer: bool = True,
) -> list[int]:
    """Return sorted token offsets [0, b_1, ..., b_{k-1}] partitioning a rollout at reasoning boundaries.

    Boundaries are placed after paragraph breaks (`\\n\\n`) and at `</think>` boundaries within the
    reasoning prefix. Stopping before the final answer preserves causal admissibility (Appendix A):
    no boundary ever peeks into the rollout's own final answer.
    """
    n = len(token_ids)
    if n <= 1:
        return [0]

    # Decode token pieces (use Rust batch_decode on HF fast tokenizers when available)
    limit = n
    if hasattr(tokenizer, "batch_decode"):
        pieces = tokenizer.batch_decode([[int(tid)] for tid in token_ids], skip_special_tokens=False)
    else:
        pieces = [tokenizer.decode([int(tid)], skip_special_tokens=False) for tid in token_ids]

    if stop_at_answer:
        # Stop before </think> (or last \boxed{) so answer tokens stay in the final segment
        joined_so_far = ""
        think_end_tok: int | None = None
        boxed_tok: int | None = None
        for idx, piece in enumerate(pieces):
            joined_so_far += piece
            if "</think>" in piece or (think_end_tok is None and "</think>" in joined_so_far[-16:]):
                think_end_tok = idx
            if "\\boxed{" in piece or "\\boxed{" in joined_so_far[-16:]:
                boxed_tok = idx
        if think_end_tok is not None and think_end_tok > 0:
            limit = min(limit, think_end_tok)
        elif boxed_tok is not None and boxed_tok > 0:
            limit = min(limit, boxed_tok)

    raw = [0]
    prev_newline = False
    for idx in range(limit):
        piece = pieces[idx]
        if "\n\n" in piece or (prev_newline and piece.startswith("\n")):
            pos = idx + 1
            if pos < limit and pos > raw[-1]:
                raw.append(pos)
        prev_newline = piece.endswith("\n")

    # If the reasoning trace had no paragraph breaks, fall back to evenly spaced quartiles (25/50/75%)
    if len(raw) == 1 and limit >= 16:
        raw = sorted({0, limit // 4, limit // 2, (3 * limit) // 4})

    if max_boundaries > 0 and len(raw) > max_boundaries:
        # Keep index 0 and uniformly subsample the remaining boundaries
        stride = (len(raw) - 1) / (max_boundaries - 1)
        raw = sorted({raw[round(i * stride)] for i in range(max_boundaries)})

    return raw


@dataclass
class CIPSCoefficient:
    """Online-fitted lagged EMA scalar coefficient c_g (Eq. 7 of arXiv:2612.36549v1)."""

    value: float = 0.045
    beta: float = 0.95
    eps: float = 1e-8
    updates: int = 0

    def update_sums(self, num: float, den: float) -> float:
        """Fold accumulated (sum(Phi * R), sum(Phi^2)) into EMA `self.value`."""
        c_hat = max(0.0, min(1.0, num / (den + self.eps)))
        if self.updates == 0 and self.value <= 0.0:
            self.value = c_hat
        else:
            self.value = self.beta * self.value + (1.0 - self.beta) * c_hat
        self.updates += 1
        return self.value

    def update(self, phis: Sequence[float], rewards: Sequence[float]) -> float:
        """Fit c_hat_g on a finished group's (Phi, R) pairs and fold into EMA `self.value`."""
        if not phis or len(phis) != len(rewards):
            return self.value
        num = sum(p * r for p, r in zip(phis, rewards))
        den = sum(p * p for p in phis)
        return self.update_sums(num, den)

    def state_dict(self) -> dict[str, float | int]:
        return {"value": float(self.value), "beta": float(self.beta), "updates": int(self.updates)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state:
            return
        if "value" in state:
            self.value = float(state["value"])
        if "updates" in state:
            self.updates = int(state["updates"])


def _is_sliceable_kv_cache(cache: Any) -> bool:
    """True when `cache` is a pure full-attention KV cache whose prefix states can be sliced directly
    along the sequence dimension (no sliding windows, no recurrent/conv states like Gated DeltaNet)."""
    layers = getattr(cache, "layers", None)
    if not layers:
        return False
    for layer in layers:
        if getattr(layer, "is_sliding", False):
            return False
        if hasattr(layer, "conv_states") or hasattr(layer, "recurrent_states"):
            return False
        if not (hasattr(layer, "keys") and hasattr(layer, "values")):
            return False
    return True


def _clone_cache_batch(cache: Any, batch_size: int, *, seq_limit: int | None = None) -> Any:
    """Single-pass cache clone & batch expansion (1 -> batch_size) without `copy.deepcopy`.

    Safely handles both pure-attention `DynamicLayer` caches (optionally slicing to `seq_limit`)
    and hybrid recurrent/SSM `LinearAttentionLayer` caches (e.g. Qwen3.5 / Gated DeltaNet),
    always cloning tensors even when `batch_size == 1` so in-place layer updates never mutate parent state.
    """
    if cache is None:
        return None
    import torch

    def _expand_tensor(t: Any, *, slice_seq: bool = False) -> Any:
        if not torch.is_tensor(t):
            return t
        if slice_seq and seq_limit is not None and t.ndim >= 3 and t.shape[-2] > seq_limit:
            t = t[..., :seq_limit, :]
        if t.ndim >= 1 and t.shape[0] == 1:
            if batch_size == 1:
                return t.clone()
            reps = [batch_size] + [1] * (t.ndim - 1)
            return t.repeat(*reps)
        return t.clone()

    # Fast path for HF Cache / DynamicCache (`cache.layers` list of CacheLayerMixin / LinearAttentionLayer)
    layers = getattr(cache, "layers", None)
    if isinstance(layers, list):
        new_cache = copy.copy(cache)
        new_layers = []
        for layer in layers:
            nl = copy.copy(layer)
            is_kv = hasattr(nl, "keys") and hasattr(nl, "values") and not hasattr(nl, "conv_states")
            for k, v in list(nl.__dict__.items()):
                if torch.is_tensor(v):
                    setattr(nl, k, _expand_tensor(v, slice_seq=is_kv and k in ("keys", "values")))
                elif k == "max_batch_size" and v == 1:
                    setattr(nl, k, batch_size)
            new_layers.append(nl)
        new_cache.layers = new_layers
        return new_cache

    # Legacy tuple-of-(K, V) or custom cache fallback
    def _expand_generic(obj: Any) -> Any:
        if torch.is_tensor(obj):
            return _expand_tensor(obj, slice_seq=False)
        if isinstance(obj, list):
            return [_expand_generic(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(_expand_generic(x) for x in obj)
        if isinstance(obj, dict):
            return {k: _expand_generic(v) for k, v in obj.items()}
        if hasattr(obj, "__dict__"):
            cloned = copy.copy(obj)
            for k, v in list(cloned.__dict__.items()):
                if k == "max_batch_size" and v == 1:
                    setattr(cloned, k, batch_size)
                else:
                    setattr(cloned, k, _expand_generic(v))
            return cloned
        return obj

    return _expand_generic(cache)


def _forward_with_logits(
    model: Any, input_ids: Any, *, past_key_values: Any = None, logits_to_keep: int | Any | None = None
):
    """Run a cached forward pass, passing `logits_to_keep` when supported to skip unnecessary LM-head GEMMs."""
    kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": True}
    if past_key_values is not None:
        kwargs["past_key_values"] = past_key_values
    if logits_to_keep is not None:
        try:
            return model(**kwargs, logits_to_keep=logits_to_keep)
        except TypeError:
            pass
    return model(**kwargs)


def _mean_logprob_from_logits(logits, target_ids, lengths: list[int]) -> list[float]:
    """Compute length-normalized log-prob (1/|a|) sum_t log p(a_t) for right-padded batch [M, max_len, V].

    Uses logsumexp + gather instead of full `log_softmax` to avoid materializing a second [M, max_len, V]
    fp32 tensor (critical for large-vocabulary models such as Qwen3.5's 248k vocab), and computes all
    row means in a single vectorized GPU op with one `.tolist()` transfer.
    """
    import torch

    if not lengths:
        return []
    logits_f = logits.float()
    lse = torch.logsumexp(logits_f, dim=-1)  # [M, max_len]
    target_logit = logits_f.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)  # [M, max_len]
    tok_lp = target_logit - lse
    device = tok_lp.device
    len_t = torch.tensor(lengths, dtype=torch.long, device=device)  # [M]
    mask = torch.arange(tok_lp.shape[1], device=device).unsqueeze(0) < len_t.unsqueeze(1)  # [M, max_len]
    masked_sum = torch.where(mask, tok_lp, 0.0).sum(dim=-1)  # [M]
    means = torch.where(len_t > 0, masked_sum / len_t.clamp(min=1).to(masked_sum.dtype), 0.0)
    return means.tolist()


def prefill_prompt_cache_hf(
    model: Any,
    prompt_ids: Sequence[int],
    *,
    device: Any,
) -> tuple[Any, Any] | None:
    """Prefill a shared group prompt once and return `(past_key_values, last_logits)` for reuse across
    every rollout in the group (K-fold reduction in prompt prefill compute). Returns None on failure."""
    import torch

    was_training = model.training
    model.eval()
    use_amp = str(device).startswith("cuda")
    cfg = getattr(model, "config", None)
    prev_cache = getattr(cfg, "use_cache", None) if cfg is not None else None
    try:
        if cfg is not None:
            cfg.use_cache = True
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            prompt_t = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
            out = _forward_with_logits(model, prompt_t, logits_to_keep=1)
            return out.past_key_values, out.logits[:, -1:, :]
    except Exception:
        return None
    finally:
        if cfg is not None and prev_cache is not None:
            cfg.use_cache = prev_cache
        model.train(was_training)


def score_answer_logprobs_hf(
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    boundaries: Sequence[int],
    answers: Sequence[str],
    *,
    device: Any,
    answer_prefix: str = "",
    answer_suffix: str = "",
    use_incremental_cache: bool = True,
    batch_size: int = 16,
    prompt_cache: tuple[Any, Any] | None = None,
) -> dict[str, list[float]]:
    """Compute length-normalized answer log-likelihoods l_phi(a | x, s_{i,k}, tau) for every answer at every boundary.

    Fast paths (all mathematically exact):
      1. Optional `prompt_cache` reuses the shared prompt prefill across all K rollouts in a group.
      2. Pure-attention KV caches (`DynamicLayer`-only) prefill the entire rollout prefix in ONE forward
         pass and slice KV tensors directly at each boundary (O(1) prefix forwards instead of O(B)).
      3. Hybrid recurrent/SSM caches (e.g. Qwen3.5 Gated DeltaNet) advance segment-by-segment with
         `logits_to_keep=1` and single-pass `_clone_cache_batch`.
      4. Clean automatic fallback to batched full-sequence prefill if any custom cache fails.
    """
    import torch

    unique_answers = list(dict.fromkeys(answers))
    if not unique_answers or not boundaries:
        return {a: [0.0] * len(boundaries) for a in unique_answers}

    # Pre-tokenize optional context template prefix (tau) and each unique candidate answer once.
    # Conditioning on `answer_prefix` as context (within-template scoring: l_phi(a | s_{i,k}, tau))
    # forwards tau once per boundary rather than M times and avoids length-asymmetric readiness leakage.
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    prefix_tokens = tokenizer.encode(answer_prefix, add_special_tokens=False) if answer_prefix else []
    prefix_t = torch.tensor([prefix_tokens], dtype=torch.long, device=device) if prefix_tokens else None

    ans_tokens: dict[str, list[int]] = {}
    for a in unique_answers:
        text = f"{a}{answer_suffix}"
        tids = tokenizer.encode(text, add_special_tokens=False)
        ans_tokens[a] = tids if tids else [pad_id]

    non_empty_answers = [a for a in unique_answers if ans_tokens[a]]
    n_ans = len(non_empty_answers)
    max_a = max(len(ans_tokens[a]) for a in non_empty_answers)
    ans_lens = [len(ans_tokens[a]) for a in non_empty_answers]
    ans_mat = torch.full((n_ans, max_a), pad_id, dtype=torch.long, device=device)
    for i, a in enumerate(non_empty_answers):
        tids = ans_tokens[a]
        ans_mat[i, : len(tids)] = torch.tensor(tids, dtype=torch.long, device=device)

    scores: dict[str, list[float]] = {a: [] for a in unique_answers}
    was_training = model.training
    model.eval()
    use_amp = str(device).startswith("cuda")
    cfg = getattr(model, "config", None)
    prev_cache = getattr(cfg, "use_cache", None) if cfg is not None else None

    def _score_at_boundary(branch_past: Any, branch_last: Any, seq_limit: int | None = None) -> list[float]:
        if prefix_t is not None:
            p_cache = _clone_cache_batch(branch_past, 1, seq_limit=seq_limit)
            p_out = _forward_with_logits(model, prefix_t, past_key_values=p_cache, logits_to_keep=1)
            use_past = p_out.past_key_values
            use_last = p_out.logits[:, -1:, :]
            use_limit = None  # already sliced to seq_limit + len(prefix_tokens)
        else:
            use_past = branch_past
            use_last = branch_last
            use_limit = seq_limit

        row_scores: list[float] = []
        for start in range(0, n_ans, batch_size):
            end = min(start + batch_size, n_ans)
            mb_ans = ans_mat[start:end]  # [mb, max_a]
            mb_lens = ans_lens[start:end]
            mb_n = end - start
            first_logits = use_last.expand(mb_n, 1, -1)  # predicts mb_ans[:, 0]
            if max_a > 1:
                mb_cache = _clone_cache_batch(use_past, mb_n, seq_limit=use_limit)
                cont_out = model(
                    input_ids=mb_ans[:, :-1],
                    past_key_values=mb_cache,
                    use_cache=True,
                )
                full_logits = torch.cat([first_logits, cont_out.logits], dim=1)
                del cont_out, mb_cache
            else:
                full_logits = first_logits
            row_scores.extend(_mean_logprob_from_logits(full_logits, mb_ans, mb_lens))
        return row_scores

    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if use_incremental_cache:
                try:
                    if cfg is not None:
                        cfg.use_cache = True
                    # Reuse group prompt cache when provided (clone batch=1 so parent prompt cache stays intact)
                    if prompt_cache is not None:
                        past = _clone_cache_batch(prompt_cache[0], 1)
                        last_logits = prompt_cache[1]
                    else:
                        prompt_t = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
                        out = _forward_with_logits(model, prompt_t, logits_to_keep=1)
                        past = out.past_key_values
                        last_logits = out.logits[:, -1:, :]

                    max_b = max(boundaries)
                    if max_b > 0 and _is_sliceable_kv_cache(past):
                        # Pure-attention fast path: ONE parallel forward for the entire rollout up to max_b,
                        # then zero-recompute KV slicing at each boundary!
                        p_len = len(prompt_ids)
                        comp_t = torch.tensor([list(completion_ids[:max_b])], dtype=torch.long, device=device)
                        if prefix_t is not None:
                            # Only need KV states (next-token logits come from prefix_t) -> keep 1 logit!
                            full_out = _forward_with_logits(model, comp_t, past_key_values=past, logits_to_keep=1)
                            full_past = full_out.past_key_values
                            for b_pos in boundaries:
                                row_scores = _score_at_boundary(full_past, last_logits, seq_limit=p_len + b_pos)
                                for a, val in zip(non_empty_answers, row_scores):
                                    scores[a].append(val)
                        else:
                            # Project ONLY the <= max_boundaries non-zero boundary tokens via tensor logits_to_keep,
                            # avoiding materializing [1, max_b, V] logits (1+ GiB on 248k-vocab models).
                            unique_nz = sorted({b - 1 for b in boundaries if b > 0})
                            idx_map = {pos: j for j, pos in enumerate(unique_nz)}
                            keep_t = torch.tensor(unique_nz, dtype=torch.long, device=device)
                            try:
                                full_out = model(
                                    input_ids=comp_t,
                                    past_key_values=past,
                                    use_cache=True,
                                    logits_to_keep=keep_t,
                                )
                            except (TypeError, ValueError, RuntimeError):
                                # Model rejected tensor logits_to_keep: restore KV cache to p_len (in case it
                                # updated past before raising) and fall back to full logits projection.
                                past = _clone_cache_batch(past, 1, seq_limit=p_len)
                                full_out = model(input_ids=comp_t, past_key_values=past, use_cache=True)
                            full_past = full_out.past_key_values
                            comp_logits = full_out.logits
                            if comp_logits.shape[1] == len(unique_nz):
                                for b_pos in boundaries:
                                    if b_pos == 0:
                                        b_last = last_logits
                                    else:
                                        k_idx = idx_map[b_pos - 1]
                                        b_last = comp_logits[:, k_idx : k_idx + 1, :]
                                    row_scores = _score_at_boundary(full_past, b_last, seq_limit=p_len + b_pos)
                                    for a, val in zip(non_empty_answers, row_scores):
                                        scores[a].append(val)
                            elif comp_logits.shape[1] == max_b:
                                for b_pos in boundaries:
                                    b_last = last_logits if b_pos == 0 else comp_logits[:, b_pos - 1 : b_pos, :]
                                    row_scores = _score_at_boundary(full_past, b_last, seq_limit=p_len + b_pos)
                                    for a, val in zip(non_empty_answers, row_scores):
                                        scores[a].append(val)
                            else:
                                raise RuntimeError(
                                    f"Unexpected logits length {comp_logits.shape[1]} for max_b={max_b}"
                                )
                        return scores

                    # Incremental path (exact for hybrid recurrent/SSM models like Qwen3.5 / Gated DeltaNet)
                    cursor = 0
                    for b_pos in boundaries:
                        if b_pos > cursor:
                            seg = torch.tensor([list(completion_ids[cursor:b_pos])], dtype=torch.long, device=device)
                            out = _forward_with_logits(model, seg, past_key_values=past, logits_to_keep=1)
                            past = out.past_key_values
                            last_logits = out.logits[:, -1:, :]
                            cursor = b_pos
                        row_scores = _score_at_boundary(past, last_logits)
                        for a, val in zip(non_empty_answers, row_scores):
                            scores[a].append(val)
                    return scores
                except Exception:
                    # Clean fallback to full batched prefill if model cache layout is custom/non-clonable
                    scores = {a: [] for a in unique_answers}

            # Fallback: batched full-sequence prefill (exact reference path)
            if cfg is not None:
                cfg.use_cache = False
            for b_pos in boundaries:
                prefix = list(prompt_ids) + list(completion_ids[:b_pos]) + prefix_tokens
                p_len = len(prefix)
                row_scores = []
                for start in range(0, n_ans, batch_size):
                    end = min(start + batch_size, n_ans)
                    seqs = [prefix + ans_tokens[a] for a in non_empty_answers[start:end]]
                    mb_lens = ans_lens[start:end]
                    max_l = max(len(s) for s in seqs)
                    ids_t = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
                    attn_t = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
                    for idx, s in enumerate(seqs):
                        ids_t[idx, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                        attn_t[idx, : len(s)] = 1
                    logits = model(input_ids=ids_t, attention_mask=attn_t, use_cache=False).logits
                    # Logit at position p_len - 1 predicts first answer token at p_len
                    ans_logits = logits[:, p_len - 1 : p_len - 1 + max_a, :]
                    row_scores.extend(_mean_logprob_from_logits(ans_logits, ans_mat[start:end], mb_lens))
                for a, val in zip(non_empty_answers, row_scores):
                    scores[a].append(val)
    finally:
        if cfg is not None and prev_cache is not None:
            cfg.use_cache = prev_cache
        model.train(was_training)
    return scores


def assign_cips_advantages(
    groups: list[list[Any]],
    *,
    score_fn: Callable[[Any, list[int], list[str]], dict[str, list[float]]],
    tokenizer: Any,
    coef: CIPSCoefficient,
    gold_field: str = "answer",
    reward_threshold: float = 0.5,
    answer_mode: str = "auto",
    max_boundaries: int = 16,
    answer_extractor: Callable[[str], str] | None = None,
    reduce: Callable[[list[float]], list[float]] | None = None,
) -> dict[str, float]:
    """Compute and assign CIPS prefix-dependent advantages (Eqs. 4-7) onto every trajectory in `groups`.

    Each trajectory `t` receives:
      - `t.prefix_starts`: boundary token offsets `[0, b_1, ...]`
      - `t.prefix_advantages`: per-segment advantages `A_{i,k} = R_i - c_{g-1} * Phi_i(k)`
      - `t.advantage`: token-weighted mean advantage (for scalar logging / fallback)
    When a trajectory's leave-one-out incorrect bank A_i^- is empty, falls back cleanly to the
    Dr. GRPO group-mean advantage `R_i - mean(R)` (Section 3, Eq. 6).
    """
    t0 = time.perf_counter()
    extract = answer_extractor or (lambda txt: extract_answer(txt, mode=answer_mode))

    all_phis: list[float] = []
    pos_phis: list[float] = []
    neg_phis: list[float] = []
    n_boundaries_total = 0
    n_scored_trajs = 0
    n_fallback = 0
    batch_num = 0.0
    batch_den = 0.0
    batch_pairs = 0

    for group in groups:
        scored = [t for t in group if getattr(t, "scored", True)]
        if not scored:
            continue

        # Reference answer a* from the prompt row
        row = getattr(scored[0], "row", {}) or {}
        gold_raw = row.get(gold_field)
        gold_answer = str(gold_raw).strip() if gold_raw is not None else ""
        if not gold_answer:
            # Also check common fallback gold keys if caller kept default gold_field="answer"
            for alt in ("risposta", "solution", "target", "ground_truth"):
                if row.get(alt):
                    gold_answer = str(row[alt]).strip()
                    break

        rewards = [float(t.reward) for t in scored]
        mean_r = sum(rewards) / len(rewards)
        is_correct = [r >= reward_threshold for r in rewards]
        extracted = [extract(t.completion) for t in scored]

        # Unique candidate answers across this group (deduplicated once for the scorer)
        unique_answers = list(dict.fromkeys(a for a in [gold_answer, *extracted] if a))

        # Use LAGGED coefficient c_{g-1} for this group (admissibility, Appendix A)
        c_lagged = coef.value
        group_phis: list[float] = []
        group_rewards: list[float] = []

        for idx, t in enumerate(scored):
            # Build leave-one-out peer multiset banks A_i^+ and A_i^- (Eq. 4)
            pos_counts: Counter[str] = Counter()
            neg_counts: Counter[str] = Counter()
            if gold_answer:
                pos_counts[gold_answer] += 1
            for j, peer_ans in enumerate(extracted):
                if j == idx or not peer_ans:
                    continue
                if is_correct[j]:
                    pos_counts[peer_ans] += 1
                else:
                    neg_counts[peer_ans] += 1

            # Empty-bank fallback -> Dr. GRPO group-mean advantage (Section 3)
            if not pos_counts or not neg_counts or not unique_answers or not t.tokens:
                adv = rewards[idx] - mean_r
                t.advantage = adv
                t.prefix_starts = []
                t.prefix_advantages = []
                t.turn_advantages = []
                n_fallback += 1
                n_scored_trajs += 1
                continue

            boundaries = find_prefix_boundaries(t.tokens, tokenizer, max_boundaries=max_boundaries)
            needed = list(dict.fromkeys([*pos_counts.keys(), *neg_counts.keys()]))
            lp_by_ans = score_fn(t, boundaries, needed)

            seg_phis: list[float] = []
            seg_advs: list[float] = []
            pos_keys, pos_w = list(pos_counts.keys()), [float(pos_counts[k]) for k in pos_counts]
            neg_keys, neg_w = list(neg_counts.keys()), [float(neg_counts[k]) for k in neg_counts]

            for k_idx in range(len(boundaries)):
                lme_pos = log_mean_exp([lp_by_ans[a][k_idx] for a in pos_keys], pos_w)
                lme_neg = log_mean_exp([lp_by_ans[a][k_idx] for a in neg_keys], neg_w)
                phi_k = lme_pos - lme_neg
                seg_phis.append(phi_k)
                seg_advs.append(rewards[idx] - c_lagged * phi_k)

            t.prefix_starts = boundaries
            t.prefix_advantages = seg_advs
            t.turn_advantages = []
            # Token-weighted scalar summary for logging / diagnostics
            n_tok = len(t.tokens)
            weighted_sum = 0.0
            for k_idx, b_start in enumerate(boundaries):
                b_end = boundaries[k_idx + 1] if k_idx + 1 < len(boundaries) else n_tok
                weighted_sum += seg_advs[k_idx] * max(0, b_end - b_start)
            t.advantage = weighted_sum / max(1, n_tok)

            all_phis.extend(seg_phis)
            (pos_phis if is_correct[idx] else neg_phis).extend(seg_phis)
            group_phis.extend(seg_phis)
            group_rewards.extend([rewards[idx]] * len(seg_phis))
            n_boundaries_total += len(boundaries)
            n_scored_trajs += 1

        # Zero out unscored trajectories cleanly
        for t in group:
            if not getattr(t, "scored", True):
                t.advantage = 0.0
                t.prefix_starts = []
                t.prefix_advantages = []
                t.turn_advantages = []

        # Update lagged EMA coefficient AFTER processing group g (Eq. 7)
        if group_phis:
            if reduce is None:
                coef.update(group_phis, group_rewards)
            else:
                batch_num += sum(p * r for p, r in zip(group_phis, group_rewards))
                batch_den += sum(p * p for p in group_phis)
                batch_pairs += len(group_phis)

    if reduce is not None:
        g_num, g_den, g_pairs = reduce([batch_num, batch_den, float(batch_pairs)])
        if g_pairs > 0:
            coef.update_sums(g_num, g_den)

    elapsed = time.perf_counter() - t0
    stats: dict[str, float] = {
        "cips/coef": float(coef.value),
        "cips/time_s": float(elapsed),
        "cips/fallback_share": n_fallback / max(1, n_scored_trajs),
        "cips/boundaries_mean": n_boundaries_total / max(1, n_scored_trajs - n_fallback),
        "advantage_abs": (
            sum(abs(t.advantage) for g in groups for t in g if getattr(t, "scored", True))
            / max(1, n_scored_trajs)
        ),
    }
    if all_phis:
        phi_mean = sum(all_phis) / len(all_phis)
        phi_std = math.sqrt(sum((p - phi_mean) ** 2 for p in all_phis) / len(all_phis))
        stats["cips/phi_mean"] = phi_mean
        stats["cips/phi_std"] = phi_std
    if pos_phis:
        stats["cips/phi_correct"] = sum(pos_phis) / len(pos_phis)
    if neg_phis:
        stats["cips/phi_incorrect"] = sum(neg_phis) / len(neg_phis)
    if pos_phis and neg_phis:
        stats["cips/sep"] = stats["cips/phi_correct"] - stats["cips/phi_incorrect"]
    return stats
