"""Direct Preference Optimisation (DPO) and its common variants.

Data
----
Rows use the standard conversational preference format, with an explicit or an
implicit prompt:

    {"prompt":   [{"role": "user", "content": "..."}],
     "chosen":   [{"role": "assistant", "content": "...", "reasoning": "..."}],
     "rejected": [{"role": "assistant", "content": "..."}],
     "chat_template_kwargs": {"enable_thinking": false}}           # optional, per row

    {"chosen": [...full conversation...], "rejected": [...full conversation...]}

`chosen` and `rejected` may each be one assistant message, several messages (a
multi-turn continuation) or a plain string (wrapped as one assistant turn). An
assistant turn carries its reasoning in `reasoning` (the OpenAI/vLLM field),
the legacy `reasoning_content`, or inline as a `<think>...</think>` block.
Like vLLM, normalize_messages exposes the trace to the template under both
keys, so templates whose Jinja still reads `reasoning_content` (e.g. Qwen3.5)
render it.

Each side is rendered as a full conversation by the SAME code path as SFT
(`ChatDataset`), with the model's own chat template, so the scored tokens are
exactly the assistant tokens SFT would train on:

  * `data.last_turn_only` scores only the final assistant turn — the usual DPO
    target when the prompt itself contains earlier assistant turns;
  * `data.train_on_reasoning` decides whether reasoning tokens count;
  * per-row `chat_template_kwargs` reach every render, fallbacks included, so a
    dataset can mix thinking and non-thinking rows.

The chosen answer is never truncated: a pair whose chosen side does not fit
`max_seq_length` is dropped. The rejected side is truncated (start kept) when
`dpo.truncate_rejected` is on, which suits degenerate rejected answers such as
repetition loops; otherwise such pairs are dropped too.

Loss
----
Every supported objective is a function of per-sequence scores

    s_b = sum_t a[b, t] * log pi(y_t | y_<t)

where `a` is the scored-token mask, optionally LD-DPO-weighted (1 on the length
both answers share, `ld_alpha` on the longer answer's tail). By the chain rule

    dL / d log pi(y_t) = (dL / d s_b) * a[b, t]

and dL/ds_b is available after a cheap no-grad pass. So the loss runs in two
chunked passes over the sequence, reusing the chunked-CE machinery:

  1. no grad: per-token log-probs, chunk by chunk (never the full [B, S, V]
     logits), for the policy and the reference;
  2. the DPO loss on the small score tensors, differentiated with autograd to
     get per-sequence weights;
  3. with grad: chunk by chunk, backpropagate sum(weight * log pi) and bridge the
     accumulated hidden-state gradient into the backbone's graph.

Peak memory is the chunked-SFT peak, independent of the vocabulary size; no
full-vocabulary quantity (logits, entropy) is ever held for the whole sequence.

Supported `loss_type`s (definitions as in Hugging Face TRL's DPOTrainer):
    sigmoid       DPO, arXiv:2305.18290                 -log sigma(beta * delta)
    hinge         SLiC-HF, arXiv:2305.10425             relu(1 - beta * delta)
    ipo           IPO, arXiv:2310.12036 (per token)     (delta_avg - 1/(2 beta))^2
    robust        rDPO, arXiv:2403.00409 (label_smoothing = flip rate)
    sigmoid_norm  length-normalised DPO                 -log sigma(beta * delta_avg)
where delta = (policy - reference) log-ratio of chosen minus that of rejected.
`sft_weight` adds the mean NLL over chosen tokens (RPO, arXiv:2404.19733).
`sft_scope: edits` restricts that NLL to the chosen tokens where chosen and
rejected differ (a token-level diff of the two answers, ± `sft_edit_window`
tokens): for minimal-edit pairs, whose chosen side is mostly the policy's own
uncorrected text, the anchor then lands on the corrections only.

Packing
-------
`dpo.packing: tree` forwards a micro-batch as one packed row (palingenesis.tree_packing)
instead of [2P, S] padded rows: every pair is a two-leaf prefix trie, so the tokens its
chosen and rejected sides share (the prompt, earlier turns, the common start of the two
answers) are forwarded once, by the policy and by the reference, and nothing is padded.
`varlen` only drops the padding. The scores, the loss and the gradients are those of the
padded rows up to floating-point order (`PackedPairs`); `dpo.micro_tokens` fills the
micro-batches against a budget of packed tokens instead of a fixed number of pairs.
"""

import difflib
import json
import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset

from palingenesis.data import IGNORE_INDEX, ChatDataset, _collate_fn, _Epochs, _shard_then_shuffle
from palingenesis.logits import is_right_padded
from palingenesis.loss import (
    _FUSED_CE_BLOCK,
    _FUSED_CE_WARPS,
    _BackwardBridge,
    _ce_slice_inplace_torch,
    _fused_ce_target_bytes,
    _FusedLinearCEBridge,
    _unwrap_linear_head,
    fused_ce_available,
    precise_cross_entropy,
    shift_labels,
)
from palingenesis.multimodal import forward_kwargs
from palingenesis.tree_packing import PackedRow, PackingError, forward_packed, group_cost, pack_groups

if fused_ce_available():
    from palingenesis.loss import _ce_fwd_bwd_inplace_kernel
else:  # pragma: no cover — CPU-only installs
    _ce_fwd_bwd_inplace_kernel = None

logger = logging.getLogger(__name__)

LOSS_TYPES = ("sigmoid", "hinge", "ipo", "robust", "sigmoid_norm", "prod")
REFERENCE_FREE_LOSS_TYPES = ("prod",)
SFT_SCOPES = ("all", "edits")


# ==============================================================================
# ProD STAGNATION MARGIN (arXiv:2610.19439, NeurIPS 2026)
# ==============================================================================


def _rouge_l_f1(a: list[str], b: list[str], cap: int = 512) -> float:
    """Token-level ROUGE-L F1 between two turns in O(min(|a|, |b|)) memory."""
    if not a or not b:
        return 0.0
    a, b = a[:cap], b[:cap]
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for tok in a:
        curr = [0] * (len(b) + 1)
        for j, btok in enumerate(b, 1):
            curr[j] = prev[j - 1] + 1 if tok == btok else (curr[j - 1] if curr[j - 1] >= prev[j] else prev[j])
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    return (2.0 * lcs) / (len(a) + len(b))


def _normalize_tool_call(call: Any) -> Any:
    if not isinstance(call, dict):
        return call
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    name = fn.get("name", "")
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    return {"name": name, "arguments": args}


def _turn_tokens(message: dict[str, Any]) -> list[str]:
    parts: list[str] = []
    for key in ("reasoning", "reasoning_content"):
        rc = message.get(key)
        if isinstance(rc, str) and rc.strip():
            parts.append(rc)
            break
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content)
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
    tc = message.get("tool_calls")
    if tc:
        norm = [_normalize_tool_call(c) for c in tc] if isinstance(tc, list) else _normalize_tool_call(tc)
        parts.append(json.dumps(norm, sort_keys=True, ensure_ascii=False))
    return " ".join(parts).split()


def trajectory_stagnation(messages: list[dict[str, Any]]) -> float:
    """Mean turn-level stagnation S(tau) in [0, 1] (ProD, arXiv:2610.19439): for each assistant
    turn t >= 1, the maximum ROUGE-L F1 against any earlier assistant turn j < t."""
    turns = [_turn_tokens(m) for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
    if len(turns) <= 1:
        return 0.0
    total = 0.0
    for t in range(1, len(turns)):
        cur = turns[t]
        total += max(_rouge_l_f1(cur, turns[j]) for j in range(t))
    return total / (len(turns) - 1)


def prod_margin(
    chosen: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    *,
    c0: float = 1.0,
    alpha: float = 0.5,
    rejected_correct: bool = False,
) -> float:
    """ProD adaptive margin f(tau_tilde, tau) = c0 * (alpha * max(0, S(rejected) - S(chosen)) + (1 - alpha) * I_fail)."""
    if c0 <= 0.0:
        return 0.0
    gap = max(0.0, trajectory_stagnation(rejected) - trajectory_stagnation(chosen))
    fail = 0.0 if rejected_correct else 1.0
    return float(c0 * (alpha * gap + (1.0 - alpha) * fail))


# ==============================================================================
# DATA
# ==============================================================================


def _as_messages(value: Any, role: str = "assistant") -> list[dict]:
    """A completion as a message list: a string becomes one `role` turn."""
    if value is None:
        return []
    if isinstance(value, str):
        return [{"role": role, "content": value}]
    if isinstance(value, dict):
        return [value]
    return list(value)


def _to_conversations(
    example: dict[str, Any],
    prompt_field: str = "prompt",
    chosen_field: str = "chosen",
    rejected_field: str = "rejected",
) -> tuple[list[dict], list[dict]] | None:
    """(chosen conversation, rejected conversation), or None if the row is unusable.

    Explicit prompt: prompt + chosen / prompt + rejected. Implicit prompt: chosen
    and rejected are already full conversations. A string prompt is one user turn.
    """
    chosen = _as_messages(example.get(chosen_field))
    rejected = _as_messages(example.get(rejected_field))
    if not chosen or not rejected:
        return None
    prompt = _as_messages(example.get(prompt_field), role="user")
    if prompt and _starts_with(chosen, prompt) and _starts_with(rejected, prompt):
        # Both completions already are full conversations that begin with the
        # prompt (e.g. HuggingFaceH4/ultrafeedback_binarized): prepending it again
        # would repeat the user turn.
        return chosen, rejected
    return prompt + chosen, prompt + rejected


def _starts_with(conversation: list[dict], prefix: list[dict]) -> bool:
    def key(message: dict) -> tuple:
        content = message.get("content")
        return message.get("role"), content.strip() if isinstance(content, str) else content

    return len(conversation) > len(prefix) and all(
        isinstance(m, dict) and isinstance(p, dict) and key(m) == key(p) for m, p in zip(conversation, prefix)
    )


class PreferenceDataset(_Epochs, IterableDataset):
    """Preference pairs tokenised exactly as SFT conversations are.

    Yields {"chosen": {input_ids, attention_mask, labels}, "rejected": {...}}.
    """

    def __init__(
        self,
        dataset,
        tokenizer,
        max_seq_length: int,
        *,
        prompt_field: str = "prompt",
        chosen_field: str = "chosen",
        rejected_field: str = "rejected",
        last_turn_only: bool = False,
        train_on_reasoning: bool = True,
        truncate_rejected: bool = True,
        tools_field: str = "tools",
        chat_template_kwargs: dict[str, Any] | None = None,
        prod_c0: float = 0.0,
        prod_alpha: float = 0.5,
        rank: int = 0,
        world_size: int = 1,
        shuffle_buffer: int = 0,
        shuffle_seed: int = 0,
        shuffle: bool = False,
    ):
        self.dataset = dataset
        self.tools_field = tools_field
        self.max_seq_length = max_seq_length
        self.prompt_field = prompt_field
        self.chosen_field = chosen_field
        self.rejected_field = rejected_field
        self.truncate_rejected = truncate_rejected
        self.prod_c0 = float(prod_c0)
        self.prod_alpha = float(prod_alpha)
        self.rank = rank
        self.world_size = world_size
        self.shuffle_buffer = shuffle_buffer
        self.shuffle_seed = shuffle_seed
        self.shuffle = shuffle  # map-style: a new random order every epoch
        # One renderer per side. The rejected one is allowed a very long render so
        # it can be measured and truncated here, instead of being cut by the
        # tokenizer's truncation, which would silently truncate chosen too.
        common = dict(
            messages_field="messages",
            last_turn_only=last_turn_only,
            train_on_reasoning=train_on_reasoning,
            chat_template_kwargs=chat_template_kwargs,
        )
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self._chosen = ChatDataset([], tokenizer, max_seq_length=10**7, **common)
        self._rejected = ChatDataset([], tokenizer, max_seq_length=10**7, **common)
        self.stats = {
            "pairs": 0,
            "dropped_unusable": 0,
            "dropped_chosen_too_long": 0,
            "dropped_rejected_too_long": 0,
            "dropped_identical": 0,
            "rejected_truncated": 0,
            "chosen_scored_tokens": 0,
            "rejected_scored_tokens": 0,
        }

    def __iter__(self):
        dataset = _shard_then_shuffle(
            self.dataset, self.rank, self.world_size, self.shuffle_buffer, self.shuffle_seed, self.shuffle, self.epoch
        )
        for example in dataset:
            pair = self.process(example)
            if pair is not None:
                yield pair

    def process(self, example: dict[str, Any]) -> dict[str, dict[str, torch.Tensor]] | None:
        convs = _to_conversations(example, self.prompt_field, self.chosen_field, self.rejected_field)
        if convs is None:
            self.stats["dropped_unusable"] += 1
            return None
        kwargs = example.get("chat_template_kwargs") or {}
        if isinstance(kwargs, str):
            kwargs = json.loads(kwargs) if kwargs.strip() else {}
        tools = example.get(self.tools_field)
        chosen = self._chosen._process({"messages": convs[0], "chat_template_kwargs": kwargs, "tools": tools})
        rejected = self._rejected._process({"messages": convs[1], "chat_template_kwargs": kwargs, "tools": tools})
        if chosen is None or rejected is None:
            self.stats["dropped_unusable"] += 1
            return None
        if chosen["input_ids"].numel() > self.max_seq_length:
            self.stats["dropped_chosen_too_long"] += 1  # never truncate the reference
            return None
        if rejected["input_ids"].numel() > self.max_seq_length:
            if not self.truncate_rejected:
                self.stats["dropped_rejected_too_long"] += 1
                return None
            if "pixel_values" in rejected:  # cutting tokens could cut an image
                self.stats["dropped_rejected_too_long"] += 1
                return None
            rejected = {k: v[: self.max_seq_length] for k, v in rejected.items()}
            if (rejected["labels"] != IGNORE_INDEX).sum() == 0:
                self.stats["dropped_rejected_too_long"] += 1  # nothing scored survives the cut
                return None
            self.stats["rejected_truncated"] += 1
        if chosen["input_ids"].numel() == rejected["input_ids"].numel() and torch.equal(
            chosen["input_ids"], rejected["input_ids"]
        ):
            self.stats["dropped_identical"] += 1  # no preference to learn
            return None
        weight = example.get("sft_weight")
        if weight is None:
            weight = 1.0
        weight = float(weight)
        if not 0.0 <= weight <= 1.0 or weight != weight:
            raise ValueError(f"sft_weight must be in [0, 1], got {example.get('sft_weight')!r}")
        raw_margin = example.get("margin")
        if raw_margin is not None:
            margin = float(raw_margin)
            if margin != margin:
                raise ValueError(f"margin must be finite, got {raw_margin!r}")
        elif self.prod_c0 > 0.0:
            margin = prod_margin(
                convs[0],
                convs[1],
                c0=self.prod_c0,
                alpha=self.prod_alpha,
                rejected_correct=bool(example.get("rejected_correct", False)),
            )
        else:
            margin = 0.0
        self.stats["pairs"] += 1
        self.stats["chosen_scored_tokens"] += int((chosen["labels"] != IGNORE_INDEX).sum().item())
        self.stats["rejected_scored_tokens"] += int((rejected["labels"] != IGNORE_INDEX).sum().item())
        return {"chosen": chosen, "rejected": rejected, "sft_weight": weight, "margin": margin}


def collate_preferences(batch: list[dict], pad_id: int, pad_to_multiple: int = 1) -> dict[str, torch.Tensor]:
    """Chosen rows first, then rejected, padded together: [2P, S]. One forward
    pass then scores both sides, and row b pairs with row b + P."""
    rows = [pair["chosen"] for pair in batch] + [pair["rejected"] for pair in batch]
    out = _collate_fn(rows, pad_id, pad_to_multiple)
    out["num_pairs"] = torch.tensor(len(batch))
    out["sft_pair_weight"] = torch.tensor([float(pair.get("sft_weight", 1.0)) for pair in batch])
    margins = [float(pair.get("margin", 0.0)) for pair in batch]
    if any(m != 0.0 for m in margins):
        out["pair_margin"] = torch.tensor(margins, dtype=torch.float32)
    return out


def build_preference_dataloader(
    dataset,
    tokenizer,
    data_config,
    dpo_config,
    rank: int,
    world_size: int,
    batch_size: int,
    streaming_shuffle_buffer: int = 0,
    shuffle_seed: int = 0,
    shuffle: bool = False,
):
    """DataLoader over preference pairs: `batch_size` pairs per micro-batch,
    collated as [2 * batch_size, S] (chosen rows first). With `dpo.micro_tokens`
    (packed rows), as many pairs as fit that many packed tokens instead."""
    from torch.utils.data import DataLoader

    pairs = PreferenceDataset(
        dataset,
        tokenizer,
        data_config.max_seq_length,
        prompt_field=dpo_config.prompt_field,
        chosen_field=dpo_config.chosen_field,
        rejected_field=dpo_config.rejected_field,
        last_turn_only=data_config.last_turn_only,
        train_on_reasoning=data_config.train_on_reasoning,
        truncate_rejected=dpo_config.truncate_rejected,
        tools_field=getattr(data_config, "tools_field", "tools"),
        chat_template_kwargs=getattr(data_config, "chat_template_kwargs", None),
        prod_c0=getattr(dpo_config, "prod_c0", 1.0) if dpo_config.loss_type == "prod" else 0.0,
        prod_alpha=getattr(dpo_config, "prod_alpha", 0.5),
        rank=rank,
        world_size=world_size,
        shuffle_buffer=streaming_shuffle_buffer,
        shuffle_seed=shuffle_seed,
        shuffle=shuffle,
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    num_workers = data_config.num_workers
    packing = getattr(dpo_config, "packing", "padded")
    from palingenesis.accelerator import should_pin_memory

    pin = should_pin_memory()
    budget = getattr(dpo_config, "micro_tokens", 0)
    if packing != "padded" and budget > 0:
        return DataLoader(
            PairBatches(pairs, budget, lambda b: collate_preferences(b, pad_id), share=packing == "tree"),
            batch_size=None,
            num_workers=num_workers,
            pin_memory=pin,
            prefetch_factor=2 if num_workers > 0 else None,
        )
    return DataLoader(
        pairs,
        batch_size=batch_size,
        collate_fn=lambda b: collate_preferences(b, pad_id, pad_to_multiple=1 if packing != "padded" else 64),
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=True,
        prefetch_factor=2 if num_workers > 0 else None,
    )


class PairBatches(_Epochs, IterableDataset):
    """Micro-batches of preference pairs filled against a budget of packed tokens (`dpo.micro_tokens`).

    Pairs are taken in the stream's order (the shuffled order: no sorting by length, which would tie a step's
    content to its pairs' sizes) until the next one would pass the budget. A pair costs what it adds to the
    packed row: the tokens of its two-leaf trie under tree packing (its shared prefix once), both sides' tokens
    under varlen. A pair larger than the budget is a micro-batch of its own. The epoch's last micro-batch may
    be smaller. Yields collated batches (DataLoader with batch_size None)."""

    def __init__(self, dataset: PreferenceDataset, budget: int, collate, share: bool = True):
        self.dataset = dataset
        self.budget = budget
        self.collate = collate
        self.share = share

    def set_epoch(self, epoch: int) -> None:
        super().set_epoch(epoch)
        self.dataset.set_epoch(epoch)

    def cost(self, pair: dict) -> int:
        chosen, rejected = pair["chosen"]["input_ids"], pair["rejected"]["input_ids"]
        if not self.share:
            return chosen.numel() + rejected.numel()
        return group_cost([chosen.numpy(), rejected.numpy()])[0]

    def __iter__(self):
        batch, load = [], 0
        for pair in self.dataset:
            cost = self.cost(pair)
            if batch and load + cost > self.budget:
                yield self.collate(batch)
                batch, load = [], 0
            batch.append(pair)
            load += cost
        if batch:
            yield self.collate(batch)


def estimate_preferences(dataset_id, dataset, tokenizer, data_config, dpo_config, world_size: int, batch_size: int):
    """Per-rank micro-batches per epoch of a preference run without a pass over the data.
    A micro-batch is `batch_size` pairs (nothing is packed or mixed), so the run is its row
    count times the share of pairs kept (usable, within max_seq_length, not identical). That
    share is measured on a sample of rows through the real pair processing, post-stratified
    on row size (data_size): pairs are dropped mostly for their length, which the census of
    every row's size predicts, so only the rows near the length limit and drops that length
    does not explain (identical pairs) add sampling error; rows are sampled in rounds until
    that error reaches data_size.target_error()."""
    from palingenesis import data_size

    k = data_size.sample_size()
    loaded = dataset if dataset is not None and not data_size._is_streaming_obj(dataset) else None
    split = getattr(data_config, "dataset_split", "train")
    rows = data_size.count_rows(dataset_id, split, loaded)
    if rows is None:
        raise ValueError(f"the number of rows of {dataset_id} is unknown")
    population = data_size.census(dataset_id, split, loaded)
    pairs = PreferenceDataset(
        [],
        tokenizer,
        data_config.max_seq_length,
        prompt_field=dpo_config.prompt_field,
        chosen_field=dpo_config.chosen_field,
        rejected_field=dpo_config.rejected_field,
        last_turn_only=data_config.last_turn_only,
        train_on_reasoning=data_config.train_on_reasoning,
        truncate_rejected=dpo_config.truncate_rejected,
        tools_field=getattr(data_config, "tools_field", "tools"),
        chat_template_kwargs=getattr(data_config, "chat_template_kwargs", None),
    )
    kept: list[float] = []

    def draw(r):
        return data_size.sample_rows(dataset_id, split, k, data_config.seed + 7919 * r, loaded)

    def evaluate(sample):  # pairs processed once each, as rounds are pooled
        kept.extend(float(pairs.process(row) is not None) for row in sample.rows[len(kept) :])
        rate, error = data_size.stratified_mean(sample, kept, population)
        return rate, error / max(rate, 1e-9)

    # more rounds of rows until the kept share is known to data_size.target_error()
    sample, (rate, relative) = data_size.sequential(draw, evaluate, population=rows)
    error = relative * rate
    per_rank = rows * rate / world_size
    source = data_size.SourceEstimate(
        f"{dataset_id} (preference pairs)", rows, 1.0, rate, [], sample.uniform, [], sample, population, error
    )
    return data_size.StepEstimate(int(per_rank // batch_size), per_rank, per_rank, error / max(rate, 1e-9), [source])


def disable_dropout(model: nn.Module) -> int:
    """Set every dropout probability to 0 (on by default, `dpo.disable_dropout`).

    With dropout the policy's log-probs are noisy while the reference's (eval mode)
    are not, so the implicit reward carries noise and, at initialisation, the
    policy does not even equal the reference. Returns the number of modules changed."""
    changed = 0
    for module in model.modules():
        if isinstance(module, nn.Dropout) and module.p > 0:
            module.p = 0.0
            changed += 1
    return changed


# ==============================================================================
# LOG-PROBABILITIES (chunked, never the full [B, S, V] logits)
# ==============================================================================


def _loss_dtype(hidden: torch.Tensor) -> torch.dtype:
    """Log-softmax precision: at least float32 (bf16 training), and float64 when
    the model itself runs in float64 (used by the exactness tests)."""
    return torch.promote_types(hidden.dtype, torch.float32)


def _resolve_valid_rows(
    flat_labels: torch.Tensor,
    total_rows: int,
    rows: torch.Tensor | None,
    all_valid: bool,
) -> tuple[torch.Tensor | None, bool, int, torch.Tensor]:
    """Return `(rows, all_valid, n_valid, targets)` without calling `nonzero()` when the
    caller already supplied precomputed `rows` or `all_valid=True`."""
    if all_valid:
        return None, True, total_rows, flat_labels
    if rows is not None:
        n_valid = rows.numel()
        return rows, False, n_valid, (flat_labels.index_select(0, rows) if n_valid else flat_labels[:0])
    rows = torch.nonzero(flat_labels != IGNORE_INDEX).flatten()
    n_valid = rows.numel()
    is_all = n_valid == total_rows and n_valid > 0
    targets = flat_labels if is_all else (flat_labels.index_select(0, rows) if n_valid else flat_labels[:0])
    return (None if is_all else rows), is_all, n_valid, targets


def _can_use_fused_head(lm_head: nn.Module) -> tuple[nn.Linear, float, float] | None:
    """Return `(linear, multiplier, softcap)` when `lm_head` can run through the in-place
    fused chunked linear kernel (local, non-FSDP, bias-free Linear or PostProcessedHead)."""
    from torch.distributed._composable.fsdp import FSDPModule

    if isinstance(getattr(lm_head, "head", lm_head), FSDPModule):
        return None
    return _unwrap_linear_head(lm_head)


def _fused_compute_dtype(flat: torch.Tensor) -> torch.dtype:
    if flat.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if flat.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        return flat.dtype
    return torch.float32


def _fused_dpo_chunk_rows(
    n_rows: int,
    vocab: int,
    c_dtype: torch.dtype,
    device: torch.device,
) -> int:
    """VRAM-budgeted chunk size (128-aligned for Tensor Cores), matching `loss._fused_chunked_linear_ce`."""
    elem_bytes = torch.empty((), dtype=c_dtype).element_size()
    raw_rows = _fused_ce_target_bytes(device) // max(vocab * elem_bytes, 1)
    vram_rows = max(128, min(2048, (raw_rows // 128) * 128 or 128))
    return min(vram_rows, max(n_rows, 1))


class _FusedHeadWorkspace:
    """Reusable compute-dtype weight cast and VRAM-budgeted `[chunk_rows, vocab]` logit buffer.

    Shared across DPO's Pass 1 (no-grad policy log-probs) and Pass 2 (weighted log-prob backward)
    so fp32->bf16 weight casting and logit-buffer allocation happen once per micro-batch.
    """

    def __init__(
        self,
        head: nn.Linear,
        multiplier: float,
        softcap: float,
        c_dtype: torch.dtype,
        chunk_rows: int,
        device: torch.device,
    ):
        self.head = head
        self.multiplier = multiplier
        self.softcap = softcap
        self.c_dtype = c_dtype
        self.chunk_rows = chunk_rows
        self.device = device
        vocab = head.weight.shape[0]
        self.w_compute = head.weight.detach().to(c_dtype)
        self.logit_buf = torch.empty((chunk_rows, vocab), device=device, dtype=c_dtype)
        self.loss_buf = torch.empty((chunk_rows,), device=device, dtype=torch.float32)

    def release(self) -> None:
        self.w_compute = None
        self.logit_buf = None
        self.loss_buf = None


@torch.compiler.disable
@torch.no_grad()
def _fused_chunked_linear_logps(
    flat_h: torch.Tensor,
    targets: torch.Tensor,
    rows: torch.Tensor | None,
    all_valid: bool,
    workspace: _FusedHeadWorkspace,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Chunked log π(target) reusing `workspace.logit_buf` and online fp32 LSE (no fp32 logit copy)."""
    n_valid = targets.shape[0]
    vocab = workspace.head.weight.shape[0]
    device = workspace.device
    c_dtype = workspace.c_dtype
    w_compute = workspace.w_compute
    logit_buf = workspace.logit_buf
    loss_buf = workspace.loss_buf
    chunk_rows = workspace.chunk_rows
    run_triton = (
        fused_ce_available()
        and _ce_fwd_bwd_inplace_kernel is not None
        and device.type == "cuda"
        and c_dtype != torch.float64
    )
    valid_logps = torch.empty(n_valid, dtype=out_dtype, device=device)
    for start in range(0, n_valid, chunk_rows):
        end = min(start + chunk_rows, n_valid)
        m = end - start
        h_slice = flat_h[start:end] if all_valid else flat_h.index_select(0, rows[start:end])
        h_c = h_slice if h_slice.dtype == c_dtype else h_slice.to(c_dtype)
        z = logit_buf[:m]
        torch.mm(h_c, w_compute.T, out=z)
        slice_targets = targets[start:end]
        if run_triton:
            # _ce_fwd_bwd_inplace_kernel computes (lse - y_tgt) * inv_scale; inv_scale = -1 gives y_tgt - lse = logp.
            _ce_fwd_bwd_inplace_kernel[(m,)](
                z,
                z.stride(0),
                slice_targets.contiguous(),
                loss_buf,
                loss_buf,
                vocab,
                -1.0,
                workspace.multiplier,
                workspace.softcap if workspace.softcap else 1.0,
                HAS_SOFTCAP=bool(workspace.softcap),
                HAS_WEIGHTS=False,
                COMPUTE_GRAD=False,
                BLOCK=_FUSED_CE_BLOCK,
                num_warps=_FUSED_CE_WARPS,
            )
            valid_logps[start:end].copy_(loss_buf[:m])
        else:
            row_logps = _ce_slice_inplace_torch(
                z,
                slice_targets,
                None,
                -1.0,
                workspace.multiplier,
                workspace.softcap,
                compute_grad=False,
            )
            valid_logps[start:end] = row_logps.to(out_dtype)
    return valid_logps


@torch.compiler.disable
def _fused_chunked_weighted_logp_backward(
    hidden: torch.Tensor,
    flat_h: torch.Tensor,
    targets: torch.Tensor,
    rows: torch.Tensor | None,
    all_valid: bool,
    row_w: torch.Tensor,
    loss_value: torch.Tensor,
    workspace: _FusedHeadWorkspace,
    *,
    in_place_weight_grad: bool = False,
) -> torch.Tensor:
    """In-place fused chunked backward for `sum(row_w * log π(target))` reusing `workspace`.

    Overwrites `workspace.logit_buf[:m]` in-place with `d(sum w_i log π_i)/dz = (-w_i) * (p - one_hot) * dy/dz`
    (exact inv_scale=-1.0 in `_ce_fwd_bwd_inplace_kernel`), avoiding separate `d_logits` and fp32 logit copies,
    and optionally accumulating `dW` in-place into `head.weight.grad` on GA micro-batches 2..N.
    """
    w_param = workspace.head.weight
    want_w = w_param.requires_grad
    n_valid = targets.shape[0]
    vocab, hidden_dim = w_param.shape
    device = workspace.device
    c_dtype = workspace.c_dtype
    w_compute = workspace.w_compute
    logit_buf = workspace.logit_buf
    loss_buf = workspace.loss_buf
    chunk_rows = workspace.chunk_rows

    grad_buffer = torch.empty_like(flat_h) if all_valid else torch.zeros_like(flat_h)
    in_place_w = False
    if want_w:
        w_acc_dtype = torch.float32 if w_param.dtype == torch.float32 else c_dtype
        existing_grad = w_param.grad
        if (
            in_place_weight_grad
            and existing_grad is not None
            and type(w_param.data) is torch.Tensor
            and type(existing_grad) is torch.Tensor
            and not existing_grad.requires_grad
            and not existing_grad.is_sparse
            and existing_grad.device == device
            and existing_grad.dtype == w_acc_dtype
            and existing_grad.shape == (vocab, hidden_dim)
            and existing_grad.is_contiguous()
            and not getattr(w_param, "_backward_hooks", None)
            and not getattr(w_param, "_post_accumulate_grad_hooks", None)
        ):
            grad_w = existing_grad
            in_place_w = True
        else:
            grad_w = torch.zeros((vocab, hidden_dim), device=device, dtype=w_acc_dtype)
    else:
        grad_w = None

    run_triton = (
        fused_ce_available()
        and _ce_fwd_bwd_inplace_kernel is not None
        and device.type == "cuda"
        and c_dtype != torch.float64
    )

    for start in range(0, n_valid, chunk_rows):
        end = min(start + chunk_rows, n_valid)
        m = end - start
        if all_valid:
            h_slice = flat_h[start:end]
        else:
            idx = rows[start:end]
            h_slice = flat_h.index_select(0, idx)
        h_c = h_slice if h_slice.dtype == c_dtype else h_slice.to(c_dtype)
        z = logit_buf[:m]
        torch.mm(h_c, w_compute.T, out=z)

        slice_targets = targets[start:end]
        slice_weights = row_w[start:end]
        if run_triton:
            _ce_fwd_bwd_inplace_kernel[(m,)](
                z,
                z.stride(0),
                slice_targets.contiguous(),
                slice_weights.contiguous(),
                loss_buf,
                vocab,
                -1.0,
                workspace.multiplier,
                workspace.softcap if workspace.softcap else 1.0,
                HAS_SOFTCAP=bool(workspace.softcap),
                HAS_WEIGHTS=True,
                COMPUTE_GRAD=True,
                BLOCK=_FUSED_CE_BLOCK,
                num_warps=_FUSED_CE_WARPS,
            )
        else:
            _ce_slice_inplace_torch(
                z,
                slice_targets,
                slice_weights,
                -1.0,
                workspace.multiplier,
                workspace.softcap,
                compute_grad=True,
            )

        # z now holds d(sum w_i log π_i)/dz in-place
        if all_valid and grad_buffer.dtype == c_dtype:
            torch.mm(z, w_compute, out=grad_buffer[start:end])
        else:
            dh = torch.mm(z, w_compute)
            if dh.dtype != grad_buffer.dtype:
                dh = dh.to(grad_buffer.dtype)
            if all_valid:
                grad_buffer[start:end] = dh
            else:
                grad_buffer.index_copy_(0, idx, dh)
        if want_w:
            if grad_w.dtype == torch.float32 and c_dtype in (torch.bfloat16, torch.float16):
                try:
                    torch.addmm(grad_w, z.T, h_c, out_dtype=torch.float32, out=grad_w)
                except (TypeError, NotImplementedError, RuntimeError):
                    grad_w.add_(torch.mm(z.T, h_c).to(grad_w.dtype))
            elif grad_w.dtype == c_dtype:
                grad_w.addmm_(z.T, h_c)
            else:
                grad_w.add_(torch.mm(z.T, h_c).to(grad_w.dtype))

    accumulated_grad = grad_buffer.reshape(hidden.shape)
    if not want_w:
        return _BackwardBridge.apply(hidden, accumulated_grad, loss_value)
    if in_place_w:
        grad_w_out = None
    else:
        if grad_w.dtype != w_param.dtype:
            grad_w = grad_w.to(w_param.dtype)
        grad_w_out = grad_w
    return _FusedLinearCEBridge.apply(hidden, w_param, accumulated_grad, grad_w_out, loss_value, in_place_w)


@torch.no_grad()
def token_logps(
    hidden: torch.Tensor,
    shifted_labels: torch.Tensor,
    lm_head: nn.Module,
    num_chunks: int = 1,
    *,
    compiled: bool | None = None,
    all_valid: bool = False,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """log pi(y_t | y_<t) at every scored position, 0 elsewhere. [B, S] float32.

    `shifted_labels` must already be shifted (see loss.shift_labels): position t
    holds the token that logits at t predict. Only scored positions (labels !=
    IGNORE_INDEX) are projected through lm_head, using the in-place fused chunked
    linear kernel when available (no fp32 logit copy) and falling back cleanly to
    `precise_cross_entropy` for FSDP2, DTensor, bias or hooked heads."""
    dtype = _loss_dtype(hidden)
    out = torch.zeros(shifted_labels.shape, dtype=dtype, device=hidden.device)
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_labels = shifted_labels.reshape(-1)
    rows, all_valid, n_valid, targets = _resolve_valid_rows(flat_labels, flat_h.shape[0], rows, all_valid)
    if n_valid == 0:
        return out

    unwrapped = _can_use_fused_head(lm_head)
    if unwrapped is not None:
        head_lin, mult, cap = unwrapped
        c_dtype = _fused_compute_dtype(flat_h)
        chunk_rows = _fused_dpo_chunk_rows(n_valid, head_lin.weight.shape[0], c_dtype, flat_h.device)
        ws = _FusedHeadWorkspace(head_lin, mult, cap, c_dtype, chunk_rows, flat_h.device)
        try:
            valid_logps = _fused_chunked_linear_logps(flat_h, targets, rows, all_valid, ws, dtype)
        finally:
            ws.release()
        if all_valid:
            return valid_logps.view_as(out)
        out.reshape(-1).index_copy_(0, rows, valid_logps)
        return out

    slice_rows = max(1, math.ceil(flat_h.shape[0] / max(num_chunks, 1)))
    use_compiled = hidden.is_cuda if compiled is None else compiled
    valid_logps = torch.empty(n_valid, dtype=dtype, device=hidden.device)
    # Single-cast weight when fp32 master weights run under autocast across multiple slices.
    w_cast = None
    starts = range(0, n_valid, slice_rows)
    if (
        len(starts) > 1
        and type(lm_head) is nn.Linear
        and lm_head.bias is None
        and flat_h.device.type == "cuda"
        and torch.is_autocast_enabled("cuda")
    ):
        ac_dtype = torch.get_autocast_dtype("cuda")
        if lm_head.weight.dtype != ac_dtype and flat_h.dtype == ac_dtype:
            w_cast = lm_head.weight.to(ac_dtype)
    for start in starts:
        end = min(start + slice_rows, n_valid)
        h_slice = flat_h[start:end] if all_valid else flat_h.index_select(0, rows[start:end])
        logits = F.linear(h_slice, w_cast) if w_cast is not None else lm_head(h_slice)
        valid_logps[start:end] = -precise_cross_entropy(
            logits, targets[start:end], reduction="none", compiled=use_compiled
        )
        del logits
    if all_valid:
        return valid_logps.view_as(out)
    out.reshape(-1).index_copy_(0, rows, valid_logps)
    return out


def score_weights(shifted_labels: torch.Tensor, num_pairs: int, ld_alpha: float | None = None) -> torch.Tensor:
    """a[b, t]: how much token t counts towards sequence b's score.

    Without LD-DPO this is the scored-token mask. With it (arXiv:2409.06411),
    tokens up to the length both answers of a pair share count fully and the
    longer answer's tail counts `ld_alpha`."""
    mask = (shifted_labels != IGNORE_INDEX).float()
    if ld_alpha is None:
        return mask
    position = mask.cumsum(dim=1)  # 1-based index among scored tokens
    lengths = mask.sum(dim=1)
    shared = torch.minimum(lengths[:num_pairs], lengths[num_pairs:])
    shared = torch.cat([shared, shared]).unsqueeze(1)
    return torch.where(position <= shared, mask, ld_alpha * mask)


def sft_token_mask(
    shifted_labels: torch.Tensor,
    num_pairs: int,
    scope: str = "all",
    window: int = 8,
    pair_weight: torch.Tensor | None = None,
    *,
    shifted_labels_cpu: torch.Tensor | None = None,
) -> torch.Tensor:
    """[2P, S] float mask of the chosen tokens the SFT (RPO) term covers; rejected rows are 0.

    pair_weight: optional [P] per-pair scale of the mask (the rows' `sft_weight` field), so
    a pair with weight 0 takes part in the preference loss but not in the SFT term, e.g. a
    chosen answer written by another model rather than edited from the policy's own.

    scope "all": every scored chosen token. scope "edits": only the scored chosen tokens
    inside a non-equal region of a token-level diff between the pair's chosen and
    rejected answers, widened by `window` scored tokens on each side (a deletion in the
    chosen answer marks the window around its position). Pairs whose answers share no
    tokens get every chosen token, as with "all"."""
    if scope not in SFT_SCOPES:
        raise ValueError(f"unknown dpo.sft_scope {scope!r}; expected one of {SFT_SCOPES}")
    if scope == "all":
        valid = shifted_labels != IGNORE_INDEX
        mask = torch.zeros(shifted_labels.shape, dtype=torch.float32, device=shifted_labels.device)
        mask[:num_pairs] = valid[:num_pairs].float()
        return _scale_pairs(mask, num_pairs, pair_weight)
    labels_cpu = (
        shifted_labels_cpu
        if shifted_labels_cpu is not None and shifted_labels_cpu.device.type == "cpu"
        else shifted_labels.detach().cpu()
    )
    valid_cpu = labels_cpu != IGNORE_INDEX
    mask_cpu = torch.zeros(labels_cpu.shape, dtype=torch.float32)
    for b in range(num_pairs):
        pos = valid_cpu[b].nonzero().squeeze(1)
        chosen = labels_cpu[b][pos].tolist()
        rejected = labels_cpu[b + num_pairs][valid_cpu[b + num_pairs]].tolist()
        keep = torch.zeros(len(chosen), dtype=torch.bool)
        matcher = difflib.SequenceMatcher(None, chosen, rejected, autojunk=False)
        if matcher.find_longest_match(0, len(chosen), 0, len(rejected)).size == 0:
            keep[:] = True
        else:
            for op, i1, i2, _, _ in matcher.get_opcodes():
                if op != "equal":
                    keep[max(0, i1 - window) : min(len(chosen), max(i2, i1 + 1) + window)] = True
        mask_cpu[b, pos[keep]] = 1.0
    device = shifted_labels.device
    mask = mask_cpu.to(device, non_blocking=(device.type == "cuda")) if device.type != "cpu" else mask_cpu
    return _scale_pairs(mask, num_pairs, pair_weight)


def _scale_pairs(mask: torch.Tensor, num_pairs: int, pair_weight: torch.Tensor | None) -> torch.Tensor:
    if pair_weight is not None:
        mask[:num_pairs] *= pair_weight.to(
            device=mask.device, dtype=mask.dtype, non_blocking=(mask.device.type == "cuda")
        ).unsqueeze(1)
    return mask


# ==============================================================================
# PACKED ROWS (dpo.packing: every pair a two-leaf prefix trie, palingenesis.tree_packing)
# ==============================================================================


class PackedPairs:
    """A collated preference micro-batch [2P, S] laid out as one packed row, and its scored terms.

    The row holds every pair's prefix trie (tree: the tokens its chosen and rejected sides share once, then
    the two tails) or the 2P sequences end to end (varlen); no padding either way. The labels, score weights
    and SFT masks stay in the collated [2P, S] layout, so every objective reads them as on padded rows; only
    the hidden states are packed. A scored term (b, t) reads the hidden state at row.positions(b)[t].

    Inside a shared prefix (earlier assistant turns when `data.last_turn_only` is off) both sides score the
    same token from the same hidden state: such terms are computed once (`positions`, `targets`: the U
    distinct (packed position, target) terms; `inverse`: each of the T scored tokens' term) and their
    loss weights summed. The last shared token predicts each side's own next token: two terms.
    """

    def __init__(
        self,
        row: PackedRow,
        valid: torch.Tensor,
        positions: torch.Tensor,
        targets: torch.Tensor,
        inverse: torch.Tensor,
        sequence_tokens: int,
        valid_flat: torch.Tensor | None = None,
    ):
        self.row = row
        self.valid = valid  # [2P, S] bool: the scored tokens (shifted labels)
        self.valid_flat = valid_flat if valid_flat is not None else valid.reshape(-1).nonzero(as_tuple=False).flatten()
        self.positions = positions  # [U] packed position of each distinct term's hidden state
        self.targets = targets  # [U] its target token
        self.inverse = inverse  # [T] the term of each scored token, in valid's row-major order
        self.sequence_tokens = sequence_tokens  # tokens of the 2P sequences (padded rows forward these + padding)

    @classmethod
    def build(
        cls,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        share: bool = True,
        min_saved: int | None = None,
        support=None,
        *,
        device: torch.device | str | None = None,
    ) -> "PackedPairs":
        """input_ids / attention_mask / labels: the collated batch (chosen rows first, right-padded, labels
        unshifted). share: tree (True) or varlen (False). Passing CPU tensors with `device=target_device`
        builds the packed layout purely on CPU with zero GPU->CPU host syncs."""
        if input_ids.shape[0] % 2:
            raise PackingError(f"a preference batch holds chosen and rejected rows, got {input_ids.shape[0]} rows")
        if min_saved is None and support is not None:
            min_saved = support.min_saved
        target_device = torch.device(device) if device is not None else labels.device
        # Run all small index bookkeeping on CPU; when callers pass CPU dataloader tensors directly
        # (with `device=...`), zero GPU->CPU host syncs occur.
        mask_cpu = (
            attention_mask.detach().to(torch.bool)
            if attention_mask.device.type == "cpu"
            else attention_mask.detach().to("cpu", dtype=torch.bool)
        )
        if bool((mask_cpu[:, 1:] & ~mask_cpu[:, :-1]).any()):
            raise PackingError("packed preference pairs need right-padded rows")
        ids_cpu = input_ids.detach() if input_ids.device.type == "cpu" else input_ids.detach().cpu()
        ids = ids_cpu.numpy()
        lengths = mask_cpu.sum(dim=1).tolist()
        num_pairs = ids.shape[0] // 2
        sequences = [ids[b, :n] for b, n in enumerate(lengths)]
        row = pack_groups(sequences, [b % num_pairs for b in range(len(sequences))], share, min_saved=min_saved)
        where = np.zeros(ids.shape, dtype=np.int64)
        for b, n in enumerate(lengths):
            where[b, :n] = row.positions(b)
        labels_cpu = labels.detach() if labels.device.type == "cpu" else labels.detach().cpu()
        shifted_cpu = shift_labels(labels_cpu)
        valid_cpu = shifted_cpu != IGNORE_INDEX
        if bool((valid_cpu & ~mask_cpu).any()):
            raise PackingError("a preference batch scores a token past the end of its row")
        valid_flat_cpu = valid_cpu.reshape(-1).nonzero(as_tuple=False).flatten()
        where_cpu = torch.from_numpy(where)
        terms = torch.stack([where_cpu.reshape(-1)[valid_flat_cpu], shifted_cpu.reshape(-1)[valid_flat_cpu]], dim=1)
        unique, inverse = torch.unique(terms, dim=0, return_inverse=True)
        nb = target_device.type == "cuda"
        return cls(
            row,
            valid_cpu.to(target_device, non_blocking=nb),
            unique[:, 0].to(target_device, non_blocking=nb),
            unique[:, 1].to(target_device, non_blocking=nb),
            inverse.to(target_device, non_blocking=nb),
            int(sum(lengths)),
            valid_flat_cpu.to(target_device, non_blocking=nb),
        )

    @property
    def num_terms(self) -> int:
        return int(self.positions.numel())

    def _term_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        """[1, U, D]: the hidden states the terms read, from the packed row's [1, N, D]."""
        if hidden.shape[0] != 1 or hidden.shape[1] != self.row.num_tokens:
            raise PackingError(f"packed hidden states {tuple(hidden.shape)} for a row of {self.row.num_tokens} tokens")
        return hidden[0].index_select(0, self.positions.to(hidden.device)).unsqueeze(0)

    @torch.no_grad()
    def token_logps(self, hidden: torch.Tensor, lm_head: nn.Module, num_chunks: int = 1) -> torch.Tensor:
        """log pi(y_t | y_<t) at every scored position, 0 elsewhere, [2P, S]: `token_logps` of padded rows."""
        out = torch.zeros(self.valid.shape, dtype=_loss_dtype(hidden), device=hidden.device)
        if self.num_terms:
            logps = token_logps(
                self._term_hidden(hidden), self.targets.unsqueeze(0), lm_head, num_chunks, all_valid=True
            )[0]
            out.reshape(-1).index_copy_(0, self.valid_flat.to(hidden.device), logps[self.inverse.to(hidden.device)])
        return out

    def weighted_backward(
        self,
        hidden: torch.Tensor,
        lm_head: nn.Module,
        weights: torch.Tensor,
        loss_value: torch.Tensor,
        num_chunks: int,
        *,
        in_place_weight_grad: bool = False,
    ) -> torch.Tensor:
        """`_weighted_logp_backward` of padded rows: weights [2P, S] = dL/dlog pi(y_t). A term shared by both
        sides of a pair carries the sum of their weights; the gathered hidden states' gradient flows back into
        the packed row through autograd."""
        if not hidden.requires_grad or not self.num_terms:
            return loss_value
        term_weights = torch.zeros(self.num_terms, dtype=weights.dtype, device=weights.device)
        w_valid = weights.reshape(-1).index_select(0, self.valid_flat.to(weights.device))
        term_weights.index_add_(0, self.inverse.to(weights.device), w_valid)
        term_hidden = self._term_hidden(hidden)
        targets = self.targets.unsqueeze(0)
        return _weighted_logp_backward(
            term_hidden,
            targets,
            lm_head,
            term_weights.unsqueeze(0),
            loss_value,
            num_chunks,
            all_valid=True,
            in_place_weight_grad=in_place_weight_grad,
        )


@torch.no_grad()
def packed_reference_logps(
    ref_model: nn.Module, support, pairs: PackedPairs, lm_head: nn.Module, num_chunks: int = 1
) -> torch.Tensor:
    """Per-token reference log-probs [2P, S] of a packed preference batch (`reference_logps` of padded rows).
    support: tree_packing.prepare_model(ref_model)."""
    hidden = forward_packed(ref_model, support, pairs.row, pairs.valid.device)
    return pairs.token_logps(hidden, lm_head, num_chunks)


# ==============================================================================
# LOSS
# ==============================================================================


def preference_loss(
    policy: torch.Tensor,
    reference: torch.Tensor | None,
    lengths: torch.Tensor,
    *,
    loss_type: str = "sigmoid",
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    margin: torch.Tensor | None = None,
    length_norm: bool = False,
    length_penalty: float = 0.0,
) -> torch.Tensor:
    """Per-pair loss [P] from per-sequence scores [2P] (chosen first).

    `length_norm`: divide each side's (policy - reference) log-ratio by its scored token count for any `loss_type`.
    `length_penalty`: R-DPO (Park et al., ACL 2024, arXiv:2403.19159) margin regularizer subtracting
    `length_penalty * (len_chosen - len_rejected)` inside the preference margin (>0 counters verbosity bias)."""
    policy_c, policy_r = policy.chunk(2)
    len_c, len_r = lengths.clamp(min=1.0).chunk(2)
    m = margin.to(device=policy.device, dtype=policy.dtype) if margin is not None else 0.0
    if length_penalty != 0.0:
        m = m + float(length_penalty) * (len_c - len_r)
    if loss_type == "prod":
        # Progress-Aware Distillation (NeurIPS 2026, arXiv:2610.19439): reference-free length-normalised
        # preference loss with a stagnation-scaled adaptive margin f(rejected, chosen).
        return -F.logsigmoid(beta * (policy_c / len_c - policy_r / len_r) - m)
    ref_c, ref_r = reference.chunk(2)
    if length_norm or loss_type in ("ipo", "sigmoid_norm"):
        delta = (policy_c - ref_c) / len_c - (policy_r - ref_r) / len_r
    else:
        delta = (policy_c - ref_c) - (policy_r - ref_r)
    if loss_type in ("sigmoid", "sigmoid_norm"):
        return -F.logsigmoid(beta * delta - m)
    if loss_type == "hinge":
        return torch.relu(1 - (beta * delta - m))
    if loss_type == "robust":
        # Unbiased estimator under label flips (arXiv:2403.00409): the flipped term
        # is SUBTRACTED.
        z = beta * delta - m
        clean = -(1 - label_smoothing) * F.logsigmoid(z)
        flipped = -label_smoothing * F.logsigmoid(-z)
        return (clean - flipped) / (1 - 2 * label_smoothing)
    if loss_type == "ipo":
        return (delta - 1 / (2 * beta) - m) ** 2
    raise ValueError(f"unknown dpo.loss_type {loss_type!r}; expected one of {LOSS_TYPES}")


_DPO_BASE_METRIC_KEYS = (
    "dpo/loss",
    "rewards/chosen",
    "rewards/rejected",
    "rewards/margins",
    "rewards/accuracies",
    "logps/chosen",
    "logps/rejected",
    "dpo/len_chosen",
    "dpo/len_rejected",
    "dpo/len_diff",
    "dpo/len_ratio",
)
_DPO_SFT_METRIC_KEYS = (*_DPO_BASE_METRIC_KEYS, "dpo/sft_nll")
_DEFERRED_KEYS = "__deferred_keys__"
_DEFERRED_VEC = "__deferred_vec__"


@dataclass
class PreferenceStep:
    """Outcome of one preference micro-step: a loss tensor wired into the
    backbone's graph (call .backward() as for SFT) plus metrics to log."""

    loss: torch.Tensor
    metrics: dict[str, float]
    deferred_metrics: tuple[tuple[str, ...], torch.Tensor] | None = None


def accumulate_dpo_metrics(
    accum: dict[str, Any],
    step: PreferenceStep,
    local_pairs: int,
    local_chosen: int,
) -> None:
    """Weighted-sum one micro-batch's DPO metrics into `accum` without forcing a GPU->CPU sync."""
    if step.deferred_metrics is not None:
        d_keys, d_vec = step.deferred_metrics
        acc_dtype = torch.float64 if d_vec.device.type != "mps" else torch.float32
        vec = d_vec.to(acc_dtype)
        term = vec * float(local_pairs)
        if d_keys[-1] == "dpo/sft_nll" and local_chosen != local_pairs:
            term[-1] = vec[-1] * float(local_chosen)
        if _DEFERRED_VEC in accum:
            accum[_DEFERRED_VEC] = accum[_DEFERRED_VEC] + term
        else:
            accum[_DEFERRED_KEYS] = d_keys
            accum[_DEFERRED_VEC] = term
    for k, v in step.metrics.items():
        w = local_chosen if k == "dpo/sft_nll" else local_pairs
        accum[k] = accum.get(k, 0.0) + v * w


def finalize_dpo_metrics(
    accum: dict[str, Any],
    total_pairs: int,
    total_chosen: int,
    device: torch.device,
    is_distributed: bool = False,
) -> dict[str, float]:
    """Reduce and materialize accumulated DPO metrics in a single device->host transfer."""
    dev = torch.device(device)
    acc_dtype = torch.float64 if dev.type != "mps" else torch.float32
    host_keys = sorted(k for k in accum if k not in (_DEFERRED_KEYS, _DEFERRED_VEC))
    d_keys = accum.get(_DEFERRED_KEYS, ())
    d_vec = accum.get(_DEFERRED_VEC)
    keys = list(d_keys) + host_keys
    if not keys:
        return {}
    if d_vec is not None and host_keys:
        host_t = torch.tensor([accum[k] for k in host_keys], device=dev, dtype=acc_dtype)
        num = torch.cat([d_vec.to(device=dev, dtype=acc_dtype), host_t])
    elif d_vec is not None:
        num = d_vec.to(device=dev, dtype=acc_dtype)
    else:
        num = torch.tensor([accum[k] for k in host_keys], device=dev, dtype=acc_dtype)
    den = torch.tensor(
        [float(total_chosen) if k == "dpo/sft_nll" else float(total_pairs) for k in keys],
        device=dev,
        dtype=acc_dtype,
    )
    if is_distributed:
        dist.all_reduce(num, op=dist.ReduceOp.SUM)
        dist.all_reduce(den, op=dist.ReduceOp.SUM)
    vals = (num / den.clamp_min(1.0)).tolist()
    return {f"train/{k}": float(v) for k, v in zip(keys, vals)}


def _frozen_linear_head(lm_head: nn.Module):
    """Return the unwrapped `Head` when `lm_head` is a local, frozen, bias-free linear head (LoRA)."""
    from torch.distributed._composable.fsdp import FSDPModule

    if isinstance(getattr(lm_head, "head", lm_head), FSDPModule):
        return None
    from palingenesis.opd.fused_rkl import unwrap

    linear = unwrap(lm_head)
    if linear is None or linear.weight.requires_grad or hasattr(linear.weight, "to_local"):
        return None
    return linear


def _frozen_head_logps_and_unit_grad(
    flat_h: torch.Tensor,
    targets: torch.Tensor,
    head,
    num_chunks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass (log π(targets), d(log π)/dh) for a frozen linear head (2 head GEMMs instead of 3)."""
    from palingenesis.opd.losses import SLICE_ELEMENTS
    from palingenesis.rl.losses import _linear_logps_and_unit_grad

    compute_dtype = flat_h.dtype
    if flat_h.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
        compute_dtype = torch.get_autocast_dtype("cuda")
    w_eff = head.weight.detach().to(compute_dtype)
    h_eff = flat_h.detach().to(compute_dtype)
    rows = max(
        1, min(math.ceil(max(flat_h.shape[0], 1) / max(num_chunks, 1)), max(1, SLICE_ELEMENTS // w_eff.shape[0]))
    )
    lp, _, dh_unit = _linear_logps_and_unit_grad(h_eff, targets, head, w_eff, rows, entropy=False)
    return lp, dh_unit


def preference_step(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    lm_head: nn.Module,
    ref_logps: torch.Tensor | None,
    num_pairs: int,
    *,
    loss_type: str = "sigmoid",
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    ld_alpha: float | None = None,
    sft_weight: float = 0.0,
    pair_denom: float | None = None,
    chosen_token_denom: float | None = None,
    num_chunks: int = 1,
    sft_scope: str = "all",
    sft_edit_window: int = 8,
    sft_pair_weight: torch.Tensor | None = None,
    pair_margin: torch.Tensor | None = None,
    packed: PackedPairs | None = None,
    length_norm: bool = False,
    length_penalty: float = 0.0,
    rows: torch.Tensor | None = None,
    all_valid: bool = False,
    shifted_labels_cpu: torch.Tensor | None = None,
    in_place_weight_grad: bool = False,
    defer_metrics: bool = False,
) -> PreferenceStep:
    """The DPO loss for one micro-batch, via two chunked passes (see module doc).

    hidden:     [2P, S, D] policy hidden states (graph attached), chosen rows first
    labels:     [2P, S] UNshifted labels, as the data pipeline emits them
    ref_logps:  [2P, S] reference per-token log-probs from `token_logps`
    pair_denom: normaliser of the summed pair losses; defaults to P. Set it to
                (global pairs) * (grad-accum steps) so micro-batches and ranks
                average exactly as SFT's valid-token denominator does.
    chosen_token_denom: normaliser of the SFT term (defaults to the local tokens it covers).
    sft_scope / sft_edit_window: which chosen tokens the SFT term covers (`sft_token_mask`).
    sft_pair_weight: optional [P] per-pair scale of the SFT term (the rows' `sft_weight`).
    packed:     the batch's packed layout (dpo.packing): `hidden` is then the packed row's
                [1, N, D], and ref_logps come from `packed_reference_logps`. Labels, weights
                and every objective stay in the [2P, S] layout.
    rows / all_valid: optional precomputed flat valid-token indices (e.g. from CPU labels)
                for padded rows, avoiding per-micro-batch GPU `nonzero()` syncs.
    shifted_labels_cpu: optional CPU copy of `shift_labels(labels)` for `sft_scope="edits"`.
    in_place_weight_grad: accumulate `dW` directly into `lm_head.weight.grad` on GA 2..N
                (only safe when `loss.backward()` uses unit `grad_output` and no DDP/FSDP).
    defer_metrics: keep step metrics as a 1D device tensor on `deferred_metrics` instead of
                calling `.tolist()` on every micro-batch (see `accumulate_dpo_metrics`).
    """
    shifted = shift_labels(labels)
    a = score_weights(shifted, num_pairs, ld_alpha)
    lengths = a.sum(dim=1)
    dtype = _loss_dtype(hidden)

    # Resolve padded valid-token indices once for both Pass 1 (logps) and Pass 2 (backward).
    r_rows: torch.Tensor | None = None
    r_all_valid = False
    r_n_valid = 0
    r_targets: torch.Tensor | None = None
    flat_h: torch.Tensor | None = None
    if packed is None:
        flat_h = hidden.detach().reshape(-1, hidden.shape[-1])
        r_rows, r_all_valid, r_n_valid, r_targets = _resolve_valid_rows(
            shifted.reshape(-1), flat_h.shape[0], rows, all_valid
        )

    frozen_head = _frozen_linear_head(lm_head) if hidden.requires_grad else None
    frozen_cache = None  # holds (dh_unit, rows_or_term_hidden, ...) when the head is frozen (2 GEMMs total)
    fused_ws: _FusedHeadWorkspace | None = None
    fused_term_hidden: torch.Tensor | None = None
    fused_flat_term_h: torch.Tensor | None = None

    try:
        if frozen_head is not None:
            if packed is None:
                policy_logps = torch.zeros(shifted.shape, dtype=dtype, device=hidden.device)
                if r_n_valid > 0:
                    h_val = flat_h if r_all_valid else flat_h.index_select(0, r_rows)
                    lp_val, dh_unit = _frozen_head_logps_and_unit_grad(h_val, r_targets, frozen_head, num_chunks)
                    if r_all_valid:
                        policy_logps = lp_val.to(dtype).view_as(policy_logps)
                    else:
                        policy_logps.reshape(-1).index_copy_(0, r_rows, lp_val.to(dtype))
                    frozen_cache = ("padded", dh_unit, None if r_all_valid else r_rows)
                else:
                    frozen_cache = ("empty", None, None)
            else:
                policy_logps = torch.zeros(packed.valid.shape, dtype=dtype, device=hidden.device)
                if packed.num_terms:
                    term_hidden = packed._term_hidden(hidden)
                    lp_u, dh_unit = _frozen_head_logps_and_unit_grad(
                        term_hidden.detach().reshape(-1, hidden.shape[-1]), packed.targets, frozen_head, num_chunks
                    )
                    policy_logps.reshape(-1).index_copy_(
                        0, packed.valid_flat.to(hidden.device), lp_u.to(dtype)[packed.inverse.to(hidden.device)]
                    )
                    frozen_cache = ("packed", dh_unit, term_hidden)
                else:
                    frozen_cache = ("empty", None, None)
        else:
            unwrapped = _can_use_fused_head(lm_head)
            if unwrapped is not None:
                head_lin, mult, cap = unwrapped
                if packed is None:
                    policy_logps = torch.zeros(shifted.shape, dtype=dtype, device=hidden.device)
                    if r_n_valid > 0:
                        c_dtype = _fused_compute_dtype(flat_h)
                        chunk_rows = _fused_dpo_chunk_rows(r_n_valid, head_lin.weight.shape[0], c_dtype, flat_h.device)
                        fused_ws = _FusedHeadWorkspace(head_lin, mult, cap, c_dtype, chunk_rows, flat_h.device)
                        valid_logps = _fused_chunked_linear_logps(
                            flat_h, r_targets, r_rows, r_all_valid, fused_ws, dtype
                        )
                        if r_all_valid:
                            policy_logps = valid_logps.view_as(policy_logps)
                        else:
                            policy_logps.reshape(-1).index_copy_(0, r_rows, valid_logps)
                else:
                    policy_logps = torch.zeros(packed.valid.shape, dtype=dtype, device=hidden.device)
                    if packed.num_terms:
                        fused_term_hidden = packed._term_hidden(hidden)
                        fused_flat_term_h = fused_term_hidden.detach().reshape(-1, hidden.shape[-1])
                        c_dtype = _fused_compute_dtype(fused_flat_term_h)
                        chunk_rows = _fused_dpo_chunk_rows(
                            packed.num_terms, head_lin.weight.shape[0], c_dtype, fused_flat_term_h.device
                        )
                        fused_ws = _FusedHeadWorkspace(
                            head_lin, mult, cap, c_dtype, chunk_rows, fused_flat_term_h.device
                        )
                        lp_u = _fused_chunked_linear_logps(
                            fused_flat_term_h, packed.targets, None, True, fused_ws, dtype
                        )
                        policy_logps.reshape(-1).index_copy_(
                            0, packed.valid_flat.to(hidden.device), lp_u[packed.inverse.to(hidden.device)]
                        )
            elif packed is None:
                policy_logps = token_logps(
                    hidden.detach(), shifted, lm_head, num_chunks, rows=r_rows, all_valid=r_all_valid
                )
            else:
                policy_logps = packed.token_logps(hidden.detach(), lm_head, num_chunks)

        pair_denom = float(pair_denom if pair_denom is not None else num_pairs)
        scores = (policy_logps * a).sum(dim=1).requires_grad_(True)
        ref_scores = (ref_logps * a).sum(dim=1) if ref_logps is not None else torch.zeros_like(scores)
        per_pair = preference_loss(
            scores,
            ref_scores,
            lengths,
            loss_type=loss_type,
            beta=beta,
            label_smoothing=label_smoothing,
            margin=pair_margin,
            length_norm=length_norm,
            length_penalty=length_penalty,
        )
        dpo_loss = per_pair.sum() / pair_denom
        (grad_scores,) = torch.autograd.grad(dpo_loss, scores)
        weights = grad_scores.unsqueeze(1) * a  # dL/dlog pi(y_t) for every token

        chosen_mask = (
            sft_token_mask(
                shifted,
                num_pairs,
                sft_scope,
                sft_edit_window,
                sft_pair_weight,
                shifted_labels_cpu=shifted_labels_cpu,
            ).to(a.dtype)
            if sft_weight
            else torch.zeros_like(a)
        )
        sft_value = torch.zeros((), device=hidden.device)
        if sft_weight:
            denom = float(chosen_token_denom if chosen_token_denom is not None else max(chosen_mask.sum().item(), 1.0))
            sft_value = -(policy_logps * chosen_mask).sum() / denom
            weights = weights - (sft_weight / denom) * chosen_mask  # d(-mean logp)/dlog pi

        total = dpo_loss.detach() + sft_weight * sft_value
        if frozen_cache is not None:
            kind, dh_unit, extra = frozen_cache
            if kind == "empty":
                loss = _BackwardBridge.apply(hidden, torch.zeros_like(hidden), total)
            elif kind == "padded":
                calc_dtype = torch.promote_types(dh_unit.dtype, torch.float32)
                flat_w = weights.reshape(-1)
                row_w = flat_w if extra is None else flat_w.index_select(0, extra)
                grad_val = (dh_unit.to(calc_dtype) * row_w[:, None].to(calc_dtype)).to(hidden.dtype)
                if extra is None:
                    grad_buf = grad_val.reshape(hidden.shape)
                else:
                    grad_buf = torch.zeros(
                        hidden.shape[0] * hidden.shape[1], hidden.shape[2], dtype=hidden.dtype, device=hidden.device
                    )
                    grad_buf.index_copy_(0, extra, grad_val)
                    grad_buf = grad_buf.reshape(hidden.shape)
                loss = _BackwardBridge.apply(hidden, grad_buf, total)
            else:  # packed
                term_hidden = extra
                term_weights = torch.zeros(packed.num_terms, dtype=weights.dtype, device=weights.device)
                w_valid = weights.reshape(-1).index_select(0, packed.valid_flat.to(weights.device))
                term_weights.index_add_(0, packed.inverse.to(weights.device), w_valid)
                calc_dtype = torch.promote_types(dh_unit.dtype, torch.float32)
                grad_term = (dh_unit.to(calc_dtype) * term_weights[:, None].to(calc_dtype)).to(hidden.dtype)
                loss = _BackwardBridge.apply(term_hidden, grad_term.reshape(term_hidden.shape), total)
        elif fused_ws is not None:
            if not hidden.requires_grad:
                loss = total
            elif packed is None:
                flat_w = weights.reshape(-1)
                row_w = flat_w if r_all_valid else flat_w.index_select(0, r_rows)
                loss = _fused_chunked_weighted_logp_backward(
                    hidden,
                    flat_h,
                    r_targets,
                    r_rows,
                    r_all_valid,
                    row_w,
                    total,
                    fused_ws,
                    in_place_weight_grad=in_place_weight_grad,
                )
            else:
                term_weights = torch.zeros(packed.num_terms, dtype=weights.dtype, device=weights.device)
                w_valid = weights.reshape(-1).index_select(0, packed.valid_flat.to(weights.device))
                term_weights.index_add_(0, packed.inverse.to(weights.device), w_valid)
                loss = _fused_chunked_weighted_logp_backward(
                    fused_term_hidden,
                    fused_flat_term_h,
                    packed.targets,
                    None,
                    True,
                    term_weights,
                    total,
                    fused_ws,
                    in_place_weight_grad=in_place_weight_grad,
                )
        elif packed is None:
            loss = _weighted_logp_backward(
                hidden,
                shifted,
                lm_head,
                weights,
                total,
                num_chunks,
                rows=r_rows,
                all_valid=r_all_valid,
                in_place_weight_grad=in_place_weight_grad,
            )
        else:
            loss = packed.weighted_backward(
                hidden, lm_head, weights, total, num_chunks, in_place_weight_grad=in_place_weight_grad
            )
    finally:
        if fused_ws is not None:
            fused_ws.release()

    with torch.no_grad():
        if loss_type == "prod":
            rewards = beta * (scores.detach() / lengths.clamp(min=1.0))
        else:
            rewards = beta * (scores.detach() - ref_scores)
        r_c, r_r = rewards.chunk(2)
        logps_c, logps_r = scores.detach().chunk(2)
        len_c, len_r = lengths.detach().chunk(2)
        stats_dtype = dpo_loss.dtype
        len_c_mean = len_c.mean().to(stats_dtype)
        len_r_mean = len_r.mean().to(stats_dtype)
        stats_tensors = [
            dpo_loss.detach().to(stats_dtype) * (pair_denom / max(num_pairs, 1)),
            r_c.mean().to(stats_dtype),
            r_r.mean().to(stats_dtype),
            (r_c - r_r).mean().to(stats_dtype),
            (r_c > r_r).to(stats_dtype).mean(),
            logps_c.mean().to(stats_dtype),
            logps_r.mean().to(stats_dtype),
            len_c_mean,
            len_r_mean,
            (len_c - len_r).mean().to(stats_dtype),
            len_c_mean / len_r_mean.clamp(min=1.0),
        ]
        if sft_weight:
            local_chosen = chosen_mask.sum().clamp(min=1.0)
            stats_tensors.append((-(policy_logps * chosen_mask).sum() / local_chosen).to(stats_dtype))
            stat_keys = _DPO_SFT_METRIC_KEYS
        else:
            stat_keys = _DPO_BASE_METRIC_KEYS
        stats_vec = torch.stack(stats_tensors)
        if defer_metrics:
            metrics: dict[str, float] = {}
            deferred_metrics: tuple[tuple[str, ...], torch.Tensor] | None = (stat_keys, stats_vec)
        else:
            vals = stats_vec.tolist()
            metrics = dict(zip(stat_keys, vals))
            deferred_metrics = None
        if packed is not None:  # tokens forwarded per token of the pairs' sequences (1 = nothing shared)
            metrics["dpo/forwarded_share"] = packed.row.num_tokens / max(packed.sequence_tokens, 1)
    return PreferenceStep(loss=loss, metrics=metrics, deferred_metrics=deferred_metrics)


def _weighted_logp_backward(
    hidden: torch.Tensor,
    shifted_labels: torch.Tensor,
    lm_head: nn.Module,
    weights: torch.Tensor,
    loss_value: torch.Tensor,
    num_chunks: int,
    *,
    compiled: bool | None = None,
    all_valid: bool = False,
    rows: torch.Tensor | None = None,
    in_place_weight_grad: bool = False,
) -> torch.Tensor:
    """Backpropagate sum(weights * log pi) chunk by chunk and bridge the summed
    hidden-state gradient into the backbone's graph (as chunked CE does).

    Because weights[b, t] = dL/dlog pi(y_t), the gradient this produces is dL/dθ.
    The returned tensor carries `loss_value` for logging. Only scored positions
    are projected through lm_head."""
    if not hidden.requires_grad:
        return loss_value
    from torch.distributed._composable.fsdp import FSDPModule

    fsdp_head = getattr(lm_head, "head", lm_head)
    fsdp_enabled = isinstance(fsdp_head, FSDPModule)
    flat_h = hidden.detach().reshape(-1, hidden.shape[-1])
    flat_labels = shifted_labels.reshape(-1)
    flat_w = weights.reshape(-1)
    rows, all_valid, n_valid, targets = _resolve_valid_rows(flat_labels, flat_h.shape[0], rows, all_valid)
    if n_valid == 0:
        return _BackwardBridge.apply(hidden, torch.zeros_like(hidden), loss_value)
    row_w = flat_w if all_valid else flat_w.index_select(0, rows)

    if not fsdp_enabled:
        unwrapped = _unwrap_linear_head(lm_head)
        if unwrapped is not None:
            head_lin, mult, cap = unwrapped
            c_dtype = _fused_compute_dtype(flat_h)
            chunk_rows = _fused_dpo_chunk_rows(n_valid, head_lin.weight.shape[0], c_dtype, flat_h.device)
            ws = _FusedHeadWorkspace(head_lin, mult, cap, c_dtype, chunk_rows, flat_h.device)
            try:
                return _fused_chunked_weighted_logp_backward(
                    hidden,
                    flat_h,
                    targets,
                    rows,
                    all_valid,
                    row_w,
                    loss_value,
                    ws,
                    in_place_weight_grad=in_place_weight_grad,
                )
            finally:
                ws.release()

    slice_rows = max(1, math.ceil(flat_h.shape[0] / max(num_chunks, 1)))
    use_compiled = hidden.is_cuda if compiled is None else compiled
    grad_buffer = torch.empty_like(flat_h) if all_valid else torch.zeros_like(flat_h)

    if fsdp_enabled:
        fsdp_head.set_reshard_after_forward(False)
        fsdp_head.set_reshard_after_backward(False)
        fsdp_head.set_requires_gradient_sync(False, recurse=False)

    starts = range(0, n_valid, slice_rows)
    w_cast = w_leaf = None
    if (
        not fsdp_enabled
        and len(starts) > 1
        and type(lm_head) is nn.Linear
        and lm_head.bias is None
        and lm_head.weight.requires_grad
        and flat_h.device.type == "cuda"
        and torch.is_autocast_enabled("cuda")
    ):
        ac_dtype = torch.get_autocast_dtype("cuda")
        if lm_head.weight.dtype != ac_dtype and flat_h.dtype == ac_dtype:
            w_cast = lm_head.weight.to(ac_dtype)
            w_leaf = w_cast.detach().requires_grad_(True)

    for start in starts:
        end = min(start + slice_rows, n_valid)
        if all_valid:
            h_slice = flat_h[start:end].detach().requires_grad_(True)
        else:
            idx = rows[start:end]
            h_slice = flat_h.index_select(0, idx).requires_grad_(True)
        if fsdp_enabled and start == starts[-1]:
            fsdp_head.set_requires_gradient_sync(True, recurse=False)
        logits = F.linear(h_slice, w_leaf) if w_leaf is not None else lm_head(h_slice)
        ce = precise_cross_entropy(logits, targets[start:end], reduction="none", compiled=use_compiled)
        surrogate = -(ce * row_w[start:end].to(ce.dtype)).sum()
        surrogate.backward()
        if all_valid:
            grad_buffer[start:end] = h_slice.grad
        else:
            grad_buffer.index_copy_(0, idx, h_slice.grad)
        del logits

    if w_cast is not None and w_leaf.grad is not None:
        w_cast.backward(w_leaf.grad)
    if fsdp_enabled:
        fsdp_head.set_reshard_after_forward(True)
        fsdp_head.set_reshard_after_backward(True)
        fsdp_head.set_requires_gradient_sync(True, recurse=False)
        fsdp_head.reshard()
    return _BackwardBridge.apply(hidden, grad_buffer.reshape(hidden.shape), loss_value)


@torch.no_grad()
def reference_logps(
    ref_model: nn.Module,
    get_hidden,
    get_lm_head,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    labels: torch.Tensor,
    num_chunks: int = 1,
    forward_kwargs: dict | None = None,
    *,
    rows: torch.Tensor | None = None,
    all_valid: bool = False,
) -> torch.Tensor:
    """Per-token reference log-probs [2P, S] for a collated preference batch. `forward_kwargs`: the
    batch's images (palingenesis.multimodal.forward_kwargs)."""
    hidden = get_hidden(ref_model, input_ids, attention_mask, **(forward_kwargs or {}))
    return token_logps(hidden, shift_labels(labels), get_lm_head(ref_model), num_chunks, rows=rows, all_valid=all_valid)


# ==============================================================================
# EVALUATION
# ==============================================================================


class PreferenceEvaluator:
    """DPO metrics on a fixed set of held-out pairs.

    The reference model never changes, so its sequence scores are computed once,
    on the first call, and reused; later evaluations run the policy only."""

    def __init__(
        self,
        batches: list[dict[str, torch.Tensor]],
        *,
        loss_type: str,
        beta: float,
        label_smoothing: float,
        ld_alpha: float | None,
        num_chunks_for,
        length_norm: bool = False,
        length_penalty: float = 0.0,
    ):
        self.batches = batches
        self.loss_type = loss_type
        self.beta = beta
        self.label_smoothing = label_smoothing
        self.ld_alpha = ld_alpha
        self.length_norm = length_norm
        self.length_penalty = length_penalty
        self.num_chunks_for = num_chunks_for  # tokens -> loss chunks
        self._ref_scores: list[torch.Tensor] | None = None

    def _scores(self, model, get_hidden, lm_head, batch, device):
        dev = torch.device(device)
        nb = dev.type == "cuda"
        ids = batch["input_ids"].to(dev, non_blocking=nb)
        raw_mask = batch["attention_mask"]
        mask = (
            None if (raw_mask.device.type == "cpu" and is_right_padded(raw_mask)) else raw_mask.to(dev, non_blocking=nb)
        )
        raw_labels = batch["labels"]
        rows = None
        all_valid = False
        if raw_labels.device.type == "cpu":
            cpu_valid = shift_labels(raw_labels).reshape(-1) != IGNORE_INDEX
            if bool(cpu_valid.all()):
                all_valid = True
            else:
                rows = torch.nonzero(cpu_valid).flatten().to(dev, non_blocking=nb)
        shifted = shift_labels(raw_labels.to(dev, non_blocking=nb))
        num_pairs = ids.shape[0] // 2
        images = {k: v.to(dev, non_blocking=nb) for k, v in forward_kwargs(batch, {}).items()}
        hidden = get_hidden(model, ids, mask, **images)
        logps = token_logps(hidden, shifted, lm_head, self.num_chunks_for(ids.numel()), rows=rows, all_valid=all_valid)
        a = score_weights(shifted, num_pairs, self.ld_alpha)
        return (logps * a).sum(dim=1), a.sum(dim=1)

    @torch.no_grad()
    def evaluate(
        self, model, ref_model, get_hidden, get_lm_head, device, dtype, autocast: bool, ref_ctx=None
    ) -> dict[str, float]:
        import contextlib

        was_training = model.training
        model.eval()
        with torch.amp.autocast("cuda", dtype=dtype, enabled=autocast):
            ref_free = self.loss_type in REFERENCE_FREE_LOSS_TYPES or ref_model is None
            if self._ref_scores is None:
                if ref_free:
                    self._ref_scores = [None] * len(self.batches)
                else:
                    with ref_ctx() if ref_ctx is not None else contextlib.nullcontext():
                        self._ref_scores = [
                            self._scores(ref_model, get_hidden, get_lm_head(ref_model), b, device)[0]
                            for b in self.batches
                        ]
            losses, chosen, rejected, correct, len_diffs = [], [], [], [], []
            for batch, ref in zip(self.batches, self._ref_scores):
                policy, lengths = self._scores(model, get_hidden, get_lm_head(model), batch, device)
                len_c, len_r = lengths.chunk(2)
                len_diffs.append(len_c - len_r)
                margin = batch.get("pair_margin")
                losses.append(
                    preference_loss(
                        policy,
                        ref,
                        lengths,
                        loss_type=self.loss_type,
                        beta=self.beta,
                        label_smoothing=self.label_smoothing,
                        margin=margin,
                        length_norm=self.length_norm,
                        length_penalty=self.length_penalty,
                    )
                )
                if self.loss_type == "prod":
                    r_c, r_r = (self.beta * (policy / lengths.clamp(min=1.0))).chunk(2)
                else:
                    r_c, r_r = (self.beta * (policy - ref)).chunk(2)
                chosen.append(r_c)
                rejected.append(r_r)
                correct.append((r_c > r_r).float())
        if was_training:
            model.train()
        r_c, r_r = torch.cat(chosen), torch.cat(rejected)
        self.pair_losses = torch.cat(losses).tolist()  # for the error of the mean, and of its change
        return {
            "eval/loss": float(torch.cat(losses).mean()),
            "eval/rewards/chosen": float(r_c.mean()),
            "eval/rewards/rejected": float(r_r.mean()),
            "eval/rewards/margins": float((r_c - r_r).mean()),
            "eval/rewards/accuracies": float(torch.cat(correct).mean()),
            "eval/dpo/len_diff": float(torch.cat(len_diffs).mean()),
        }
