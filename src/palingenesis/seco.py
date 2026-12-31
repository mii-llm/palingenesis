"""SeCO / SpaCO: chunk-wise training on sequences of any length.

Idea from "Training Long-Context LLMs Efficiently via Chunk-wise Optimization"
(Li et al., arXiv:2505.16710); ChunkFlow (Yuan et al., arXiv:2503.02356) describes
the same scheme, with short sequences packed into chunks and the last chunk's
activations kept. The sequence is split into k chunks; only ONE
chunk's activations are alive at a time, so activation memory is set by the
chunk size, not by the sequence length. What grows with the sequence is only
the cache (attention K/V) and, during the backward sweep, its gradient.

  Stage 1  no grad: run chunks 1..k-1 in order through the model with a cache and
           keep, per chunk, its checkpoint: the K/V it appends to full-attention
           layers, and the state every bounded-state layer starts it from. The
           last chunk is not run here: nothing reads what it would write.
  Stage 2  for i = k..1: rebuild chunk i's cache from grad-carrying leaves of
           those checkpoints, recompute the chunk with grad, and backpropagate its
           loss plus the relay terms <out, leaf.grad>: the gradient that later
           chunks sent into what this chunk produced. Chunks run in reverse, so
           every such gradient is complete when its chunk is recomputed.

Every cache layer is one of two kinds, whatever the architecture:

  append-only    full attention (`DynamicLayer`): the K/V grows by one slab per
                 chunk. Slabs are stored once and their gradients accumulate.
  bounded state  sliding-window / chunked attention, linear attention (Gated
                 DeltaNet, ...), short convolutions (LFM2, ...): the layer's
                 whole state at each chunk boundary is snapshotted and treated as
                 a Markov state, with the gradient relayed boundary to boundary.
  (hybrid layers have both parts and get both treatments.)

This follows the installed transformers' own cache classes, so every model
that uses them (Llama, Mistral, Qwen2/3, Qwen3.5, Qwen3-Next, Gemma 2/3, LFM2,
GPT-OSS, ...) is covered without per-model code. Static, quantized and indexed
caches raise.

SeCO visits every chunk: exact gradients (tested equal to full backprop) for
an extra no-grad forward of all chunks but the last (none for a sequence of one
chunk). SpaCO visits t = `budget` random chunks, after a stage 1 over all k
(it reports the loss of the chunks it skips from there): relayed
gradients are scaled by k/t as in the paper, and so is each visited chunk's
loss. The paper's pseudocode leaves the loss unscaled, which we measured to
give E[g] = (t/k) * grad; with it scaled, E[g] ~= grad (measured scale
0.92-0.99, cosine 0.98-0.9999 at k=5, t=1-4). SpaCO is an estimate, not exact.

The one assumption is that the model's cached, chunked forward equals its full
forward. That holds for most transformers implementations but not all (we
measured Bamba, Jamba, Mamba and RecurrentGemma to differ), so
`verify_chunked_forward` checks it on the actual model; the trainer runs it
before the first step. Randomness (dropout, router jitter) is replayed: each
chunk's RNG state is saved in stage 1 and restored for its recomputation, so
gradients stay exact in train mode.

Rows may be right-padded (padding only follows real tokens, and causality keeps
it inert).

Packed rows (`position_ids` restarting at 0 at every document, data.packing) are
taken apart again, so documents share nothing but the optimizer step: a document
longer than a chunk runs as its own chunk sequence; shorter ones run in batches of
right-padded rows, similar lengths together, of at most `chunk_size` padded tokens
each, in one forward and backward (a sequence of one chunk). Every document is then
a row of its own from position 0 with a fresh cache: no attention across documents
and no state carried over, whatever the layers are, with no kernel support needed.
The gradient equals the sum of the documents' own full backpropagations.
"""

import contextlib
import contextvars
import logging
import math
import random
import threading
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import cache_utils as cu

from palingenesis.logits import output_head, verify_output_head
from palingenesis.loss import chunked_cross_entropy_loss, shift_labels, shift_weights
from palingenesis.loss import repeat_unlikelihood as _repeat_unlikelihood
from palingenesis.moe import routing_active, sync_routing, token_window
from palingenesis.seco_attention import (
    KVStore,
    attention_cache_active,
    cached_causal_attention,
    cached_varlen_causal_attention,
    check_host_budget,
    chunk_attention,
    reset_host_budget,
)

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100

# transformers >= 5.15 keeps linear-attention states in dicts keyed by state
# index and passes only the NEW tokens to update_conv_state; earlier 5.x keeps
# one tensor per state and passes the already-assembled conv window.
_DICT_STATES = isinstance(cu.LinearAttentionLayer().conv_states, dict)

# Cache layer classes this module understands (any subclass of these that
# overrides their update logic is rejected: its semantics are unknown).
_APPEND_ONLY = (cu.DynamicLayer,)
_BOUNDED = tuple(
    c
    for c in (
        getattr(cu, "DynamicSlidingWindowLayer", None),
        cu.LinearAttentionLayer,
        getattr(cu, "LinearAttentionAndSlidingWindowAttentionLayer", None),
    )
    if c is not None
)
_HYBRID = tuple(c for c in (getattr(cu, "LinearAttentionAndFullAttentionLayer", None),) if c is not None)
_KV = ("keys", "values")
# Per-chunk bookkeeping set on cache layers by this module, not model state.
_TRANSIENT = ("_store_ctx", "_chunk_kv")


# ── attention for chunk-vs-prefix queries ──────────────────────────────────────
# A chunk's queries attend to a longer prefix (q_len < kv_len). HF's sdpa path
# then builds an explicit [q, kv] mask, and with a mask it expands grouped K/V
# heads to all query heads (repeat_kv) and saves the copies for backward: O(kv x
# query heads) per layer, which dominated SeCO's memory at long lengths. While
# SeCO runs, models configured for sdpa use this path instead: no mask for plain
# causal layers, lower-right causal bias and native GQA in SDPA's efficient
# kernels. Anything else (sliding windows, sinks, padding masks, position bias)
# goes through HF's own sdpa unchanged.


class _ThreadLocalDict:
    """Per-thread dict proxy so concurrent threads (e.g. async TraceTrainer teacher scoring + student
    training) never race on SeCO's active KV-store map or cached causal biases."""

    def __init__(self) -> None:
        self._tls = threading.local()

    def _d(self) -> dict:
        d = getattr(self._tls, "data", None)
        if d is None:
            d = {}
            self._tls.data = d
        return d

    def __getitem__(self, key):
        return self._d()[key]

    def __setitem__(self, key, value) -> None:
        self._d()[key] = value

    def __delitem__(self, key) -> None:
        del self._d()[key]

    def __contains__(self, key) -> bool:
        return key in self._d()

    def __len__(self) -> int:
        return len(self._d())

    def __bool__(self) -> bool:
        return bool(self._d())

    def get(self, key, default=None):
        return self._d().get(key, default)

    def clear(self) -> None:
        self._d().clear()

    def pop(self, key, *args):
        return self._d().pop(key, *args)

    def items(self):
        return self._d().items()


_ATTN = "palingenesis_seco_sdpa"
_REGISTERED = False
# Lower-right causal biases, created per chunk OUTSIDE the layers: the CausalBias
# tensor subclass cannot be constructed inside selective activation
# checkpointing (its dispatch mode intercepts the construction).
_BIASES: dict[tuple[int, int], object] = _ThreadLocalDict()  # type: ignore[assignment]
# Full-attention layers served from a KVStore in the current forward:
# layer_idx -> (store, prefix length, block size). Filled by the layers' update().
_ACTIVE: dict[int, tuple[KVStore, int, int]] = _ThreadLocalDict()  # type: ignore[assignment]
KV_BLOCK = 8192  # prefix tokens per attention block (bounds per-block memory and transfers)


# Set by the training loop around a packed forward whose rows were flattened with
# cu_seq_lens (packing.PackedBatch), or that carries a packed row (tree_packing.PackedRow):
# the attention layers run variable-length flash attention over the documents (or the
# tree's paths), so the [L, L] block-diagonal mask transformers would build from
# position_ids (1 GiB at 32k tokens, and a memory-efficient kernel doing L^2 work over
# the whole packed row) is not needed.
PACKED_VARLEN: contextvars.ContextVar[bool] = contextvars.ContextVar("pgs_packed_varlen", default=False)


def _mask(*args, **kwargs):
    from transformers.masking_utils import causal_mask_function, sdpa_mask

    if PACKED_VARLEN.get():
        return None
    plain_causal = (
        kwargs.get("mask_function") is causal_mask_function
        and kwargs.get("attention_mask") is None
        and not kwargs.get("kv_offset")
        and kwargs.get("local_size") is None
        and kwargs.get("allow_is_causal_skip", True)
    )
    return None if plain_causal else sdpa_mask(*args, **kwargs)


def _to_blhd(out: torch.Tensor) -> torch.Tensor:
    out = out.transpose(1, 2)
    return out if out.is_contiguous() else out.contiguous()


def _use_cached_attn(module) -> bool:
    if getattr(module, "sliding_window", None) is not None:
        return False
    cfg = getattr(module, "config", None)
    if cfg is not None and getattr(cfg, "attn_logit_softcapping", None) is not None:
        return False
    if getattr(module, "_pgs_cache_attn", False):
        return True
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return False
    return attention_cache_active()


def _varlen_attention(query, key, value, cu_seqlens, max_len, scaling, *, use_cache: bool = False):
    """Causal attention within each packed document of a flattened [1, H, L, D] row: the
    flash kernel's variable-length form (cu_seqlens), grouped K/V heads natively. Each
    document attends only to itself, with no mask; the cost is the sum of the documents'
    squared lengths instead of the row's. None when the flash kernel does not apply."""
    if query.is_cuda and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
    head = query.shape[-1]
    if not (
        query.is_cuda
        and query.shape[0] == 1
        and query.dtype in (torch.float16, torch.bfloat16)
        and head % 8 == 0
        and head <= 256
        and key.shape[-1] == value.shape[-1] == head
    ):
        return None
    q, k, v = (t[0].transpose(0, 1) for t in (query, key, value))  # [L, heads, D]
    q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
    cu = (
        cu_seqlens
        if (cu_seqlens.device == q.device and cu_seqlens.dtype == torch.int32)
        else cu_seqlens.to(device=q.device, dtype=torch.int32)
    )
    if max_len is None:
        max_len = int((cu[1:] - cu[:-1]).max())
    elif isinstance(max_len, torch.Tensor):
        max_len = int(max_len.item())
    if use_cache:
        scale = float(scaling) if scaling is not None else 1.0 / math.sqrt(head)
        out = cached_varlen_causal_attention(q, k, v, cu, int(max_len), scale)
    else:
        out = torch.ops.aten._flash_attention_forward(
            q, k, v, cu, cu, max_len, max_len, 0.0, True, False, scale=scaling
        )[0]
    return out.unsqueeze(0)  # [1, L, heads, D]: the layout attention interfaces return


_ATTN_HELPERS: tuple | None = None


def _attn_helpers():
    global _ATTN_HELPERS
    if _ATTN_HELPERS is None:
        from torch.nn.attention.bias import causal_lower_right
        from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

        _ATTN_HELPERS = (causal_lower_right, repeat_kv, sdpa_attention_forward)
    return _ATTN_HELPERS


def _attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    causal_lower_right, repeat_kv, sdpa_attention_forward = _attn_helpers()

    packed = kwargs.get("pgs_packed")
    if packed is not None:  # a packed row (palingenesis.tree_packing): varlen documents or a prefix tree
        from palingenesis.tree_packing import packed_attention

        return packed_attention(module, query, key, value, packed, scaling, dropout, kwargs), None
    q_len, kv_len = query.shape[2], key.shape[2]
    causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
    special = any(kwargs.get(k) is not None for k in ("position_bias", "s_aux", "sinks"))
    cache_attn = _use_cached_attn(module)
    cu_seqlens = kwargs.get("cu_seq_lens_q")
    # packed documents of a flattened row (cu_seq_lens from packing.PackedBatch): variable-length
    # flash attention is exactly the packed block-diagonal causal mask, with or without the mask
    # built (it is not, under PACKED_VARLEN), and activation checkpointing's recompute replays the
    # same arguments, so forward and recompute take the same path
    if cu_seqlens is not None and causal and not special and not dropout and q_len == kv_len:
        out = _varlen_attention(
            query, key, value, cu_seqlens, kwargs.get("max_length_q"), scaling, use_cache=cache_attn
        )
        if out is not None:
            return out, None
    entry = _ACTIVE.get(getattr(module, "layer_idx", None)) if _ACTIVE else None
    if entry is not None:
        store, prefix, block = entry
        if query.is_cuda and torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
            query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
        if attention_mask is None and causal and not special and not dropout:
            out = chunk_attention(query, key, value, store, prefix, scaling, block)
            return _to_blhd(out), None
        # Anything else: materialise the prefix (exactly the previous behaviour),
        # routing its gradient into the store's buffer.
        if prefix:
            pk, pv = store.load(0, prefix)
            if torch.is_grad_enabled() and store.has_gradients():
                pk, pv = pk.requires_grad_(True), pv.requires_grad_(True)
                pk.register_hook(lambda g, _s=store, _p=prefix: _s.add_grad_k(0, _p, g))
                pv.register_hook(lambda g, _s=store, _p=prefix: _s.add_grad_v(0, _p, g))
            key, value = torch.cat([pk, key], dim=-2), torch.cat([pv, value], dim=-2)
            kv_len = key.shape[2]
    if attention_mask is not None or not causal or special or q_len == 1:
        if query.is_cuda and torch.is_autocast_enabled("cuda"):  # see below: one dtype, a fused kernel
            dtype = torch.get_autocast_dtype("cuda")
            query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
        )
    # Under autocast, RoPE's fp32 cos/sin promote q/k to fp32 while v stays bf16.
    # The CausalBias dispatcher picks its kernel BEFORE autocast casts anything, and
    # with fp32 inputs it rules out flash and materialises the [q, kv] scores. Cast
    # to the autocast dtype here so the flash kernel (lower-right causal + GQA) runs.
    if query.is_cuda and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
    flash_capable = (
        query.is_cuda and query.dtype in (torch.float16, torch.bfloat16) and key.shape[-1] == value.shape[-1] <= 256
    )
    if cache_attn and flash_capable and q_len == kv_len and not dropout and query.shape[-1] % 8 == 0:
        scale = float(scaling) if scaling is not None else 1.0 / math.sqrt(query.shape[-1])
        out = cached_causal_attention(query, key, value, scale)
        return _to_blhd(out), None
    if flash_capable and q_len == kv_len and not dropout and query.shape[-1] > 128 and query.shape[-1] % 8 == 0:
        # Plain causal self-attention: the flash kernel itself, grouped K/V heads natively.
        # SDPA's dispatcher rules flash out for some shapes it supports (Qwen3.5: head_dim 256
        # with grouped K/V) and picks the memory-efficient kernel, measured 3x slower at 32k.
        # Standard head_dim <= 128 runs through F.scaled_dot_product_attention below so
        # torch.compile and selective activation checkpointing see the native flash op without
        # extra transpose/contiguous copies.
        out = chunk_attention(query, key, value, None, 0, scaling, KV_BLOCK)
        return _to_blhd(out), None
    extra = {}
    if key.shape[1] != query.shape[1]:
        if flash_capable:
            extra["enable_gqa"] = True
        else:  # the other kernels need matching head counts
            key = repeat_kv(key, query.shape[1] // key.shape[1])
            value = repeat_kv(value, query.shape[1] // value.shape[1])
    bias = None
    if q_len != kv_len:
        bias = _BIASES.get((q_len, kv_len))
        if bias is None:
            try:
                bias = causal_lower_right(q_len, kv_len)
            except RuntimeError:  # e.g. inside selective checkpointing: explicit mask
                bias = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).tril(kv_len - q_len)
    out = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, attn_mask=bias, dropout_p=dropout, scale=scaling, is_causal=q_len == kv_len, **extra
    )
    return _to_blhd(out), None


def use_chunk_attention(model: nn.Module) -> bool:
    """Route an sdpa-configured model's attention through `_attention` for good (training).

    Under bf16 autocast with fp32 weights, RoPE's fp32 cos/sin promote q and k to fp32
    while v stays bf16; SDPA then rules out its fused kernels and materializes the
    [L, L] scores (31 GiB for 32k tokens on Qwen3.5). `_attention` casts q/k/v to the
    autocast dtype first, so the flash kernel runs; anything it does not handle goes to
    transformers' sdpa unchanged. Returns whether the model was rerouted."""
    global _REGISTERED
    from transformers import AttentionInterface, PretrainedConfig
    from transformers.masking_utils import AttentionMaskInterface

    if not _REGISTERED:
        AttentionInterface.register(_ATTN, _attention)
        AttentionMaskInterface.register(_ATTN, _mask)
        _REGISTERED = True
    rerouted = False
    for m in model.modules():
        cfg = getattr(m, "config", None)
        if isinstance(cfg, PretrainedConfig) and cfg._attn_implementation == "sdpa":
            cfg._attn_implementation_internal = _ATTN
            rerouted = True
    return rerouted


@contextmanager
def _chunk_attention(model: nn.Module):
    """Route sdpa-configured attention through `_attention` for the duration."""
    global _REGISTERED
    from transformers import AttentionInterface, PretrainedConfig
    from transformers.masking_utils import AttentionMaskInterface

    if not _REGISTERED:
        AttentionInterface.register(_ATTN, _attention)
        AttentionMaskInterface.register(_ATTN, _mask)
        _REGISTERED = True
    configs = {
        id(m.config): m.config for m in model.modules() if isinstance(getattr(m, "config", None), PretrainedConfig)
    }
    original = {key: cfg._attn_implementation for key, cfg in configs.items()}
    try:
        for key, cfg in configs.items():
            if original[key] == "sdpa":
                cfg._attn_implementation_internal = _ATTN
        yield
    finally:
        for key, cfg in configs.items():
            cfg._attn_implementation_internal = original[key]


@dataclass
class ChunkwiseResult:
    """`loss` is the summed CE over all scored tokens divided by the loss
    denominator — the value a full forward with that denominator would give."""

    loss: float
    num_chunks: int
    backpropagated: int
    # unlikelihood terms (data.repeat_unlikelihood / stop_unlikelihood), one entry per term: sum of p(target) over
    # its targets, and their count
    unlikely_p: tuple = ()
    unlikely_n: tuple = ()
    # packed rows: padding tokens run in the batched forwards of the short documents
    padding: int = 0
    # deferred GPU loss tensor when defer_sync=True (avoids a per-microbatch GPU sync in _sweep)
    loss_tensor: torch.Tensor | None = None


def seco_forward_backward(model, input_ids, labels, *, chunk_size: int = 4096, **kwargs) -> ChunkwiseResult:
    """SeCO: exact gradients, activations of one chunk at a time."""
    return chunkwise_forward_backward(model, input_ids, labels, chunk_size=chunk_size, budget=None, **kwargs)


def spaco_forward_backward(
    model, input_ids, labels, *, chunk_size: int = 4096, budget: int = 8, **kwargs
) -> ChunkwiseResult:
    """SpaCO: backpropagate `budget` random chunks (a stochastic gradient estimate)."""
    return chunkwise_forward_backward(model, input_ids, labels, chunk_size=chunk_size, budget=budget, **kwargs)


def chunkwise_forward_backward(
    model: nn.Module, input_ids: torch.Tensor, labels: torch.Tensor, **kwargs
) -> ChunkwiseResult:
    """Accumulate d(loss)/d(params) into `.grad`, chunk by chunk; the caller must
    NOT call `.backward()` afterwards. See `_chunkwise` for the arguments."""
    from palingenesis.compat import require_tested_transformers
    from palingenesis.fast_gated_deltanet import patched as fast_gated_deltanet

    require_tested_transformers("SeCO (memory.seco)")  # before the model's attention is patched
    # Gated DeltaNet layers continue a chunk from the cached conv context without copying the chunk
    # (palingenesis.fast_gated_deltanet; only on the transformers source it was made from)
    with _chunk_attention(model), differentiable_decode(model), fast_gated_deltanet(model):
        return _chunkwise(model, input_ids, labels, **kwargs)


@contextmanager
def differentiable_decode(model: nn.Module):
    """One-token cached forwards through kernels that backpropagate, for the duration.

    transformers' linear-attention layers (Gated DeltaNet: Qwen3.5, Qwen3-Next, ...)
    switch to decode kernels when a cached forward gets a single token: fla's
    fused_recurrent (its backward raises) and causal-conv1d's update (no autograd:
    gradients would silently stop there). A chunk of one token happens in chunk-wise
    training (a sequence one token past a multiple of the chunk size, adjacent
    branch points). Route them to the layer's chunk kernel, which handles any length,
    and to the model's own torch convolution update."""
    import sys

    patched = []
    for module in model.modules():
        if "recurrent_gated_delta_rule" in module.__dict__ and "chunk_gated_delta_rule" in module.__dict__:
            patched.append((module, "recurrent_gated_delta_rule", module.recurrent_gated_delta_rule))
            module.recurrent_gated_delta_rule = module.chunk_gated_delta_rule
        torch_update = getattr(sys.modules.get(type(module).__module__), "torch_causal_conv1d_update", None)
        if "causal_conv1d_update" in module.__dict__ and torch_update is not None:
            patched.append((module, "causal_conv1d_update", module.causal_conv1d_update))
            module.causal_conv1d_update = torch_update
    try:
        yield
    finally:
        for module, name, original in patched:
            setattr(module, name, original)


def _chunkwise(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int,
    budget: int | None = None,
    loss_denom: float | None = None,
    num_loss_chunks=None,
    rng: random.Random | None = None,
    kv_offload: bool = False,
    unlikely: list | None = None,
    loss_fn=None,
    stable_softmax: bool = False,
    position_ids: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    compiled_loss: bool = False,
    labels_cpu: torch.Tensor | None = None,
    defer_sync: bool = False,
) -> ChunkwiseResult:
    """Accumulate d(loss)/d(params) into `.grad`, chunk by chunk; the caller must
    NOT call `.backward()` afterwards.

    input_ids:  [B, S]; rows may be right-padded.
    labels:     [B, S] aligned with input_ids (the data-pipeline convention);
                shifted here for next-token prediction.
    budget:     None = SeCO (exact); an int < number of chunks = SpaCO.
    loss_denom: normaliser of the summed CE (default: number of scored tokens);
                the trainer passes global valid tokens x grad-accum steps.
    num_loss_chunks: tokens -> number of lm_head chunks (bounds logits memory).
    kv_offload: keep full-attention K/V (and recurrent start states) in pinned CPU
                memory, streamed to the GPU block by block. Exact; costs transfers.
    unlikely:   [(targets, weight)]: targets [B, S] like labels (unshifted), token ids whose probability is
                pushed down by weight * -log(1 - p) / loss_denom; IGNORE_INDEX elsewhere (data.repeat_unlikelihood,
                data.stop_unlikelihood).
    loss_fn:    replaces the chunk's cross-entropy: loss_fn(hidden [B, L, H], lo, hi, denom) -> the chunk's
                loss divided by denom, with the head's gradients already accumulated (off-policy
                distillation: palingenesis.distill.Distiller.seco_loss_fn). Packed rows: called per document,
                hidden [1, L, H], with lo and hi counted in the flattened batch [1, B * S].
    stable_softmax: the chunk's cross-entropy from palingenesis.stable_softmax (train.stable_softmax).
    position_ids: [B, S] of packed rows, restarting at 0 at every document (data.packing): every document
                is trained on its own (module doc). Exact SeCO only.
    weights:    [B, S] per-token loss weights aligned with the labels (data.turn_scaling, the observation loss),
                shifted here like them; they scale each token's cross-entropy (not a loss_fn's: distillation
                weighs its own targets).
    """
    backbone, lm_head = _backbone(model), _lm_head(model)
    if getattr(backbone, "gradient_checkpointing", False) and backbone.training:
        raise RuntimeError(
            "SeCO needs the cache during training, which HF gradient checkpointing disables. "
            "Use palingenesis activation checkpointing (train.gradient_checkpointing) instead."
        )
    if budget is not None and budget < 1:
        raise ValueError(f"SpaCO budget must be >= 1 (got {budget})")
    if position_ids is not None and budget is not None:
        raise ValueError("SpaCO (budget) does not support packed rows (position_ids)")
    if position_ids is not None and routing_active():
        # the balancing losses need every token's routing before the first backward, and the
        # documents run one after the other, each with its own backward
        raise NotImplementedError(
            "SeCO on packed rows does not support MoE router balancing: set data.packing: false or moe.balance: false."
        )
    shifted = shift_labels(labels, position_ids)
    shifted_cpu = shift_labels(labels_cpu, None) if (labels_cpu is not None and position_ids is None) else None
    shifted_weights = shift_weights(weights) if weights is not None else None
    if loss_denom is not None:
        denom = float(loss_denom)
    elif shifted_cpu is not None:
        denom = float(max((shifted_cpu != IGNORE_INDEX).sum().item(), 1))
    else:
        denom = float(max((shifted != IGNORE_INDEX).sum().item(), 1))
    loss_chunks = num_loss_chunks or (lambda n: 1)

    # positions kept (a term that is off stays None), so the statistics line up with the caller's list
    terms = [(shift_labels(t, position_ids) if t is not None and w > 0 else None, w) for t, w in (unlikely or [])]
    stats = [[0.0, 0, 0.0] for _ in terms]  # per term: sum of p, targets, the term's value (kept out of the logged CE)

    def chunk_loss_of(view, spans=None, cpu_shifted=None):
        """The chunk loss of one sweep's rows. view(t): their part of a [B, S] tensor (shifted labels,
        unlikelihood targets). spans: per row, (its first token in loss_fn's coordinates, its length),
        when the rows are documents of packed rows; None: the rows are the batch's own."""
        # The trained positions of these rows, found once (on CPU when labels_cpu was provided, so the GPU
        # is never waited on) instead of by every chunk's loss; pre-sorted by column so each chunk slices in
        # O(log N) via searchsorted instead of scanning the full sequence every chunk.
        trained_rows = trained_cols = None
        if loss_fn is None:
            src = cpu_shifted if cpu_shifted is not None else view(shifted)
            trained = torch.nonzero(src != IGNORE_INDEX)
            if trained.device.type != "cpu":
                trained = trained.cpu()
            if trained.shape[0] > 0 and src.shape[0] > 1:
                order_idx = torch.argsort(trained[:, 1], stable=True)
                trained = trained[order_idx]
            trained_rows = trained[:, 0].contiguous()
            trained_cols = trained[:, 1].contiguous()

        def chunk_rows(lo: int, hi: int, device) -> torch.Tensor:
            a = int(torch.searchsorted(trained_cols, lo, right=False))
            b = int(torch.searchsorted(trained_cols, hi, right=False))
            flat = trained_rows[a:b] * (hi - lo) + (trained_cols[a:b] - lo)
            if device.type == "cuda":
                from palingenesis.accelerator import should_pin_memory

                if should_pin_memory(device):
                    return flat.pin_memory().to(device, non_blocking=True)
                return flat.to(device, non_blocking=True)
            return flat.to(device)

        def chunk_loss(hidden, lo, hi, weight=1.0, with_repeat=True):
            # The weight goes into the denominator: chunked CE computes lm_head's
            # gradients inside this call, so scaling the returned loss would miss them.
            if loss_fn is None:
                loss = chunked_cross_entropy_loss(
                    hidden,
                    view(shifted)[:, lo:hi],
                    lm_head,
                    num_chunks=loss_chunks(hidden.shape[0] * hidden.shape[1]),
                    global_valid_tokens=denom / weight,
                    weights=view(shifted_weights)[:, lo:hi] if shifted_weights is not None else None,
                    stable=stable_softmax,
                    compiled=compiled_loss,
                    rows=chunk_rows(lo, hi, hidden.device),
                )
            elif spans is None:
                loss = loss_fn(hidden, lo, hi, denom / weight)
            else:
                loss = hidden.new_zeros(())
                for row, (first, length) in enumerate(spans):
                    end = min(hi, length)
                    if end > lo:
                        loss = loss + loss_fn(
                            hidden[row : row + 1, : end - lo], first + lo, first + end, denom / weight
                        )
            if with_repeat:
                for (targets, w), st in zip(terms, stats):
                    if targets is None:
                        continue
                    loss = loss + _repeat_unlikelihood(hidden, view(targets)[:, lo:hi], lm_head, w * weight / denom, st)
            return loss

        return chunk_loss

    # K/V are cached in the autocast dtype: attention consumes them in that dtype
    # anyway (autocast casts its inputs), so this matches the full forward exactly
    # while halving the cache and its gradient (RoPE otherwise promotes k to fp32).
    cast = torch.get_autocast_dtype("cuda") if input_ids.is_cuda and torch.is_autocast_enabled("cuda") else None

    def sweep(ids, chunk_loss):
        return _sweep(
            backbone,
            ids,
            chunk_loss,
            chunk_size=chunk_size,
            budget=budget,
            rng=rng,
            kv_offload=kv_offload,
            cast=cast,
            defer_sync=defer_sync,
        )

    padding = 0
    loss_tensor = None
    if position_ids is None:
        logged, k, backpropagated = sweep(input_ids, chunk_loss_of(lambda t: t, cpu_shifted=shifted_cpu))
        if torch.is_tensor(logged):
            loss_tensor, logged = logged, 0.0
    else:
        # Tokens after a document's last scored position reach no loss (causality): they are not run.
        # A loss_fn's positions are its own: every document is kept whole.
        scored = torch.ones_like(shifted, dtype=torch.bool) if loss_fn is not None else shifted != IGNORE_INDEX
        for targets, _ in terms:
            if targets is not None:
                scored = scored | (targets != IGNORE_INDEX)
        chains, groups = _packed_plan(position_ids, scored, chunk_size)
        width = input_ids.shape[1]
        logged, k, backpropagated = 0.0, 0, 0
        for row, lo, hi in chains:  # a document longer than a chunk: its own chunk sequence

            def view(t, row=row, lo=lo, hi=hi):
                return t[row : row + 1, lo:hi]

            out = sweep(view(input_ids), chunk_loss_of(view, [(row * width + lo, hi - lo)]))
            if torch.is_tensor(out[0]):
                loss_tensor = out[0] if loss_tensor is None else loss_tensor + out[0]
            else:
                logged = logged + out[0]
            k, backpropagated = k + out[1], backpropagated + out[2]
        for docs in groups:  # shorter documents: the right-padded rows of one forward

            def view(t, docs=docs):
                return _rows(t, docs)

            ids = _rows(input_ids, docs, pad=0)
            out = sweep(ids, chunk_loss_of(view, [(row * width + lo, hi - lo) for row, lo, hi in docs]))
            if torch.is_tensor(out[0]):
                loss_tensor = out[0] if loss_tensor is None else loss_tensor + out[0]
            else:
                logged = logged + out[0]
            k, backpropagated = k + out[1], backpropagated + out[2]
            padding += ids.numel() - sum(hi - lo for _, lo, hi in docs)
    _ACTIVE.clear()
    sparse = backpropagated < k
    unlikely_offset = 0.0 if sparse else sum(st[2] for st in stats)
    if loss_tensor is not None:
        if unlikely_offset:
            loss_tensor = loss_tensor - unlikely_offset
        return ChunkwiseResult(
            loss=0.0,
            num_chunks=k,
            backpropagated=backpropagated,
            unlikely_p=tuple(st[0] for st in stats),
            unlikely_n=tuple(st[1] for st in stats),
            padding=padding,
            loss_tensor=loss_tensor,
        )
    return ChunkwiseResult(
        loss=logged - unlikely_offset,
        num_chunks=k,
        backpropagated=backpropagated,
        unlikely_p=tuple(st[0] for st in stats),
        unlikely_n=tuple(st[1] for st in stats),
        padding=padding,
    )


def _packed_plan(position_ids: torch.Tensor, scored: torch.Tensor, chunk_size: int):
    """The documents (row, lo, hi) of packed rows, each cut after its last scored position (a document
    without one is dropped: the collator's padding, among others), as (chains, groups): the documents
    longer than a chunk, and batches of the others, longest first, of at most `chunk_size` padded
    tokens each (rows x the longest row), so a batch holds no more activations than a chunk."""
    position_ids, scored = position_ids.cpu(), scored.cpu()
    chains, short = [], []
    for row in range(position_ids.shape[0]):
        starts = torch.nonzero(position_ids[row] == 0).flatten().tolist()
        if not starts or starts[0] != 0:
            starts = [0, *starts]
        for lo, hi in zip(starts, [*starts[1:], position_ids.shape[1]]):
            last = torch.nonzero(scored[row, lo:hi]).flatten()
            if last.numel():
                doc = (row, lo, lo + int(last[-1]) + 1)
                (chains if doc[2] - lo > chunk_size else short).append(doc)
    short.sort(key=lambda doc: doc[2] - doc[1], reverse=True)
    groups: list[list[tuple[int, int, int]]] = []
    for doc in short:
        if groups and (len(groups[-1]) + 1) * (groups[-1][0][2] - groups[-1][0][1]) <= chunk_size:
            groups[-1].append(doc)
        else:
            groups.append([doc])
    return chains, groups


def _rows(t: torch.Tensor, docs: list[tuple[int, int, int]], pad: int = IGNORE_INDEX) -> torch.Tensor:
    """The documents (row, lo, hi) of a [B, S] tensor as right-padded rows [len(docs), longest]."""
    out = t.new_full((len(docs), max(hi - lo for _, lo, hi in docs)), pad)
    for i, (row, lo, hi) in enumerate(docs):
        out[i, : hi - lo] = t[row, lo:hi]
    return out


def _sweep(
    backbone: nn.Module,
    input_ids: torch.Tensor,
    chunk_loss,
    *,
    chunk_size: int,
    budget: int | None,
    rng: random.Random | None,
    kv_offload: bool,
    cast: torch.dtype | None,
    defer_sync: bool = False,
) -> tuple[float | torch.Tensor, int, int]:
    """The two stages (module doc) over the rows `input_ids` [B, S], whose chunk [lo, hi) has the loss
    chunk_loss(hidden, lo, hi, weight, with_repeat). Returns the loss to report, the number of chunks
    and how many of them were backpropagated."""
    seq_len = input_ids.shape[1]
    bounds = [(lo, min(lo + chunk_size, seq_len)) for lo in range(0, seq_len, chunk_size)]
    k = len(bounds)
    sparse = budget is not None and budget < k
    # Exact SeCO runs the last chunk once, with grad, as the first of stage 2: no chunk reads what it
    # adds to the cache, so stage 1 stops before it and the K/V stores end where it starts. SpaCO
    # needs every chunk's loss from stage 1 (it reports the ones it skips) and may skip the last.
    stored = seq_len if sparse or not bounds else bounds[-1][0]  # the tokens stage 1 runs

    # Full-attention K/V go to a KVStore per layer (no prefix copies, optional CPU
    # offload) whenever attention runs through `_attention`, i.e. the model is
    # configured for sdpa. Otherwise (e.g. eager-only models) the previous path.
    use_stores = _uses_chunk_attention(backbone)
    if kv_offload and not use_stores:
        raise NotImplementedError("memory.seco_kv_offload needs a model configured for sdpa attention")
    if kv_offload:
        # Check the WHOLE offloaded size before allocating any of it: pinning tens
        # of GiB and only then failing already brings the host to its knees.
        check_host_budget(_offloaded_bytes(backbone, input_ids.shape[0], stored, cast))
    stores: dict[int, KVStore] = {}
    reset_host_budget()

    # ── Stage 1: no-grad forward, keep the per-chunk checkpoints ────────────
    cache = _new_cache(backbone, cast)
    append = [_is_append_only(layer) for layer in cache.layers]
    in_store = [app and use_stores and stored > 0 and _storable(layer) for layer, app in zip(cache.layers, append)]
    starts: list[list[dict]] = []  # starts[i][layer]: layer state chunk i starts from (bounded part)
    rng_states = []  # RNG state each chunk of stage 1 starts from (dropout replay)
    devices = [input_ids.device] if input_ids.device.type == "cuda" else []
    logged = 0.0
    # the loss to report, summed on the GPU: a float() per chunk made the CPU wait for every chunk (one sync point
    # per chunk), so the next chunk's work was queued only after the GPU had caught up
    logged_gpu = None

    with torch.no_grad():
        for lo, hi in bounds:
            starts.append(
                [_offload(_state(layer, app, clone=True), kv_offload) for layer, app in zip(cache.layers, append)]
            )
            if lo == stored:
                break  # exact SeCO: the last chunk waits for stage 2
            rng_states.append(_rng_state(devices))
            _attach_stores(cache, in_store, stores, stored, lo, write=True, offload=kv_offload)
            with token_window(lo, hi), torch.profiler.record_function("seco.stage1"):
                hidden = _run(backbone, input_ids[:, lo:hi], cache)
            if sparse:  # skipped chunks are not recomputed; report their loss from here
                value = chunk_loss(hidden, lo, hi, with_repeat=False).detach()
                logged_gpu = value if logged_gpu is None else logged_gpu + value
            del hidden
    # Append-only checkpoints: ONE leaf per layer holding the K/V of every chunk stage 1 ran.
    # A chunk's prefix is a view of it (no copy), and every chunk's gradient
    # accumulates into a single buffer of the same size.
    kv = [
        tuple(getattr(layer, a).detach().requires_grad_(True) for a in _KV)
        if app and not stored_here and getattr(layer, "is_initialized", False)
        else None
        for layer, app, stored_here in zip(cache.layers, append, in_store)
    ]
    del cache
    if sparse:
        order = sorted((rng or random).sample(range(k), budget), reverse=True)
        scale = k / budget
    else:
        order, scale = list(reversed(range(k))), 1.0
    # Allocate per-chunk KV gradient buffers only for chunks that stage 2 will relay;
    # each chunk's buffer is freed via `pop_grad` as stage 2 sweeps backwards.
    relay_bounds = sorted(bounds[i] for i in order[1:] if bounds[i][0] < stored)
    for store in stores.values():
        store.start_gradients(relay_bounds)
    if sparse:
        sync_routing()  # MoE: every token is routed; the routers' balancing gradients need the global counts

    # ── Stage 2: reverse sweep with gradient relay ─────────────────────────
    next_leaves, next_chunk = None, None  # state leaves of the chunk processed last
    for i in order:
        lo, hi = bounds[i]
        cache = _new_cache(backbone, cast)
        _attach_stores(cache, in_store, stores, stored, lo, write=False, offload=kv_offload)
        leaves = []
        for idx, (layer, app) in enumerate(zip(cache.layers, append)):
            state = _leafify(_onto(starts[i][idx], input_ids.device)) if i > 0 else {}
            # clones of the leaves (the gradient still reaches them): a one-token chunk updates the
            # conv state in place (the decode path), which a leaf does not allow
            _apply_state(
                layer, {path: (v.clone() if torch.is_tensor(v) and v.requires_grad else v) for path, v in state.items()}
            )
            if app and i > 0 and not in_store[idx]:
                _seed_kv(layer, [t[..., :lo, :] for t in kv[idx]])
            leaves.append(state)
        before = _hold(cache, hi - lo)

        # A chunk that stage 1 ran is replayed from its RNG state (the same dropout masks) and leaves
        # the generators where they were. The last chunk of exact SeCO runs here for the first time
        # and draws on from where stage 1 stopped, as it would have there.
        replay = i < len(rng_states)
        with torch.random.fork_rng(devices=devices) if replay else contextlib.nullcontext():
            if replay:
                _set_rng_state(rng_states[i], devices)
            with token_window(lo, hi, scale), torch.profiler.record_function("seco.stage2.forward"):
                hidden = _run(backbone, input_ids[:, lo:hi], cache)
        sync_routing()  # MoE, exact SeCO: the last chunk was routed just now (a second call does nothing)
        with torch.profiler.record_function("seco.stage2.loss"):
            loss = chunk_loss(hidden, lo, hi, weight=scale)  # SpaCO: J_i scaled by k/t (module doc)
        # The relay, d<out, scale * grad>/dθ for every output later chunks read, passed to
        # autograd as (root, incoming gradient) pairs next to the loss (no scalar to build).
        roots, grads = ([loss], [torch.ones_like(loss)]) if loss.requires_grad else ([], [])
        for idx, (layer, app) in enumerate(zip(cache.layers, append)):
            pairs = []
            if i == order[0]:
                pass  # no later chunk was backpropagated: nothing was sent into this chunk's K/V
            elif in_store[idx]:
                store = stores[idx]
                chunk_k, chunk_v = layer._chunk_kv
                gk, gv = store.pop_grad(lo, hi)
                pairs += [(chunk_k, gk), (chunk_v, gv)]
            elif app:
                pairs += [
                    (getattr(layer, a)[..., lo:, :], None if leaf.grad is None else leaf.grad[..., lo:hi, :])
                    for a, leaf in zip(_KV, kv[idx])
                ]
            if next_chunk == i + 1:
                after = _state(layer, app, clone=False)
                pairs += [(after[path], leaf.grad) for path, leaf in _tensors(next_leaves[idx])]
            for out, grad in pairs:
                if grad is not None and out.requires_grad:
                    roots.append(out)
                    grads.append((grad * scale if scale != 1.0 else grad).to(out.dtype))
        # Restore the pre-forward cache: activation checkpointing re-runs layer
        # forwards during backward and must see exactly the same inputs.
        for layer, state in zip(cache.layers, before):
            _restore(layer, state)
        if roots:
            with torch.profiler.record_function("seco.stage2.backward"):
                torch.autograd.backward(roots, grads)
        if not sparse:
            logged_gpu = loss.detach() if logged_gpu is None else logged_gpu + loss.detach()

        next_leaves, next_chunk = leaves, i
        del cache, hidden, loss, roots, grads, before
    if defer_sync and logged_gpu is not None:
        return logged_gpu.float() + logged, k, len(order)
    return logged + (float(logged_gpu) if logged_gpu is not None else 0.0), k, len(order)


# ── cache plumbing ─────────────────────────────────────────────────────────────


def _backbone(model: nn.Module) -> nn.Module:
    backbone = getattr(model, "base_model", None)
    if backbone is None or backbone is model:
        raise RuntimeError("SeCO needs a Hugging Face causal LM (a backbone at model.base_model and an lm_head).")
    return backbone


def _lm_head(model: nn.Module) -> nn.Module:
    head = output_head(model)  # lm_head + the model's logit transform, if any
    if head is None:
        raise RuntimeError("SeCO needs the model's output projection (get_output_embeddings()).")
    return head


def _rng_state(devices):
    return torch.get_rng_state(), [torch.cuda.get_rng_state(d) for d in devices]


def _set_rng_state(state, devices) -> None:
    cpu, cuda = state
    torch.set_rng_state(cpu)
    for d, s in zip(devices, cuda):
        torch.cuda.set_rng_state(s, d)


@torch.no_grad()
def verify_chunked_forward(
    model: nn.Module, chunk_size: int = 64, num_chunks: int = 3, tolerance: float | None = None
) -> float:
    """Check the one assumption SeCO rests on: running the model chunk by chunk
    with a cache gives the same logits as one full forward (through the same
    attention path SeCO uses). Returns the relative max difference; raises if it
    exceeds `tolerance` (default: 1e-4 for fp32/fp64 weights, 2e-2 otherwise).
    Random tokens, eval mode; the model's mode is restored."""
    backbone, head = _backbone(model), _lm_head(model)
    verify_output_head(model, head, backbone)
    dtype = next(model.parameters()).dtype
    if tolerance is None:
        tolerance = 1e-4 if dtype in (torch.float32, torch.float64) else 5e-2
        if tolerance < 1e-3 and _uses_fla_kernels(model):
            # flash-linear-attention's Triton kernels do not reproduce fp32 exactly
            # (their chunked and full forwards differ by ~6e-4 on Qwen3.5-0.8B); SeCO's
            # gradients then match full backprop to cosine 0.99998 instead of bit-exactly.
            tolerance = 2e-3
    device = next(model.parameters()).device
    vocab = head.weight.shape[0]
    g = torch.Generator(device="cpu").manual_seed(0)
    ids = torch.randint(0, vocab, (1, chunk_size * num_chunks), generator=g).to(device)
    was_training = model.training
    model.eval()
    # Check the implementation, not the numerics: TF32 (float32_matmul_precision
    # "high", the trainer default) alone makes chunked and full forwards differ by
    # ~1e-3 in fp32, which would hide nothing and reject every model.
    matmul_precision, cudnn_tf32 = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        with _chunk_attention(model):
            full = head(_run(backbone, ids, None)).float()
            cache = _new_cache(backbone)
            in_store = [
                _is_append_only(layer) and _uses_chunk_attention(backbone) and _storable(layer)
                for layer in cache.layers
            ]
            stores: dict[int, KVStore] = {}
            try:
                outs = []
                for lo in range(0, ids.shape[1], chunk_size):
                    _attach_stores(cache, in_store, stores, ids.shape[1], lo, write=True, offload=False)
                    outs.append(head(_run(backbone, ids[:, lo : lo + chunk_size], cache)).float())
                chunked = torch.cat(outs, dim=1)
            except NotImplementedError:
                raise
            except Exception as exc:
                raise NotImplementedError(
                    f"SeCO: this model cannot run chunk by chunk with a cache ({type(exc).__name__}: {exc})"
                ) from exc
    finally:
        _ACTIVE.clear()
        model.train(was_training)
        torch.set_float32_matmul_precision(matmul_precision)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
    diff = float((chunked - full).abs().max() / full.abs().max().clamp(min=1e-30))
    if dtype in (torch.float32, torch.float64):
        failed = diff > tolerance
        detail = f"relative difference {diff:.1e} > {tolerance:.0e}"
    else:
        # In bf16/fp16 (7-bit mantissa, 1 ULP ~7.8e-3), 24-80 layers of chunked vs full matmuls
        # naturally drift ~1-2% in relative L2 and ~3-5% in max-norm over millions of logits,
        # whereas broken recurrent caches diverge by >20%. Gate on both rel L2 and max-norm.
        rel_l2 = float((chunked - full).norm() / full.norm().clamp(min=1e-30))
        max_tol = max(tolerance * 2.0, 1e-1)
        failed = rel_l2 > tolerance or diff > max_tol
        detail = f"rel_l2={rel_l2:.1e} (tol {tolerance:.0e}), max_diff={diff:.1e} (tol {max_tol:.0e})"
    if failed:
        raise NotImplementedError(
            f"SeCO: this model's cached, chunked forward differs from its full forward ({detail}), "
            "so chunk-wise training would not compute its gradient. This is a limitation of the model "
            f"implementation in transformers {__import__('transformers').__version__} "
            "(measured for e.g. Bamba, Jamba, Mamba, RecurrentGemma)."
        )
    return diff


def _uses_fla_kernels(model: nn.Module) -> bool:
    """Linear-attention layers running flash-linear-attention's Triton kernels."""
    from palingenesis.packing import has_linear_attention

    if not has_linear_attention(model):
        return False
    from transformers.utils.import_utils import is_flash_linear_attention_available

    return is_flash_linear_attention_available()


def _run(backbone: nn.Module, input_ids: torch.Tensor, cache, position_ids: torch.Tensor | None = None) -> torch.Tensor:
    # attention_mask=None: rows are right-padded at most, so padding only follows
    # real tokens and causal attention keeps it from influencing them.
    from torch.nn.attention.bias import causal_lower_right

    q_len = input_ids.shape[1]
    prefix = _prefix_length(cache)
    _BIASES.clear()
    _ACTIVE.clear()
    if prefix:
        _BIASES[(q_len, prefix + q_len)] = causal_lower_right(q_len, prefix + q_len)
    extra = {"position_ids": position_ids} if position_ids is not None else {}
    out = backbone(input_ids=input_ids, past_key_values=cache, use_cache=cache is not None, **extra)
    return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


def _prefix_length(cache) -> int:
    """Tokens already in the full-attention layers of the cache (0 if none)."""
    if cache is None:
        return 0
    return max(
        (
            layer.keys.shape[-2]
            for layer in cache.layers
            if _is_append_only(layer)
            and "_store_ctx" not in layer.__dict__
            and getattr(layer, "is_initialized", False)
            and layer.keys.numel()
        ),
        default=0,
    )


class _StoreCtx:
    """Where a full-attention cache layer's K/V live during one chunk."""

    def __init__(self, stores, idx, seq_len, lo, write, offload):
        self.stores, self.idx, self.seq_len, self.lo, self.write, self.offload = (
            stores,
            idx,
            seq_len,
            lo,
            write,
            offload,
        )


def _offloaded_bytes(backbone: nn.Module, batch: int, seq_len: int, cast: torch.dtype | None) -> int:
    """Host memory the K/V stores will need: every full-attention layer's K and V
    for the whole sequence."""
    config = backbone.config.get_text_config() if hasattr(backbone.config, "get_text_config") else backbone.config
    layers = getattr(config, "layer_types", None)
    count = sum(1 for t in layers if t in ("full_attention", "attention")) if layers else config.num_hidden_layers
    heads = getattr(config, "num_attention_heads", 1)
    kv_heads = getattr(config, "num_key_value_heads", None) or heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // max(heads, 1)
    dtype = cast or next(backbone.parameters()).dtype
    return 2 * count * batch * kv_heads * head_dim * seq_len * (torch.finfo(dtype).bits // 8)


def _uses_chunk_attention(backbone: nn.Module) -> bool:
    return getattr(backbone.config, "_attn_implementation", None) == _ATTN


def _storable(layer) -> bool:
    """Plain full-attention layers (hybrid layers also carry linear state and keep
    the previous path)."""
    return not isinstance(layer, cu.LinearAttentionCacheLayerMixin)


def _attach_stores(cache, in_store, stores, seq_len, lo, write, offload) -> None:
    for idx, layer in enumerate(cache.layers):
        if in_store[idx]:
            layer._store_ctx = _StoreCtx(stores, idx, seq_len, lo, write, offload)
            layer.__dict__.pop("_chunk_kv", None)  # the previous chunk's (stage 1 reuses the cache)


def _offload(state: dict, offload: bool) -> dict:
    """Move a snapshotted state to pinned CPU memory (stage 1, with kv_offload)."""
    if not offload:
        return state
    from palingenesis.accelerator import should_pin_memory

    out = {}
    for path, v in state.items():
        if torch.is_tensor(v) and v.is_cuda:
            host = torch.empty(v.shape, dtype=v.dtype, pin_memory=should_pin_memory(v.device))
            host.copy_(v, non_blocking=True)
            v = host
        out[path] = v
    return out


def _onto(state: dict, device: torch.device) -> dict:
    return {
        path: (v.to(device, non_blocking=True) if torch.is_tensor(v) and v.device != device else v)
        for path, v in state.items()
    }


def _new_cache(backbone: nn.Module, cast: torch.dtype | None = None):
    """A DynamicCache for the model whose layers update functionally (see
    `_functional`); K/V cast to `cast` when given."""
    cache = cu.DynamicCache(config=backbone.config)
    if not cache.layers:
        raise NotImplementedError("SeCO needs a model whose config describes its layers (DynamicCache(config=...)).")
    for idx, layer in enumerate(cache.layers):
        cls = type(layer)
        if cls not in _APPEND_ONLY + _BOUNDED + _HYBRID and cls.__name__ not in _FUNCTIONAL_NAMES:
            raise NotImplementedError(
                f"SeCO does not support the {cls.__name__} cache layer (layer {idx}); supported: full, "
                "sliding-window/chunked and linear attention, short convolutions, and their hybrids."
            )
        cache.layers[idx] = _functional(layer, cast)
    return cache


def _is_append_only(layer) -> bool:
    return isinstance(layer, _APPEND_ONLY) and not getattr(layer, "is_sliding", False)


def _state(layer, append_only: bool, clone: bool) -> dict:
    """The layer's bounded state: every attribute except an append-only K/V, with
    dicts flattened to (name, key) paths. Tensors cloned in stage 1 (the stock
    layers mutate some of them in place)."""
    out = {}
    for name, value in layer.__dict__.items():
        if (append_only and name in _KV) or name in _TRANSIENT:
            continue
        if isinstance(value, dict):
            for key, item in value.items():
                out[(name, key)] = item.clone() if clone and torch.is_tensor(item) else item
        else:
            out[(name,)] = value.clone() if clone and torch.is_tensor(value) else value
    return out


def _leafify(state: dict) -> dict:
    return {
        path: (v.detach().requires_grad_(True) if torch.is_tensor(v) and v.is_floating_point() else v)
        for path, v in state.items()
    }


def _tensors(state: dict):
    return [(path, v) for path, v in state.items() if torch.is_tensor(v) and v.requires_grad]


def _apply_state(layer, state: dict) -> None:
    for path, value in state.items():
        if len(path) == 1:
            setattr(layer, path[0], value)
        else:
            getattr(layer, path[0])[path[1]] = value


def _seed_kv(layer, kv) -> None:
    layer.keys, layer.values = kv
    layer.dtype, layer.device = kv[0].dtype, kv[0].device
    layer.is_initialized = True


def _snapshot(layer) -> dict:
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in layer.__dict__.items()}


def _hold(cache, tokens: int) -> list[dict]:
    """Snapshots of the cache layers before a forward with grad, to `_restore` after it: activation
    checkpointing re-runs layer forwards during backward and must see exactly the same cache.

    A one-token forward advances the convolution state IN PLACE (transformers' decode path), which a
    snapshot of references would follow. The layers then get copies to advance (the gradient still
    reaches the originals), and the snapshot keeps the values the forward started from."""
    before = [_snapshot(layer) for layer in cache.layers]
    if tokens == 1:
        for layer in cache.layers:
            for name, value in layer.__dict__.items():
                if name in _TRANSIENT or (name in _KV and _is_append_only(layer)):
                    continue
                if isinstance(value, dict):
                    layer.__dict__[name] = {k: _grad_clone(v) for k, v in value.items()}
                else:
                    layer.__dict__[name] = _grad_clone(value)
    return before


def _grad_clone(value):
    return value.clone() if torch.is_tensor(value) and value.requires_grad else value


def _restore(layer, snapshot: dict) -> None:
    layer.__dict__.clear()
    layer.__dict__.update(_snapshot_copy(snapshot))


def _snapshot_copy(snapshot: dict) -> dict:
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in snapshot.items()}


# ── functional linear-attention updates ────────────────────────────────────────
# The stock linear-attention layers copy new states into static buffers in
# place. That breaks autograd once a state carries a graph (or was saved for
# backward by the op that read it), so stage 2 swaps in a subclass that
# reassigns instead, with otherwise identical semantics.


def _update_conv_state(
    self, conv_states: torch.Tensor, state_idx: int = 0, conv_kernel_size: int | None = None, **kwargs
) -> torch.Tensor:
    self.dtype, self.device = conv_states.dtype, conv_states.device
    if not _DICT_STATES:
        # Called with the conv window already padded/cropped to the kernel size
        # (cached context prepended): it IS the new state.
        kernel = conv_states.shape[-1] if self.conv_states is None else self.conv_states.shape[-1]
        self.conv_states = conv_states[..., -kernel:]
        self.is_conv_states_initialized = self.has_previous_state = True
        return self.conv_states
    # Called with the new tokens only; returns the window the causal conv needs
    # (cached context + new tokens) and keeps the last `kernel` columns.
    s = state_idx
    kernel = self.conv_kernel_size[s] or conv_kernel_size or conv_states.shape[-1]
    if self.has_previous_state[s]:
        full = torch.cat([self.conv_states[s], conv_states], dim=-1)
    else:
        full = F.pad(conv_states, (max(kernel - conv_states.shape[-1], 0), 0))
        self.has_previous_state[s] = True
    self.conv_kernel_size[s] = kernel
    self.conv_states[s] = full[..., -kernel:]
    self.is_conv_states_initialized[s] = True
    return full


def _update_recurrent_state(self, recurrent_states: torch.Tensor, state_idx: int = 0, **kwargs) -> torch.Tensor:
    if not _DICT_STATES:
        self.recurrent_states = recurrent_states
        self.is_recurrent_states_initialized = True
    else:
        self.recurrent_states[state_idx] = recurrent_states
        self.is_recurrent_states_initialized[state_idx] = True
    return recurrent_states


_FUNCTIONAL: dict[type, type] = {}
_FUNCTIONAL_NAMES: set[str] = set()


def _functional(layer, cast: torch.dtype | None = None):
    """The same layer, with functional linear-attention updates and K/V cast to
    `cast` on the way into the cache."""
    cls = type(layer)
    if cls.__name__ in _FUNCTIONAL_NAMES:
        layer._cast = cast
        return layer
    if cls not in _FUNCTIONAL:
        methods = {}
        if isinstance(layer, cu.LinearAttentionCacheLayerMixin):
            methods.update(update_conv_state=_update_conv_state, update_recurrent_state=_update_recurrent_state)
        if isinstance(layer, cu.DynamicLayer):
            base_update = cls.update

            base_seq_length = cls.get_seq_length

            def update(self, key_states, value_states, *args, **kwargs):
                dtype = self.__dict__.get("_cast")
                if dtype is not None:
                    key_states, value_states = key_states.to(dtype), value_states.to(dtype)
                ctx = self.__dict__.get("_store_ctx")
                if ctx is None:
                    return base_update(self, key_states, value_states, *args, **kwargs)
                # Store layer: the prefix stays in the KVStore; attention (see
                # `_attention`) reads it block by block. Return the chunk only.
                store = ctx.stores.get(ctx.idx)
                if store is None:
                    store = ctx.stores[ctx.idx] = KVStore(key_states, ctx.seq_len, ctx.offload)
                if ctx.write:
                    store.write(ctx.lo, key_states, value_states)
                self._chunk_kv = (key_states, value_states)
                _ACTIVE[ctx.idx] = (store, ctx.lo, KV_BLOCK)
                return key_states, value_states

            def get_seq_length(self, *args, **kwargs):
                ctx = self.__dict__.get("_store_ctx")
                if ctx is None:
                    return base_seq_length(self, *args, **kwargs)
                chunk = self.__dict__.get("_chunk_kv")
                # rows continuing the store from different positions (seco_tree) pass their own
                # position ids; the cache then reports no shared past
                lo = ctx.lo if isinstance(ctx.lo, int) else 0
                return lo + (chunk[0].shape[-2] if chunk is not None else 0)

            methods["update"] = update
            methods["get_seq_length"] = get_seq_length
        sub = type(f"Functional{cls.__name__}", (cls,), methods)
        _FUNCTIONAL[cls] = sub
        _FUNCTIONAL_NAMES.add(sub.__name__)
    new = object.__new__(_FUNCTIONAL[cls])
    new.__dict__.update(_snapshot(layer))
    new._cast = cast
    return new
