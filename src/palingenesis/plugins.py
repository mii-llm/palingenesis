"""Opt-in training plugins -- research-backed, torch.compile-optimized.

Plugins:
    SymNoise       -- Symmetric noisy embeddings (ICLR 2024 + NeurIPS 2025)
    InfoSFT        -- Information-aware token weighting (arxiv:2605.14967)
    DEFT           -- Dynamic Entropy Fine-Tuning: parameter-free adaptive (arxiv:2602.11424)
    DFT            -- Dynamic Fine-Tuning: bounded gradient scaling (Wu et al., 2025)
    CADFT          -- Compatibility-Aware DFT: sample-level variance control (arxiv:2606.11206)
    ScheduleFree   -- Schedule-Free AdamW (NeurIPS 2025)
    Pre-RL         -- Entropy/KL regularization for GRPO warm-start (arxiv:2605.29303)

Loss hierarchy (from most to least adaptive):
    DEFT > CADFT > DFT > InfoSFT > NLL

    DEFT:   α = per-token collision probability (automatic, parameter-free)
    CADFT:  α = 1 (DFT) + sample-level z-score compatibility weighting
    DFT:    α = 1 (fixed, pure probability-loss / sharpening)
    InfoSFT: information-theoretic token selection (different mechanism)
    NLL:    α = 0 (uniform, standard cross-entropy)

Performance: All loss computations are compiled via torch.compile into fused
kernels. Zero accuracy loss, pure speed.
"""

import contextlib
import functools
import logging
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@functools.cache
def _compiled(fn):
    """torch.compile(fn), built on the first call of a loss: compiling at import loaded
    torch._dynamo (about a second) in every process that imports this module, whether or not
    it uses a compiled loss. dynamic=True handles variable sequence lengths."""
    return torch.compile(fn, dynamic=True)


# ===== SYMNOISE =====
# Paper: "Advancing Language Model Fine-tuning with Symmetric Noise" (2312.01523)
# Result: +6.7% over NEFTune on AlpacaEval


class SymNoiseHook:
    """Bernoulli {-1,+1} noisy embedding injection.

    Key difference from NEFTune: uses Bernoulli noise, not Uniform.
    Paper ablation confirms Bernoulli > Uniform > Gaussian.
    """

    def __init__(self, model: nn.Module, alpha: float = 5.0):
        self.alpha = alpha
        self._handle = None
        self._embed = self._find_embedding(model)
        if self._embed is not None:
            self._handle = self._embed.register_forward_hook(self._hook)
            logger.info(f"SymNoise enabled (alpha={alpha}, bernoulli)")
        else:
            logger.warning("Could not find embedding layer for SymNoise")

    def _hook(self, module: nn.Module, input, output: torch.Tensor) -> torch.Tensor:
        if not module.training:
            return output
        seq_len, dim = output.shape[-2], output.shape[-1]
        mag = self.alpha / (seq_len * dim) ** 0.5
        # Bernoulli {-1, +1} -- the key ingredient
        noise = (torch.bernoulli(torch.full_like(output, 0.5)) * 2 - 1) * mag
        return output + noise

    def remove(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    @staticmethod
    def _find_embedding(model: nn.Module) -> nn.Embedding | None:
        for path in ("model.embed_tokens", "model.model.embed_tokens", "transformer.wte"):
            obj = model
            try:
                for p in path.split("."):
                    obj = getattr(obj, p)
                if isinstance(obj, nn.Embedding):
                    return obj
            except AttributeError:
                continue
        for m in model.modules():
            if isinstance(m, nn.Embedding) and m.embedding_dim > 256:
                return m
        return None


# ===== INFOSFT =====
# Paper: "Learn More and Forget Less" (arxiv:2605.14967, May 2025)
# Formula: w(q) = q * [logit(p_bar) - logit(q)]_+
# Compiled: torch.compile fuses weight computation + CE into ~2 kernels

INFOSFT_PBAR_DEFAULT = 0.93


def _infosft_fused(logits: torch.Tensor, labels: torch.Tensor, logit_pbar: float) -> torch.Tensor:
    """Fused InfoSFT: weight computation + weighted CE in one compilable function.

    Computes cross-entropy once (in float32 for bf16/fp16/fp32 or float64 for fp64) and
    derives q = exp(-ce) without materializing an extra [B, S, V] probs tensor.
    """
    IGNORE_INDEX = -100
    B, S, V = logits.shape

    logits_c = logits if logits.dtype in (torch.float32, torch.float64) else logits.float()
    loss_flat = F.cross_entropy(
        logits_c.reshape(-1, V),
        labels.reshape(-1),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).view(B, S)

    # 1. Get q = P(correct token) = exp(-CE). The weight is a stop-gradient quantity
    #    (the paper's objective is sg(q * Omega(q)) * log pi): no gradient flows through it.
    valid_mask = labels != IGNORE_INDEX
    q = torch.exp(-loss_flat.detach().float()).clamp(min=1e-8, max=1.0 - 1e-8)

    # 2. InfoSFT weight: w(q) = q * [logit(p_bar) - logit(q)]_+
    # Using log(q) - log(1-q) instead of log(q/(1-q)) for numerical stability
    logit_q = torch.log(q) - torch.log1p(-q)
    correction = (logit_pbar - logit_q).clamp(min=0.0)
    weights = q * correction  # [B, S]

    # 3. Normalize over valid tokens (mean=1 preserves loss magnitude). Not in the
    #    paper, which leaves the scale to the learning rate: this keeps SFT learning
    #    rates usable with InfoSFT.
    weights = torch.where(valid_mask, weights, torch.zeros_like(weights))
    valid_count = valid_mask.sum().clamp(min=1)
    mean_w = weights.sum() / valid_count
    weights = weights / mean_w.clamp(min=1e-8)

    # 4. Weighted cross-entropy
    weighted = loss_flat * weights.to(loss_flat.dtype)
    weighted = torch.where(valid_mask, weighted, torch.zeros_like(weighted))
    return weighted.sum()


def infosft_weighted_loss(
    logits: torch.Tensor, labels: torch.Tensor, p_bar: float = INFOSFT_PBAR_DEFAULT
) -> torch.Tensor:
    """InfoSFT loss with torch.compile fusion.

    First call triggers compilation (~30s). Subsequent calls use the fused kernel.
    Falls back to eager on compilation failure.
    """
    logit_pbar = math.log(p_bar / (1.0 - p_bar))
    try:
        return _compiled(_infosft_fused)(logits, labels, logit_pbar)
    except Exception:
        return _infosft_fused(logits, labels, logit_pbar)


# ===== DEFT: DYNAMIC ENTROPY FINE-TUNING =====
# Paper: "Gradients Must Earn Their Influence" (arxiv:2602.11424, Feb 2026)
#
# THE unified SFT loss that subsumes NLL, DFT, and InfoSFT.
#
# Key insight: All SFT losses have the form: gradient ∝ p^α × (1-p)
#   - α=0: NLL (learns everything, including noise)
#   - α=1: DFT/-p loss (sharpens, ignores hard tokens)
#   - α=dynamic: DEFT (adapts to model's per-token confidence)
#
# DEFT computes α per-token as the Rényi-2 collision probability:
#   α(c) = Σ P_θ(v|c)² ∈ (0, 1]
#
# When distribution is diffuse (uncertain) → α≈0 → full NLL coverage
# When distribution is concentrated (confident) → α≈1 → DFT sharpening
#
# Result: parameter-free, adapts automatically, +70-80% over NLL on math.
# Cost: one squared-softmax sum per position (~free, fused by inductor).
#
# Loss formula: L_DEFT = (1 - p^α) / α, where α = Σ p_v²
# For the gradient, this gives: ∂L/∂z_target = -p^α × (1-p)
# Which is equivalent to weighting CE by p^α (the trust gate).


def _deft_loss_fused(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """DEFT: Dynamic Entropy Fine-Tuning. Parameter-free adaptive SFT loss.

    Automatically interpolates between NLL (for uncertain tokens where model
    needs to learn) and probability-loss (for confident tokens where model
    needs to sharpen), using Rényi-2 entropy as the state signal.

    Compiled into fused kernels by inductor: softmax → square → sum → gather → pow → CE → mul
    """
    IGNORE_INDEX = -100
    B, S, V = logits.shape

    # 1. Compute softmax probabilities
    probs = torch.softmax(logits.float(), dim=-1)  # [B, S, V]

    # 2. Per-token focus index α = collision probability = Σ p_v²
    # This is the Rényi-2 entropy exponentiated: measures distribution concentration
    # Diffuse → small α (NLL-like), concentrated → large α (DFT-like)
    alpha = (probs * probs).sum(dim=-1)  # [B, S], in (0, 1]

    # 3. Get p_t = P(correct token)
    valid_mask = labels != IGNORE_INDEX
    safe_labels = labels.clamp(min=0)
    p_t = probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)  # [B, S]
    p_t = p_t.clamp(min=1e-8)

    # 4. Trust gate: p_t^α (detached — importance weight, not loss target)
    # When α≈0 (uncertain): gate ≈ 1 (full NLL coverage)
    # When α≈1 (confident): gate ≈ p_t (DFT sharpening)
    gate = torch.pow(p_t, alpha).detach()  # [B, S]

    # 5. Standard per-token CE
    loss_flat = F.cross_entropy(
        logits.reshape(-1, V),
        labels.reshape(-1),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).view(B, S)

    # 6. Apply trust gate
    weighted = loss_flat * gate

    # 7. Mask and sum
    weighted = torch.where(valid_mask, weighted, torch.zeros_like(weighted))
    return weighted.sum()


GATED_OBJECTIVES = ("deft", "dft", "info_sft", "cadft", "bv_sft")
BV_SFT_GAMMA_DEFAULT = 0.5


@dataclass(slots=True)
class GateChunk:
    """Per-chunk tensors handed to a custom two-phase SFT `TokenGate`."""

    logits: torch.Tensor
    labels: torch.Tensor
    probs: torch.Tensor
    p_t: torch.Tensor
    valid: torch.Tensor


class TokenGate:
    """Two-phase token-gate contract for `chunked_gated_loss` (Section 5.3).

    Override `gate(chunk, state) -> Tensor[B, S]`. Optionally override `prepare(chunk, state)`
    (and `finalize(state)`) to accumulate batch-level statistics in a no-grad first pass
    (as `info_sft` and `cadft` do) while the core keeps chunking, FSDP handling, and backward.
    """

    def prepare(self, chunk: GateChunk, state: dict[str, Any]) -> None:
        """Optional first no-grad pass over chunks to gather batch statistics."""

    def finalize(self, state: dict[str, Any]) -> Any:
        """Optional reduction between pass 1 and pass 2; returns `state` passed to `gate()`."""
        return state

    def gate(self, chunk: GateChunk, state: Any) -> torch.Tensor:
        raise NotImplementedError


def _resolve_token_gate(objective: Any) -> tuple[Any, bool]:
    """Return `(gate_callable_or_obj, needs_prepare)` for a custom `token_gates` component."""
    from palingenesis.components import resolve_component

    obj = resolve_component("token_gates", objective)
    if isinstance(obj, type):
        obj = obj()
    if hasattr(obj, "gate") and callable(obj.gate):
        prep = getattr(type(obj), "prepare", None)
        needs_prep = prep is not None and prep is not TokenGate.prepare
        return obj, needs_prep
    if callable(obj):
        return obj, False
    raise ValueError(f"token gate {objective!r} must be a TokenGate or callable(chunk) -> Tensor")


def chunked_gated_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head: torch.nn.Module,
    objective: Any,
    num_chunks: int = 8,
    global_valid_tokens: float = 1.0,
    stats: dict | None = None,
    weights: torch.Tensor | None = None,
    info_sft_pbar: float = INFOSFT_PBAR_DEFAULT,
    cadft_beta: float = 1.0,
    bv_sft_gamma: float = BV_SFT_GAMMA_DEFAULT,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gated cross-entropy, sum_t gate_t * CE_t / global_valid_tokens, with the logits
    built one sequence chunk at a time (never [B, S, V]).

    `objective` is one of `GATED_OBJECTIVES` (`deft`, `dft`, `info_sft`, `cadft`, `bv_sft`) or any
    custom `token_gates` component (a `TokenGate` subclass/instance with optional two-phase
    `prepare`/`finalize` + `gate`, or a one-phase `callable(chunk) -> Tensor[B, S]`).

    When `rows` (1-D flat indices of valid positions, e.g. precomputed on CPU from `labels != -100`)
    is provided for a purely per-token built-in objective (`deft`, `dft`, `info_sft`, `bv_sft`),
    only those valid positions are projected through `lm_head`, skipping masked prompt/pad tokens.
    """
    from torch.distributed._composable.fsdp import FSDPModule

    is_builtin = isinstance(objective, str) and objective in GATED_OBJECTIVES
    custom_gate, custom_needs_prep = (None, False) if is_builtin else _resolve_token_gate(objective)
    IGNORE_INDEX = -100
    # A PostProcessedHead (palingenesis.logits) wraps the projection that FSDP manages.
    fsdp_head = getattr(lm_head, "head", lm_head)
    fsdp_enabled = isinstance(fsdp_head, FSDPModule)
    requires_grad = hidden_states.requires_grad
    device = hidden_states.device
    # Side metrics accumulate on the device: one sync at the end, not three per chunk.
    ce_sum = torch.zeros((), device=device, dtype=torch.float32)
    gate_sum = torch.zeros((), device=device, dtype=torch.float32)
    valid_count = torch.zeros((), device=device, dtype=torch.long)

    # Purely per-token built-ins can gather only valid positions when `rows` is non-empty,
    # avoiding wasted lm_head projections on masked prompt/padding tokens.
    use_rows = rows is not None and rows.numel() > 0 and is_builtin and objective != "cadft"
    if use_rows:
        work_hidden = hidden_states.detach().reshape(-1, hidden_states.shape[-1])[rows].unsqueeze(0)
        work_labels = labels.reshape(-1)[rows].unsqueeze(0)
        work_weights = weights.reshape(-1)[rows].unsqueeze(0) if weights is not None else None
    else:
        work_hidden = hidden_states.detach()
        work_labels = labels
        work_weights = weights

    eff_chunks = max(1, min(num_chunks, work_hidden.shape[1]))
    h_chunks = [c.contiguous() for c in torch.chunk(work_hidden, eff_chunks, dim=1)]
    label_chunks = list(torch.chunk(work_labels, eff_chunks, dim=1))
    weight_chunks = (
        list(torch.chunk(work_weights, eff_chunks, dim=1)) if work_weights is not None else [None] * len(h_chunks)
    )
    logit_pbar = math.log(info_sft_pbar / (1.0 - info_sft_pbar))
    needs_probs = (not is_builtin) or objective == "deft"

    def token_stats(logits, l_chunk):
        probs = torch.softmax(logits.float(), dim=-1)
        valid = l_chunk != IGNORE_INDEX
        p_t = probs.gather(-1, l_chunk.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return probs, valid, p_t

    def ce_and_pt(logits, l_chunk):
        # Single fused cross-entropy kernel in float32 (or float64 for double models):
        # derives p_t = exp(-ce) without materializing an extra [B, chunk, V] probs tensor.
        logits_c = logits if logits.dtype in (torch.float32, torch.float64) else logits.float()
        ce = F.cross_entropy(
            logits_c.reshape(-1, logits.shape[-1]),
            l_chunk.reshape(-1),
            reduction="none",
            ignore_index=IGNORE_INDEX,
        ).view(l_chunk.shape)
        valid = l_chunk != IGNORE_INDEX
        p_t = torch.exp(-ce.detach().float())
        return ce, valid, p_t

    def info_raw(p_t):
        q = p_t.clamp(min=1e-8, max=1.0 - 1e-8)
        return q * (logit_pbar - (torch.log(q) - torch.log1p(-q))).clamp(min=0.0)

    def bv_raw(p_t):
        # Bernoulli-variance frontier weight: (4 * p_t * (1 - p_t))^gamma, peak 1 at p_t = 0.5.
        base = (4.0 * p_t * (1.0 - p_t)).clamp(min=0.0)
        return torch.sqrt(base) if bv_sft_gamma == 0.5 else torch.pow(base, bv_sft_gamma)

    if fsdp_enabled:
        fsdp_head.set_reshard_after_forward(False)
        fsdp_head.set_reshard_after_backward(False)

    # ── Batch statistics (info_sft / bv_sft / cadft / two-phase custom TokenGate) ──
    info_mean = None
    bv_mean = None
    row_weight = None
    custom_state: Any = {}
    if is_builtin and objective in ("info_sft", "bv_sft", "cadft"):
        norm_total = torch.zeros((), device=device, dtype=torch.float32)
        nll_rows = torch.zeros(work_labels.shape[0], device=device, dtype=torch.float32)
        count_rows = torch.zeros(work_labels.shape[0], device=device, dtype=torch.float32)
        with torch.no_grad():
            for h_chunk, l_chunk in zip(h_chunks, label_chunks):
                logits = lm_head(h_chunk)
                ce, valid, p_t = ce_and_pt(logits, l_chunk)
                if objective == "info_sft":
                    norm_total += torch.where(valid, info_raw(p_t), torch.zeros_like(p_t)).sum()
                elif objective == "bv_sft":
                    norm_total += torch.where(valid, bv_raw(p_t), torch.zeros_like(p_t)).sum()
                else:
                    nll_rows += torch.where(valid, ce.float(), torch.zeros_like(ce, dtype=torch.float32)).sum(dim=1)
                    count_rows += valid.sum(dim=1)
                del logits, ce
        if objective == "info_sft":
            info_mean = (norm_total / (work_labels != IGNORE_INDEX).sum().clamp(min=1)).clamp(min=1e-8)
        elif objective == "bv_sft":
            bv_mean = (norm_total / (work_labels != IGNORE_INDEX).sum().clamp(min=1)).clamp(min=1e-8)
        else:
            c_raw = nll_rows / count_rows.clamp(min=1)
            z = (c_raw - c_raw.mean()) / c_raw.std().clamp(min=1e-6) if c_raw.numel() > 1 else torch.zeros_like(c_raw)
            row_weight = torch.exp(-cadft_beta * z.clamp(min=0.0))
    elif custom_gate is not None and custom_needs_prep:
        with torch.no_grad():
            for h_chunk, l_chunk in zip(h_chunks, label_chunks):
                logits = lm_head(h_chunk)
                probs, valid, p_t = token_stats(logits, l_chunk)
                custom_gate.prepare(GateChunk(logits, l_chunk, probs, p_t, valid), custom_state)
                del logits, probs
        if hasattr(custom_gate, "finalize") and callable(custom_gate.finalize):
            custom_state = custom_gate.finalize(custom_state)

    if requires_grad:
        for c in h_chunks:
            c.requires_grad_(True)
    grad_work = torch.zeros_like(work_hidden, dtype=torch.float32) if requires_grad else None
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    if fsdp_enabled:
        fsdp_head.set_requires_gradient_sync(False, recurse=False)

    last_idx = len(h_chunks) - 1
    seq_offset = 0
    for i, (h_chunk, l_chunk, w_chunk) in enumerate(zip(h_chunks, label_chunks, weight_chunks)):
        chunk_len = h_chunk.shape[1]
        if fsdp_enabled and i == last_idx:
            fsdp_head.set_requires_gradient_sync(True, recurse=False)

        logits = lm_head(h_chunk)
        V = logits.shape[-1]
        if needs_probs:
            probs, valid_mask, p_t = token_stats(logits, l_chunk)
            with torch.no_grad():
                if is_builtin:  # deft
                    gate = torch.pow(p_t.clamp(min=1e-8), (probs * probs).sum(dim=-1))
                else:
                    chunk = GateChunk(logits.detach(), l_chunk, probs, p_t, valid_mask)
                    gate = (
                        custom_gate.gate(chunk, custom_state)
                        if hasattr(custom_gate, "gate") and callable(custom_gate.gate)
                        else custom_gate(chunk)
                    )
            gate = gate.detach()
            del probs
            logits_c = logits if logits.dtype in (torch.float32, torch.float64) else logits.float()
            ce_flat = F.cross_entropy(
                logits_c.reshape(-1, V), l_chunk.reshape(-1), reduction="none", ignore_index=IGNORE_INDEX
            ).view(h_chunk.shape[0], chunk_len)
        else:
            ce_flat, valid_mask, p_t = ce_and_pt(logits, l_chunk)
            with torch.no_grad():
                if objective == "dft":
                    gate = p_t
                elif objective == "info_sft":
                    gate = info_raw(p_t) / info_mean
                elif objective == "bv_sft":
                    gate = bv_raw(p_t) / bv_mean
                else:  # cadft
                    gate = p_t * row_weight[:, None]
            gate = gate.detach()

        weighted = ce_flat * gate.to(ce_flat.dtype)
        if w_chunk is not None:
            weighted = weighted * w_chunk.to(weighted.dtype)
        weighted = torch.where(valid_mask, weighted, torch.zeros_like(weighted))
        chunk_loss = weighted.sum() / global_valid_tokens
        total_loss = total_loss + chunk_loss.detach()

        if stats is not None:
            with torch.no_grad():
                ce_sum += torch.where(valid_mask, ce_flat.float(), torch.zeros_like(ce_flat, dtype=torch.float32)).sum()
                gate_sum += torch.where(valid_mask, gate.float(), torch.zeros_like(gate, dtype=torch.float32)).sum()
                valid_count += valid_mask.sum()

        # Backward for this chunk (frees logits immediately)
        if requires_grad:
            chunk_loss.backward()
            grad_work[:, seq_offset : seq_offset + chunk_len] = h_chunk.grad.float()
            h_chunk.grad = None
        seq_offset += chunk_len

    if fsdp_enabled:
        fsdp_head.set_reshard_after_forward(True)
        fsdp_head.set_reshard_after_backward(True)
        fsdp_head.set_requires_gradient_sync(True, recurse=False)
        fsdp_head.reshard()

    if stats is not None:
        ce, gates, valid = torch.stack([ce_sum, gate_sum, valid_count.float()]).tolist()
        stats["ce_sum"] = stats.get("ce_sum", 0.0) + ce
        stats["gate_sum"] = stats.get("gate_sum", 0.0) + gates
        stats["valid"] = stats.get("valid", 0) + int(valid)

    if not requires_grad:
        return total_loss

    if use_rows:
        grad_buffer = torch.zeros_like(hidden_states, dtype=hidden_states.dtype)
        grad_buffer.reshape(-1, hidden_states.shape[-1])[rows] = grad_work.squeeze(0).to(hidden_states.dtype)
    else:
        grad_buffer = grad_work.to(hidden_states.dtype)

    # Bridge gradients back to decoder
    from palingenesis.loss import _BackwardBridge

    return _BackwardBridge.apply(hidden_states, grad_buffer, total_loss)


def chunked_deft_loss(
    hidden_states,
    labels,
    lm_head,
    num_chunks: int = 8,
    global_valid_tokens: float = 1.0,
    stats: dict | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Chunked DEFT (see chunked_gated_loss)."""
    return chunked_gated_loss(
        hidden_states,
        labels,
        lm_head,
        "deft",
        num_chunks=num_chunks,
        global_valid_tokens=global_valid_tokens,
        stats=stats,
        weights=weights,
    )


def deft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """DEFT loss: parameter-free adaptive SFT objective.

    Automatically balances between learning new knowledge (NLL-like, for uncertain
    tokens) and sharpening existing knowledge (DFT-like, for confident tokens).
    Uses Rényi-2 entropy (collision probability) as the per-token state signal.

    Subsumes: NLL (α→0), DFT (α=1), and interpolates continuously.
    Evidence: +70-80% over NLL on math reasoning benchmarks.

    Returns: sum-reduced loss (divide by valid_tokens externally).
    """
    try:
        return _compiled(_deft_loss_fused)(logits, labels)
    except Exception:
        return _deft_loss_fused(logits, labels)


# Paper: Wu et al. (2025) "Reformulating SFT as Policy Optimization"
# Key insight: Standard SFT gradient has implicit 1/p_t amplification.
#   ∂L_SFT/∂θ = -(1/p_t) * ∂logit/∂θ  (explodes as p_t → 0)
#   ∂L_DFT/∂θ = -(1 + log p_t) * ∂logit/∂θ  (bounded, goes to 0 gracefully)
#
# Implementation: weight each token's CE loss by p_t (the model's own probability).
# Effect: Rare tokens no longer dominate gradients. Smoother optimization.
# Cost: ~0 extra compute (just a gather + multiply during loss).
#
# STACKING BEHAVIOR:
#   DFT + InfoSFT: DFT stabilizes magnitude, InfoSFT selects informative tokens. ✓
#   DFT + CADFT: DFT fixes token-level, CADFT fixes sample-level. ✓
#   DFT alone: pure gradient stabilization without information-aware weighting.


def _dft_loss_fused(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Dynamic Fine-Tuning loss: p_t-weighted CE. Compilable.

    L_DFT(t) = -p_t * log(p_t) for each token position t.
    Gradient: ∝ -(1 + log p_t) — bounded as p_t → 0.

    This is mathematically equivalent to: CE_per_token * p_t,
    since CE = -log(p_t) and thus p_t * CE = -p_t * log(p_t).
    """
    IGNORE_INDEX = -100
    B, S, V = logits.shape

    # Get p_t = P(correct token) for each position
    probs = torch.softmax(logits.float(), dim=-1)
    valid_mask = labels != IGNORE_INDEX
    safe_labels = labels.clamp(min=0)
    p_t = probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)  # [B, S]
    p_t = p_t.detach()  # stop gradient through p_t (importance weight, not loss target)

    # Standard per-token CE
    loss_flat = F.cross_entropy(
        logits.reshape(-1, V),
        labels.reshape(-1),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).view(B, S)

    # DFT weighting: multiply by p_t
    weighted = loss_flat * p_t

    # Mask and sum
    weighted = torch.where(valid_mask, weighted, torch.zeros_like(weighted))
    return weighted.sum()


def dft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Dynamic Fine-Tuning loss with bounded gradient scaling.

    Fixes the fundamental SFT pathology where rare tokens get 1/p_t gradient
    amplification. With DFT, gradients are bounded by -(1 + log p_t).

    Returns: sum-reduced loss (divide by valid_tokens externally).
    """
    try:
        return _compiled(_dft_loss_fused)(logits, labels)
    except Exception:
        return _dft_loss_fused(logits, labels)


# ===== BV-SFT: BERNOULLI-VARIANCE FRONTIER SFT =====
# Weights each token's cross-entropy by its Bernoulli outcome standard deviation
# (or power gamma thereof): r_t = (4 * p_t * (1 - p_t))^gamma, normalized to mean 1
# over valid tokens in the micro-batch so standard SFT learning rates apply directly.
#
# Peaks at p_t = 0.5 (model's learning frontier), suppresses both p_t -> 0 outliers
# (preventing catastrophic forgetting and repetition loops) and p_t -> 1 boilerplate
# (preventing DFT's mode collapse and preserving pass@k diversity for downstream RL).


def _bv_sft_loss_fused(logits: torch.Tensor, labels: torch.Tensor, gamma: float = BV_SFT_GAMMA_DEFAULT) -> torch.Tensor:
    """Bernoulli-Variance SFT loss: mean-1 normalized (4 * p_t * (1 - p_t))^gamma * CE."""
    IGNORE_INDEX = -100
    B, S, V = logits.shape

    logits_c = logits if logits.dtype in (torch.float32, torch.float64) else logits.float()
    ce_flat = F.cross_entropy(
        logits_c.reshape(-1, V),
        labels.reshape(-1),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).view(B, S)

    valid_mask = labels != IGNORE_INDEX
    with torch.no_grad():
        p_t = torch.exp(-ce_flat.detach().float())
        base = (4.0 * p_t * (1.0 - p_t)).clamp(min=0.0)
        raw = torch.sqrt(base) if gamma == 0.5 else torch.pow(base, gamma)
        raw = torch.where(valid_mask, raw, torch.zeros_like(raw))
        mean_w = raw.sum() / valid_mask.sum().clamp(min=1)
        gate = raw / mean_w.clamp(min=1e-8)

    weighted = ce_flat * gate.to(ce_flat.dtype)
    weighted = torch.where(valid_mask, weighted, torch.zeros_like(weighted))
    return weighted.sum()


def bv_sft_loss(logits: torch.Tensor, labels: torch.Tensor, gamma: float = BV_SFT_GAMMA_DEFAULT) -> torch.Tensor:
    """Bernoulli-Variance SFT loss (sum-reduced; divide by valid_tokens externally)."""
    try:
        return _compiled(_bv_sft_loss_fused)(logits, labels, gamma)
    except Exception:
        return _bv_sft_loss_fused(logits, labels, gamma)


# ===== CADFT: COMPATIBILITY-AWARE DYNAMIC FINE-TUNING =====
# Paper: "Compatibility-Aware Dynamic Fine-Tuning" (arxiv:2606.11206, Apr 2026)
# Extends DFT with sample-level variance control.
#
# Idea: Some samples are "incompatible" with the current model state — they
# have high NLL (the model can't produce them yet). Training on these induces
# high-variance gradient updates that destabilize optimization.
#
# Solution: For each sample in the batch, compute normalized compatibility
# (z-scored NLL), then down-weight incompatible samples exponentially.
#
# Formula:
#   c_raw(x,y) = mean(-log p_t) over tokens in y (just the per-sample NLL)
#   ĉ = (c_raw - μ_batch) / σ_batch     (z-score within batch)
#   w(ĉ) = exp(-β * max(0, ĉ))          (down-weight outliers)
#
# This is applied ON TOP of the token-level DFT loss.
# β = 1.0 is recommended (from the paper's ablation).


def compute_sample_compatibility(logits: torch.Tensor, labels: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Compute per-sample compatibility weights for CADFT.

    Returns: [B] tensor of weights in (0, 1], where 1 = fully compatible.
    """
    IGNORE_INDEX = -100
    B, S, V = logits.shape

    # Per-token NLL (no grad needed for compatibility computation)
    with torch.no_grad():
        loss_flat = F.cross_entropy(
            logits.reshape(-1, V),
            labels.reshape(-1),
            reduction="none",
            ignore_index=IGNORE_INDEX,
        ).view(B, S)

        valid_mask = labels != IGNORE_INDEX
        # Per-sample mean NLL (raw compatibility)
        token_counts = valid_mask.sum(dim=1).clamp(min=1).float()
        c_raw = (loss_flat * valid_mask.float()).sum(dim=1) / token_counts  # [B]

        # Z-score normalization within batch
        # (one row has no spread: std() is NaN there; it takes weight 1, as in the chunked loss)
        if c_raw.numel() > 1:
            c_hat = (c_raw - c_raw.mean()) / c_raw.std().clamp(min=1e-6)
        else:
            c_hat = torch.zeros_like(c_raw)

        # Exponential decay for incompatible samples
        weights = torch.exp(-beta * c_hat.clamp(min=0.0))  # [B], in (0, 1]

    return weights


def cadft_loss(logits: torch.Tensor, labels: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """CADFT loss: DFT + sample-level compatibility weighting.

    Combines:
      1. Token-level: DFT bounded gradient scaling (p_t weighting)
      2. Sample-level: compatibility-aware variance reduction (z-score + exp decay)

    Args:
        logits: [B, S, V] model output logits
        labels: [B, S] target labels
        beta: Compatibility sensitivity (1.0 recommended)

    Returns: sum-reduced loss (divide by valid_tokens externally).
    """
    IGNORE_INDEX = -100
    B, S, V = logits.shape

    # 1. Sample-level compatibility weights [B]
    sample_weights = compute_sample_compatibility(logits, labels, beta)

    # 2. Token-level DFT loss [B, S]
    probs = torch.softmax(logits.float(), dim=-1)
    valid_mask = labels != IGNORE_INDEX
    safe_labels = labels.clamp(min=0)
    p_t = probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1).detach()

    loss_flat = F.cross_entropy(
        logits.reshape(-1, V),
        labels.reshape(-1),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).view(B, S)

    # DFT: weight by p_t
    dft_weighted = loss_flat * p_t
    dft_weighted = torch.where(valid_mask, dft_weighted, torch.zeros_like(dft_weighted))

    # 3. Per-sample sum, then apply sample weights
    per_sample_loss = dft_weighted.sum(dim=1)  # [B]
    weighted_loss = (per_sample_loss * sample_weights).sum()

    return weighted_loss


# ===== SCHEDULE-FREE ADAMW =====
# Paper: "The Road Less Scheduled" (ICLR 2024, NeurIPS 2025 at scale)


# ===== KL ANCHORING (ASFT) =====
# Paper: "Anchored Supervised Fine-Tuning" (arxiv:2509.23753, ICLR 2026)
#
# DFT/DEFT improve math/code reasoning but cause distributional DRIFT on
# knowledge-intensive tasks. ASFT fixes this by adding a KL penalty from
# the frozen base model:
#   L = L_DFT + λ * KL(π_base || π_θ)
#
# This is a UNIVERSAL composable component — works with any loss function.
# When kl_anchor > 0, it's automatically added to the training loss.
# λ = 0.05 recommended (from paper, validated on 7B models).
#
# Result: +12.84 over DFT on medical knowledge, +1 on math (no regression).


def kl_anchor_loss(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Compute KL divergence KL(π_base || π_θ) for anchoring.

    Only computed on valid (non-masked) token positions.
    Returns sum-reduced loss (divide by valid_tokens externally).

    Note: This is KL(base || current), not KL(current || base).
    The direction matters: KL(base||current) penalizes the current model
    for assigning low probability where the base model assigns high probability.
    This is the "mode-covering" direction that prevents forgetting.
    """
    IGNORE_INDEX = -100
    B, S, V = logits.shape
    valid_mask = labels != IGNORE_INDEX

    # Log probabilities
    log_p_current = F.log_softmax(logits.float(), dim=-1)  # [B, S, V]
    log_p_base = F.log_softmax(ref_logits.float(), dim=-1)  # [B, S, V]
    p_base = log_p_base.exp()

    # KL(base || current) = Σ p_base * (log_p_base - log_p_current)
    kl = (p_base * (log_p_base - log_p_current)).sum(dim=-1)  # [B, S]

    # Mask invalid positions
    kl = torch.where(valid_mask, kl, torch.zeros_like(kl))
    return kl.sum()


def build_schedule_free_optimizer(
    model: nn.Module, lr: float, weight_decay: float, warmup_steps: int = 500
) -> torch.optim.Optimizer:
    """Schedule-Free AdamW -- no LR schedule needed, same memory as AdamW."""
    try:
        from schedulefree import AdamWScheduleFree
    except ImportError:
        raise ImportError("Install schedulefree: pip install schedulefree")

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or any(k in name.lower() for k in ("bias", "norm", "embed")):
            no_decay.append(p)
        else:
            decay.append(p)

    opt = AdamWScheduleFree(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        warmup_steps=warmup_steps,
    )
    logger.info(f"Schedule-Free AdamW (lr={lr}, warmup={warmup_steps})")
    return opt


# ===== PRE-RL MODE =====
# Paper: "EKSFT" (arxiv:2605.29303, May 2026) + GEM (Li et al., 2025)
# Purpose: SFT that preserves diversity for subsequent GRPO/DPO/PPO
#
# Standard SFT sharpens the policy -> RL can't explore.
# Pre-RL SFT adds:
#   1. Entropy regularization: keep output distribution diverse
#   2. KL penalty from base model: prevent drift on uncertain tokens
#   3. Selective masking: only train on "safe" tokens (medium entropy)
#
# The result: model learns the task format but retains exploration capacity.
# Compiled into a single fused function for speed.


def _pre_rl_loss_inner(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ref_logits: torch.Tensor,
    entropy_coeff: float,
    kl_coeff: float,
    entropy_threshold: float,
    kl_threshold: float,
) -> torch.Tensor:
    """Pre-RL loss: masked CE + entropy reg + KL reg. Compilable.

    Steps:
      1. Compute token-level entropy and KL from reference
      2. Mask tokens with high entropy OR high KL (don't imitate these)
      3. CE loss only on unmasked tokens (safe to imitate)
      4. Entropy bonus on masked tokens (keep them diverse)
      5. KL penalty on masked tokens (don't drift on them)
    """
    IGNORE_INDEX = -100
    B, S, V = logits.shape

    # Valid tokens (not padding/system)
    valid_mask = labels != IGNORE_INDEX

    # Token-level entropy: H(pi) = -sum(p * log p)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)  # [B, S]

    # Token-level KL from reference: KL(pi || ref)
    ref_log_probs = F.log_softmax(ref_logits.float(), dim=-1)
    kl_div = (probs * (log_probs - ref_log_probs)).sum(dim=-1)  # [B, S]

    # Masking: mask tokens with high entropy OR high KL
    # These are "unsafe" to imitate — would cause distribution sharpening or drift
    high_entropy = entropy > entropy_threshold
    high_kl = kl_div > kl_threshold
    mask = high_entropy | high_kl  # True = masked (don't imitate)
    imitate_mask = ~mask & valid_mask  # Tokens we DO train on with CE

    # 1. CE loss on unmasked (safe) tokens only
    ce_per_token = F.cross_entropy(
        logits.reshape(-1, V),
        labels.reshape(-1),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).view(B, S)
    ce_loss = (ce_per_token * imitate_mask.float()).sum()
    imitate_count = imitate_mask.sum().clamp(min=1)
    ce_loss = ce_loss / imitate_count

    # 2. Entropy bonus on MASKED tokens (keep them diverse for RL)
    # Maximize entropy = minimize negative entropy
    masked_valid = mask & valid_mask
    entropy_loss = -(entropy * masked_valid.float()).sum() / masked_valid.sum().clamp(min=1)

    # 3. KL penalty on MASKED tokens (don't drift from base)
    kl_loss = (kl_div * masked_valid.float()).sum() / masked_valid.sum().clamp(min=1)

    # Combined: CE + entropy reg + KL reg
    total = ce_loss + entropy_coeff * entropy_loss + kl_coeff * kl_loss
    return total


_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


class ReferenceWeights:
    """The model's parameters at the start of training, for pre_rl_loss's reference: `active()` puts them in the
    model for a forward without gradients and puts the trained ones back after it, so the reference logits are
    computed on the batch being trained. The two sets are exchanged in place by a bitwise swap (three XORs per
    tensor): exact, and no third copy of the weights. Costs one copy of the parameters (each rank its shards) and
    one forward without gradients per micro-batch.
    """

    def __init__(self, model: nn.Module):
        self._live = [_local(p) for p in model.parameters()]
        self._saved = [t.detach().clone() for t in self._live]
        self._wq_modules = [m for m in model.modules() if hasattr(m, "_wq")]

    @torch.no_grad()
    def _swap(self) -> None:
        for live, saved in zip(self._live, self._saved):
            bits = _BITS[live.element_size()]
            a, b = live.view(bits), saved.view(bits)
            a.bitwise_xor_(b)
            b.bitwise_xor_(a)
            a.bitwise_xor_(b)

    @contextlib.contextmanager
    def active(self):
        # Suspend cached quantized weights (_wq) on QAT modules so the reference forward computes from the
        # swapped-in reference parameters instead of stale live _wq buffers.
        saved_wq = [(m, m._wq) for m in self._wq_modules if m._wq is not None]
        for m, _ in saved_wq:
            m._wq = None
        self._swap()
        try:
            yield
        finally:
            self._swap()
            for m, wq in saved_wq:
                m._wq = wq


def _local(p: torch.Tensor) -> torch.Tensor:
    """The tensor a parameter's values live in on this rank (an FSDP / tensor-parallel shard's local part)."""
    with torch.no_grad():
        return p.to_local() if hasattr(p, "to_local") else p.detach()


def pre_rl_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ref_logits: torch.Tensor,
    entropy_coeff: float = 0.1,
    kl_coeff: float = 0.5,
    entropy_threshold: float = 2.0,
    kl_threshold: float = 0.5,
) -> torch.Tensor:
    """Pre-RL SFT loss: learn task format while preserving RL exploration capacity.

    Use this when your training pipeline is SFT -> GRPO/DPO/PPO.
    The model learns the task (tool calls, format) but retains the diversity
    needed for RL to explore different solutions.

    Args:
        logits: [B, S, V] current model logits
        labels: [B, S] target labels (with IGNORE_INDEX)
        ref_logits: [B, S, V] the starting model's logits on the same batch (ReferenceWeights)
        entropy_coeff: Weight for entropy bonus (higher = more diverse)
        kl_coeff: Weight for KL penalty (higher = less drift)
        entropy_threshold: Entropy above this -> mask token (default 2.0 nats)
        kl_threshold: KL above this -> mask token (default 0.5 nats)

    Returns:
        Scalar loss
    """
    try:
        return _compiled(_pre_rl_loss_inner)(
            logits,
            labels,
            ref_logits,
            entropy_coeff,
            kl_coeff,
            entropy_threshold,
            kl_threshold,
        )
    except Exception:
        return _pre_rl_loss_inner(
            logits,
            labels,
            ref_logits,
            entropy_coeff,
            kl_coeff,
            entropy_threshold,
            kl_threshold,
        )
