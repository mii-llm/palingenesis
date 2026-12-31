"""Policy-gradient objectives, advantages and loss aggregation.

target_logprobs(hidden, head, targets) is log π_θ(y_t) of every sampled token, differentiable,
with logits in fp32 one slice of rows at a time: [N, V] logits are never materialized, and
the backward pass recomputes each slice. Every objective is then a few lines over the
per-token log-probs lp, the sampler's log-probs μ (vLLM's processed log-probs: the
distribution actually sampled from), advantages A and aggregation weights w:

  ratio ρ = exp(lp - μ)  (policy vs sampler: staleness and engine mismatch in one ratio)

  masked_is  -Σ w · M · S · min(sg ρ, C) · A · lp,
             M drops tokens PPO's clip would (A>0, ρ>1+ε_high or A<0, ρ<1-ε_low). While ρ ≤ C
             the gradient is DAPO's clipped surrogate against μ; no recompute of π_old.
  cispo      -Σ w · S · min(sg ρ, C) · A · lp                              (MiniMax-M1, ScaleRL)
  icepop     -Σ w · S · 1[ρ ∈ [lo, hi]] · sg ρ · A · lp                    (INTELLECT-3)
  gspo       per sequence s = exp(mean_t log ρ), -Σ_seq w · min(s A, clip(s, 1±ε) A)
             (gradient s · A · mean_t ∇lp where unclipped)                  (Qwen GSPO)
  ipo        -Σ w · S · 1[|e^lp - e^μ| ≤ ε] · min(sg ρ, C) · A · lp       (probability-difference mask)
  reinforce  -Σ w · S · A · lp                                             (score function, on-policy only)
  decoupled  -Σ w · S · W(ω) · 1[u inside the clip] · sg u · A · lp        (decoupled PPO, AReaL arXiv:2505.24298)
             three policies instead of two: the sampler μ (stale by up to rollout.max_staleness versions), the
             proximal policy π_prox the trust region is centred on, and the trained π_θ. ω = π_prox / μ is the
             behaviour weight (an importance weight only: capped at is_cap, W(ω) = min(ω, C), or masked,
             W(ω) = ω · 1[ω ≤ C], loss.behaviour_weight), u = π_θ / π_prox the trust-region ratio PPO's clip acts
             on (A>0, u>1+ε_high or A<0, u<1-ε_low: no gradient). It is the gradient of
             -ω · min(u A, clip(u, 1-ε_low, 1+ε_high) A). masked_is clips ρ = ω · u against the sampler, so the more
             stale the data, the more of an improving policy's tokens fall outside the clip and the update is pulled
             back to the old sampler; here staleness only enters as the weight ω.
             π_prox (loss.proximal): "step", the policy at the start of the optimizer step, whose log-probs are the
             trainer's own forward pass (no recompute; with one optimizer step per batch u = 1 and nothing is
             clipped: the objective is then cispo's with behaviour_weight clamp); "reference", loss.kl_ref's
             policy (reset every loss.kl_ref_reset steps): a trust region around the policy of the last reset that
             holds over several steps whatever the data's staleness.

reinforce leaves ρ out: its gradient is the policy gradient only when the tokens were sampled from π_θ, which the
configuration guarantees (rollout.max_staleness 0, no forced tokens); ρ is still measured and logged, and S still
drops a trajectory the sampler and the trainer disagree on.

S is the sequence mask (Trust Region Masking): a trajectory whose mean |ρ - 1| exceeds
loss.seq_mask is dropped whole, since token-level clipping cannot bound a long sequence's
divergence. All coefficients are detached: the loss's value is not an objective, its
gradient is.

The observation loss (loss.observation_weight, ECHO) is added to any of them: λ x the mean over trajectories of
the summed NLL of the environment's output tokens divided by the trajectory's observation length
(observation_weights gives each target its weight).

Truncated sampling (rollout.top_p / top_k). The sampler draws y_t from the policy renormalised over its support S_t
(the tokens top-k / top-p keep), and μ is that renormalised distribution. The ratio then needs the trained policy
renormalised over the same S_t (sampled_logprobs, from the sampler's candidates):

  log π_S(y_t) = z_y - logsumexp_{v ∈ S_t} z_v        (z = logits / temperature)

which only needs the |S_t| logits of the support (one gathered row of the head per candidate, not the vocabulary).
The full-vocabulary log π(y_t) is smaller by log π(S_t) and biases every ratio low (DeepSeek-V3.2, arXiv:2512.02556,
section 3.1; TRL AsyncGRPOTrainer, "Top-k and top-p sampling").

Score centering (loss.score_centering topk; arXiv:2609.20807, Appendix A.2, as in TRL AsyncGRPOTrainer). The token
objectives above are -A · f(ρ_t) ∇log π(y_t) with f(ρ) = ρ g(ρ) (g: the clip mask and cap of the loss type). Its
expectation under the sampler at a position is not 0 when π ≠ μ: E_μ[f(ρ_v) ∇log π(v)] = Σ_v π(v) g(ρ_v) ∇log π(v),
so a constant advantage still pulls π toward μ. Centering subtracts that expectation, estimated from the sampler's
top-k candidates V_t (q_v = μ(v), p_v = π(v)) and one ratio for the tail outside them,
ρ_tail = (1 - Σ_V p) / (1 - Σ_V q), on which Σ_tail π(v) ∇log π(v) = -Σ_V p_v ∇log π(v):

  correction_t = Σ_{v ∈ V_t} sg(p_v (g(ρ_v) - g(ρ_tail))) · log π(v)
  loss         -Σ w · S · (sg(coef_t) · lp_t - A · correction_t)
"""

import logging
import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from palingenesis.evalstats import pass_at_k_rewards
from palingenesis.opd.fused_rkl import Head, unwrap
from palingenesis.opd.losses import SLICE_ELEMENTS
from palingenesis.rl import head_kernels

logger = logging.getLogger(__name__)
# A step with more of its trained tokens left out for an incomplete support than this warns: ties at the k-th logit
# are rare, so a high share means the engine returned raw (not processed) log-probs or too few of them.
SUPPORT_INCOMPLETE_WARN = 0.05

# ------------------------------------------------------------ token log-probs


class LowPrecisionWeight:
    """A bf16 copy of the output head's fp32 master weight, refreshed only when the optimizer
    has changed it (the weight's version counter), so micro-batches share one cast."""

    def __init__(self):
        self.key = None
        self.value = None

    def get(self, weight: Tensor) -> Tensor:
        dtype = torch.bfloat16 if weight.is_cuda else weight.dtype
        key = (weight.data_ptr(), weight._version, dtype)
        if key != self.key:
            self.value, self.key = weight.detach().to(dtype), key
        return self.value


def _logits(h: Tensor, w: Tensor, head: Head) -> tuple[Tensor, Tensor]:
    """(fp32 projection z, the model's logits y) for a slice: bf16 GEMM, fp32 accumulate and output."""
    if h.is_cuda and h.dtype == torch.bfloat16:
        z = torch.mm(h, w.T, out_dtype=torch.float32)
    else:  # other devices: no mixed-dtype GEMM, compute in fp32
        z = torch.mm(h.float(), w.float().T)
    y = z * head.multiplier if head.multiplier != 1.0 else z
    if head.softcap:
        y = head.softcap * torch.tanh(y / head.softcap)
    return z, y


def _linear_logps_and_unit_grad(
    h: Tensor, targets: Tensor, head: Head, w_low: Tensor, rows: int, entropy: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute (log π(targets), entropies, d(log π)/dh) in one forward pass over a frozen linear head.

    Because the head weight is frozen, no dW GEMM is needed; computing the unscaled row gradient
    (onehot(target) - softmax(y)) · dy/dz · W while the slice's logits are already live eliminates
    the backward logit-recomputation GEMM (2 head GEMMs instead of 3) with no extra saved memory."""
    n = h.shape[0]
    out_dtype = torch.promote_types(h.dtype, torch.float32)
    lp = torch.empty(n, dtype=out_dtype, device=h.device)
    ent = torch.empty(n if entropy else 0, dtype=out_dtype, device=h.device)
    dh_unit = torch.empty(h.shape, dtype=h.dtype, device=h.device)
    if n == 0:
        return lp, ent, dh_unit
    fused = head_kernels.available(h) and h.dtype == torch.bfloat16 and w_low.dtype == torch.bfloat16
    slice_n = min(rows, n)
    z_buf = torch.empty((slice_n, w_low.shape[0]), dtype=out_dtype, device=h.device)
    ones = torch.ones(slice_n, dtype=torch.float32, device=h.device) if fused else None
    buffer = torch.empty(slice_n, w_low.shape[0], dtype=h.dtype, device=h.device) if fused else None
    index = None if fused else torch.arange(slice_n, device=h.device)
    for a in range(0, n, rows):
        b = min(a + rows, n)
        r = b - a
        if fused:
            z = torch.mm(h[a:b], w_low.T, out_dtype=torch.float32, out=z_buf[:r])
            lp[a:b], lse_s, e = head_kernels.forward(z, targets[a:b], head.multiplier, head.softcap, entropy)
            if entropy:
                ent[a:b] = e
            grad_z = head_kernels.backward(z, targets[a:b], lse_s, ones[:r], head.multiplier, head.softcap, buffer[:r])
            dh_unit[a:b] = torch.mm(grad_z, w_low)
            continue
        if h.is_cuda and h.dtype == torch.bfloat16 and w_low.dtype == torch.bfloat16:
            z = torch.mm(h[a:b], w_low.T, out_dtype=torch.float32, out=z_buf[:r])
        else:
            z = torch.mm(h[a:b].to(out_dtype), w_low.to(out_dtype).T, out=z_buf[:r])
        y = z * head.multiplier if head.multiplier != 1.0 else z
        if head.softcap:
            y = head.softcap * torch.tanh(y / head.softcap)
        lse_s = y.logsumexp(-1)
        lp[a:b] = y.gather(1, targets[a:b, None]).squeeze(1) - lse_s
        p = (y - lse_s[:, None]).exp()
        if entropy:
            ent[a:b] = lse_s - (p * y).sum(-1)
        grad_y = p.neg_()
        grad_y[index[:r], targets[a:b]] += 1.0
        if head.softcap:
            grad_y.mul_(1 - (y / head.softcap) ** 2)
        if head.multiplier != 1.0:
            grad_y.mul_(head.multiplier)
        grad_z = grad_y.to(h.dtype)
        del y, grad_y
        dh_unit[a:b] = torch.mm(grad_z, w_low)
    return lp, ent, dh_unit


class _LinearTargetLogProbs(torch.autograd.Function):
    """log π(target) for a bias-free linear head (with its multiplier / softcap): two GEMM
    passes per slice and an analytic gradient; the forward keeps each row's log-sum-exp so
    the backward only recomputes the logits. When the head weight is frozen (LoRA), the
    forward computes the unscaled hidden gradient in the same pass (2 head GEMMs total)."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, head, w_low, rows, entropy):
        h = hidden.detach().to(w_low.dtype)
        if (not weight.requires_grad) and hidden.requires_grad:
            lp, ent, dh_unit = _linear_logps_and_unit_grad(h, targets, head, w_low, rows, entropy)
            ctx.save_for_backward(dh_unit)
            ctx.frozen_head = True
            ctx.hidden_dtype = hidden.dtype
            ctx.mark_non_differentiable(ent)
            return lp, ent
        n = h.shape[0]
        lp = torch.empty(n, dtype=torch.float32, device=h.device)
        lse = torch.empty(n, dtype=torch.float32, device=h.device)
        ent = torch.empty(n if entropy else 0, dtype=torch.float32, device=h.device)
        fused = head_kernels.available(h) and h.dtype == torch.bfloat16
        z_buf = (
            torch.empty((min(rows, n), w_low.shape[0]), dtype=torch.float32, device=h.device)
            if fused and n > 0
            else None
        )
        for a in range(0, n, rows):
            b = min(a + rows, n)
            if fused:  # one pass over the slice's logits (head_kernels)
                z = torch.mm(h[a:b], w_low.T, out_dtype=torch.float32, out=z_buf[: b - a])
                lp[a:b], lse[a:b], e = head_kernels.forward(z, targets[a:b], head.multiplier, head.softcap, entropy)
                if entropy:
                    ent[a:b] = e
                continue
            _, y = _logits(h[a:b], w_low, head)
            lse[a:b] = y.logsumexp(-1)
            lp[a:b] = y.gather(1, targets[a:b, None]).squeeze(1) - lse[a:b]
            if entropy:
                p = (y - lse[a:b, None]).exp_()
                ent[a:b] = lse[a:b] - (p * y).sum(-1)
        ctx.save_for_backward(h, targets, lse)
        ctx.frozen_head = False
        ctx.head, ctx.w_low, ctx.rows = head, w_low, rows
        ctx.hidden_dtype, ctx.weight_dtype = hidden.dtype, weight.dtype
        ctx.mark_non_differentiable(ent)
        return lp, ent

    @staticmethod
    def backward(ctx, grad_lp, grad_ent):
        if ctx.frozen_head:
            (dh_unit,) = ctx.saved_tensors
            if not ctx.needs_input_grad[0]:
                return None, None, None, None, None, None, None
            calc_dtype = torch.promote_types(dh_unit.dtype, torch.float32)
            grad_hidden = (dh_unit.to(calc_dtype) * grad_lp[:, None].to(calc_dtype)).to(ctx.hidden_dtype)
            return grad_hidden, None, None, None, None, None, None
        h, targets, lse = ctx.saved_tensors
        head, w_low, rows = ctx.head, ctx.w_low, ctx.rows
        want_hidden, want_weight = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_hidden = torch.zeros(h.shape, dtype=ctx.hidden_dtype, device=h.device) if want_hidden else None
        grad_weight = torch.zeros(w_low.shape, dtype=ctx.weight_dtype, device=h.device) if want_weight else None
        if (not want_hidden and not want_weight) or h.shape[0] == 0:
            return grad_hidden, grad_weight, None, None, None, None, None
        # Skip zero-grad rows (clipped/masked/stale RL tokens) with one compaction pass before the
        # slice loop so 248k-vocab backward GEMMs only run on active tokens.
        nz_idx = grad_lp.ne(0).nonzero(as_tuple=True)[0]
        n_nz = nz_idx.shape[0]
        if n_nz == 0:
            return grad_hidden, grad_weight, None, None, None, None, None
        compacted = n_nz < h.shape[0]
        if compacted:
            h_act = h.index_select(0, nz_idx)
            targets_act = targets.index_select(0, nz_idx)
            lse_act = lse.index_select(0, nz_idx)
            g_act = grad_lp.index_select(0, nz_idx)
        else:
            h_act, targets_act, lse_act, g_act = h, targets, lse, grad_lp
        slice_n = min(rows, n_nz)
        fused = head_kernels.available(h) and h.dtype == torch.bfloat16
        index = None if fused else torch.arange(slice_n, device=h.device)
        buffer = torch.empty(slice_n, w_low.shape[0], dtype=h.dtype, device=h.device) if fused else None
        z_buf = torch.empty(slice_n, w_low.shape[0], dtype=torch.float32, device=h.device) if fused else None
        for a in range(0, n_nz, rows):
            b = min(a + rows, n_nz)
            r = b - a
            h_slice = h_act[a:b]
            g = g_act[a:b].float()
            if fused:  # one pass: softmax, one-hot, softcap / multiplier chain rule, bf16 out
                z = torch.mm(h_slice, w_low.T, out_dtype=torch.float32, out=z_buf[:r])
                grad_z = head_kernels.backward(
                    z, targets_act[a:b], lse_act[a:b], g.contiguous(), head.multiplier, head.softcap, buffer[:r]
                )
            else:
                _, y = _logits(h_slice, w_low, head)
                # d lp / d y = onehot(target) - softmax(y)
                grad_y = (y - lse_act[a:b, None]).exp_().mul_(-g[:, None])
                grad_y[index[:r], targets_act[a:b]] += g
                if head.softcap:
                    grad_y.mul_(1 - (y / head.softcap) ** 2)
                if head.multiplier != 1.0:
                    grad_y.mul_(head.multiplier)
                grad_z = grad_y.to(h.dtype)
                del y, grad_y
            if want_hidden:
                gh_slice = torch.mm(grad_z, w_low).to(ctx.hidden_dtype)
                if compacted:
                    grad_hidden.index_copy_(0, nz_idx[a:b], gh_slice)
                else:
                    grad_hidden[a:b] = gh_slice
            if want_weight:
                if grad_weight.dtype == grad_z.dtype == h_slice.dtype:
                    grad_weight.addmm_(grad_z.T, h_slice)
                elif grad_weight.dtype == torch.float32 and grad_z.is_cuda and grad_z.dtype == torch.bfloat16:
                    torch.addmm(grad_weight, grad_z.T, h_slice, out_dtype=torch.float32, out=grad_weight)
                else:
                    grad_weight.addmm_(grad_z.T.to(grad_weight.dtype), h_slice.to(grad_weight.dtype))
        return grad_hidden, grad_weight, None, None, None, None, None


class _TargetLogProbs(torch.autograd.Function):
    """log π(target) through any head module (autograd per slice in the backward)."""

    @staticmethod
    def forward(ctx, hidden, targets, head, rows, entropy, scale, *params):
        n = hidden.shape[0]
        lp = torch.empty(n, dtype=torch.float32, device=hidden.device)
        ent = torch.empty(n if entropy else 0, dtype=torch.float32, device=hidden.device)
        with torch.no_grad():
            for a in range(0, n, rows):
                logits = head(hidden[a : a + rows]).float() * scale
                lse = torch.logsumexp(logits, -1)
                lp[a : a + rows] = logits.gather(1, targets[a : a + rows, None]).squeeze(1) - lse
                if entropy:
                    ent[a : a + rows] = lse - (torch.softmax(logits, -1) * logits).sum(-1)
        ctx.save_for_backward(hidden, targets)
        ctx.head, ctx.rows, ctx.scale, ctx.params = head, rows, scale, params
        ctx.mark_non_differentiable(ent)
        return lp, ent

    @staticmethod
    def backward(ctx, grad_lp, grad_ent):
        hidden, targets = ctx.saved_tensors
        params = [p for p in ctx.params if p.requires_grad]
        grad_hidden = torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
        grad_params = [torch.zeros_like(p) for p in params]
        starts = list(range(0, hidden.shape[0], ctx.rows))
        active = (
            torch.stack([grad_lp[a : a + ctx.rows].any() for a in starts]).tolist()
            if len(starts) > 1
            else [bool(grad_lp.any())]
        )
        for a, has_grad in zip(starts, active):
            if not has_grad:
                continue
            g = grad_lp[a : a + ctx.rows]
            with torch.enable_grad():
                h = hidden[a : a + ctx.rows].detach().requires_grad_(grad_hidden is not None)
                logits = ctx.head(h).float() * ctx.scale
                lp = logits.gather(1, targets[a : a + ctx.rows, None]).squeeze(1) - torch.logsumexp(logits, -1)
                inputs = ([h] if grad_hidden is not None else []) + params
                grads = torch.autograd.grad(lp, inputs, g, allow_unused=True)
            if grad_hidden is not None:
                grad_hidden[a : a + ctx.rows] = grads[0]
                grads = grads[1:]
            for acc, grad in zip(grad_params, grads):
                if grad is not None:
                    acc += grad
        it = iter(grad_params)
        out_params = [next(it) if p.requires_grad else None for p in ctx.params]
        return grad_hidden, None, None, None, None, None, *out_params


def target_logprobs(
    hidden: Tensor,
    head: nn.Module,
    targets: Tensor,
    entropy: bool = False,
    low: LowPrecisionWeight | None = None,
    scale: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """(log π(targets), entropies) for hidden-state rows [N, H]: differentiable log-probs with
    fp32 logits, a slice of rows at a time (and, with `entropy`, the policy's entropy at each
    row, for logging). Linear heads take the fused path: bf16 GEMMs on the GPU with fp32
    accumulation, one cast of the weight per optimizer step (`low`). `scale` multiplies the fp32 logits (1 / the
    sampling temperature): scaling the bf16 hidden state instead would round it once more."""
    rows = max(1, SLICE_ELEMENTS // head.weight.shape[0])
    linear = unwrap(head)
    if linear is not None and (scale == 1.0 or not linear.softcap):  # logits * scale = z * (multiplier * scale)
        if scale != 1.0:
            linear = Head(linear.weight, linear.multiplier * scale, linear.softcap)
        w_low = (low or LowPrecisionWeight()).get(linear.weight)
        with torch.autocast(hidden.device.type, enabled=False):
            return _LinearTargetLogProbs.apply(hidden, linear.weight, targets, linear, w_low, rows, entropy)
    return _TargetLogProbs.apply(hidden, targets, head, rows, entropy, float(scale), *head.parameters())


# ------------------------------------------------- the sampler's candidates


@dataclass
class SamplerCandidates:
    """The sampler's candidates at a micro-batch's trained tokens, padded to [N, K] (most likely first).

    ids, logprobs: [N, K] token ids (0 at padding) and the sampler's processed log-probs μ(v) (-inf at padding).
    support: the candidates are the sampler's support (rollout.top_p / top_k): the policy is renormalised over them.
    complete: [N] bool, the token's support was seen whole: fewer candidates than requested (with exactly as many,
        tokens tied at the k-th logit may be missing; such tokens are left out of the loss). All True without support.
    present: [N] bool, the token has candidates (a forced token has none: it is scored over the whole vocabulary).
    all_present: True when every row has candidates (computed on CPU in `build` to skip `.nonzero()` GPU syncs).
    """

    ids: Tensor
    logprobs: Tensor
    support: bool
    complete: Tensor
    present: Tensor
    all_present: bool | None = None

    @classmethod
    def build(cls, parts, requested: int, support: bool, device) -> "SamplerCandidates":
        """From opd.rollout.Candidates of the micro-batch's trained tokens, in token order (one part per row)."""
        import numpy as np

        counts = np.concatenate([p.counts for p in parts]).astype(np.int64) if parts else np.zeros(0, np.int64)
        flat_ids = np.concatenate([p.ids for p in parts]) if parts else np.zeros(0, np.int32)
        flat_lp = np.concatenate([p.logprobs for p in parts]) if parts else np.zeros(0, np.float32)
        n, width = len(counts), max(1, int(counts.max()) if len(counts) else 1)
        rows = np.repeat(np.arange(n), counts)
        cols = np.arange(len(flat_ids)) - np.repeat(np.cumsum(counts) - counts, counts)
        ids = np.zeros((n, width), np.int64)
        logprobs = np.full((n, width), -np.inf, np.float32)
        ids[rows, cols] = flat_ids
        logprobs[rows, cols] = flat_lp
        present = counts > 0
        complete = counts < requested if support else np.ones(n, bool)
        all_present = bool(present.all())
        return cls(
            torch.from_numpy(ids).to(device, non_blocking=True),
            torch.from_numpy(logprobs).to(device, non_blocking=True),
            support,
            torch.from_numpy(complete).to(device, non_blocking=True),
            torch.from_numpy(present).to(device, non_blocking=True),
            all_present=all_present,
        )


@dataclass
class SampledLogProbs:
    """sampled_logprobs' result. lp: [N] log-prob of each trained token under the distribution the sampler drew it
    from (renormalised over the support with top-p / top-k), differentiable; entropy: [N] that distribution's
    entropy (or [0]); candidate_lp: [N, K] log-probs of the candidates under the same distribution, differentiable
    (-inf at padding); valid: [N] bool, False for tokens to leave out of the loss (support possibly incomplete, or the
    sampled token missing from it); sampler: the candidates."""

    lp: Tensor
    entropy: Tensor
    candidate_lp: Tensor
    valid: Tensor
    sampler: SamplerCandidates


class _GatheredLogits(torch.autograd.Function):
    """z[n, j] = hidden[n] · weight[ids[n, j]]: the raw projection of a few chosen tokens per row (computed in fp32,
    or fp64 for fp64 inputs, from the head's low-precision copy, as the full-vocabulary path accumulates bf16 GEMMs
    in fp32), a slice of rows at a time; the backward recomputes the gathered rows instead of keeping them.

    Memory: when the head's weight trains, the backward returns its gradient in `weight.dtype` (bf16 for bf16 heads,
    accumulating unique active token rows in fp32 first so there is neither bf16 atomicAdd drift nor an extra full
    [V, H] fp32 buffer). Zero-gradient entries (padded candidates, clipped/masked RL tokens) are skipped so padded
    slots (id=0) never contend on row 0 of `grad_weight`. A frozen head (LoRA) allocates none."""

    @staticmethod
    def forward(ctx, hidden, weight, ids, w_low, rows):
        dtype = torch.promote_types(torch.promote_types(w_low.dtype, hidden.dtype), torch.float32)
        z = torch.empty(ids.shape, dtype=dtype, device=hidden.device)
        for a in range(0, ids.shape[0], rows):
            gathered = w_low[ids[a : a + rows]].to(dtype)  # [r, J, H]
            z[a : a + rows] = torch.bmm(gathered, hidden[a : a + rows].detach().to(dtype).unsqueeze(-1)).squeeze(-1)
        ctx.save_for_backward(hidden, ids)
        ctx.w_low, ctx.rows, ctx.weight_shape, ctx.weight_dtype, ctx.dtype = (
            w_low,
            rows,
            weight.shape,
            weight.dtype,
            dtype,
        )
        return z

    @staticmethod
    def backward(ctx, grad_z):
        hidden, ids = ctx.saved_tensors
        w_low, rows = ctx.w_low, ctx.rows
        want_hidden, want_weight = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_hidden = torch.zeros(hidden.shape, dtype=hidden.dtype, device=hidden.device) if want_hidden else None
        grad_weight = (
            torch.zeros(ctx.weight_shape, dtype=ctx.weight_dtype, device=hidden.device) if want_weight else None
        )
        if (not want_hidden and not want_weight) or ids.numel() == 0:
            return grad_hidden, grad_weight, None, None, None
        # Filter zero-gradient entries (padded candidate slots with id=0 and clipped/masked RL tokens) once so
        # padded slots never scatter-add into row 0 of grad_weight.
        nz_rows, nz_cols = grad_z.ne(0).nonzero(as_tuple=True)
        m = nz_rows.shape[0]
        if m == 0:
            return grad_hidden, grad_weight, None, None, None
        sparse_hidden = want_hidden and (m * 2 < ids.numel())
        active_ids = ids[nz_rows, nz_cols] if (want_weight or sparse_hidden) else None
        active_g = grad_z[nz_rows, nz_cols].to(ctx.dtype) if (want_weight or sparse_hidden) else None
        flat_chunk = max(1, GATHER_ELEMENTS // max(1, hidden.shape[1]))
        if want_hidden:
            if sparse_hidden:
                gh_acc = (
                    grad_hidden
                    if hidden.dtype == ctx.dtype
                    else torch.zeros(hidden.shape, dtype=ctx.dtype, device=hidden.device)
                )
                for a in range(0, m, flat_chunk):
                    b = min(a + flat_chunk, m)
                    w_c = w_low.index_select(0, active_ids[a:b]).to(ctx.dtype)
                    gh_acc.index_add_(0, nz_rows[a:b], active_g[a:b].unsqueeze(-1) * w_c)
                if gh_acc is not grad_hidden:
                    grad_hidden.copy_(gh_acc.to(hidden.dtype))
            else:
                for a in range(0, ids.shape[0], rows):
                    g = grad_z[a : a + rows].to(ctx.dtype)
                    gathered = w_low[ids[a : a + rows]].to(ctx.dtype)
                    grad_hidden[a : a + rows] = torch.bmm(g.unsqueeze(1), gathered).squeeze(1).to(hidden.dtype)
        if want_weight:
            if ctx.weight_dtype == ctx.dtype:
                for a in range(0, m, flat_chunk):
                    b = min(a + flat_chunk, m)
                    h_c = hidden.index_select(0, nz_rows[a:b]).to(ctx.dtype)
                    grad_weight.index_add_(0, active_ids[a:b], active_g[a:b].unsqueeze(-1) * h_c)
            else:
                # Accumulate unique active token rows in fp32/fp64 then copy once into low-precision grad_weight.
                uniq_ids, inv = torch.unique(active_ids, return_inverse=True)
                uniq_grad = torch.zeros((uniq_ids.shape[0], hidden.shape[1]), dtype=ctx.dtype, device=hidden.device)
                for a in range(0, m, flat_chunk):
                    b = min(a + flat_chunk, m)
                    h_c = hidden.index_select(0, nz_rows[a:b]).to(ctx.dtype)
                    uniq_grad.index_add_(0, inv[a:b], active_g[a:b].unsqueeze(-1) * h_c)
                grad_weight.index_copy_(0, uniq_ids, uniq_grad.to(ctx.weight_dtype))
        return grad_hidden, grad_weight, None, None, None


GATHER_ELEMENTS = 2**25  # fp32 elements of gathered head rows per slice (128 MiB)


def candidate_logits(hidden: Tensor, head: nn.Module, ids: Tensor, low=None, scale: float = 1.0) -> Tensor:
    """[N, J] logits (the model's: multiplier, soft-capping) of the tokens `ids` [N, J] at each row of `hidden`
    [N, H], times `scale`, in fp32 (fp64 for fp64 inputs) and differentiable. Needs a bias-free linear head (opd.fused_rkl.unwrap)."""
    linear = unwrap(head)
    if linear is None:
        raise ValueError(
            "renormalising over the sampler's candidates (rollout.top_p / top_k, loss.score_centering) needs a plain "
            "linear output head (no bias)"
        )
    w_low = (low or LowPrecisionWeight()).get(linear.weight)
    rows = max(1, GATHER_ELEMENTS // max(1, ids.shape[1] * w_low.shape[1]))
    with torch.autocast(hidden.device.type, enabled=False):
        y = _GatheredLogits.apply(hidden, linear.weight, ids, w_low, rows)
        if linear.multiplier != 1.0:
            y = y * linear.multiplier
        if linear.softcap:
            y = linear.softcap * torch.tanh(y / linear.softcap)
        return y * scale if scale != 1.0 else y


def sampled_logprobs(
    hidden: Tensor,
    head: nn.Module,
    targets: Tensor,
    sampler: SamplerCandidates,
    entropy: bool = False,
    low: LowPrecisionWeight | None = None,
    scale: float = 1.0,
) -> SampledLogProbs:
    """target_logprobs for tokens sampled with candidates: log π_S(y_t) = z_y - logsumexp_{v ∈ S_t} z_v over the
    sampler's support S_t when `sampler.support` (z = logits x scale; its gradient flows through the
    renormalisation; the entropy is that of π_S), the full-vocabulary log π(y_t) otherwise and for tokens without
    candidates. Also the log-probs of every candidate under the same distribution (score centering): over the support
    z_v - logsumexp_S z, over the vocabulary log π(y) + z_v - z_y (exact, and the gradient of the normaliser flows
    through log π(y))."""
    n = targets.shape[0]
    device = hidden.device
    pad = torch.isneginf(sampler.logprobs)  # [N, K]
    z = candidate_logits(hidden, head, torch.cat([targets[:, None], sampler.ids], 1), low, scale)
    z_y, z_c = z[:, 0], z[:, 1:]
    if not sampler.support:
        # Score centering without top-p / top-k support renormalisation: every token uses the full vocabulary,
        # avoiding two nonzero() GPU syncs plus index_select / index_copy.
        lp_full, ent_full = target_logprobs(hidden, head, targets, entropy, low, scale)
        lp = lp_full.to(z.dtype)
        candidate_lp = (lp[:, None] + (z_c - z_y[:, None])).masked_fill(pad, float("-inf"))
        ent = ent_full.to(z.dtype) if entropy else torch.zeros(0, dtype=z.dtype, device=device)
        return SampledLogProbs(lp, ent, candidate_lp, torch.ones(n, dtype=torch.bool, device=device), sampler)
    renormalised = sampler.present
    member = ((sampler.ids == targets[:, None]) & ~pad).any(1)
    valid = ~renormalised | (sampler.complete & member)
    if sampler.all_present is True:
        # Every token has sampler candidates (known on CPU from SamplerCandidates.build): avoid two nonzero() GPU
        # syncs plus index_select / index_copy.
        zs = z_c.masked_fill(pad, float("-inf"))
        lse = torch.logsumexp(zs, -1)
        lp = z_y - lse
        candidate_lp = zs - lse[:, None]
        if entropy:
            with torch.no_grad():
                probs = candidate_lp.detach().exp()
                ent = lse - (probs * zs.masked_fill(pad, 0.0)).sum(-1)
        else:
            ent = torch.zeros(0, dtype=z.dtype, device=device)
        return SampledLogProbs(lp, ent, candidate_lp, valid, sampler)
    lp = torch.zeros(n, dtype=z.dtype, device=device)
    ent = torch.zeros(n if entropy else 0, dtype=z.dtype, device=device)
    candidate_lp = torch.full(z_c.shape, float("-inf"), dtype=z.dtype, device=device)
    over = renormalised.nonzero().squeeze(1)
    full = (~renormalised).nonzero().squeeze(1)
    if over.numel():
        zs = z_c.index_select(0, over).masked_fill(pad.index_select(0, over), float("-inf"))
        lse = torch.logsumexp(zs, -1)
        lp = lp.index_copy(0, over, z_y.index_select(0, over) - lse)
        candidate_lp = candidate_lp.index_copy(0, over, zs - lse[:, None])
        if entropy:
            with torch.no_grad():
                probs = (zs - lse[:, None]).exp()
                ent[over] = lse - (probs * zs.masked_fill(pad.index_select(0, over), 0.0)).sum(-1)
    if full.numel():
        lp_full, ent_full = target_logprobs(
            hidden.index_select(0, full), head, targets.index_select(0, full), entropy, low, scale
        )
        lp_full = lp_full.to(z.dtype)
        lp = lp.index_copy(0, full, lp_full)
        shift = z_c.index_select(0, full) - z_y.index_select(0, full)[:, None]
        candidate_lp = candidate_lp.index_copy(
            0, full, (lp_full[:, None] + shift).masked_fill(pad.index_select(0, full), float("-inf"))
        )
        if entropy:
            ent[full] = ent_full.to(z.dtype)
    return SampledLogProbs(lp, ent, candidate_lp, valid, sampler)


def _keep_factor(config, ratio: Tensor, advantage: Tensor, p: Tensor | None = None, q: Tensor | None = None) -> Tensor:
    """g(ρ) = f(ρ) / ρ of the loss type's token coefficient f (its clip mask and cap; ρ = 0 is finite): the factor
    score centering weighs each candidate's π(v) ∇log π(v) by. `advantage` broadcasts against `ratio`; `p`, `q`: the
    policy's and the sampler's probabilities (ipo's mask)."""
    capped = torch.where(ratio > config.is_cap, config.is_cap / ratio.clamp(min=1e-30), torch.ones_like(ratio))
    if config.type == "masked_is":
        clipped = ((advantage > 0) & (ratio > 1 + config.eps_high)) | ((advantage < 0) & (ratio < 1 - config.eps_low))
        return (~clipped).float() * capped
    if config.type == "cispo":
        is_floor = float(getattr(config, "is_floor", 0.0) or 0.0)
        if is_floor > 0.0:
            return (~((advantage < 0) & (ratio < is_floor))).float() * capped
        return capped
    if config.type == "icepop":
        return ((ratio >= config.icepop_low) & (ratio <= config.icepop_high)).float()
    if config.type == "ipo":
        return ((p - q).abs() <= config.ipo_eps).float() * capped
    if config.type == "decoupled" and getattr(config, "proximal", "step") == "step":  # u = 1: f(ρ) = W(ρ)
        return (ratio <= config.is_cap).float() if getattr(config, "behaviour_weight", "clamp") == "mask" else capped
    if not isinstance(config.type, str) or config.type not in ("gspo", "aspo", "reinforce", "decoupled"):
        obj_fn = _resolve_rl_objective(config.type)
        custom_kf = getattr(obj_fn, "keep_factor", None)
        if callable(custom_kf):
            return custom_kf(config, ratio, advantage, p, q)
        if getattr(obj_fn, "supports_centering", False):
            ctx = TokenContext(
                ratio=ratio,
                log_ratio=ratio.clamp(min=1e-30).log(),
                advantage=advantage,
                forced=None,
                config=config,
                _p=p,
                _q=q,
            )
            out = obj_fn(ctx)
            factor = out[0] if isinstance(out, tuple) else out
            return torch.where(ratio > 0, factor / ratio.clamp(min=1e-30), torch.zeros_like(ratio))
    raise ValueError(f"loss.score_centering is not defined for loss.type {config.type!r}")


def centering_correction(sampled: SampledLogProbs, advantage: Tensor, config) -> tuple[Tensor, dict[str, Tensor]]:
    """Score centering's per-token term Σ_v sg(p_v (g(ρ_v) - g(ρ_tail))) log π(v) over the sampler's top
    loss.score_centering_k candidates (see the module docstring), differentiable through log π(v); and statistics
    (sampler_mass: Σ_V q summed over tokens, the share of the sampler's mass the candidates cover)."""
    k = config.score_centering_k
    lp_v = sampled.candidate_lp[:, :k]
    mu_v = sampled.sampler.logprobs[:, :k]
    with torch.no_grad():
        q = mu_v.exp()  # 0 at padding
        p = lp_v.detach().exp()
        ratio = p / q.clamp(min=torch.finfo(q.dtype).tiny)
        a = advantage[:, None]
        g_v = _keep_factor(config, ratio, a, p, q)
        rest_q, rest_p = (1 - q.sum(-1)).clamp(min=0.0), (1 - p.sum(-1)).clamp(min=0.0)
        tail_ratio = rest_p / rest_q.clamp(min=torch.finfo(q.dtype).tiny)
        g_tail = _keep_factor(config, tail_ratio[:, None], a, rest_p[:, None], rest_q[:, None])
        g_tail = g_tail.masked_fill((rest_q <= 1e-6)[:, None], 0.0)  # no tail: the candidates hold the whole support
        residual = torch.where(q > 0, p * (g_v - g_tail), torch.zeros_like(p))
        stats = {"sampler_mass": q.sum(), "centered_tokens": (q > 0).any(1).sum().float()}
    correction = (residual * lp_v.masked_fill(q <= 0, 0.0)).sum(-1)
    return correction, stats


def sampling_metrics(values: dict[str, float]) -> dict[str, float]:
    """The step's candidate statistics (sampled_logprobs, score centering) as per-token means."""
    metrics = {}
    if values.get("support_tokens"):
        incomplete = values.get("support_incomplete", 0.0) / values["support_tokens"]
        metrics["sampling/support_incomplete"] = incomplete
        metrics["sampling/support_size"] = values.get("support_size", 0.0) / values["support_tokens"]
        if incomplete > SUPPORT_INCOMPLETE_WARN:
            logger.warning(
                "%.0f%% of the trained tokens are out of the loss: their support filled every candidate the engine "
                "returned (or lacked the sampled token). The engine's top log-probs must be processed ones "
                "(vLLM --logprobs-mode processed_logprobs) and cover rollout.top_k + 8 tokens.",
                100 * incomplete,
            )
    if values.get("centered_tokens"):
        metrics["sampling/sampler_mass"] = values.get("sampler_mass", 0.0) / values["centered_tokens"]
    return metrics


# ------------------------------------------------------------------ objective


@dataclass(slots=True)
class TokenContext:
    """Per-token tensors passed to a custom RL objective factor function (`rl_objectives`).

    All fields broadcast together, so one function works for sampled tokens and candidate tokens:
        loss = -sum(weight * factor(t) * advantage * sequence_mask * log_pi)
    Return `factor` or `(factor, clipped)`. `p`, `q`, and `u` are computed lazily on first access
    so objectives that only read `ratio` / `advantage` pay zero extra `.exp()` launches.
    """

    ratio: Tensor
    log_ratio: Tensor
    advantage: Tensor
    forced: Tensor | None
    config: Any
    _lp: Tensor | None = None
    _behaviour: Tensor | None = None
    _proximal: Tensor | None = None
    _sampled_valid: Tensor | None = None
    _p: Tensor | None = None
    _q: Tensor | None = None
    _u: Tensor | None = None

    @property
    def p(self) -> Tensor:
        if self._p is None:
            self._p = self._lp.exp() if self._lp is not None else torch.zeros_like(self.ratio)
        return self._p

    @property
    def q(self) -> Tensor:
        if self._q is None:
            self._q = self._behaviour.exp() if self._behaviour is not None else torch.zeros_like(self.ratio)
        return self._q

    @property
    def u(self) -> Tensor:
        if self._u is None:
            if self._proximal is None or self._lp is None:
                self._u = torch.ones_like(self.ratio)
            else:
                log_u = self._lp - self._proximal
                if self._sampled_valid is not None:
                    log_u = log_u.masked_fill(~self._sampled_valid, 0.0)
                self._u = log_u.exp()
        return self._u


_RL_OBJECTIVE_CACHE: dict[str, Any] = {}


def _resolve_rl_objective(spec: Any) -> Any:
    if not isinstance(spec, str):
        return spec
    obj = _RL_OBJECTIVE_CACHE.get(spec)
    if obj is None:
        from palingenesis.components import resolve_component

        obj = resolve_component("rl_objectives", spec)
        _RL_OBJECTIVE_CACHE[spec] = obj
    return obj


def _scale_advantage(advantage: Tensor, config) -> Tensor:
    pos_scale = float(getattr(config, "pos_adv_scale", 1.0))
    neg_scale = float(getattr(config, "neg_adv_scale", 1.0))
    if pos_scale == 1.0 and neg_scale == 1.0:
        return advantage
    return torch.where(
        advantage > 0, advantage * pos_scale, torch.where(advantage < 0, advantage * neg_scale, advantage)
    )


def clipped_mask(
    lp: Tensor,
    behaviour: Tensor,
    advantage: Tensor,
    config,
    *,
    log_ratio: Tensor | None = None,
    ratio: Tensor | None = None,
    seq: Tensor | None = None,
    n_seq: int | None = None,
    seq_len: Tensor | None = None,
    proximal: Tensor | None = None,
    sampled: SampledLogProbs | None = None,
    fresh: Tensor | None = None,
) -> Tensor:
    """Per-token boolean clip/mask indicator matching `policy_loss` for every `loss.type`."""
    with torch.no_grad():
        if log_ratio is None:
            log_ratio = lp.detach() - behaviour
            if sampled is not None:
                log_ratio = log_ratio.masked_fill(~sampled.valid, 0.0)
            if fresh is not None:
                log_ratio = log_ratio.masked_fill(~fresh, 0.0)
        if ratio is None:
            ratio = log_ratio.exp()
        advantage = _scale_advantage(advantage, config)
        kind = config.type
        if kind == "gspo":
            if seq is None or n_seq is None or seq_len is None:
                return torch.zeros_like(ratio, dtype=torch.bool)
            seq_log_ratio = (
                torch.zeros(n_seq, dtype=log_ratio.dtype, device=lp.device).index_add_(0, seq, log_ratio) / seq_len
            )
            s = seq_log_ratio.exp()
            seq_adv = (
                torch.zeros(n_seq, dtype=advantage.dtype, device=lp.device).index_add_(0, seq, advantage) / seq_len
            )
            seq_clipped = ((seq_adv > 0) & (s > 1 + config.gspo_eps)) | ((seq_adv < 0) & (s < 1 - config.gspo_eps))
            return seq_clipped[seq]
        if kind == "masked_is":
            return ((advantage > 0) & (ratio > 1 + config.eps_high)) | ((advantage < 0) & (ratio < 1 - config.eps_low))
        if kind == "cispo":
            is_floor = float(getattr(config, "is_floor", 0.0) or 0.0)
            if is_floor > 0.0:
                return (ratio > config.is_cap) | ((advantage < 0) & (ratio < is_floor))
            return ratio > config.is_cap
        if kind == "aspo":
            inv_ratio = 1.0 / ratio.clamp(min=1e-6)
            pos_lo, pos_hi = 1.0 - config.eps_low, 1.0 + config.eps_high
            pos_clipped = (advantage > 0) & ((inv_ratio < pos_lo) | (inv_ratio > pos_hi))
            neg_low = (advantage < 0) & (ratio < 1.0 - config.eps_low)
            return pos_clipped | neg_low | ((advantage < 0) & (ratio > config.is_cap))
        if kind == "icepop":
            return (ratio < config.icepop_low) | (ratio > config.icepop_high)
        if kind == "ipo":
            return (lp.detach().exp() - behaviour.exp()).abs() > config.ipo_eps
        if kind == "reinforce":
            return torch.zeros_like(ratio, dtype=torch.bool)
        if kind == "decoupled":
            log_u = torch.zeros_like(log_ratio) if proximal is None else lp.detach() - proximal
            if proximal is not None and sampled is not None:
                log_u = log_u.masked_fill(~sampled.valid, 0.0)
            if proximal is not None and fresh is not None:
                log_u = log_u.masked_fill(~fresh, 0.0)
            u = log_u.exp()
            return ((advantage > 0) & (u > 1 + config.eps_high)) | ((advantage < 0) & (u < 1 - config.eps_low))
        obj_fn = _resolve_rl_objective(kind)
        if getattr(obj_fn, "whole_sequence", False):
            return torch.zeros_like(ratio, dtype=torch.bool)
        ctx = TokenContext(
            ratio=ratio,
            log_ratio=log_ratio,
            advantage=advantage,
            forced=None,
            config=config,
            _lp=lp.detach(),
            _behaviour=behaviour,
            _proximal=proximal,
            _sampled_valid=sampled.valid if sampled is not None else None,
        )
        out = obj_fn(ctx)
        if isinstance(out, tuple) and len(out) == 2:
            return out[1].bool()
        return torch.zeros_like(ratio, dtype=torch.bool)


def policy_loss(
    lp: Tensor,
    behaviour: Tensor,
    advantage: Tensor,
    weight: Tensor,
    seq: Tensor,
    n_seq: int,
    seq_len: Tensor,
    config,
    forced: Tensor | None = None,
    sampled: SampledLogProbs | None = None,
    proximal: Tensor | None = None,
    fresh: Tensor | None = None,
    *,
    details: dict[str, Tensor] | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """The loss over a micro-batch's trained tokens.

    lp, behaviour, advantage, weight, seq: [N] per token (seq: the token's sequence index in
    0..n_seq-1); seq_len: [n_seq] trained tokens per sequence; config: the RLLossConfig; forced: [N] bool or None,
    tokens whose behaviour log-prob is a forcing probability (think-skip): their ratio is an intended importance
    weight, so it stays out of the sampler-mismatch statistics and the sequence mask. sampled: sampled_logprobs'
    result when the tokens came with the sampler's candidates (lp is then sampled.lp): tokens it marks invalid are
    left out of the loss, and loss.score_centering uses its candidates. proximal: [N] or None, log π_prox of each
    token for loss.type decoupled (None: the policy as it is now, lp detached: loss.proximal step). fresh: [N] bool
    or None, False for tokens sampled by a policy version older than rollout.max_staleness (rollout.stale mask): they
    are left out of the loss and of its statistics' ratios (counted as stale_masked).
    Returns the loss (to backward) and summed statistics as 0-d tensors (no host sync).
    """
    centering = getattr(config, "score_centering", "off") != "off"
    if centering and sampled is None:
        raise ValueError("loss.score_centering needs the sampler's candidates (sampled_logprobs)")
    candidate_stats = {}
    if fresh is not None:
        weight = weight * fresh
        candidate_stats["stale_masked"] = (~fresh).sum().float()
    if sampled is not None:
        weight = weight * sampled.valid
        if sampled.sampler.support:
            with torch.no_grad():
                counted = sampled.sampler.present
                candidate_stats.update(
                    {
                        "support_tokens": counted.sum().float(),
                        "support_incomplete": (counted & ~sampled.valid).sum().float(),
                        "support_size": (~torch.isneginf(sampled.sampler.logprobs) & counted[:, None]).sum().float(),
                    }
                )
    with torch.no_grad():
        log_ratio = lp.detach() - behaviour
        active = torch.ones(lp.shape, dtype=torch.bool, device=lp.device)
        if sampled is not None:
            # a token left out of the loss (its support may be incomplete, or lacks the sampled token) has no
            # meaningful ratio: it counts as on-policy (ρ = 1) in the sequence deviation (loss.seq_mask), gspo's
            # sequence ratio, the mismatch statistics and its (zero-weighted) coefficient, which stays finite
            log_ratio = log_ratio.masked_fill(~sampled.valid, 0.0)
            active = active & sampled.valid
        if fresh is not None:  # too old to train: like a token left out above, it counts as on-policy
            log_ratio = log_ratio.masked_fill(~fresh, 0.0)
            active = active & fresh
        ratio = log_ratio.exp()
        deviation = (ratio - 1).abs()
        seen = ratio  # the sampler-mismatch view of the ratios
        if forced is not None:
            deviation = deviation.masked_fill(forced, 0.0)
            seen = ratio.masked_fill(forced, 1.0)
        eff_seq_len = (
            torch.zeros(n_seq, dtype=seq_len.dtype, device=lp.device)
            .index_add_(0, seq, active.to(seq_len.dtype))
            .clamp(min=1.0)
            if (sampled is not None or fresh is not None)
            else seq_len
        )
        seq_deviation = (
            torch.zeros(n_seq, dtype=deviation.dtype, device=lp.device).index_add_(0, seq, deviation) / eff_seq_len
        )
        keep_seq = (
            seq_deviation <= config.seq_mask
            if config.seq_mask > 0
            else torch.ones_like(seq_deviation, dtype=torch.bool)
        )
        s_mask = keep_seq[seq].float()
        stats = {  # tensors: the caller syncs once per step
            "tokens": torch.tensor(float(lp.numel()), device=lp.device),
            "ratio": seen.sum(),
            "ratio_max": seen.max(),
            "abs_ratio_dev": deviation.sum(),
            "mismatch_k3": (
                ratio - 1 - log_ratio if forced is None else (ratio - 1 - log_ratio).masked_fill(forced, 0.0)
            ).sum(),
            "seq_masked": (~keep_seq).sum().float(),
            "sequences": torch.tensor(float(n_seq), device=lp.device),
            **candidate_stats,
        }

    advantage = _scale_advantage(advantage, config)
    if config.type == "gspo":
        with torch.no_grad():
            seq_log_ratio = (
                torch.zeros(n_seq, dtype=log_ratio.dtype, device=lp.device).index_add_(0, seq, log_ratio) / eff_seq_len
            )
            s = seq_log_ratio.exp()
            active_adv = (
                advantage * active.to(advantage.dtype) if (sampled is not None or fresh is not None) else advantage
            )
            seq_adv = (
                torch.zeros(n_seq, dtype=advantage.dtype, device=lp.device).index_add_(0, seq, active_adv) / eff_seq_len
            )
            clipped = ((seq_adv > 0) & (s > 1 + config.gspo_eps)) | ((seq_adv < 0) & (s < 1 - config.gspo_eps))
            clipped_tok = clipped[seq]
            # Use torch.where instead of (~clipped).float() * s so an overflowed clipped s=inf yields 0.0, not NaN.
            safe_s = torch.where(clipped, torch.zeros_like(s), s)
            coef = safe_s[seq] * advantage / eff_seq_len[seq] * s_mask
            stats["clipped"] = clipped_tok.sum().float()
            if details is not None:
                details["clipped"] = clipped_tok
                details["log_ratio"] = log_ratio
                details["ratio"] = ratio
        return -(weight * coef * lp).sum(), stats

    with torch.no_grad():
        capped = ratio.clamp(max=config.is_cap)
        if config.type == "masked_is":
            clipped = ((advantage > 0) & (ratio > 1 + config.eps_high)) | (
                (advantage < 0) & (ratio < 1 - config.eps_low)
            )
            coef = (~clipped).float() * capped * advantage
        elif config.type == "cispo":
            is_floor = float(getattr(config, "is_floor", 0.0) or 0.0)
            if is_floor > 0.0:
                neg_low = (advantage < 0) & (ratio < is_floor)
                clipped = (ratio > config.is_cap) | neg_low
                coef = (~neg_low).float() * capped * advantage
            else:
                clipped = ratio > config.is_cap
                coef = capped * advantage
        elif config.type == "aspo":
            # ASPO (Wang et al., arXiv:2510.06062): invert importance weight for positive advantages
            # (soft dual-clipped reciprocal ratio 1/rho in [1-eps_low, 1+eps_high] boosts lagging tokens
            # and damps over-confident ones) while lower-bounding negative advantages at 1-eps_low.
            inv_ratio = 1.0 / ratio.clamp(min=1e-6)
            pos_lo, pos_hi = 1.0 - config.eps_low, 1.0 + config.eps_high
            pos_w = inv_ratio.clamp(min=pos_lo, max=pos_hi)
            neg_low = (advantage < 0) & (ratio < 1.0 - config.eps_low)
            pos_clipped = (advantage > 0) & ((inv_ratio < pos_lo) | (inv_ratio > pos_hi))
            clipped = pos_clipped | neg_low | ((advantage < 0) & (ratio > config.is_cap))
            coef = torch.where(advantage > 0, pos_w * advantage, (~neg_low).float() * capped * advantage)
        elif config.type == "icepop":
            clipped = (ratio < config.icepop_low) | (ratio > config.icepop_high)
            # torch.where avoids 0.0 * inf = NaN when an outlier async ratio overflows exp()
            coef = torch.where(clipped, torch.zeros_like(ratio), ratio * advantage)
        elif config.type == "ipo":
            clipped = (lp.detach().exp() - behaviour.exp()).abs() > config.ipo_eps
            coef = (~clipped).float() * capped * advantage
        elif config.type == "reinforce":
            if forced is not None and bool(forced.any()):
                raise ValueError("loss.type reinforce cannot train forced tokens (they need an importance weight)")
            clipped = torch.zeros_like(ratio, dtype=torch.bool)
            coef = advantage
        elif config.type == "decoupled":
            # u = π_θ / π_prox (the clip's ratio), ω = π_prox / μ = ρ / u (the behaviour weight)
            log_u = torch.zeros_like(log_ratio) if proximal is None else lp.detach() - proximal
            if proximal is not None and sampled is not None:
                log_u = log_u.masked_fill(~sampled.valid, 0.0)
            if proximal is not None and fresh is not None:
                log_u = log_u.masked_fill(~fresh, 0.0)
            u = log_u.exp()
            omega = (log_ratio - log_u).exp()
            clipped = ((advantage > 0) & (u > 1 + config.eps_high)) | ((advantage < 0) & (u < 1 - config.eps_low))
            over = omega > config.is_cap
            if getattr(config, "behaviour_weight", "clamp") == "mask":
                held = torch.where(over, torch.zeros_like(omega), omega)
            else:
                held = omega.clamp(max=config.is_cap)
            # torch.where avoids 0.0 * inf = NaN when a clipped proximal ratio u overflows exp()
            coef = torch.where(clipped, torch.zeros_like(u), held * u * advantage)
            stats["behaviour_capped"] = over.sum().float()
            stats["behaviour_weight"] = held.sum() if forced is None else held.masked_fill(forced, 0.0).sum()
            stats["proximal_dev"] = (u - 1).abs().sum()
        else:
            obj_fn = _resolve_rl_objective(config.type)
            if getattr(obj_fn, "whole_sequence", False):
                return obj_fn(
                    lp,
                    behaviour,
                    advantage,
                    weight,
                    seq,
                    n_seq,
                    seq_len,
                    config,
                    forced=forced,
                    sampled=sampled,
                    proximal=proximal,
                    fresh=fresh,
                    details=details,
                )
            ctx = TokenContext(
                ratio=ratio,
                log_ratio=log_ratio,
                advantage=advantage,
                forced=forced,
                config=config,
                _lp=lp.detach(),
                _behaviour=behaviour,
                _proximal=proximal,
                _sampled_valid=sampled.valid if sampled is not None else None,
            )
            out = obj_fn(ctx)
            if isinstance(out, tuple) and len(out) == 2:
                factor, clipped = out
                clipped = clipped.bool()
            else:
                factor = out
                clipped = torch.zeros_like(ratio, dtype=torch.bool)
            coef = factor * advantage
        coef = coef * s_mask
        stats["clipped"] = clipped.sum().float()
        if details is not None:
            details["clipped"] = clipped
            details["log_ratio"] = log_ratio
            details["ratio"] = ratio
    if centering:
        correction, centering_stats = centering_correction(sampled, advantage, config)
        stats.update(centering_stats)
        return -(weight * (coef * lp - s_mask * advantage * correction)).sum(), stats
    return -(weight * coef * lp).sum(), stats


# Buckets of the sampler-mismatch breakdown: the token's position in the completion (tokens after the prompt, tool
# results included: [0, 1024), [1024, 4096), 4096 and beyond), then the policy version that sampled it.
POSITION_BOUNDS = (1024, 4096)
MISMATCH_BUCKETS = ("pos_0_1k", "pos_1k_4k", "pos_4k_plus", "current", "stale")


def mismatch_by_bucket(
    lp: Tensor, behaviour: Tensor, position: Tensor, sampled_by: Tensor, forced: Tensor | None = None
) -> dict[str, Tensor]:
    """policy_loss's mismatch statistics (k3 = ρ - 1 - log ρ and |ρ - 1|) summed per bucket, with the bucket's token
    count, as 0-d tensors (no host sync): mismatch_k3/<bucket>, abs_ratio_dev/<bucket>, bucket_tokens/<bucket>.

    position: [N] long, the token's index in the completion; sampled_by: [N] long, 0 = sampled by the policy being
    trained (the sampler's error alone), 1 = by an older version (staleness on top), -1 = unknown (counted in the
    position buckets only). Tokens in `forced` (think-skip) carry an intended importance weight and are left out.
    """
    with torch.no_grad():
        log_ratio = lp.detach() - behaviour
        ratio = log_ratio.exp()
        keep = torch.ones_like(ratio) if forced is None else (~forced).float()
        values = torch.stack([(ratio - 1 - log_ratio) * keep, (ratio - 1).abs() * keep, keep])  # [3, N]
        bounds = torch.tensor(POSITION_BOUNDS, device=position.device, dtype=position.dtype)
        by_position = torch.bucketize(position, bounds, right=True)  # 0, 1, 2
        # columns 3 / 4: current / stale; column 5 collects the unknown ones and is dropped
        by_version = torch.where(sampled_by < 0, 5, 3 + sampled_by.clamp(max=1))
        sums = values.new_zeros(3, 6).index_add_(1, by_position, values).index_add_(1, by_version, values)
    stats = {}
    for i, name in enumerate(MISMATCH_BUCKETS):
        stats[f"mismatch_k3/{name}"] = sums[0, i]
        stats[f"abs_ratio_dev/{name}"] = sums[1, i]
        stats[f"bucket_tokens/{name}"] = sums[2, i]
    return stats


def mismatch_metrics(values: dict[str, float]) -> dict[str, float]:
    """Per-token means of a step's summed mismatch_by_bucket statistics, for the buckets that had tokens, and the
    share of tokens sampled by an older policy version."""
    metrics = {}
    for name in MISMATCH_BUCKETS:
        n = values.get(f"bucket_tokens/{name}", 0.0)
        if n > 0:
            metrics[f"policy/mismatch_k3/{name}"] = values[f"mismatch_k3/{name}"] / n
            metrics[f"policy/abs_ratio_dev/{name}"] = values[f"abs_ratio_dev/{name}"] / n
    versioned = values.get("bucket_tokens/current", 0.0) + values.get("bucket_tokens/stale", 0.0)
    if versioned > 0:
        metrics["policy/stale_tokens"] = values.get("bucket_tokens/stale", 0.0) / versioned
    return metrics


def decoupled_metrics(values: dict[str, float]) -> dict[str, float]:
    """loss.type decoupled and rollout.stale mask: per-token means of a step's summed statistics.
    policy/behaviour_weight (the mean capped weight π_prox / μ), policy/behaviour_capped (share above is_cap),
    policy/proximal_dev (mean |π / π_prox - 1|: 0 with loss.proximal step), policy/stale_masked (share of tokens
    older than rollout.max_staleness, left out)."""
    tokens = max(values.get("tokens", 0.0), 1.0)
    out = {}
    for key in ("behaviour_weight", "behaviour_capped", "proximal_dev", "stale_masked"):
        if key in values:
            out[f"policy/{key}"] = values[key] / tokens
    return out


# ------------------------------------------------------- advantages & weights


def group_rewards(scored, pass_k: int = 1) -> list[float]:
    """The rewards a group's scored rollouts are compared on: their own (pass_k 1), or the pass@k rewards of
    evalstats.pass_at_k_rewards (loss.pass_k), with k capped at the number of scored rollouts."""
    rewards = [t.reward for t in scored]
    if pass_k <= 1 or not rewards:
        return rewards
    return pass_at_k_rewards(rewards, min(pass_k, len(rewards)))


def apply_aem_modulation(groups, strength: float, eps: float = 1e-6) -> dict[str, float]:
    """Adaptive Entropy Modulation (AEM, NeurIPS 2026, arXiv:2605.00425): rescale each assistant turn's advantage by
    the policy's relative confidence in that turn within the prompt group.

    For turn t of rollout i with mean response surprisal s_{i,t} = -mean(log mu):
        z_{i,t} = (s_{i,t} - mean_group(s)) / (std_group(s) + eps)
        alpha_{i,t} = 1 - strength * tanh(z_{i,t})   in [1 - strength, 1 + strength]
        A_{i,t} = alpha_{i,t} * A_i
    Confident turns (z < 0, alpha > 1) are reinforced more on successes (exploitation) and suppressed more on
    failures (breaking overconfident loops), while uncertain turns (z > 0, alpha < 1) are protected on failures
    (preserving exploration) and dampened on lucky successes.
    """
    if strength <= 0.0:
        return {}
    scales_all: list[float] = []
    surprisals_all: list[float] = []
    for group in groups:
        scored = [t for t in group if t.scored]
        if not scored:
            continue
        per_traj = [t.turn_surprisals() for t in scored]
        flat = [s for vals in per_traj for s in vals]
        if len(flat) < 2:
            for t in scored:
                t.turn_advantages = []
            continue
        mean_s = sum(flat) / len(flat)
        var_s = sum((s - mean_s) ** 2 for s in flat) / len(flat)
        sd_s = math.sqrt(var_s)
        surprisals_all.extend(flat)
        for t, vals in zip(scored, per_traj):
            if not vals:
                t.turn_advantages = []
                continue
            alphas = [1.0 - strength * math.tanh((s - mean_s) / (sd_s + eps)) for s in vals]
            t.turn_advantages = [t.advantage * a for a in alphas]
            scales_all.extend(alphas)
    if not scales_all:
        return {}
    return {
        "aem_scale_min": min(scales_all),
        "aem_scale_max": max(scales_all),
        "aem_surprisal_mean": sum(surprisals_all) / max(len(surprisals_all), 1),
    }


def assign_advantages(
    groups,
    std: str = "batch",
    eps: float = 1e-6,
    reduce=None,
    baseline: str = "mean",
    pass_k: int = 1,
    aem_strength: float = 0.0,
    floor: float = 0.0,
    family_keys: list[str] | tuple[str, ...] = (),
    families: tuple[str, ...] = (),
) -> dict[str, float]:
    """Group-relative advantages in place: reward minus the group's baseline, divided by the batch's std of those
    values ("batch"), each task family's std ("family", grouped by `family_keys`), the group's ("group"), or not
    ("none"). Never divides by less than `floor` (+ eps), preventing micro-variance shaped rewards from exploding to
    unit gradient. The baseline is the mean reward of the group's scored rollouts ("mean") or of the other scored
    rollouts ("leave_one_out": n / (n - 1) x the former; a rollout alone in its group has no baseline and gets 0).
    `reduce` sums a list of floats over data-parallel ranks (the batch spans them); `families` fixes the family key
    order across ranks when `std == "family"`.
    pass_k > 1 (loss.pass_k): the rewards are first replaced by their pass@k rewards (group_rewards).
    aem_strength > 0 (loss.aem_strength): applies AEM per-turn confidence modulation (arXiv:2605.00425).
    """
    from palingenesis.rl.pipeline import row_family

    use_family = std == "family"
    fam_of: list[str] = []
    if use_family:
        for group in groups:
            fam_of.append(row_family(group[0].row, list(family_keys)) if group else "other")
        names = list(families) or sorted(set(fam_of))
        by_fam: dict[str, list[float]] = {name: [] for name in names}
    else:
        by_fam = {}

    denom_of: dict[int, float] = {}
    centered = []
    for idx, group in enumerate(groups):
        scored = [t for t in group if t.scored]
        if not scored:
            continue
        rewards = dict(zip(map(id, scored), group_rewards(scored, pass_k)))
        r_vals = list(rewards.values())
        if min(r_vals) == max(r_vals):
            # Exact tie: zero advantages directly instead of amplifying IEEE-754 (r - mean) rounding dust.
            # For turn_rewards on tied groups, honour explicit floor > 0 and otherwise fall back to 1.0
            # instead of dividing by eps (1e-6).
            for t in group:
                t.advantage = 0.0
                t.turn_advantages = []
            if std == "group":
                denom = floor if floor > 0.0 else 1.0
                for t in scored:
                    denom_of[id(t)] = denom
        else:
            mean = sum(r_vals) / len(scored)
            scale = len(scored) / (len(scored) - 1) if baseline == "leave_one_out" and len(scored) > 1 else 1.0
            for t in group:
                t.advantage = (rewards[id(t)] - mean) * scale if t.scored else 0.0
                t.turn_advantages = []
            if std == "group":
                sd = math.sqrt(sum(t.advantage**2 for t in scored) / len(scored))
                denom = max(sd, floor) + eps
                for t in scored:
                    t.advantage /= denom
                    denom_of[id(t)] = denom
        vals = [t.advantage for t in scored]
        centered += vals
        if use_family:
            by_fam.setdefault(fam_of[idx], []).extend(vals)

    stats: dict[str, float] = {}
    if use_family:
        names = list(by_fam)
        sums = [
            x
            for name in names
            for x in (sum(a * a for a in by_fam[name]), float(len(by_fam[name])), sum(map(abs, by_fam[name])))
        ]
        if reduce is not None:
            sums = reduce(sums)
        per_fam = {name: sums[3 * i : 3 * i + 3] for i, name in enumerate(names)}
        total_count = sum(v[1] for v in per_fam.values())
        total_abs = sum(v[2] for v in per_fam.values())
        denom_by_fam = {}
        for name, (sq, n, ab) in per_fam.items():
            sd = math.sqrt(sq / n) if n else 0.0
            denom_by_fam[name] = (max(sd, floor) + eps) if sd > 0.0 else (floor if floor > 0.0 else 1.0)
            if n:
                stats[f"family/{name}/advantage_abs"] = ab / n
                stats[f"family/{name}/advantage_std"] = sd
        for fam, group in zip(fam_of, groups):
            denom = denom_by_fam[fam]
            for t in group:
                t.advantage /= denom
                denom_of[id(t)] = denom
        stats["advantage_abs"] = total_abs / max(1.0, total_count)
    else:
        squares, count, absolute = sum(a * a for a in centered), len(centered), sum(abs(a) for a in centered)
        if reduce is not None:
            squares, count, absolute = reduce([squares, count, absolute])
        if std == "batch" and count:
            sd = math.sqrt(squares / count)
            denom = (max(sd, floor) + eps) if sd > 0.0 else (floor if floor > 0.0 else 1.0)
            for group in groups:
                for t in group:
                    t.advantage /= denom
                    denom_of[id(t)] = denom
        stats["advantage_abs"] = absolute / max(1, count)
    if aem_strength > 0.0:
        stats.update(apply_aem_modulation(groups, aem_strength, eps))
    # Per-turn additive reward offsets (e.g. deterministic tool/hygiene penalties on the exact offending turn):
    # scaled by the same advantage denominator so turn credit is in identical units to episode advantages.
    turn_credit_abs: list[float] = []
    for group in groups:
        for t in group:
            tr_list = getattr(t, "turn_rewards", None)
            if not t.scored or not tr_list:
                continue
            denom = denom_of.get(id(t), 1.0)
            n_turns = len(tr_list)
            base = list(t.turn_advantages) if t.turn_advantages else [t.advantage] * n_turns
            if len(base) < n_turns:
                base.extend([t.advantage] * (n_turns - len(base)))
            for i, tr in enumerate(tr_list):
                offset = float(tr) / denom
                base[i] += offset
                if tr != 0.0:
                    turn_credit_abs.append(abs(offset))
            t.turn_advantages = base
    if turn_credit_abs:
        stats["turn_credit_abs"] = sum(turn_credit_abs) / len(turn_credit_abs)
    return stats


def token_weights(
    groups,
    aggregation: str,
    budget: int,
    sequence_level: bool = False,
    reduce=None,
    family_balance: bool = False,
    family_keys: list[str] | tuple[str, ...] = (),
    families: tuple[str, ...] = (),
) -> dict[int, float]:
    """Per-trajectory weight of each of its trained tokens, keyed by id(trajectory), so that
    micro-batches (and data-parallel ranks, through `reduce`) accumulate exactly the full
    batch's loss:
      prompt       1 / (prompts x the group's trained tokens)       token-mean per prompt, mean over prompts
      token        1 / (all trained tokens)                          DAPO
      constant     1 / (trained sequences x completion budget)       Dr. GRPO
      sqrt_prompt  1 / (sum_g sqrt(L_g) x sqrt(L_group))             geometric midpoint between prompt and token
    With `family_balance=True` (loss.family_balance), each active task family (grouped by `family_keys`)
    is aggregated on its own and scaled by 1 / n_active_families so every active family receives equal loss mass.
    `sequence_level` (GSPO): 1 / (prompts x the group's trained sequences) per sequence.
    """
    if family_balance:
        from palingenesis.rl.pipeline import row_family

        by_fam: dict[str, list] = {name: [] for name in families}
        for g in groups:
            if not g:
                continue
            by_fam.setdefault(row_family(g[0].row, list(family_keys)), []).append(g)
        names = list(by_fam)
        present = [float(any(t.trained and t.sampled_tokens for g in by_fam[name] for t in g)) for name in names]
        if reduce is not None:
            present = reduce(present)
        active = [name for name, has in zip(names, present) if has > 0]
        if not active:
            return {}
        factor = 1.0 / len(active)
        weights: dict[int, float] = {}
        for name in active:
            fam_w = token_weights(by_fam[name], aggregation, budget, sequence_level, reduce)
            weights.update({k: v * factor for k, v in fam_w.items()})
        return weights
    trained = [[t for t in g if t.trained and t.sampled_tokens] for g in groups]
    trained = [g for g in trained if g]
    group_lens = [sum(t.sampled_tokens for t in g) for g in trained]
    totals = [
        float(len(trained)),
        float(sum(group_lens)),
        float(sum(len(g) for g in trained)),
        sum(math.sqrt(n) for n in group_lens),
    ]
    prompts, total_tokens, sequences, sqrt_total = reduce(totals) if reduce is not None else totals
    weights: dict[int, float] = {}
    for g, group_tokens in zip(trained, group_lens):
        for t in g:
            if sequence_level:
                weights[id(t)] = 1.0 / (prompts * len(g))
            elif aggregation == "prompt":
                weights[id(t)] = 1.0 / (prompts * group_tokens)
            elif aggregation == "token":
                weights[id(t)] = 1.0 / total_tokens
            elif aggregation == "sqrt_prompt":
                weights[id(t)] = 1.0 / (sqrt_total * math.sqrt(group_tokens))
            else:
                weights[id(t)] = 1.0 / (sequences * budget)
    return weights


def observation_weights(trajectories, weight: float, reduce=None) -> dict[int, float]:
    """The observation loss (ECHO, arXiv:2605.24517; loss.observation_weight): per trajectory with observations,
    keyed by id(trajectory), the weight of each of its targets' NLL,
        λ / (trajectories with observations, over the ranks x the trajectory's observation length |O|),
    so that the step adds λ x the mean over those trajectories of (summed target NLL / |O|): each trajectory's
    observation term is normalised by its observation length (targets or not), as in the paper, and averaged over
    trajectories like the policy loss over prompts. Empty when the loss is off."""
    if weight <= 0:
        return {}
    observed = [t for t in trajectories if t.observation_tokens]
    count = len(observed)
    if reduce is not None:
        count = reduce([count])[0]
    return {id(t): weight / (count * t.observation_tokens) for t in observed}
