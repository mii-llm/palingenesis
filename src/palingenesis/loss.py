"""Loss computation: standard CE + FSDP-compatible chunked CE + Cut Cross-Entropy.

Three modes:
  1. Standard: sum-reduction CE / global_valid_tokens (correct multi-GPU scaling)
  2. Chunked: split hidden states into N chunks, lm_head+CE per chunk, accumulate
     grads. Works with FSDP2 by managing lm_head reshard state (like torchtitan).
  3. CCE (Cut Cross-Entropy): Apple's memory-free CE via custom Triton kernel.
     Never materializes the [B, S, V] logit tensor. Reduces memory from GB to MB.
     Paper: "Cut Your Losses in Large-Vocabulary Language Models" (ICLR 2025)

Both sum reduction + explicit valid-token normalization for correct gradients
across ranks with unbalanced masking (different # of valid tokens per rank).
"""

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from palingenesis import stable_softmax
from palingenesis.logits import PostProcessedHead

IGNORE_INDEX = -100

logger = logging.getLogger(__name__)

# Optional Triton for in-place fused chunked linear cross-entropy (~128 MiB peak buffer)
try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover — CPU-only installs
    triton = None
    tl = None

FUSED_CE_TARGET_BYTES = 128 * (1 << 20)  # fallback target (~128 MiB); scaled to VRAM on CUDA
_FUSED_CE_MIN_BYTES = 64 * (1 << 20)
_FUSED_CE_MAX_BYTES = 320 * (1 << 20)
_FUSED_CE_TARGET_CACHE: dict[int, int] = {}
_FUSED_CE_BLOCK = 4096
_FUSED_CE_WARPS = 8


def _fused_ce_target_bytes(device: torch.device) -> int:
    """VRAM-aware logit buffer budget: min(320 MiB, max(64 MiB, total_vram // 64)) on CUDA, else fallback."""
    if device.type != "cuda":
        return FUSED_CE_TARGET_BYTES
    try:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        cached = _FUSED_CE_TARGET_CACHE.get(idx)
        if cached is not None:
            return cached
        total_vram = int(torch.cuda.get_device_properties(idx).total_memory)
        target = min(_FUSED_CE_MAX_BYTES, max(_FUSED_CE_MIN_BYTES, total_vram // 64))
        _FUSED_CE_TARGET_CACHE[idx] = target
        return target
    except Exception:  # noqa: BLE001 — fallback cleanly if device query fails
        return FUSED_CE_TARGET_BYTES


def fused_ce_available() -> bool:
    """Whether the in-place fused Triton linear cross-entropy kernel is available."""
    return triton is not None


if triton is not None:

    @triton.jit
    def _ce_transform(z, multiplier, softcap, HAS_SOFTCAP: tl.constexpr):
        y = z * multiplier
        if HAS_SOFTCAP:
            # Overflow-free softcap * tanh(y / softcap) without external libdevice imports
            x = y / softcap
            e = tl.math.exp2(-2.0 * tl.abs(x) * 1.4426950408889634)
            t = (1.0 - e) / (1.0 + e)
            y = softcap * tl.where(x >= 0.0, t, -t)
        return y

    @triton.jit
    def _ce_fwd_bwd_inplace_kernel(
        Z,
        stride_z,
        TARGETS,
        WEIGHTS,
        LOSS_OUT,
        V,
        inv_scale,
        multiplier,
        softcap,
        HAS_SOFTCAP: tl.constexpr,
        HAS_WEIGHTS: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Online fp32 LSE cross-entropy + in-place dL/dz overwrite into Z[row, :]."""
        LOG2E = 1.4426950408889634
        row = tl.program_id(0)
        z_row = Z + row.to(tl.int64) * stride_z
        target = tl.load(TARGETS + row)
        valid_tgt = (target >= 0) & (target < V)
        offsets = tl.arange(0, BLOCK)

        # Pass 1: vectorized per-lane online LSE in fp32 with hardware exp2, reduced once after the loop
        # (eliminates per-tile block-wide __syncthreads barriers across large vocabularies).
        m_vec = tl.full([BLOCK], float("-inf"), dtype=tl.float32)
        s_vec = tl.zeros([BLOCK], dtype=tl.float32)
        for start in range(0, V, BLOCK):
            cols = start + offsets
            valid = cols < V
            z_val = tl.load(z_row + cols, mask=valid, other=0.0).to(tl.float32)
            y = _ce_transform(z_val, multiplier, softcap, HAS_SOFTCAP)
            y = tl.where(valid, y, float("-inf"))
            m_new = tl.maximum(m_vec, y)
            resc = tl.where(m_vec == float("-inf"), 0.0, tl.math.exp2((m_vec - m_new) * LOG2E))
            e = tl.where(valid, tl.math.exp2((y - m_new) * LOG2E), 0.0)
            s_vec = s_vec * resc + e
            m_vec = m_new
        m = tl.max(m_vec, 0)
        s = tl.sum(
            tl.where(m_vec == float("-inf"), 0.0, s_vec * tl.math.exp2((m_vec - m) * LOG2E)),
            0,
        )
        lse = m + tl.log(s)

        safe_tgt = tl.where(valid_tgt, target, 0)
        z_tgt = tl.load(z_row + safe_tgt).to(tl.float32)
        y_tgt = _ce_transform(z_tgt, multiplier, softcap, HAS_SOFTCAP)
        w = tl.load(WEIGHTS + row).to(tl.float32) if HAS_WEIGHTS else 1.0
        g = tl.where(valid_tgt, w * inv_scale, 0.0)
        tl.store(LOSS_OUT + row, tl.where(valid_tgt, (lse - y_tgt) * g, 0.0))

        # Pass 2: overwrite Z[row, :] in-place with dL/dz in Z's dtype
        if COMPUTE_GRAD:
            for start in range(0, V, BLOCK):
                cols = start + offsets
                valid = cols < V
                z_val = tl.load(z_row + cols, mask=valid, other=0.0).to(tl.float32)
                y = _ce_transform(z_val, multiplier, softcap, HAS_SOFTCAP)
                p = tl.math.exp2((y - lse) * LOG2E)
                grad = g * (p - tl.where(cols == target, 1.0, 0.0))
                if HAS_SOFTCAP:
                    c = y / softcap
                    grad = grad * (1.0 - c * c)
                grad = grad * multiplier
                tl.store(z_row + cols, grad.to(Z.dtype.element_ty), mask=valid)


def _unwrap_linear_head(lm_head: nn.Module) -> tuple[nn.Linear, float, float] | None:
    """Return (linear, multiplier, softcap) if `lm_head` is a bias-free Linear or PostProcessedHead around one."""
    multiplier, softcap = 1.0, 0.0
    head = lm_head
    if isinstance(head, PostProcessedHead):
        multiplier, softcap = float(head.multiplier), float(head.softcap or 0.0)
        head = head.head
    if type(head) is not nn.Linear or head.bias is not None:
        return None
    # Module hooks (activation capture, tests, plugins) require calling lm_head() normally
    for mod in (lm_head, head):
        if mod._forward_hooks or mod._forward_pre_hooks or mod._backward_hooks or mod._backward_pre_hooks:
            return None
    # DTensor (FSDP2 or Tensor Parallel): use the FSDP2-aware chunked path instead
    if type(head.weight.data) is not torch.Tensor:
        return None
    return head, multiplier, softcap


def _ce_slice_inplace_torch(
    z: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None,
    inv_scale: float,
    multiplier: float,
    softcap: float,
    compute_grad: bool,
) -> torch.Tensor:
    """Plain-PyTorch equivalent of `_ce_fwd_bwd_inplace_kernel` (CPU tests and non-Triton fallback)."""
    zf = z if z.dtype == torch.float64 else z.float()
    y = zf * multiplier
    if softcap:
        y = torch.tanh(y / softcap) * softcap
    valid_tgt = (targets >= 0) & (targets < z.shape[1])
    safe_tgt = torch.where(valid_tgt, targets, torch.zeros_like(targets))
    lse = torch.logsumexp(y, dim=-1)
    y_tgt = y.gather(1, safe_tgt.unsqueeze(1)).squeeze(1)
    w = weights.to(zf.dtype) if weights is not None else torch.ones_like(lse)
    g = torch.where(valid_tgt, w * inv_scale, torch.zeros_like(lse))
    loss = torch.where(valid_tgt, (lse - y_tgt) * g, torch.zeros_like(lse))
    if compute_grad:
        p = torch.exp(y - lse.unsqueeze(1))
        p.scatter_add_(1, safe_tgt.unsqueeze(1), -valid_tgt.to(zf.dtype).unsqueeze(1))
        grad = g.unsqueeze(1) * p
        if softcap:
            grad = grad * (1.0 - (y / softcap).square())
        grad = grad * multiplier
        z.copy_(grad.to(z.dtype))
    return loss


class _FusedLinearCEBridge(torch.autograd.Function):
    """Connect pre-computed (grad_hidden, grad_weight) from chunked in-place CE to PyTorch autograd."""

    @staticmethod
    def forward(ctx, hidden_states, weight, grad_hidden, grad_weight, total_loss, in_place_w=False):
        # Store detached precomputed gradients on ctx so backward can scale them in-place and
        # immediately release references without allocating a second [V, H] weight-grad copy.
        ctx._grad_hidden = grad_hidden
        ctx._grad_weight = grad_weight
        ctx._in_place_w = in_place_w
        return total_loss

    @staticmethod
    def backward(ctx, grad_output):
        grad_hidden = ctx._grad_hidden
        grad_weight = ctx._grad_weight
        ctx._grad_hidden = None
        ctx._grad_weight = None
        if grad_hidden is None:
            raise RuntimeError("_FusedLinearCEBridge does not support retain_graph=True")
        grad_hidden.mul_(grad_output)
        if grad_weight is not None:
            grad_weight.mul_(grad_output)
        return grad_hidden, grad_weight, None, None, None, None


@torch.compiler.disable
def _fused_chunked_linear_ce(
    hidden_states: torch.Tensor,
    flat: torch.Tensor,
    targets: torch.Tensor,
    rows: torch.Tensor | None,
    all_valid: bool,
    row_weights: torch.Tensor | None,
    head: nn.Linear,
    multiplier: float,
    softcap: float,
    scale: float,
    global_valid_tokens: float,
    use_triton: bool = True,
    in_place_weight_grad: bool = False,
) -> torch.Tensor:
    """In-place fused chunked linear cross-entropy with a single VRAM-scaled reusable logit buffer.

    When `in_place_weight_grad=True` and `head.weight.grad` already exists with matching dtype/shape
    (GA micro-batches 2..N), accumulates `dW` directly into `head.weight.grad` in-place, avoiding a
    second `[V, H]` allocation and `AccumulateGrad`'s 3x HBM sweep. Callers must only enable this
    when `loss.backward()` is called with unit `grad_output` (no multiplicative scaling / GradScaler,
    no DDP/FSDP reducer or per-parameter backward hooks on `head.weight`).
    """
    requires_grad = hidden_states.requires_grad
    w_param = head.weight
    want_w = requires_grad and w_param.requires_grad
    n_rows = targets.shape[0]
    vocab, hidden_dim = w_param.shape
    device = flat.device

    if device.type == "cuda" and torch.is_autocast_enabled("cuda"):
        c_dtype = torch.get_autocast_dtype("cuda")
    elif flat.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        c_dtype = flat.dtype
    else:
        c_dtype = torch.float32

    elem_bytes = torch.empty((), dtype=c_dtype).element_size()
    # Size single reusable buffer to VRAM-aware budget, aligned to 128 rows for Tensor Core efficiency
    raw_rows = _fused_ce_target_bytes(device) // max(vocab * elem_bytes, 1)
    chunk_rows = max(128, min(2048, (raw_rows // 128) * 128 or 128))
    chunk_rows = min(chunk_rows, max(n_rows, 1))

    w_compute = w_param.detach().to(c_dtype)
    logit_buf = torch.empty((chunk_rows, vocab), device=device, dtype=c_dtype)
    loss_buf = torch.empty((chunk_rows,), device=device, dtype=torch.float32)

    grad_buffer = (torch.empty_like(flat) if all_valid else torch.zeros_like(flat)) if requires_grad else None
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

    inv_scale = float(scale) / float(global_valid_tokens)
    total_loss = torch.zeros((), device=device, dtype=loss_dtype(hidden_states.dtype))
    run_triton = use_triton and triton is not None and device.type == "cuda" and c_dtype != torch.float64

    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        m = end - start
        if all_valid:
            h_slice = flat[start:end]
        else:
            idx = rows[start:end]
            h_slice = flat.index_select(0, idx)
        h_c = h_slice if h_slice.dtype == c_dtype else h_slice.to(c_dtype)
        z = logit_buf[:m]
        torch.mm(h_c, w_compute.T, out=z)

        slice_targets = targets[start:end]
        slice_weights = row_weights[start:end] if row_weights is not None else None
        if run_triton:
            w_ptr = slice_weights.contiguous() if slice_weights is not None else loss_buf
            _ce_fwd_bwd_inplace_kernel[(m,)](
                z,
                z.stride(0),
                slice_targets.contiguous(),
                w_ptr,
                loss_buf,
                vocab,
                inv_scale,
                multiplier,
                softcap if softcap else 1.0,
                HAS_SOFTCAP=bool(softcap),
                HAS_WEIGHTS=slice_weights is not None,
                COMPUTE_GRAD=requires_grad,
                BLOCK=_FUSED_CE_BLOCK,
                num_warps=_FUSED_CE_WARPS,
            )
            total_loss = total_loss + loss_buf[:m].sum().to(total_loss.dtype)
        else:
            row_losses = _ce_slice_inplace_torch(
                z, slice_targets, slice_weights, inv_scale, multiplier, softcap, requires_grad
            )
            total_loss = total_loss + row_losses.sum().to(total_loss.dtype)

        if requires_grad:
            # z now holds dL/dz in-place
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

    del logit_buf, loss_buf, w_compute
    if not requires_grad:
        return total_loss
    if in_place_w:
        grad_w_out = None
    else:
        if grad_w is not None and grad_w.dtype != w_param.dtype:
            grad_w = grad_w.to(w_param.dtype)
        grad_w_out = grad_w
    accumulated_grad = grad_buffer.view_as(hidden_states)
    return _FusedLinearCEBridge.apply(hidden_states, w_param, accumulated_grad, grad_w_out, total_loss, in_place_w)


# Try importing Cut Cross-Entropy (optional dependency)
_CCE_AVAILABLE = False
try:
    from cut_cross_entropy import linear_cross_entropy

    _CCE_AVAILABLE = True
except ImportError:
    pass


def cce_available() -> bool:
    """Check if Cut Cross-Entropy is installed."""
    return _CCE_AVAILABLE


def shift_labels(labels: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Shift labels left by one position for next-token prediction.

    The data pipeline produces labels aligned with input_ids (labels[t] is
    input_ids[t], with non-trained positions masked). A causal LM's logits at
    position t predict the token at position t+1, so the loss must compare
    logits[t] against labels[t+1]. HF models do this shift internally when you
    pass labels= to forward(); since this codebase computes the loss manually
    from logits/hidden states, the shift must happen here — once, at the batch
    level — before any loss function or valid-token counting.

    Args:
        labels: [B, S] labels aligned with input_ids
        position_ids: optional [B, S] positions for packed sequences. Positions
            reset to 0 at each document boundary; the last token of a document
            must not be trained to predict the first token of the next one, so
            those positions are masked.

    Returns:
        [B, S] shifted labels; the final position is IGNORE_INDEX.
    """
    shifted = torch.full_like(labels, IGNORE_INDEX)
    shifted[:, :-1] = labels[:, 1:]
    if position_ids is not None:
        # position_ids[t+1] == 0 marks a document boundary after position t
        boundary = position_ids[:, 1:] == 0
        shifted[:, :-1] = torch.where(boundary, torch.full_like(shifted[:, :-1], IGNORE_INDEX), shifted[:, :-1])
    return shifted


def shift_weights(weights: torch.Tensor) -> torch.Tensor:
    """Per-token loss weights aligned like `shift_labels`: the weight of predicting
    token t+1 sits at position t. Positions whose label is masked keep any weight;
    the loss never reads them."""
    shifted = torch.zeros_like(weights)
    shifted[:, :-1] = weights[:, 1:]
    return shifted


def counted_tokens(labels: torch.Tensor, observed: torch.Tensor | None = None) -> torch.Tensor:
    """The number of tokens a loss is normalised by: the labelled ones (shifted labels), without the observation
    targets of data.include_observations (`observed`, shifted like the labels, any layout with the same number of
    elements): their loss weights normalise the observation term per conversation already, and counting them
    would dilute the assistant's loss."""
    counted = labels != IGNORE_INDEX
    if observed is not None:
        counted = counted & (observed.reshape(labels.shape) == 0)
    return counted.sum()


def _weighted_sum(per_token: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    return per_token.sum() if weights is None else (per_token * weights.reshape(-1).to(per_token.dtype)).sum()


# ==============================================================================
# STANDARD CROSS-ENTROPY (sum reduction, correct for distributed)
# ==============================================================================


def loss_dtype(dtype: torch.dtype) -> torch.dtype:
    """The precision of the loss arithmetic: float32 at least (bf16, fp16 and fp32 logits all compute in float32),
    float64 for a float64 model (exactness checks compare in float64; a float32 loss would make them depend on the
    order of its sums)."""
    return torch.promote_types(dtype, torch.float32)


def _cross_entropy_in(
    logits: torch.Tensor, targets: torch.Tensor, precision: torch.dtype, reduction: str
) -> torch.Tensor:
    return F.cross_entropy(logits.to(precision), targets, reduction=reduction, ignore_index=IGNORE_INDEX)


_compiled_cross_entropy = None
_compile_failed = False


def precise_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, reduction: str = "sum", compiled: bool = False
) -> torch.Tensor:
    """F.cross_entropy of [N, V] logits computed in loss_dtype(logits.dtype) (float32 for bf16 logits).

    compiled: through torch.compile, which fuses the upcast, the log-sum-exp and the gradient into kernels that read
    the logits in their own dtype, instead of materialising a float32 copy of them and running float32 log-softmax
    forward and backward over it: the same float32 arithmetic, less memory and time (Qwen3.5-2B on an A100, 16 rows
    of 600 tokens, chunked loss: 9.6k to 10.1k tokens/s). The first call compiles (seconds);
    when compiling fails, it warns once and computes eagerly from then on.
    """
    global _compiled_cross_entropy, _compile_failed
    precision = loss_dtype(logits.dtype)
    if compiled and not _compile_failed:
        try:
            if _compiled_cross_entropy is None:
                _compiled_cross_entropy = torch.compile(_cross_entropy_in, dynamic=True)
            return _compiled_cross_entropy(logits, targets, precision, reduction)
        except Exception as error:  # noqa: BLE001 — the eager computation is the same loss
            _compile_failed = True
            logger.warning(f"compiled cross-entropy unavailable ({type(error).__name__}: {error}); computing eagerly")
    return _cross_entropy_in(logits, targets, precision, reduction)


def cross_entropy_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    global_valid_tokens: float = 1.0,
    weights: torch.Tensor | None = None,
    stable: bool = False,
    compiled: bool = False,
) -> torch.Tensor:
    """Cross-entropy with sum reduction / global_valid_tokens normalization.

    This gives correct gradients across distributed ranks when each rank
    has different numbers of valid (non-masked) tokens. `weights` ([B, S], shifted
    like the labels) scale each token's term (per-turn scaling). `stable`: palingenesis.stable_softmax.
    `compiled`: precise_cross_entropy's fused kernels (no float32 copy of the logits).
    """
    if stable:
        loss = stable_softmax.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), IGNORE_INDEX)
        return _weighted_sum(loss, weights) / global_valid_tokens
    loss = precise_cross_entropy(
        logits.view(-1, logits.size(-1)),
        labels.view(-1),
        reduction="none" if weights is not None else "sum",
        compiled=compiled,
    )
    return _weighted_sum(loss, weights) / global_valid_tokens


# ==============================================================================
# CUT CROSS-ENTROPY (Apple, ICLR 2025) — ZERO LOGIT MATERIALIZATION
# ==============================================================================


def cut_cross_entropy_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head: nn.Module,
    global_valid_tokens: float = 1.0,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cut Cross-Entropy: memory-free CE via custom Triton kernel.

    From Apple (ICLR 2025): computes CE without materializing the [B,S,V] logit
    tensor. For Gemma 4 (262K vocab, seq=8192): saves 8+ GB per batch.

    Memory: O(1) instead of O(B*S*V). Speed: same or faster than standard CE.

    Works by computing only:
      1. The dot product for the correct token (indexed matmul)
      2. The log-sum-exp over all vocab entries (on-the-fly in SRAM)

    Args:
        hidden_states: [B, S, D] from model backbone
        labels: [B, S] target labels
        lm_head: The lm_head linear layer (needs .weight attribute)
        global_valid_tokens: Denominator for loss normalization

    Returns:
        Scalar loss (sum / global_valid_tokens)

    Requires: pip install cut-cross-entropy (+ CUDA GPU)
    """
    if not _CCE_AVAILABLE:
        raise ImportError("cut-cross-entropy not installed. pip install cut-cross-entropy")

    # Get lm_head weight (V, D)
    weight = lm_head.weight

    # Flatten to 2D for CCE: (B*S, D) and (B*S,)
    B, S, D = hidden_states.shape
    e_flat = hidden_states.reshape(-1, D)
    targets_flat = labels.reshape(-1)

    # CCE: computes CE without materializing (B*S, V) logit matrix
    loss = linear_cross_entropy(
        e_flat,
        weight,
        targets_flat,
        ignore_index=IGNORE_INDEX,
        reduction="none" if weights is not None else "sum",
    )

    return _weighted_sum(loss, weights) / global_valid_tokens


# ==============================================================================
# CHUNKED CROSS-ENTROPY (FSDP2-compatible, mimics torchtitan ChunkedCELoss)
# ==============================================================================


class _BackwardBridge(torch.autograd.Function):
    """Bridges chunked loss backward with decoder backward via autograd.

    Forward: takes hidden_states (in decoder graph) + accumulated gradient + loss.
    Returns detached loss with this Function as grad_fn.
    Backward: returns accumulated_grad as gradient for hidden_states.
    Autograd then propagates through the decoder layers automatically.
    """

    @staticmethod
    def forward(ctx, hidden_states, accumulated_grad, loss):
        ctx.save_for_backward(accumulated_grad)
        return loss.detach()

    @staticmethod
    def backward(ctx, grad_output):
        (accumulated_grad,) = ctx.saved_tensors
        # Respect downstream scaling (e.g. loss / grad_accum_steps before
        # .backward()): the accumulated per-chunk gradient was computed with
        # an implicit grad_output of 1.0, so scale it here.
        return accumulated_grad * grad_output, None, None


def chunked_cross_entropy_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head: nn.Module,
    num_chunks: int = 8,
    global_valid_tokens: float = 1.0,
    weights: torch.Tensor | None = None,
    stable: bool = False,
    compiled: bool = False,
    rows: torch.Tensor | None = None,
    all_valid: bool = False,
    in_place_weight_grad: bool = False,
) -> torch.Tensor:
    """FSDP2-compatible chunked cross-entropy loss over the trained positions.

    Only positions with a label reach lm_head: their hidden states are gathered and projected a
    slice at a time, each slice back-propagated at once, so peak memory is one slice of logits
    and the head's work is proportional to the trained tokens. On agentic traces (tool results
    and prompts carry no label) that is a fraction of the sequence; projecting every position
    spent most of the head's time on logits the loss then ignored.

    FSDP2 composability (mimics torchtitan):
      - Disable reshard_after_forward on lm_head (keep weight unsharded across slices)
      - Disable reshard_after_backward on lm_head (same reason)
      - Disable gradient sync for slices 0..N-2, enable only on the last one
        (coalesce reduce-scatter into a single operation)
      - Re-enable all and reshard after the loop

    Args:
        hidden_states: [B, S, D] from model backbone (before lm_head)
        labels: [B, S] target tokens
        lm_head: The lm_head module (may be FSDP-wrapped)
        num_chunks: Bounds a slice at ceil(B*S / num_chunks) positions (the logits of one slice)
        global_valid_tokens: Denominator for loss normalization
        stable: palingenesis.stable_softmax's cross-entropy instead of PyTorch's
        compiled: each slice through precise_cross_entropy's fused kernels (no float32 copy of the slice's logits)
        rows: the flat indices (into labels.reshape(-1)) of the trained positions, when the caller knows them
            (SeCO computes them once for all its chunks); None: found here with nonzero(), which makes the CPU wait
            for the GPU (a data-dependent size)
    """
    from torch.distributed._composable.fsdp import FSDPModule

    # A PostProcessedHead (palingenesis.logits) wraps the projection that FSDP manages.
    fsdp_head = getattr(lm_head, "head", lm_head)
    fsdp_enabled = isinstance(fsdp_head, FSDPModule)
    requires_grad = hidden_states.requires_grad

    flat = hidden_states.detach().reshape(-1, hidden_states.shape[-1])
    flat_labels = labels.reshape(-1)
    scale = 1.0
    if all_valid and flat.shape[0] > 0:
        n_rows = flat.shape[0]
        targets = flat_labels
    else:
        rows_sorted_unique = rows is None
        if rows is None:
            rows = torch.nonzero(flat_labels != IGNORE_INDEX).flatten()
        if rows.numel() == 0:
            # Nothing trained in this batch: one position at zero weight, so the head still takes part
            # in the backward (under FSDP every rank must reduce its gradient).
            rows, scale = rows.new_zeros(1), 0.0
            targets = flat_labels.new_zeros(1)
            all_valid = False
        else:
            all_valid = rows_sorted_unique and rows.numel() == flat.shape[0]
            targets = flat_labels if all_valid else flat_labels.index_select(0, rows)
        n_rows = rows.numel()
    row_weights = (
        (weights.reshape(-1) if all_valid else weights.reshape(-1).index_select(0, rows))
        if weights is not None
        else None
    )

    # Fast path: in-place fused chunked Linear CE (VRAM-scaled reusable buffer, zero separate d_logits
    # allocation, single outer backward pass so DDP/tied weights mark lm_head ready exactly once).
    if not stable and not fsdp_enabled:
        unwrapped = _unwrap_linear_head(lm_head)
        if unwrapped is not None:
            head_linear, mult, cap = unwrapped
            return _fused_chunked_linear_ce(
                hidden_states,
                flat,
                targets,
                rows,
                all_valid,
                row_weights,
                head_linear,
                mult,
                cap,
                scale,
                global_valid_tokens,
                use_triton=(flat.device.type == "cuda" and triton is not None),
                in_place_weight_grad=in_place_weight_grad,
            )

    slice_rows = max(1, math.ceil(flat.shape[0] / max(num_chunks, 1)))

    # Gradient of the hidden states, filled slice by slice (zero at untrained positions). In the hidden states' dtype:
    # every row is written once (no sum), and a slice's gradient already has that dtype, so a float32 buffer only
    # added two casts of the whole buffer
    precision = loss_dtype(hidden_states.dtype)
    grad_buffer = (torch.empty_like(flat) if all_valid else torch.zeros_like(flat)) if requires_grad else None

    total_loss = torch.zeros((), device=hidden_states.device, dtype=precision)

    # === FSDP reshard management (exactly like torchtitan) ===
    # Disable reshard to keep lm_head weight unsharded across all slices
    # (avoids N all-gathers; just 1 all-gather at the start)
    # Disable grad sync for slices 0..N-2, coalesce into the last one
    if fsdp_enabled:
        fsdp_head.set_reshard_after_forward(False)
        fsdp_head.set_reshard_after_backward(False)
        fsdp_head.set_requires_gradient_sync(False, recurse=False)

    starts = range(0, n_rows, slice_rows)
    # Single-cast weight leaf: when fp32 master weights run under lower-precision autocast across multiple slices,
    # casting lm_head.weight once into a detached leaf avoids N-1 weight casts, N-1 bf16->fp32 dW casts, and
    # N-1 full-tensor fp32 AccumulateGrad passes, then relays the accumulated dW back through w_cast once.
    w_cast = w_leaf = None
    if (
        requires_grad
        and not fsdp_enabled
        and len(starts) > 1
        and type(lm_head) is nn.Linear
        and lm_head.bias is None
        and lm_head.weight.requires_grad
        and flat.device.type == "cuda"
        and torch.is_autocast_enabled("cuda")
    ):
        ac_dtype = torch.get_autocast_dtype("cuda")
        if lm_head.weight.dtype != ac_dtype and flat.dtype == ac_dtype:
            w_cast = lm_head.weight.to(ac_dtype)
            w_leaf = w_cast.detach().requires_grad_(True)

    for start in starts:
        end = min(start + slice_rows, n_rows)
        if all_valid:
            h_slice = flat[start:end].detach()
        else:
            idx = rows[start:end]
            h_slice = flat.index_select(0, idx)
        if requires_grad:
            h_slice.requires_grad_(True)

        # Enable grad sync only on the last slice (single reduce-scatter)
        if fsdp_enabled and start == starts[-1]:
            fsdp_head.set_requires_gradient_sync(True, recurse=False)

        # lm_head projection: [rows, D] -> [rows, V]
        logits = F.linear(h_slice, w_leaf) if w_leaf is not None else lm_head(h_slice)

        # CE with sum reduction (weighted per token under turn scaling)
        slice_targets = targets[start:end]
        if stable:
            per_token = stable_softmax.cross_entropy(logits, slice_targets)
        else:
            per_token = precise_cross_entropy(
                logits, slice_targets, reduction="none" if row_weights is not None else "sum", compiled=compiled
            )
        slice_loss = _weighted_sum(
            per_token,
            row_weights[start:end] if row_weights is not None else None,
        )
        scaled_loss = slice_loss * scale / global_valid_tokens
        total_loss = total_loss + scaled_loss.detach()

        # Per-slice backward: frees logits immediately
        if requires_grad:
            scaled_loss.backward()
            if all_valid:
                grad_buffer[start:end] = h_slice.grad
            else:
                grad_buffer.index_copy_(0, idx, h_slice.grad)

    if w_cast is not None and w_leaf.grad is not None:
        w_cast.backward(w_leaf.grad)

    # === Restore FSDP state ===
    if fsdp_enabled:
        fsdp_head.set_reshard_after_forward(True)
        fsdp_head.set_reshard_after_backward(True)
        fsdp_head.set_requires_gradient_sync(True, recurse=False)
        fsdp_head.reshard()

    if not requires_grad:
        return total_loss

    # Bridge: connect accumulated gradient back to decoder's autograd graph
    accumulated_grad = grad_buffer.view_as(hidden_states)
    return _BackwardBridge.apply(hidden_states, accumulated_grad, total_loss)


def repeat_unlikelihood(
    hidden: torch.Tensor | None,
    targets: torch.Tensor | None,
    lm_head: nn.Module | None,
    scale: float,
    stats: list | None = None,
    *,
    logits: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    sync_head: bool = False,
    defer_stats: bool = False,
) -> torch.Tensor:
    """`scale * sum(-log(1 - p(target)))` over the positions carrying an unlikelihood target.

    Accepts either `hidden` + `lm_head` (chunked / SeCO paths — only the target rows are projected) or
    ready-made `logits` (plain path). Pass precomputed 1-D `positions` (built from CPU targets) and
    `defer_stats=True` to avoid per-microbatch GPU-to-CPU syncs. With `sync_head=True` (FSDP2), a rank
    with no targets still calls `lm_head` on one dummy token multiplied by 0 so all-gathers stay in lockstep.
    """
    ref = logits if logits is not None else hidden
    if ref is None:
        raise ValueError("repeat_unlikelihood requires either `hidden` or `logits`.")

    if targets is None:
        has_targets = False
        flat_targets = None
        pos = None
    else:
        flat_targets = targets.reshape(-1)
        if positions is not None:
            pos = positions
            has_targets = pos.numel() > 0
        else:
            pos = (flat_targets != IGNORE_INDEX).nonzero(as_tuple=False).flatten()
            has_targets = pos.numel() > 0

    if not has_targets:
        if sync_head and logits is None and lm_head is not None and hidden is not None and hidden.numel() > 0:
            dummy = lm_head(hidden.reshape(-1, hidden.shape[-1])[:1])
            return dummy.float().sum() * 0.0
        return ref.new_zeros((), dtype=torch.float32)

    assert flat_targets is not None and pos is not None
    if pos.device != ref.device:
        pos = pos.to(ref.device, non_blocking=True)
    if logits is not None:
        sel_logits = logits.reshape(-1, logits.shape[-1]).index_select(0, pos).float()
    else:
        assert hidden is not None and lm_head is not None
        sel_hidden = hidden.reshape(-1, hidden.shape[-1]).index_select(0, pos)
        sel_logits = lm_head(sel_hidden).float()

    sel_targets = flat_targets.index_select(0, pos)
    logp = torch.log_softmax(sel_logits, dim=-1)
    p = logp.gather(-1, sel_targets.unsqueeze(-1)).squeeze(-1).exp()
    term = scale * -torch.log1p(-p.clamp(max=1 - 1e-6)).sum()

    if stats is not None:
        count = int(sel_targets.numel())
        if defer_stats:
            p_sum = p.detach().float().sum()
            stats[0] = p_sum if (not torch.is_tensor(stats[0]) and stats[0] == 0.0) else (stats[0] + p_sum)
            stats[1] += count
            if len(stats) >= 3:
                t_val = term.detach().float()
                stats[2] = t_val if (not torch.is_tensor(stats[2]) and stats[2] == 0.0) else (stats[2] + t_val)
        else:
            stats[0] += float(p.detach().sum())
            stats[1] += count
            if len(stats) >= 3:
                stats[2] += float(term.detach())
    return term
