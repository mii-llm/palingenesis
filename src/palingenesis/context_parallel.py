"""Context parallelism: one sequence split over the ranks of a group, every layer exact across them.

Each rank of a context-parallel (CP) group of size N holds 1/N of every sequence and runs the
model on it: embeddings, MLPs, norms and the loss are per token, so they need nothing from the
other ranks. The sequence mixers do.

Three communication methods (`parallel.cp_rotate_method`):

  * `allgather` (default, Llama 3 recipe): every full-attention layer gathers K/V across the group
    with async overlap against local diagonal blocks; backward scatters K/V gradients via
    reduce-scatter (respecting `reduce_dtype` and skipping the 3rd K/V AllGather during full-AC
    recomputation). Head-tail load balancing (2N chunks).
  * `ring` (Zigzag Ring Attention): async P2P ring passes (`dist.batch_isend_irecv`) of O(T/N)
    K/V and dK/dV blocks with (N-1)/N comm/compute overlap in both forward and backward, zero
    masked-block FLOPs wasted, supporting FlashAttention (CUDA) and exact math fallback. Head-tail
    load balancing (2N chunks).
  * `ulysses` (DeepSpeed-Ulysses): sequence<->head all-to-all (`dist.all_to_all_single`) inside
    attention so every rank attends over the full sequence T for H_q / N query heads (with clean
    GQA KV replication when H_kv < N). Contiguous sequence layout (N chunks). Unlocks packed
    varlen sequences (`data.packing: true`), attention logit soft-capping (Gemma 2/3), native
    sliding-window FlashAttention/SDPA with zero backward K/V re-gather, and 1x-width Gated
    DeltaNet (no 2x [v|0] extension, no state AllGather).

Sliding-window attention (allgather / ring): when `sliding_window - 1 <= chunk_size`, exchanges
only the `sliding_window - 1` boundary K/V halo tokens with neighbor ranks via P2P instead of a
full-sequence AllGather (4x-32x less communication and memory on Gemma 3 / Mistral / Qwen3-sliding);
falls back cleanly to full gather when `sliding_window - 1 > chunk_size`.

Linear attention (Gated DeltaNet, as in Qwen3.5 and Qwen3-Next):
  * Head-tail (`allgather` / `ring`): affine state passing (LASP-2 with matrix transitions), with
    fast paths that pass `initial_states` directly to `causal_conv1d_fn` (no full-chunk cat copy),
    skip the 2x [v|0] extension on rank 0's first chunk (S_in == 0), skip computing/gathering
    outgoing state on the final chunk (2N - 1), and avoid unnecessary fp32 full-chunk output
    materialization.
  * Contiguous (`ulysses`): 1-hop P2P conv1d halo (with `initial_states` / `seq_idx` support) and
    head-sharded 1x-width `chunk_gated_delta_rule` over the full sequence (with `cu_seqlens`
    packed support).
"""

from __future__ import annotations

import inspect
import logging
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from palingenesis.config import ConfigError
from palingenesis.seco_attention import _block_backward, _block_forward, _flash_ok, _merge

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
CP_ROTATE_METHODS = ("allgather", "ring", "ulysses")

# Per-layer types (config.layer_types) this module computes exactly.
SUPPORTED_LAYER_TYPES = frozenset({"full_attention", "sliding_attention", "attention"})
# Submodule names of recurrent / linear-attention / convolutional sequence mixers, for models
# without `layer_types` in their config.
_RECURRENT_NAMES = ("linear_attn", "mamba", "ssm", "delta_net", "deltanet", "recurrent", "short_conv")
# Attention keyword arguments not implemented by allgather / ring: a non-None value raises.
_UNSUPPORTED_KWARGS = ("softcap", "s_aux", "sinks", "position_bias", "alibi_slopes")
# Under Ulysses, `softcap` is supported natively over the full sequence; only the rest raise.
_ULYSSES_UNSUPPORTED_KWARGS = ("s_aux", "sinks", "position_bias", "alibi_slopes")


class ContextParallelError(RuntimeError):
    """A forward under context parallelism met something it cannot compute exactly."""


def _in_backward() -> bool:
    """Whether this thread is currently executing an autograd backward (e.g. full-AC layer recompute)."""
    task = getattr(torch._C, "_current_graph_task_id", None)
    return task is not None and task() != -1


def _resolve_reduce_dtype(reduce_dtype: torch.dtype | str | None) -> torch.dtype | None:
    if reduce_dtype is None or isinstance(reduce_dtype, torch.dtype):
        return reduce_dtype
    mapping = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if reduce_dtype in mapping:
        return mapping[reduce_dtype]
    raise ValueError(f"unsupported reduce_dtype={reduce_dtype!r} (expected float32, bfloat16, torch.dtype, or None)")


def _global_peer(group, group_rank: int) -> int:
    """Global rank corresponding to `group_rank` inside `group` (works for sub-groups like DPxCP / HSDP+CP)."""
    return dist.get_global_rank(group, group_rank) if group is not None else group_rank


def _p2p_tag(group, tag: int) -> int:
    """Explicit tags on non-NCCL backends (e.g. Gloo) to isolate concurrent P2P pairs; 0 on NCCL."""
    if group is not None and dist.get_backend(group) == "nccl":
        return 0
    return tag


def _accepts_kwarg(fn, name: str) -> bool:
    """Whether callable `fn` accepts keyword argument `name` (directly or via **kwargs)."""
    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)


# ── layout: which tokens a rank holds ──────────────────────────────────────────


def padded_length(seq_len: int, cp_size: int, rotate_method: str = "allgather") -> int:
    """`seq_len` rounded up to the layout multiple (`cp_size` for Ulysses, `2 * cp_size` for head-tail)."""
    multiple = cp_size if rotate_method == "ulysses" else 2 * cp_size
    return -(-seq_len // multiple) * multiple


def load_balanced_indices(seq_len: int, cp_size: int, cp_rank: int, device=None) -> torch.Tensor:
    """Global positions of the tokens rank `cp_rank` holds in head-tail layout, in local order.

    The (padded) sequence is cut into 2 x cp_size chunks; rank r holds chunk r, then chunk
    2 x cp_size - 1 - r. Over all ranks the indices are a permutation of range(seq_len)."""
    if seq_len % (2 * cp_size):
        raise ValueError(f"sequence length {seq_len} is not a multiple of 2 x cp_size = {2 * cp_size}")
    chunk = seq_len // (2 * cp_size)
    head = torch.arange(cp_rank * chunk, (cp_rank + 1) * chunk, device=device)
    tail_start = (2 * cp_size - 1 - cp_rank) * chunk
    tail = torch.arange(tail_start, tail_start + chunk, device=device)
    return torch.cat([head, tail])


def contiguous_indices(seq_len: int, cp_size: int, cp_rank: int, device=None) -> torch.Tensor:
    """Global positions of the tokens rank `cp_rank` holds in contiguous (Ulysses) layout."""
    if seq_len % cp_size:
        raise ValueError(f"sequence length {seq_len} is not a multiple of cp_size = {cp_size}")
    local = seq_len // cp_size
    return torch.arange(cp_rank * local, (cp_rank + 1) * local, device=device)


def to_global_order(parts: torch.Tensor) -> torch.Tensor:
    """[N, B, H, L, D] per-rank blocks (rank order, head-tail layout) -> [B, H, N*L, D] in sequence order."""
    n, b, h, length, d = parts.shape
    halves = parts.reshape(n, b, h, 2, length // 2, d)
    chunks = torch.cat([halves[:, :, :, 0], halves[:, :, :, 1].flip(0)], dim=0)  # [2N, B, H, C, D]
    return chunks.permute(1, 2, 0, 3, 4).reshape(b, h, n * length, d)


def to_rank_order(full: torch.Tensor, cp_size: int) -> torch.Tensor:
    """Inverse of `to_global_order`: [B, H, T, D] in sequence order -> [N, B, H, T/N, D] per rank."""
    b, h, t, d = full.shape
    chunks = full.reshape(b, h, 2 * cp_size, t // (2 * cp_size), d).permute(2, 0, 1, 3, 4)  # [2N, B, H, C, D]
    halves = torch.stack([chunks[:cp_size], chunks[cp_size:].flip(0)], dim=3)  # [N, B, H, 2, C, D]
    return halves.reshape(cp_size, b, h, t // cp_size, d)


# ── collectives (autograd-aware) ───────────────────────────────────────────────


def _all_gather_async(x: torch.Tensor, group, size: int):
    """Launch an all-gather of `x`; return a callable that waits and returns `[N, *x.shape]`."""
    x = x.contiguous()
    if size == 1:
        return lambda: x.unsqueeze(0)
    if dist.get_backend(group) == "nccl":
        out = x.new_empty((size, *x.shape))
        work = dist.all_gather_into_tensor(out, x, group=group, async_op=True)

        def finish():
            work.wait()
            _ = x  # keep input alive until the async NCCL kernel finishes reading it
            return out

        return finish
    parts = [torch.empty_like(x) for _ in range(size)]
    work = dist.all_gather(parts, x, group=group, async_op=True)

    def finish():
        work.wait()
        _ = x
        return torch.stack(parts)

    return finish


def _all_gather(x: torch.Tensor, group, size: int) -> torch.Tensor:
    """[N, *x.shape]: every rank's `x`, in rank order."""
    return _all_gather_async(x, group, size)()


def _reduce_scatter(parts: torch.Tensor, group, rank: int) -> torch.Tensor:
    """parts [N, ...] on every rank -> the sum over ranks of parts[rank]."""
    parts = parts.contiguous()
    if parts.shape[0] == 1:
        return parts[0]
    if dist.get_backend(group) == "nccl":
        out = parts.new_empty(parts.shape[1:])
        dist.reduce_scatter_tensor(out, parts, group=group)
        return out
    dist.all_reduce(parts, group=group)  # gloo has no reduce-scatter
    return parts[rank].clone()


def _ring_p2p_start(
    tensors: tuple[torch.Tensor, ...], group, next_peer: int, prev_peer: int, tag: int
) -> tuple[tuple[torch.Tensor, ...], list, tuple[torch.Tensor, ...]]:
    """Launch non-blocking ring shift: send `tensors` to `next_peer`, receive same shapes from `prev_peer`."""
    send_bufs = tuple(t.contiguous() for t in tensors)
    recvs = tuple(torch.empty_like(t) for t in send_bufs)
    ops = []
    base_tag = _p2p_tag(group, tag)
    for i, (s, r) in enumerate(zip(send_bufs, recvs)):
        t = base_tag + i if base_tag else 0
        ops.append(dist.P2POp(dist.isend, s, next_peer, group=group, tag=t))
        ops.append(dist.P2POp(dist.irecv, r, prev_peer, group=group, tag=t))
    works = dist.batch_isend_irecv(ops)
    return recvs, works, send_bufs


def _ring_p2p_wait(
    handle: tuple[tuple[torch.Tensor, ...], list, tuple[torch.Tensor, ...]],
) -> tuple[torch.Tensor, ...]:
    recvs, works, send_bufs = handle
    for w in works:
        w.wait()
    _ = send_bufs  # keep contiguous send buffers alive until async P2P completes
    return recvs


class _GatherSequence(torch.autograd.Function):
    """[B, H, L, D] local K or V (head-tail layout) -> [B, H, N*L, D], the whole sequence in order.

    Backward: the gradient of the whole sequence's K/V is summed over the group (each rank's
    queries contribute to every key) and each rank keeps its own tokens'. Reduced in `cp.grad_reduce_dtype`."""

    @staticmethod
    def forward(ctx, x, cp: ContextParallel):
        ctx.cp = cp
        return cp.gather(x)

    @staticmethod
    def backward(ctx, grad):
        rdtype = ctx.cp.grad_reduce_dtype
        return ctx.cp.scatter_gradient(grad.to(rdtype)).to(grad.dtype), None


class _ExchangeHeadTailHalo(torch.autograd.Function):
    """Exchange the trailing `halo` tokens of each head-tail block with its sequence successor.

    In head-tail layout (rank r holds blocks r and 2N - 1 - r):
      * block r (r < N - 1) precedes block r + 1 (head chunk of rank r + 1) -> send r -> r + 1
      * block N - 1 (head chunk of rank N - 1) precedes block N (tail chunk of rank N - 1) -> local seam!
      * block 2N - 1 - r (r > 0) precedes block 2N - r (tail chunk of rank r - 1) -> send r -> r - 1
      * block 0 has no predecessor; block 2N - 1 (rank 0 tail) has no successor.

    Backward is the exact P2P adjoint, returning gradients to the originating boundary slices."""

    @staticmethod
    def forward(ctx, send_head: torch.Tensor, send_tail: torch.Tensor, cp: ContextParallel):
        ctx.cp = cp
        ctx.meta = (send_head.shape, send_head.dtype, send_head.device)
        if cp.size == 1:
            return send_head.new_zeros(send_head.shape), send_head
        r, n, g = cp.rank, cp.size, cp.group
        ops = []
        keep: list[torch.Tensor] = []
        if r < n - 1:
            next_p = _global_peer(g, r + 1)
            sh = send_head.contiguous()
            keep.append(sh)
            recv_tail = torch.empty(send_tail.shape, dtype=send_tail.dtype, device=send_tail.device)
            ops.append(dist.P2POp(dist.isend, sh, next_p, group=g, tag=_p2p_tag(g, 11)))
            ops.append(dist.P2POp(dist.irecv, recv_tail, next_p, group=g, tag=_p2p_tag(g, 12)))
        else:
            recv_tail = send_head
        if r > 0:
            prev_p = _global_peer(g, r - 1)
            st = send_tail.contiguous()
            keep.append(st)
            recv_head = torch.empty(send_head.shape, dtype=send_head.dtype, device=send_head.device)
            ops.append(dist.P2POp(dist.irecv, recv_head, prev_p, group=g, tag=_p2p_tag(g, 11)))
            ops.append(dist.P2POp(dist.isend, st, prev_p, group=g, tag=_p2p_tag(g, 12)))
        else:
            recv_head = send_head.new_zeros(send_head.shape)
        if ops:
            for w in dist.batch_isend_irecv(ops):
                w.wait()
            _ = keep
        return recv_head, recv_tail

    @staticmethod
    def backward(ctx, grad_recv_head, grad_recv_tail):
        cp = ctx.cp
        shape, dtype, device = ctx.meta
        if cp.size == 1:
            gh = grad_recv_tail if grad_recv_tail is not None else torch.zeros(shape, dtype=dtype, device=device)
            gt = torch.zeros(shape, dtype=dtype, device=device)
            return gh.to(dtype), gt, None
        r, n, g = cp.rank, cp.size, cp.group
        gh_in = (
            grad_recv_head.to(dtype).contiguous()
            if grad_recv_head is not None
            else torch.zeros(shape, dtype=dtype, device=device)
        )
        gt_in = (
            grad_recv_tail.to(dtype).contiguous()
            if grad_recv_tail is not None
            else torch.zeros(shape, dtype=dtype, device=device)
        )
        ops = []
        if r < n - 1:
            next_p = _global_peer(g, r + 1)
            grad_send_head = torch.empty(shape, dtype=dtype, device=device)
            ops.append(dist.P2POp(dist.irecv, grad_send_head, next_p, group=g, tag=_p2p_tag(g, 13)))
            ops.append(dist.P2POp(dist.isend, gt_in, next_p, group=g, tag=_p2p_tag(g, 14)))
        else:
            grad_send_head = gt_in
        if r > 0:
            prev_p = _global_peer(g, r - 1)
            grad_send_tail = torch.empty(shape, dtype=dtype, device=device)
            ops.append(dist.P2POp(dist.isend, gh_in, prev_p, group=g, tag=_p2p_tag(g, 13)))
            ops.append(dist.P2POp(dist.irecv, grad_send_tail, prev_p, group=g, tag=_p2p_tag(g, 14)))
        else:
            grad_send_tail = torch.zeros(shape, dtype=dtype, device=device)
        if ops:
            for w in dist.batch_isend_irecv(ops):
                w.wait()
        return grad_send_head, grad_send_tail, None


class _ExchangeContiguousHalo(torch.autograd.Function):
    """1-hop P2P halo for contiguous (Ulysses) layout: rank r sends its last `halo` elements to rank r + 1."""

    @staticmethod
    def forward(ctx, tail: torch.Tensor, cp: ContextParallel):
        ctx.cp = cp
        ctx.meta = (tail.shape, tail.dtype, tail.device)
        if cp.size == 1:
            return tail.new_zeros(tail.shape)
        r, n, g = cp.rank, cp.size, cp.group
        ops = []
        send_buf = None
        if r < n - 1:
            send_buf = tail.contiguous()
            ops.append(dist.P2POp(dist.isend, send_buf, _global_peer(g, r + 1), group=g, tag=_p2p_tag(g, 21)))
        if r > 0:
            recv = torch.empty(tail.shape, dtype=tail.dtype, device=tail.device)
            ops.append(dist.P2POp(dist.irecv, recv, _global_peer(g, r - 1), group=g, tag=_p2p_tag(g, 21)))
        else:
            recv = tail.new_zeros(tail.shape)
        if ops:
            for w in dist.batch_isend_irecv(ops):
                w.wait()
            _ = send_buf
        return recv

    @staticmethod
    def backward(ctx, grad_recv):
        cp = ctx.cp
        shape, dtype, device = ctx.meta
        if cp.size == 1:
            return torch.zeros(shape, dtype=dtype, device=device), None
        r, n, g = cp.rank, cp.size, cp.group
        ops = []
        send_buf = None
        if r > 0:
            send_buf = (
                grad_recv.to(dtype).contiguous()
                if grad_recv is not None
                else torch.zeros(shape, dtype=dtype, device=device)
            )
            ops.append(dist.P2POp(dist.isend, send_buf, _global_peer(g, r - 1), group=g, tag=_p2p_tag(g, 22)))
        if r < n - 1:
            grad_tail = torch.empty(shape, dtype=dtype, device=device)
            ops.append(dist.P2POp(dist.irecv, grad_tail, _global_peer(g, r + 1), group=g, tag=_p2p_tag(g, 22)))
        else:
            grad_tail = torch.zeros(shape, dtype=dtype, device=device)
        if ops:
            for w in dist.batch_isend_irecv(ops):
                w.wait()
            _ = send_buf
        return grad_tail, None


def _all_to_all_single_contig(send: torch.Tensor, group) -> torch.Tensor:
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    return recv


class _UlyssesSeqToHead(torch.autograd.Function):
    """[B, H, L, D] (seq-sharded) -> [B, H/N, N*L, D] (head-sharded) via one `all_to_all_single`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, cp: ContextParallel):
        ctx.cp = cp
        n = cp.size
        if n == 1:
            return x
        b, h, length, d = x.shape
        h_local = h // n
        send = x.reshape(b, n, h_local, length, d).permute(1, 0, 2, 3, 4).contiguous()
        recv = _all_to_all_single_contig(send, cp.group)
        return recv.permute(1, 2, 0, 3, 4).reshape(b, h_local, n * length, d).contiguous()

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        cp = ctx.cp
        n = cp.size
        if n == 1:
            return grad, None
        b, h_local, full_len, d = grad.shape
        length = full_len // n
        send = grad.reshape(b, h_local, n, length, d).permute(2, 0, 1, 3, 4).contiguous()
        recv = _all_to_all_single_contig(send, cp.group)
        return recv.permute(1, 0, 2, 3, 4).reshape(b, n * h_local, length, d).contiguous(), None


class _UlyssesQKVSeqToHead(torch.autograd.Function):
    """Fused Q+K+V seq->head exchange: ONE `all_to_all_single` in forward and ONE in backward when
    q, k, v share head_dim and dtype and both H_q and H_kv divide N."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cp: ContextParallel):
        ctx.cp = cp
        n = cp.size
        if n == 1:
            return q, k, v
        b, hq_all, length, d = q.shape
        hkv_all = k.shape[1]
        hq, hkv = hq_all // n, hkv_all // n
        ctx.dims = (hq, hkv)
        send = (
            torch.cat(
                (
                    q.reshape(b, n, hq, length, d),
                    k.reshape(b, n, hkv, length, d),
                    v.reshape(b, n, hkv, length, d),
                ),
                dim=2,
            )
            .permute(1, 0, 2, 3, 4)
            .contiguous()
        )
        recv = _all_to_all_single_contig(send, cp.group)
        full = recv.permute(1, 2, 0, 3, 4).reshape(b, hq + 2 * hkv, n * length, d)
        return full[:, :hq].contiguous(), full[:, hq : hq + hkv].contiguous(), full[:, hq + hkv :].contiguous()

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        cp = ctx.cp
        n = cp.size
        if n == 1:
            return dq, dk, dv, None
        hq, hkv = ctx.dims
        b, _, full_len, d = dq.shape
        length = full_len // n
        send = (
            torch.cat((dq, dk, dv), dim=1)
            .reshape(b, hq + 2 * hkv, n, length, d)
            .permute(2, 0, 1, 3, 4)
            .contiguous()
        )
        recv = _all_to_all_single_contig(send, cp.group)
        # recv: [N, B, hq + 2*hkv, L, D] -> split along dim=2 then reshape each to [B, H, L, D]
        out_q = recv[:, :, :hq].permute(1, 0, 2, 3, 4).reshape(b, n * hq, length, d).contiguous()
        out_k = recv[:, :, hq : hq + hkv].permute(1, 0, 2, 3, 4).reshape(b, n * hkv, length, d).contiguous()
        out_v = recv[:, :, hq + hkv :].permute(1, 0, 2, 3, 4).reshape(b, n * hkv, length, d).contiguous()
        return out_q, out_k, out_v, None


class _UlyssesHeadToSeqBLHD(torch.autograd.Function):
    """[B, N*L, H/N, D] (head-sharded attention / DeltaNet output) -> [B, L, H, D] (seq-sharded)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, cp: ContextParallel):
        ctx.cp = cp
        n = cp.size
        if n == 1:
            return x
        b, full_len, h_local, d = x.shape
        length = full_len // n
        send = x.reshape(b, n, length, h_local, d).permute(1, 0, 2, 3, 4).contiguous()
        recv = _all_to_all_single_contig(send, cp.group)
        return recv.permute(1, 2, 0, 3, 4).reshape(b, length, n * h_local, d).contiguous()

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        cp = ctx.cp
        n = cp.size
        if n == 1:
            return grad, None
        b, length, h_all, d = grad.shape
        h_local = h_all // n
        send = grad.reshape(b, length, n, h_local, d).permute(2, 0, 1, 3, 4).contiguous()
        recv = _all_to_all_single_contig(send, cp.group)
        return recv.permute(1, 0, 2, 3, 4).reshape(b, n * length, h_local, d).contiguous(), None


class _UlyssesSeqToHeadBLHD(torch.autograd.Function):
    """[B, L, H, D] (seq-sharded DeltaNet inputs) -> [B, N*L, H/N, D] (head-sharded)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, cp: ContextParallel):
        ctx.cp = cp
        n = cp.size
        if n == 1:
            return x
        b, length, h_all, d = x.shape
        h_local = h_all // n
        send = x.reshape(b, length, n, h_local, d).permute(2, 0, 1, 3, 4).contiguous()
        recv = _all_to_all_single_contig(send, cp.group)
        return recv.permute(1, 0, 2, 3, 4).reshape(b, n * length, h_local, d).contiguous()

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        cp = ctx.cp
        n = cp.size
        if n == 1:
            return grad, None
        b, full_len, h_local, d = grad.shape
        length = full_len // n
        send = grad.reshape(b, n, length, h_local, d).permute(1, 0, 2, 3, 4).contiguous()
        recv = _all_to_all_single_contig(send, cp.group)
        return recv.permute(1, 2, 0, 3, 4).reshape(b, length, n * h_local, d).contiguous(), None


# Full causal layers under `allgather` use _GatheredCausalAttention (False: SDPA under autograd; tests compare both).
FUSED = True


class _LocalGQAModuleProxy:
    """Thin proxy forwarding attributes to `module` while setting `num_key_value_groups` to match
    the actual `(q, k)` head ratio passed to `seco._attention` (needed when Ulysses replicates KV
    heads for GQA with `H_kv < cp_size`, or when a minimal attention module omits the attribute)."""

    def __init__(self, module, num_key_value_groups: int):
        self._module = module
        self.num_key_value_groups = num_key_value_groups

    def __getattr__(self, name: str):
        return getattr(self._module, name)


def _with_local_gqa(module, q: torch.Tensor, k: torch.Tensor):
    local_groups = q.shape[1] // k.shape[1]
    if getattr(module, "num_key_value_groups", None) == local_groups:
        return module
    return _LocalGQAModuleProxy(module, local_groups)


class _GatheredCausalAttention(torch.autograd.Function):
    """Causal attention of this rank's two query chunks over the whole sequence's K/V (allgather mode).

    q [B, H, L, D], k / v [B, Hkv, L, D]: this rank's tokens (head-tail layout). Per query chunk
    the keys are the chunks before it (full attention) and the chunk itself (causal): two kernel
    calls merged through their log-sum-exp, the way flash and ring attention combine blocks. The
    backward runs the kernels' backward from the merged output and log-sum-exp, so it is exact.

    Memory & communication optimizations:
      * Full-AC recompute K/V reuse: during activation checkpointing recomputation (`_in_backward()`),
        the gathered `(keys, values)` are pushed onto `cp._recompute_kv_stack` tagged with `layer_id`
        (at most 1 layer alive at a time under per-layer AC; works for both `use_reentrant=False` and
        `use_reentrant=True`) and popped immediately by this layer's backward, skipping the 3rd full
        K/V AllGather (-33% K/V AllGathers under `gradient_checkpointing: full`).
      * Respects `cp.grad_reduce_dtype` (default fp32, or bf16 when `parallel.reduce_dtype: bfloat16`),
        allocates a single fused `[2B, Hkv, T, D]` gradient staging buffer when K/V shapes match
        (eliminating the full-sequence `torch.cat` copy before reduce-scatter), and slices contiguous
        halves once up front in backward.
    """

    @staticmethod
    def forward(ctx, q, k, v, cp: ContextParallel, scale: float, layer_id: int = 0):
        chunk = q.shape[2] // 2
        # Start one fused async K/V all-gather, then overlap both local diagonal causal blocks with the transfer.
        wait_kv = cp.gather_pair_async(k, v)
        ranges = cp._key_ranges(chunk, None)
        diag_results = []
        for half in range(2):
            rows = slice(half * chunk, (half + 1) * chunk)
            diag_results.append(_block_forward(q[:, :, rows], k[:, :, rows], v[:, :, rows], True, scale))
        keys, values = wait_kv()
        outs, lses, auxes = [], [], []
        for half, ((_, hi), (out, lse, aux)) in enumerate(zip(ranges, diag_results)):
            prefix_aux = None
            if hi > chunk:
                qh = q[:, :, half * chunk : (half + 1) * chunk]
                o, l_, prefix_aux = _block_forward(
                    qh, keys[:, :, : hi - chunk], values[:, :, : hi - chunk], False, scale
                )
                out, lse = _merge(*_merge(None, None, out, lse), o, l_)
            outs.append(out.to(q.dtype))
            lses.append(lse.to(torch.promote_types(q.dtype, torch.float32)))
            auxes.append((aux, prefix_aux))
        out = torch.cat(outs, dim=2)
        ctx.save_for_backward(q, k, v, out, torch.cat(lses, dim=2))
        ctx.cp, ctx.scale, ctx.auxes, ctx.layer_id = cp, scale, auxes, layer_id
        # During full-AC recomputation (both use_reentrant=False and use_reentrant=True), backward for
        # this layer consumes the gathered K/V immediately next: push onto the LIFO recompute cache
        # (detached, cleared in backward and on deactivate) so backward skips the 3rd K/V AllGather.
        if _in_backward():
            cp._recompute_kv_stack.append((layer_id, keys.detach(), values.detach()))
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse = ctx.saved_tensors
        cp, scale = ctx.cp, ctx.scale
        recompute_kv = None
        if cp._recompute_kv_stack and cp._recompute_kv_stack[-1][0] == ctx.layer_id:
            _, rk, rv = cp._recompute_kv_stack.pop()
            recompute_kv = (rk, rv)
        chunk = q.shape[2] // 2
        dout = dout.to(q.dtype)
        # Pre-slice contiguous halves once (reused across diagonal + prefix backward calls).
        dout_h = (dout[:, :, :chunk].contiguous(), dout[:, :, chunk:].contiguous())
        q_h = (q[:, :, :chunk].contiguous(), q[:, :, chunk:].contiguous())
        k_h = (k[:, :, :chunk].contiguous(), k[:, :, chunk:].contiguous())
        v_h = (v[:, :, :chunk].contiguous(), v[:, :, chunk:].contiguous())
        out_h = (out[:, :, :chunk].contiguous(), out[:, :, chunk:].contiguous())
        lse_h = (lse[:, :, :chunk].contiguous(), lse[:, :, chunk:].contiguous())

        wait_kv = cp.gather_pair_async(k, v) if recompute_kv is None else None
        ranges = cp._key_ranges(chunk, None)
        rdtype = cp.grad_reduce_dtype
        dq_dtype = torch.promote_types(q.dtype, rdtype)
        dq_halves: list[torch.Tensor] = []
        diag_grads: list[tuple[torch.Tensor, torch.Tensor]] = []
        for half, (aux, prefix_aux) in enumerate(ctx.auxes):
            dqh, dkh, dvh = _block_backward(
                dout_h[half],
                q_h[half],
                k_h[half],
                v_h[half],
                out_h[half],
                lse_h[half],
                True,
                scale,
                aux,
            )
            dq_halves.append(dqh.to(dq_dtype) if prefix_aux is not None else dqh)
            diag_grads.append((dkh, dvh))

        keys, values = recompute_kv if recompute_kv is not None else wait_kv()
        fused_kv = keys.shape == values.shape and keys.dtype == values.dtype
        b = keys.shape[0]
        if fused_kv:
            # Single staging buffer [2B, Hkv, T, D] in `rdtype`: zero `torch.cat` copy before reduce-scatter.
            dkv = torch.zeros((2 * b, *keys.shape[1:]), dtype=rdtype, device=k.device)
            dkeys, dvalues = dkv[:b], dkv[b:]
        else:
            dkv = None
            dkeys = torch.zeros(keys.shape, dtype=rdtype, device=k.device)
            dvalues = torch.zeros(values.shape, dtype=rdtype, device=v.device)

        for half, ((_, hi), (_, prefix_aux), (dkh, dvh)) in enumerate(zip(ranges, ctx.auxes, diag_grads)):
            diag = slice(hi - chunk, hi)
            dkeys[:, :, diag].add_(dkh)
            dvalues[:, :, diag].add_(dvh)
            if prefix_aux is not None:
                prefix = slice(0, hi - chunk)
                dqh, dkh, dvh = _block_backward(
                    dout_h[half],
                    q_h[half],
                    keys[:, :, prefix],
                    values[:, :, prefix],
                    out_h[half],
                    lse_h[half],
                    False,
                    scale,
                    prefix_aux,
                )
                dq_halves[half].add_(dqh)
                dkeys[:, :, prefix].add_(dkh)
                dvalues[:, :, prefix].add_(dvh)

        dq = torch.cat([h.to(q.dtype) for h in dq_halves], dim=2)
        if fused_kv:
            dk, dv = cp._scatter_gradient_fused(dkv, b)
        else:
            dk, dv = cp.scatter_gradient_pair(dkeys, dvalues)
        return dq, dk.to(k.dtype), dv.to(v.dtype), None, None, None


class _RingCausalAttention(torch.autograd.Function):
    """Exact Zigzag Ring Attention using async `dist.batch_isend_irecv` (P2POp).

    Peak K/V and dK/dV memory is strictly O(T / N) (two local buffers), with (N - 1) / N comm/compute
    overlap in both forward and backward. In head-tail layout (rank r holds blocks r and 2N - 1 - r),
    every ring step (src == r, src < r, src > r) executes a single FlashAttention / math kernel call
    with zero masked-block FLOPs wasted and exact load balance across all ranks."""

    @staticmethod
    def forward(ctx, q, k, v, cp: ContextParallel, scale: float):
        chunk = q.shape[2] // 2
        rank, world = cp.rank, cp.size
        packed_kv = k.shape == v.shape and k.dtype == v.dtype
        b = k.shape[0]
        q_c = q.contiguous()
        q1 = q_c[:, :, chunk:].contiguous()
        kv_cur = (torch.cat((k, v), dim=0).contiguous(),) if packed_kv else (k.contiguous(), v.contiguous())
        next_peer = _global_peer(cp.group, (rank + 1) % world) if world > 1 else 0
        prev_peer = _global_peer(cp.group, (rank - 1) % world) if world > 1 else 0

        out_acc = lse_acc = None
        auxes = []
        for step in range(world):
            src = (rank - step) % world
            pending = _ring_p2p_start(kv_cur, cp.group, next_peer, prev_peer, tag=10 + 4 * step) if step < world - 1 else None
            if packed_kv:
                k_cur, v_cur = kv_cur[0][:b], kv_cur[0][b:]
            else:
                k_cur, v_cur = kv_cur

            if step == 0:
                o, l_, aux = _block_forward(q_c, k_cur, v_cur, True, scale)
                out_acc, lse_acc = _merge(None, None, o, l_)
            elif src < rank:
                o, l_, aux = _block_forward(
                    q_c, k_cur[:, :, :chunk].contiguous(), v_cur[:, :, :chunk].contiguous(), False, scale
                )
                out_acc, lse_acc = _merge(out_acc, lse_acc, o, l_)
            else:
                o1, l1, aux = _block_forward(q1, k_cur, v_cur, False, scale)
                ot, lt = _merge(out_acc[:, :, chunk:], lse_acc[:, :, chunk:], o1, l1)
                out_acc[:, :, chunk:] = ot
                lse_acc[:, :, chunk:] = lt
            auxes.append(aux)

            if pending is not None:
                kv_cur = _ring_p2p_wait(pending)

        out = out_acc.to(q.dtype)
        lse = lse_acc.to(torch.promote_types(q.dtype, torch.float32))
        ctx.save_for_backward(q_c, k, v, out, lse)
        ctx.cp, ctx.scale, ctx.auxes = cp, scale, auxes
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse = ctx.saved_tensors
        cp, scale, auxes = ctx.cp, ctx.scale, ctx.auxes
        chunk = q.shape[2] // 2
        rank, world = cp.rank, cp.size
        dout = dout.to(q.dtype).contiguous()
        out = out.contiguous()
        lse = lse.contiguous()
        dout1 = dout[:, :, chunk:].contiguous()
        q1 = q[:, :, chunk:].contiguous()
        out1 = out[:, :, chunk:].contiguous()
        lse1 = lse[:, :, chunk:].contiguous()

        rdtype = cp.grad_reduce_dtype
        dq_dtype = torch.promote_types(q.dtype, rdtype)
        dq = torch.zeros(q.shape, dtype=dq_dtype, device=q.device)

        packed_kv = k.shape == v.shape and k.dtype == v.dtype
        b = k.shape[0]
        kv_cur = (torch.cat((k, v), dim=0).contiguous(),) if packed_kv else (k.contiguous(), v.contiguous())
        next_peer = _global_peer(cp.group, (rank + 1) % world) if world > 1 else 0
        prev_peer = _global_peer(cp.group, (rank - 1) % world) if world > 1 else 0

        pending_dkv = None
        dkv_cur = None
        for step in range(world):
            src = (rank - step) % world
            pending_kv = (
                _ring_p2p_start(kv_cur, cp.group, next_peer, prev_peer, tag=100 + 8 * step) if step < world - 1 else None
            )
            if packed_kv:
                k_cur, v_cur = kv_cur[0][:b], kv_cur[0][b:]
            else:
                k_cur, v_cur = kv_cur

            if step == 0:
                dq_s, dk_s, dv_s = _block_backward(dout, q, k_cur, v_cur, out, lse, True, scale, auxes[0])
                dq.add_(dq_s)
                if packed_kv:
                    dkv_cur = (torch.cat((dk_s.to(rdtype), dv_s.to(rdtype)), dim=0),)
                else:
                    dkv_cur = (dk_s.to(rdtype), dv_s.to(rdtype))
            elif src < rank:
                dq_s, dk0, dv0 = _block_backward(
                    dout,
                    q,
                    k_cur[:, :, :chunk].contiguous(),
                    v_cur[:, :, :chunk].contiguous(),
                    out,
                    lse,
                    False,
                    scale,
                    auxes[step],
                )
                dq.add_(dq_s)
                dkv_cur = _ring_p2p_wait(pending_dkv)
                if packed_kv:
                    dkv_cur[0][:b, :, :chunk].add_(dk0)
                    dkv_cur[0][b:, :, :chunk].add_(dv0)
                else:
                    dkv_cur[0][:, :, :chunk].add_(dk0)
                    dkv_cur[1][:, :, :chunk].add_(dv0)
            else:
                dq1, dk_s, dv_s = _block_backward(dout1, q1, k_cur, v_cur, out1, lse1, False, scale, auxes[step])
                dq[:, :, chunk:].add_(dq1)
                dkv_cur = _ring_p2p_wait(pending_dkv)
                if packed_kv:
                    dkv_cur[0][:b].add_(dk_s)
                    dkv_cur[0][b:].add_(dv_s)
                else:
                    dkv_cur[0].add_(dk_s)
                    dkv_cur[1].add_(dv_s)

            if world > 1:
                pending_dkv = _ring_p2p_start(dkv_cur, cp.group, next_peer, prev_peer, tag=104 + 8 * step)
            if pending_kv is not None:
                kv_cur = _ring_p2p_wait(pending_kv)

        if world > 1:
            dkv_cur = _ring_p2p_wait(pending_dkv)
        if packed_kv:
            dk, dv = dkv_cur[0][:b], dkv_cur[0][b:]
        else:
            dk, dv = dkv_cur
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None


def _softcap_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float | None,
    dropout: float,
    window: int | None,
    softcap: float,
) -> torch.Tensor:
    """Exact causal attention with logit soft-capping (and optional sliding window), returning [B, T, H, D]."""
    groups = query.shape[1] // key.shape[1]
    kr = key.repeat_interleave(groups, dim=1) if groups > 1 else key
    vr = value.repeat_interleave(groups, dim=1) if groups > 1 else value
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    dtype = torch.promote_types(query.dtype, torch.float32)
    scores = torch.matmul(query.to(dtype), kr.to(dtype).transpose(-1, -2)) * scale
    scores = torch.tanh(scores / softcap) * softcap
    t = query.shape[2]
    pos = torch.arange(t, device=query.device)
    dist_ = pos[:, None] - pos[None, :]
    keep = (dist_ >= 0) & (dist_ < window) if window is not None else (dist_ >= 0)
    scores = scores.masked_fill(~keep[None, None], float("-inf"))
    attn = torch.softmax(scores, dim=-1, dtype=dtype)
    if dropout > 0.0:
        attn = F.dropout(attn, p=dropout, training=True)
    out = torch.matmul(attn, vr.to(dtype)).to(query.dtype)
    return out.transpose(1, 2).contiguous()


def incoming_states(states: torch.Tensor, blocks: tuple[int, ...], value_dim: int) -> torch.Tensor:
    """The recurrent state entering each chunk of `blocks` (global chunk indices, ascending).

    states [B, H, 2N, Dk, Dv + Dk]: chunk c's [B_c | A_c], the affine map S -> A_c S + B_c it applies to
    the state entering it (zero before chunk 0). Returns [len(blocks) x B, H, Dk, Dv], block-major."""
    carry = states.new_zeros(*states.shape[:2], states.shape[3], value_dim)
    entering = []
    last = max(blocks)
    for c in range(last + 1):
        if c in blocks:
            entering.append(carry)
        if c < last:
            carry = states[:, :, c, :, value_dim:] @ carry + states[:, :, c, :, :value_dim]
    return torch.cat(entering)


# ── the context-parallel group and its attention ───────────────────────────────


class ContextParallel:
    """One context-parallel group: the ranks that split a sequence, and this rank's place in it."""

    def __init__(
        self,
        group,
        size: int,
        rank: int,
        *,
        rotate_method: str = "allgather",
        reduce_dtype: torch.dtype | str | None = None,
    ):
        if rotate_method not in CP_ROTATE_METHODS:
            raise ValueError(f"rotate_method must be one of {CP_ROTATE_METHODS}, got {rotate_method!r}")
        self.group, self.size, self.rank = group, size, rank
        self.rotate_method = rotate_method
        self.reduce_dtype = _resolve_reduce_dtype(reduce_dtype)
        self._indices: dict[tuple[int, str], torch.Tensor] = {}
        self._masks: dict[tuple, torch.Tensor] = {}
        self._recompute_kv_stack: list[tuple[int, torch.Tensor, torch.Tensor]] = []

    @property
    def grad_reduce_dtype(self) -> torch.dtype:
        """Dtype used to accumulate/reduce K/V gradients across ranks (fp32 by default)."""
        return self.reduce_dtype if self.reduce_dtype is not None else torch.float32

    @classmethod
    def from_mesh(
        cls,
        cp_mesh,
        *,
        rotate_method: str = "allgather",
        reduce_dtype: torch.dtype | str | None = None,
    ) -> ContextParallel:
        return cls(
            cp_mesh.get_group(),
            cp_mesh.size(),
            cp_mesh.get_local_rank(),
            rotate_method=rotate_method,
            reduce_dtype=reduce_dtype,
        )

    # -- inputs

    def padded_length(self, seq_len: int) -> int:
        return padded_length(seq_len, self.size, self.rotate_method)

    def indices(self, seq_len: int, device) -> torch.Tensor:
        """Global positions of this rank's tokens for a batch of length `seq_len` (padded first)."""
        total = self.padded_length(seq_len)
        key = (total, str(device))
        if key not in self._indices:
            if self.rotate_method == "ulysses":
                self._indices[key] = contiguous_indices(total, self.size, self.rank, device)
            else:
                self._indices[key] = load_balanced_indices(total, self.size, self.rank, device)
        return self._indices[key]

    def shard(self, t: torch.Tensor, pad_value=0) -> torch.Tensor:
        """This rank's tokens of a per-token batch field [B, T, ...]: right-padded with `pad_value`
        to the layout multiple, then this rank's slice (contiguous for Ulysses, head-tail otherwise)."""
        seq_len = t.shape[1]
        total = self.padded_length(seq_len)
        if total != seq_len:
            pad = t.new_full((t.shape[0], total - seq_len, *t.shape[2:]), pad_value)
            t = torch.cat([t, pad], dim=1)
        if self.rotate_method == "ulysses":
            local = total // self.size
            start = self.rank * local
            return t[:, start : start + local].contiguous()
        return t.index_select(1, self.indices(seq_len, t.device)).contiguous()

    def position_ids(self, seq_len: int, batch_size: int, device) -> torch.Tensor:
        """[B, T_local] global positions of this rank's tokens (rotary embeddings need them)."""
        return self.indices(seq_len, device).unsqueeze(0).expand(batch_size, -1)

    def shard_packed(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        *,
        seq_idx: torch.Tensor | None = None,
        loss_weights: torch.Tensor | None = None,
        observed: torch.Tensor | None = None,
    ) -> dict:
        """Shard a flattened packed micro-batch (`[1, T]`) across a Ulysses CP group.

        Right-pads to a multiple of `cp.size` (adding a trailing dummy document in `cu_seqlens` so
        padding never attends to real tokens), slices this rank's contiguous token span, and returns
        the full-sequence varlen metadata (`cu_seq_lens_q/k`, `max_length_q/k`) for attention."""
        if self.rotate_method != "ulysses":
            raise ContextParallelError(
                f"context parallel: shard_packed requires cp_rotate_method='ulysses' (got {self.rotate_method!r})."
            )
        seq_len = input_ids.shape[1]
        total = self.padded_length(seq_len)
        pad_len = total - seq_len
        cu = cu_seqlens.to(dtype=torch.int32)
        if pad_len > 0:
            cu = torch.cat([cu, cu.new_tensor([total])])
        longest = int((cu[1:] - cu[:-1]).max())

        local_input_ids = self.shard(input_ids, pad_value=0)
        local_labels = self.shard(labels, pad_value=IGNORE_INDEX)
        local_pos = self.shard(position_ids, pad_value=0)
        local_lw = self.shard(loss_weights, pad_value=0) if loss_weights is not None else None
        local_obs = self.shard(observed, pad_value=0) if observed is not None else None

        fwd_kwargs: dict = {
            "input_ids": local_input_ids,
            "attention_mask": None,
            "position_ids": local_pos,
            "cu_seq_lens_q": cu,
            "cu_seq_lens_k": cu,
            "max_length_q": longest,
            "max_length_k": longest,
        }
        if seq_idx is not None:
            pad_doc = int(cu.numel() - 2) if pad_len > 0 else 0
            fwd_kwargs["seq_idx"] = self.shard(seq_idx, pad_value=pad_doc)
        return {
            "input_ids": local_input_ids,
            "labels": local_labels,
            "loss_weights": local_lw,
            "observed": local_obs,
            "forward_kwargs": fwd_kwargs,
            "total_seq_len": total,
        }

    # -- communication

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, L, D] this rank's tokens -> [B, H, N*L, D], the group's in sequence order."""
        return to_global_order(_all_gather(x, self.group, self.size))

    def gather_pair_async(self, k: torch.Tensor, v: torch.Tensor):
        """Launch a fused async all-gather of `(k, v)` when shapes and dtypes match (stacking along
        batch keeps both slices contiguous after `to_global_order`), halving collective launches and
        letting local diagonal attention overlap the transfer."""
        if k.shape == v.shape and k.dtype == v.dtype:
            b = k.shape[0]
            wait = _all_gather_async(torch.cat((k, v), dim=0), self.group, self.size)

            def finish() -> tuple[torch.Tensor, torch.Tensor]:
                kv = to_global_order(wait())
                return kv[:b], kv[b:]

            return finish
        wait_k = _all_gather_async(k, self.group, self.size)
        wait_v = _all_gather_async(v, self.group, self.size)
        return lambda: (to_global_order(wait_k()), to_global_order(wait_v()))

    def scatter_gradient(self, grad: torch.Tensor) -> torch.Tensor:
        """Inverse of `gather` for gradients: [B, H, T, D] from every rank, summed over the group, ->
        this rank's [B, H, T/N, D]."""
        return _reduce_scatter(to_rank_order(grad, self.size), self.group, self.rank)

    def _scatter_gradient_fused(self, dkv: torch.Tensor, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce-scatter a pre-fused `[2B, Hkv, T, D]` gradient buffer without an extra `torch.cat` copy."""
        reduced = _reduce_scatter(to_rank_order(dkv, self.size), self.group, self.rank)
        return reduced[:batch_size], reduced[batch_size:]

    def scatter_gradient_pair(
        self, dkeys: torch.Tensor, dvalues: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inverse of `gather_pair_async`: fuse `(dkeys, dvalues)` into one reduce-scatter when shapes match."""
        if dkeys.shape == dvalues.shape and dkeys.dtype == dvalues.dtype:
            b = dkeys.shape[0]
            return self._scatter_gradient_fused(torch.cat((dkeys, dvalues), dim=0), b)
        return self.scatter_gradient(dkeys), self.scatter_gradient(dvalues)

    # -- attention

    def attention(
        self,
        module,
        query,
        key,
        value,
        scaling,
        dropout: float,
        window: int | None,
        *,
        softcap: float | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_len: int | None = None,
    ) -> torch.Tensor:
        """Causal attention of this rank's queries [B, H, L, D] over the whole sequence's K/V.

        Returns [B, L, H, D] (the layout transformers' attention functions return)."""
        if query.is_cuda and torch.is_autocast_enabled("cuda"):
            # One dtype before communication: RoPE's fp32 cos/sin promote q/k to fp32 under autocast,
            # which would double communication volume and rule out FlashAttention kernels.
            dtype = torch.get_autocast_dtype("cuda")
            query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)

        if self.rotate_method == "ulysses":
            return self._ulysses_attention(
                module,
                query,
                key,
                value,
                scaling,
                dropout,
                window,
                softcap=softcap,
                cu_seqlens=cu_seqlens,
                max_len=max_len,
            )

        local = query.shape[2]
        if local % 2:
            raise ContextParallelError(
                f"context parallel: a local sequence of {local} tokens is not two equal chunks (inputs must be "
                "split with ContextParallel.shard)."
            )
        chunk = local // 2
        scale = scaling if scaling is not None else query.shape[-1] ** -0.5

        if window is None and not dropout:
            if self.rotate_method == "ring":
                out = _RingCausalAttention.apply(query, key, value, self, scale)
                return out.transpose(1, 2).contiguous()
            if (_flash_ok(query, key) or not query.is_cuda) and FUSED:
                out = _GatheredCausalAttention.apply(query, key, value, self, scale, id(module))
                return out.transpose(1, 2).contiguous()

        # Sliding-Window Halo Gather: when `window - 1 <= chunk`, exchange only the `window - 1`
        # boundary K/V tokens with neighbor ranks via P2P instead of a full-sequence AllGather.
        if window is not None and window - 1 <= chunk:
            return self._sliding_window_halo_attention(module, query, key, value, scaling, dropout, window)

        # Fallback: large sliding windows (`window - 1 > chunk`), dropout, or non-fused SDPA mode.
        from palingenesis import seco

        attn_mod = _with_local_gqa(module, query, key)
        keys = _GatherSequence.apply(key, self)
        values = _GatherSequence.apply(value, self)
        outs = []
        for half, (lo, hi) in enumerate(self._key_ranges(chunk, window)):
            q = query[:, :, half * chunk : (half + 1) * chunk]
            k, v = keys[:, :, lo:hi], values[:, :, lo:hi]
            if window is not None:
                k, v = k.clone(), v.clone()
            mask = None
            if window is not None and hi - 1 - lo >= window:
                mask = self._window_mask(chunk, lo, hi, window, query.device)
            out, _ = seco._attention(attn_mod, q, k, v, mask, dropout=dropout, scaling=scaling)
            outs.append(out)
        return torch.cat(outs, dim=1)

    def _sliding_window_halo_attention(
        self, module, query, key, value, scaling, dropout: float, window: int
    ) -> torch.Tensor:
        """Exact sliding-window attention exchanging only `window - 1` boundary K/V tokens via P2P."""
        from palingenesis import seco

        attn_mod = _with_local_gqa(module, query, key)
        b, _, local, _ = query.shape
        chunk = local // 2
        halo = window - 1

        if halo == 0:
            # window == 1: each token attends only to itself (zero communication).
            outs = []
            for half, block in enumerate(self._blocks()):
                hi = (block + 1) * chunk
                lo = hi - chunk
                qh = query[:, :, half * chunk : (half + 1) * chunk]
                kh = key[:, :, half * chunk : (half + 1) * chunk]
                vh = value[:, :, half * chunk : (half + 1) * chunk]
                mask = self._window_mask(chunk, lo, hi, window, query.device) if chunk > 1 else None
                out, _ = seco._attention(attn_mod, qh, kh, vh, mask, dropout=dropout, scaling=scaling)
                outs.append(out)
            return torch.cat(outs, dim=1)

        if key.shape == value.shape and key.dtype == value.dtype:
            kv = torch.cat((key, value), dim=0)
            recv_h, recv_t = _ExchangeHeadTailHalo.apply(
                kv[:, :, chunk - halo : chunk], kv[:, :, local - halo :], self
            )
            kh0, vh0 = recv_h[:b], recv_h[b:]
            kh1, vh1 = recv_t[:b], recv_t[b:]
        else:
            kh0, kh1 = _ExchangeHeadTailHalo.apply(
                key[:, :, chunk - halo : chunk], key[:, :, local - halo :], self
            )
            vh0, vh1 = _ExchangeHeadTailHalo.apply(
                value[:, :, chunk - halo : chunk], value[:, :, local - halo :], self
            )

        outs = []
        blocks = self._blocks()
        for half, block in enumerate(blocks):
            rows = slice(half * chunk, (half + 1) * chunk)
            qh = query[:, :, rows]
            if block == 0:
                kh, vh = key[:, :, rows], value[:, :, rows]
                lo, hi = 0, chunk
            else:
                h_k, h_v = (kh0, vh0) if half == 0 else (kh1, vh1)
                kh = torch.cat((h_k, key[:, :, rows]), dim=2)
                vh = torch.cat((h_v, value[:, :, rows]), dim=2)
                hi = (block + 1) * chunk
                lo = hi - chunk - halo
            mask = self._window_mask(chunk, lo, hi, window, query.device) if (hi - 1 - lo >= window) else None
            out, _ = seco._attention(attn_mod, qh, kh, vh, mask, dropout=dropout, scaling=scaling)
            outs.append(out)
        return torch.cat(outs, dim=1)

    def _ulysses_attention(
        self,
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scaling,
        dropout: float,
        window: int | None,
        *,
        softcap: float | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_len: int | None = None,
    ) -> torch.Tensor:
        """DeepSpeed-Ulysses sequence<->head all-to-all attention over the full sequence T."""
        from palingenesis import seco

        n = self.size
        h_q, h_kv = query.shape[1], key.shape[1]
        if h_q % n:
            raise ContextParallelError(
                f"context parallel (ulysses): num_attention_heads={h_q} must be divisible by cp_size={n}."
            )
        if h_kv % n:
            # GQA with fewer KV heads than CP ranks (e.g. H_kv=2, cp_size=4 or 8): replicate KV heads
            # minimally so every rank receives the exact KV head(s) paired with its query heads.
            if n % h_kv == 0:
                rep = n // h_kv
            else:
                rep = h_q // h_kv
            key = key.repeat_interleave(rep, dim=1)
            value = value.repeat_interleave(rep, dim=1)

        if (
            query.shape[-1] == key.shape[-1] == value.shape[-1]
            and query.dtype == key.dtype == value.dtype
        ):
            q_full, k_full, v_full = _UlyssesQKVSeqToHead.apply(query, key, value, self)
        else:
            q_full = _UlyssesSeqToHead.apply(query, self)
            k_full = _UlyssesSeqToHead.apply(key, self)
            v_full = _UlyssesSeqToHead.apply(value, self)

        attn_mod = _with_local_gqa(module, q_full, k_full)
        full_t = q_full.shape[2]
        if cu_seqlens is not None:
            out_full = self._ulysses_varlen_attention(
                attn_mod, q_full, k_full, v_full, cu_seqlens, max_len, scaling, dropout, window, softcap
            )
        elif softcap is not None:
            out_full = _softcap_attention(q_full, k_full, v_full, scaling, dropout, window, softcap)
        else:
            mask = None
            if window is not None and full_t > window:
                mask = self._window_mask(full_t, 0, full_t, window, q_full.device)
            out_full, _ = seco._attention(attn_mod, q_full, k_full, v_full, mask, dropout=dropout, scaling=scaling)

        return _UlyssesHeadToSeqBLHD.apply(out_full, self)

    def _ulysses_varlen_attention(
        self,
        module,
        q_full: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_len: int | None,
        scaling,
        dropout: float,
        window: int | None,
        softcap: float | None,
    ) -> torch.Tensor:
        """Exact packed variable-length causal attention on the full sequence inside Ulysses."""
        from palingenesis import seco

        if window is None and softcap is None and not dropout:
            out = seco._varlen_attention(q_full, k_full, v_full, cu_seqlens, max_len, scaling)
            if out is not None:
                return out

        bounds = cu_seqlens.tolist()
        outs = []
        for s, e in zip(bounds[:-1], bounds[1:]):
            if e <= s:
                continue
            qs, ks, vs = q_full[:, :, s:e], k_full[:, :, s:e], v_full[:, :, s:e]
            seg_len = e - s
            if softcap is not None:
                o = _softcap_attention(qs, ks, vs, scaling, dropout, window, softcap)
            else:
                mask = None
                if window is not None and seg_len > window:
                    mask = self._window_mask(seg_len, 0, seg_len, window, q_full.device)
                o, _ = seco._attention(module, qs, ks, vs, mask, dropout=dropout, scaling=scaling)
            outs.append(o)
        return torch.cat(outs, dim=1)

    # -- linear attention (Gated DeltaNet)

    @torch.compiler.disable
    def causal_conv1d(
        self,
        conv,
        x: torch.Tensor,
        kernel_size: int,
        *,
        conv_with_init=None,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Depthwise causal convolution of this rank's sequence slice, x [B, C, L] -> [B, C, L].

        Passes `initial_states` directly to `conv_with_init` (`causal_conv1d_fn`) when available to
        avoid copying the full chunk via `torch.cat`, with a clean fallback when unavailable.
        Under Ulysses (contiguous layout), exchanges a single 1-hop P2P halo (supporting `seq_idx`
        for packed sequences). Under head-tail layout, exchanges boundary halos via P2P."""
        halo = kernel_size - 1
        b, channels, local = x.shape
        if halo == 0:
            return conv(x) if seq_idx is None else conv(x, seq_idx=seq_idx)

        if self.rotate_method == "ulysses":
            if local < halo:
                raise ContextParallelError(
                    f"context parallel (ulysses): local sequence length {local} is shorter than the "
                    f"convolution's look-back ({halo}); use longer sequences or fewer ranks."
                )
            before = _ExchangeContiguousHalo.apply(x[..., local - halo :], self)
            if seq_idx is None:
                if conv_with_init is not None:
                    return conv_with_init(
                        x.transpose(1, 2).contiguous().transpose(1, 2),
                        before.transpose(1, 2).contiguous().transpose(1, 2),
                    )
                return conv(torch.cat([before, x], dim=-1))[..., halo:]
            # Packed sequence: also exchange the preceding `halo` document indices so conv1d never
            # bleeds across packed document boundaries spanning a rank seam.
            before_idx = self._exchange_contiguous_seq_idx(seq_idx[..., local - halo :])
            x_ext = torch.cat([before, x], dim=-1)
            idx_ext = torch.cat([before_idx, seq_idx], dim=-1)
            return conv(x_ext, seq_idx=idx_ext)[..., halo:]

        chunk = local // 2
        if local % 2 or chunk < halo:
            raise ContextParallelError(
                f"context parallel: a local sequence of {local} tokens is not two chunks of at least {halo} tokens "
                f"(the convolution's look-back); use longer sequences or fewer ranks."
            )
        before0, before1 = _ExchangeHeadTailHalo.apply(
            x[..., chunk - halo : chunk], x[..., local - halo :], self
        )
        if conv_with_init is not None:
            x_both = torch.cat([x[..., :chunk], x[..., chunk:]], dim=0)
            init_both = torch.cat([before0, before1], dim=0)
            out = conv_with_init(
                x_both.transpose(1, 2).contiguous().transpose(1, 2),
                init_both.transpose(1, 2).contiguous().transpose(1, 2),
            )
            return torch.cat([out[:b], out[b:]], dim=-1)

        parts = [
            torch.cat([before0, x[..., :chunk]], dim=-1),
            torch.cat([before1, x[..., chunk:]], dim=-1),
        ]
        out = conv(torch.cat(parts))[..., halo:]  # both chunks in one call: [2B, C, chunk]
        return torch.cat([out[:b], out[b:]], dim=-1)

    def _exchange_contiguous_seq_idx(self, tail_idx: torch.Tensor) -> torch.Tensor:
        """Non-differentiable 1-hop P2P of `seq_idx` halo tokens for packed Ulysses conv1d."""
        if self.size == 1:
            return torch.full_like(tail_idx, -1)
        r, n, g = self.rank, self.size, self.group
        ops = []
        send_buf = None
        if r < n - 1:
            send_buf = tail_idx.contiguous()
            ops.append(dist.P2POp(dist.isend, send_buf, _global_peer(g, r + 1), group=g, tag=_p2p_tag(g, 25)))
        if r > 0:
            recv = torch.empty(tail_idx.shape, dtype=tail_idx.dtype, device=tail_idx.device)
            ops.append(dist.P2POp(dist.irecv, recv, _global_peer(g, r - 1), group=g, tag=_p2p_tag(g, 25)))
        else:
            recv = torch.full_like(tail_idx, -1)
        if ops:
            for w in dist.batch_isend_irecv(ops):
                w.wait()
            _ = send_buf
        return recv

    @torch.compiler.disable
    def gated_delta_rule(self, kernel, query, key, value, g, beta, **kwargs) -> torch.Tensor:
        """The gated delta rule over the whole sequence at this rank's positions (head-tail layout):
        query / key [B, L, H, Dk], value [B, L, H, Dv], g / beta [B, L, H] -> [B, L, H, Dv].

        Fast paths:
          * Rank 0 chunk 0 (`S_in == 0`): runs at 1x value width `Dv` (no 2x `[v|0]` extension and
            no output correction).
          * Final chunk `2N - 1` (rank 0 tail): skips computing/gathering its unused outgoing state
            (`output_final_state=False`; for `size == 1` runs directly at 1x width from chunk 0's state).
          * Applies the state correction `P @ S_in` via batched `torch.matmul` in `out.dtype` instead
            of promoting full-chunk `[2B, chunk, H, Dv + Dk]` tensors to fp32."""
        b, local, heads, dk = key.shape
        dv = value.shape[-1]
        chunk = local // 2

        if self.size == 1:
            # Single rank: run chunk 0 then chunk 1 directly at 1x width with exact state handoff.
            out0, s0 = kernel(
                query[:, :chunk],
                key[:, :chunk],
                value[:, :chunk],
                g=g[:, :chunk],
                beta=beta[:, :chunk],
                initial_state=None,
                output_final_state=True,
                **kwargs,
            )
            out1, _ = kernel(
                query[:, chunk:],
                key[:, chunk:],
                value[:, chunk:],
                g=g[:, chunk:],
                beta=beta[:, chunk:],
                initial_state=s0,
                output_final_state=False,
                **kwargs,
            )
            return torch.cat([out0, out1], dim=1)

        if self.rank == 0:
            # Block 0 (S_in == 0): 1x value width, compute only B_0 (A_0 is never read).
            out0, b0 = kernel(
                query[:, :chunk],
                key[:, :chunk],
                value[:, :chunk],
                g=g[:, :chunk],
                beta=beta[:, :chunk],
                initial_state=None,
                output_final_state=True,
                **kwargs,
            )
            # Block 2N - 1 (last chunk): no chunk follows it, so skip computing outgoing state.
            v1_ext = torch.cat([value[:, chunk:], value.new_zeros(b, chunk, heads, dk)], dim=-1)
            start1 = torch.zeros(b, heads, dk, dv + dk, dtype=torch.float32, device=value.device)
            start1[..., dv:] = torch.eye(dk, device=value.device)
            out1_ext, _ = kernel(
                query[:, chunk:],
                key[:, chunk:],
                v1_ext,
                g=g[:, chunk:],
                beta=beta[:, chunk:],
                initial_state=start1,
                output_final_state=False,
                **kwargs,
            )
            # Pack [B_0 | 0] into slot 0 and zeros into unused slot 1 for the uniform-size gather.
            b0_padded = torch.cat([b0.float(), b0.new_zeros(b, heads, dk, dk, dtype=torch.float32)], dim=-1)
            local_final = torch.stack(
                [b0_padded.reshape(b, heads, dk * (dv + dk)), b0_padded.new_zeros(b, heads, dk * (dv + dk))],
                dim=2,
            )  # [B, H, 2, Dk * (Dv + Dk)]
            states = _GatherSequence.apply(local_final, self).reshape(b, heads, 2 * self.size, dk, dv + dk)
            entering1 = incoming_states(states, (2 * self.size - 1,), dv)  # [B, H, Dk, Dv]
            corr1 = torch.matmul(out1_ext[..., dv:].transpose(1, 2), entering1.to(out1_ext.dtype)).transpose(1, 2)
            out1 = out1_ext[..., :dv] + corr1
            return torch.cat([out0.to(out1.dtype), out1], dim=1)

        def chunks(t):  # [B, 2 x chunk, ...] -> [2B, chunk, ...]: head chunks, then tail chunks
            return torch.cat(t.split(chunk, dim=1))

        extended = torch.cat([value, value.new_zeros(b, local, heads, dk)], dim=-1)
        start = torch.zeros(2 * b, heads, dk, dv + dk, dtype=torch.float32, device=value.device)
        start[..., dv:] = torch.eye(dk, device=value.device)
        out, final = kernel(
            chunks(query),
            chunks(key),
            chunks(extended),
            g=chunks(g),
            beta=chunks(beta),
            initial_state=start,
            output_final_state=True,
            **kwargs,
        )
        # Every chunk's [B | A], gathered in sequence order: [B, H, 2N, Dk, Dv + Dk]
        final = final.float().reshape(2, b, heads, dk * (dv + dk)).permute(1, 2, 0, 3)
        states = _GatherSequence.apply(final, self).reshape(b, heads, 2 * self.size, dk, dv + dk)
        entering = incoming_states(states, self._blocks(), dv)  # [2B, H, Dk, Dv]
        corr = torch.matmul(out[..., dv:].transpose(1, 2), entering.to(out.dtype)).transpose(1, 2)
        corrected = out[..., :dv] + corr
        return torch.cat([corrected[:b], corrected[b:]], dim=1)

    @torch.compiler.disable
    def gated_delta_rule_ulysses(
        self, kernel, query, key, value, g, beta, *, cu_seqlens: torch.Tensor | None = None, **kwargs
    ) -> torch.Tensor:
        """Native 1x-width Gated DeltaNet under Ulysses: sequence<->head all-to-all so each rank runs
        the unmodified 1x-width kernel over the full sequence T for H / N heads (with native packed
        `cu_seqlens` support, zero [v|0] extension, and zero state AllGather)."""
        heads = key.shape[2]
        if heads % self.size:
            raise ContextParallelError(
                f"context parallel (ulysses): linear-attention value head count ({heads}) must be divisible by "
                f"cp_size={self.size}."
            )
        dk = key.shape[-1]
        dv = value.shape[-1]
        if query.dtype == key.dtype == value.dtype:
            qkv = torch.cat((query, key, value), dim=-1)
            qkv_full = _UlyssesSeqToHeadBLHD.apply(qkv, self)
            q_full, k_full, v_full = qkv_full.split((dk, dk, dv), dim=-1)
            q_full, k_full, v_full = q_full.contiguous(), k_full.contiguous(), v_full.contiguous()
        else:
            q_full = _UlyssesSeqToHeadBLHD.apply(query, self)
            k_full = _UlyssesSeqToHeadBLHD.apply(key, self)
            v_full = _UlyssesSeqToHeadBLHD.apply(value, self)

        if g.dtype == beta.dtype:
            gb = torch.stack((g, beta), dim=-1)
            gb_full = _UlyssesSeqToHeadBLHD.apply(gb, self)
            g_full, beta_full = gb_full[..., 0].contiguous(), gb_full[..., 1].contiguous()
        else:
            g_full = _UlyssesSeqToHeadBLHD.apply(g.unsqueeze(-1), self).squeeze(-1)
            beta_full = _UlyssesSeqToHeadBLHD.apply(beta.unsqueeze(-1), self).squeeze(-1)

        if cu_seqlens is None:
            out_full, _ = kernel(q_full, k_full, v_full, g=g_full, beta=beta_full, **kwargs)
        elif _accepts_kwarg(kernel, "cu_seqlens") and getattr(kernel, "__name__", "") != "torch_chunk_gated_delta_rule":
            out_full, _ = kernel(q_full, k_full, v_full, g=g_full, beta=beta_full, cu_seqlens=cu_seqlens, **kwargs)
        else:
            # Pure-torch fallback ignores cu_seqlens: run each packed document independently.
            bounds = cu_seqlens.tolist()
            outs = []
            for s, e in zip(bounds[:-1], bounds[1:]):
                if e <= s:
                    continue
                seg_out, _ = kernel(
                    q_full[:, s:e],
                    k_full[:, s:e],
                    v_full[:, s:e],
                    g=g_full[:, s:e],
                    beta=beta_full[:, s:e],
                    **kwargs,
                )
                outs.append(seg_out)
            out_full = torch.cat(outs, dim=1)

        return _UlyssesHeadToSeqBLHD.apply(out_full, self)

    def _blocks(self) -> tuple[int, int]:
        """The global indices of this rank's two chunks (head, tail)."""
        return self.rank, 2 * self.size - 1 - self.rank

    def _key_ranges(self, chunk: int, window: int | None) -> list[tuple[int, int]]:
        """Per local chunk (head, tail): the global key range [lo, hi) its queries attend to. The chunk's
        queries are the last `chunk` positions of the range (lower-right causal alignment)."""
        ranges = []
        for block in self._blocks():
            hi = (block + 1) * chunk
            lo = 0 if window is None else max(0, hi - chunk - window + 1)
            ranges.append((lo, hi))
        return ranges

    def _window_mask(self, chunk: int, lo: int, hi: int, window: int, device) -> torch.Tensor:
        """[1, 1, chunk, hi - lo] boolean: query i (position hi - chunk + i) sees key j (position lo + j)
        iff 0 <= distance < window (transformers' sliding-window convention)."""
        key = (chunk, lo, hi, window, str(device))
        mask = self._masks.get(key)
        if mask is None:
            q_pos = torch.arange(hi - chunk, hi, device=device)
            k_pos = torch.arange(lo, hi, device=device)
            dist_ = q_pos[:, None] - k_pos[None, :]
            mask = ((dist_ >= 0) & (dist_ < window))[None, None]
            if len(self._masks) > 8:
                self._masks.clear()
            self._masks[key] = mask
        return mask

    def prepare(self, seq_len: int, device) -> None:
        """Before a forward on a batch of length `seq_len`: build the lower-right causal biases the
        attention will use, outside the layers (selective activation checkpointing cannot construct
        them inside)."""
        if self.rotate_method == "ulysses":
            return
        from torch.nn.attention.bias import causal_lower_right

        from palingenesis import seco

        chunk = self.padded_length(seq_len) // (2 * self.size)
        for block in self._blocks():
            hi = (block + 1) * chunk
            if hi != chunk and (chunk, hi) not in seco._BIASES:
                seco._BIASES[(chunk, hi)] = causal_lower_right(chunk, hi)

    # -- scope

    def activate(self, seq_len: int | None = None, device=None) -> None:
        """Route the rerouted models' attention through this group until `deactivate` (forward AND
        backward: activation checkpointing recomputes attention during the backward)."""
        global _ACTIVE
        if seq_len is not None:
            self.prepare(seq_len, device)
        _ACTIVE = self

    def deactivate(self) -> None:
        global _ACTIVE
        self._recompute_kv_stack.clear()
        _ACTIVE = None

    def all_reduce_sum(self, values: list[float], device) -> list[float]:
        t = torch.tensor(values, dtype=torch.float64, device=device)
        dist.all_reduce(t, group=self.group)
        return t.tolist()


# Set by ContextParallel.activate. A plain global, not a context variable: the autograd engine runs
# the backward (and with it activation checkpointing's recompute) on its own threads.
_ACTIVE: ContextParallel | None = None
# Attention modules that ran under context parallelism in the current backbone forward.
_SEEN: set[int] = set()


# ── routing a model's attention ────────────────────────────────────────────────

# original attention implementation -> the name registered for it here
_NAMES: dict[str, str] = {}


def _fallback(original: str, module):
    """The attention function `original` names, for forwards outside context parallelism."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if original != "eager" and original in ALL_ATTENTION_FUNCTIONS:
        return ALL_ATTENTION_FUNCTIONS[original]
    eager = getattr(sys.modules.get(type(module).__module__), "eager_attention_forward", None)
    if eager is None:
        raise ContextParallelError(f"no attention function {original!r} for {type(module).__name__}")
    return eager


def _make_attention(original: str):
    @torch.compiler.disable  # collectives and a Python-side check: run eagerly between compiled regions
    def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
        cp = _ACTIVE
        if cp is None:
            return _fallback(original, module)(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout=dropout,
                scaling=scaling,
                is_causal=is_causal,
                **kwargs,
            )
        name = type(module).__name__
        if attention_mask is not None:
            raise ContextParallelError(
                f"context parallel: {name} received an attention mask. Only right-padded, unpacked rows are "
                "supported (causal attention keeps the padding inert); left padding, custom masks, and non-Ulysses "
                "packing are not."
            )
        causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
        if not causal:
            raise ContextParallelError(
                f"context parallel: {name} is bidirectional; only causal attention is supported."
            )
        unsupported = _ULYSSES_UNSUPPORTED_KWARGS if cp.rotate_method == "ulysses" else _UNSUPPORTED_KWARGS
        for arg in unsupported:
            if kwargs.get(arg) is not None:
                raise ContextParallelError(f"context parallel: {name} uses `{arg}`, which is not supported.")
        cu_seqlens = kwargs.get("cu_seq_lens_q")
        if cu_seqlens is not None and cp.rotate_method != "ulysses":
            raise ContextParallelError(
                f"context parallel: {name} received packed sequences (cu_seq_lens_q), which require "
                "parallel.cp_rotate_method='ulysses'."
            )
        window = kwargs["sliding_window"] if "sliding_window" in kwargs else getattr(module, "sliding_window", None)
        softcap = kwargs.get("softcap")
        _SEEN.add(id(module))
        return (
            cp.attention(
                module,
                query,
                key,
                value,
                scaling,
                dropout,
                window,
                softcap=softcap,
                cu_seqlens=cu_seqlens,
                max_len=kwargs.get("max_length_q"),
            ),
            None,
        )

    return attention


def _mask_function(original: str):
    def mask(*args, **kwargs):
        if _ACTIVE is not None:
            return None  # the attention computes causality, windows and varlen boundaries directly
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask

        fn = ALL_MASK_ATTENTION_FUNCTIONS._global_mapping.get(original, eager_mask)
        return fn(*args, **kwargs)

    return mask


def _registered_name(original: str) -> str:
    """The attention / mask implementation name that wraps `original` (registered once)."""
    if original not in _NAMES:
        from transformers import AttentionInterface
        from transformers.masking_utils import AttentionMaskInterface

        # no "flash" / "sdpa" in the name: transformers branches on those substrings
        name = f"palingenesis_context_parallel_{len(_NAMES)}"
        AttentionInterface.register(name, _make_attention(original))
        AttentionMaskInterface.register(name, _mask_function(original))
        _NAMES[original] = name
    return _NAMES[original]


# ── routing a model's linear attention ─────────────────────────────────────────


def is_gated_delta_net(module: nn.Module) -> bool:
    """A transformers Gated DeltaNet layer (Qwen3.5, Qwen3.5-MoE, Qwen3-Next): its kernels are instance
    attributes (`chunk_gated_delta_rule`, `causal_conv1d_fn`), the latter applied with the weights of a
    depthwise causal `conv1d`."""
    conv = getattr(module, "conv1d", None)
    return (
        "chunk_gated_delta_rule" in module.__dict__
        and "causal_conv1d_fn" in module.__dict__
        and isinstance(conv, nn.Conv1d)
        and conv.groups == conv.in_channels == conv.out_channels
        and conv.stride == (1,)
        and conv.dilation == (1,)
        and conv.padding == (conv.kernel_size[0] - 1,)
    )


class _LinearAttentionRoute:
    """The kernels of one Gated DeltaNet layer: through context parallelism when it is active, the
    layer's own otherwise (eval, generation and cached forwards are unchanged).

    The layer calls its kernels through instance attributes; they are replaced by this route's
    methods. Without causal-conv1d installed the layer's attribute is None and its forward runs
    `F.silu(self.conv1d(x)[..., :T])`; the route computes exactly that outside context parallelism."""

    def __init__(self, module: nn.Module):
        self.layer = id(module)
        self.keys = {(self.layer, "conv"), (self.layer, "delta_rule")}  # both must run under context parallelism
        self.delta_rule = module.chunk_gated_delta_rule
        self.conv = module.causal_conv1d_fn
        self._has_init_state = _accepts_kwarg(self.conv, "initial_states")
        module.chunk_gated_delta_rule = self.chunk_gated_delta_rule
        module.causal_conv1d_fn = self.causal_conv1d_fn

    @classmethod
    def of(cls, module: nn.Module) -> _LinearAttentionRoute:
        """The route of `module`, attached once."""
        route = getattr(module.chunk_gated_delta_rule, "__self__", None)
        return route if isinstance(route, cls) else cls(module)

    def _local_conv(self, x, weight, bias, activation, seq_idx=None, **kwargs):
        if self.conv is not None:
            return self.conv(x=x, weight=weight, bias=bias, activation=activation, seq_idx=seq_idx, **kwargs)
        if seq_idx is not None:
            # Pure-torch packed fallback: convolve each document independently so taps never cross boundaries.
            b, _, t = x.shape
            if b != 1:
                raise ContextParallelError("packed causal_conv1d expects a flattened [1, C, T] sequence.")
            ids = seq_idx[0].tolist()
            outs = []
            start = 0
            for i in range(1, t + 1):
                if i == t or ids[i] != ids[start]:
                    seg = x[..., start:i]
                    o = F.conv1d(seg, weight.unsqueeze(1), bias, padding=weight.shape[-1] - 1, groups=x.shape[1])
                    outs.append(F.silu(o[..., : seg.shape[-1]]))
                    start = i
            return torch.cat(outs, dim=-1)
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=weight.shape[-1] - 1, groups=x.shape[1])
        return F.silu(out[..., : x.shape[-1]])

    def causal_conv1d_fn(self, x, weight, bias=None, activation=None, seq_idx=None, **kwargs):
        cp = _ACTIVE
        if cp is None:
            return self._local_conv(x, weight, bias, activation, seq_idx=seq_idx, **kwargs)
        if kwargs.get("initial_states") is not None or (seq_idx is not None and cp.rotate_method != "ulysses"):
            raise ContextParallelError(
                "context parallel: a linear-attention convolution got packed sequences or a cached state; only "
                "unpacked, uncached rows are supported (use cp_rotate_method='ulysses' for packed sequences)."
            )
        _SEEN.add((self.layer, "conv"))
        conv_with_init = (
            (
                lambda t, init: self.conv(
                    x=t, weight=weight, bias=bias, activation=activation, initial_states=init
                )
            )
            if (self._has_init_state and seq_idx is None)
            else None
        )
        extra = {}
        if conv_with_init is not None:
            extra["conv_with_init"] = conv_with_init
        if seq_idx is not None:
            extra["seq_idx"] = seq_idx
        return cp.causal_conv1d(
            lambda t, seq_idx=None: self._local_conv(t, weight, bias, activation, seq_idx=seq_idx),
            x,
            weight.shape[-1],
            **extra,
        )

    def chunk_gated_delta_rule(self, *args, **kwargs):
        cp = _ACTIVE
        if cp is None:
            return self.delta_rule(*args, **kwargs)
        return self._split(cp, *args, **kwargs)

    def _split(self, cp, query, key, value, g, beta, initial_state=None, output_final_state=False, **kwargs):
        cu_seqlens = kwargs.pop("cu_seqlens", None)
        if initial_state is not None or output_final_state or (cu_seqlens is not None and cp.rotate_method != "ulysses"):
            raise ContextParallelError(
                "context parallel: a linear-attention layer got a cached state or packed sequences (cu_seqlens); "
                "only unpacked, uncached rows are supported (use cp_rotate_method='ulysses' for packed sequences)."
            )
        _SEEN.update({(self.layer, "delta_rule"), self.layer})
        if cp.rotate_method == "ulysses":
            return cp.gated_delta_rule_ulysses(
                self.delta_rule, query, key, value, g, beta, cu_seqlens=cu_seqlens, **kwargs
            ), None
        return cp.gated_delta_rule(self.delta_rule, query, key, value, g, beta, **kwargs), None


def check_model_support(
    model: nn.Module,
    label: str = "the model",
    *,
    rotate_method: str = "allgather",
    cp_size: int | None = None,
) -> None:
    """Raise ConfigError if `model` has layers context parallelism cannot compute exactly."""
    from transformers import PretrainedConfig

    delta_nets = [n for n, m in model.named_modules() if is_gated_delta_net(m)]
    supported = SUPPORTED_LAYER_TYPES | ({"linear_attention"} if delta_nets else set())
    configs = [model.config] if isinstance(getattr(model, "config", None), PretrainedConfig) else []
    configs += [m.config for m in model.modules() if isinstance(getattr(m, "config", None), PretrainedConfig)]
    seen = set()
    for cfg in configs:
        if id(cfg) in seen:
            continue
        seen.add(id(cfg))
        text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        types = set(getattr(text, "layer_types", None) or [])
        other = sorted(types - supported)
        if other:
            raise ConfigError(
                f"parallel.context_parallel: {label} has {other} layers. Context parallelism splits each sequence "
                "over the ranks and computes softmax attention and transformers' Gated DeltaNet layers (Qwen3.5, "
                "Qwen3-Next) exactly across them; other recurrent or linear-attention layers (Mamba, short "
                "convolutions, linear attention of another structure) carry a state from one rank's chunk into the "
                "next in a way that is not implemented. Use memory.seco for long sequences on one GPU, or FSDP "
                "without context parallelism."
            )
        if getattr(text, "attention_chunk_size", None):
            raise ConfigError(f"parallel.context_parallel: {label} uses chunked attention, which is not supported.")
        if rotate_method != "ulysses" and getattr(text, "attn_logit_softcapping", None) is not None:
            raise ConfigError(
                f"parallel.context_parallel: {label} uses attention logit soft-capping "
                f"(attn_logit_softcapping={text.attn_logit_softcapping}), which {rotate_method!r} does not "
                "compute. Use parallel.cp_rotate_method: ulysses."
            )
        if rotate_method == "ulysses" and cp_size is not None and cp_size > 1:
            num_heads = getattr(text, "num_attention_heads", None)
            if num_heads and num_heads % cp_size:
                raise ConfigError(
                    f"parallel.cp_rotate_method=ulysses: {label}'s num_attention_heads ({num_heads}) must be "
                    f"divisible by cp_degree ({cp_size})."
                )
            num_lin_v = getattr(text, "linear_num_value_heads", None)
            if delta_nets and num_lin_v and num_lin_v % cp_size:
                raise ConfigError(
                    f"parallel.cp_rotate_method=ulysses: {label}'s linear_num_value_heads ({num_lin_v}) must be "
                    f"divisible by cp_degree ({cp_size})."
                )
    recurrent = sorted(
        n
        for n, _ in model.named_modules()
        if n.rsplit(".", 1)[-1].lower() in _RECURRENT_NAMES
        and not any(n == d or n.startswith(d + ".") for d in delta_nets)
    )
    if recurrent:
        raise ConfigError(
            f"parallel.context_parallel: {label} has recurrent / convolutional sequence mixers ({recurrent[0]}, ...) "
            "that are not transformers' Gated DeltaNet layers; their state would have to pass from one rank's chunk "
            "to the next. Not supported."
        )


def route_attention(model: nn.Module, layers: list[nn.Module]) -> int:
    """Send the sequence mixers of `model`'s decoder `layers` through context parallelism when it is
    active (their own kernels otherwise): softmax attention through transformers' attention interface,
    Gated DeltaNet layers through their kernel attributes. After every forward under context
    parallelism, check that each layer did. Returns the number of attention configs and
    linear-attention layers rerouted."""
    from transformers import PretrainedConfig

    from palingenesis.logits import backbone_of

    configs = {}
    routes: list[set] = []  # per layer: what its linear attention must record under context parallelism
    for layer in layers:
        keys = set()
        for m in layer.modules():
            cfg = getattr(m, "config", None)
            if isinstance(cfg, PretrainedConfig):
                configs[id(cfg)] = cfg
            if is_gated_delta_net(m):
                keys |= _LinearAttentionRoute.of(m).keys
        routes.append(keys)
    for cfg in configs.values():
        original = cfg._attn_implementation or "eager"
        if not original.startswith("palingenesis_context_parallel"):
            cfg._attn_implementation_internal = _registered_name(original)
    if not configs and not any(routes):
        raise ConfigError("parallel.context_parallel: cannot find the attention configuration of the decoder layers.")

    layer_modules = [{id(m) for m in layer.modules()} for layer in layers]
    backbone = backbone_of(model)

    def start(module, args, kwargs=None):
        _SEEN.clear()

    def check(module, args, output):
        if _ACTIVE is None:
            return
        missing = [i for i, (ids, keys) in enumerate(zip(layer_modules, routes)) if not (ids & _SEEN and keys <= _SEEN)]
        _SEEN.clear()
        if missing:
            raise ContextParallelError(
                f"context parallel: decoder layer(s) {missing} did not run their sequence mixer through context "
                "parallelism (a layer type that uses neither transformers' attention interface nor the Gated "
                "DeltaNet kernels). Their output would be computed on this rank's slice of the sequence only. Not "
                "supported."
            )

    backbone.register_forward_pre_hook(start)
    backbone.register_forward_hook(check)
    return len(configs) + sum(1 for keys in routes if keys)
