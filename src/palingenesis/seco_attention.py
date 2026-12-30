"""Attention of a SeCO chunk against a stored prefix, without copying the prefix.

A chunk's queries attend to (a) every token of the prefix and (b) the chunk's own
tokens causally. The two parts, and the prefix itself block by block, are computed
separately and merged through their log-sum-exp, the same exact combination that
flash attention and ring attention use internally:

    out = sum_b exp(lse_b - lse) * out_b,        lse = logsumexp_b(lse_b)

The backward runs block by block from the MERGED output and log-sum-exp (as the
flash backward kernel expects), so gradients are exact. Prefix-K/V gradients are
accumulated straight into the store's gradient buffer, which SeCO relays to the
chunk that produced them.

So the prefix is never concatenated with the chunk (the copy that
`DynamicLayer.update` makes), and it can live in pinned CPU memory, streamed to
the GPU one block at a time (`memory.seco_kv_offload`).

Kernels: flash (bf16/fp16 on CUDA; grouped K/V heads natively) or an exact math
path (any dtype/device) with the same interface, used for fp32/fp64 and on CPU.
"""

import contextlib
import logging
import math
import os
import threading

import torch

logger = logging.getLogger(__name__)


def _host_bytes(name: str) -> int | None:
    try:
        return os.sysconf(name) * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


_HOST_USED = 0  # bytes of host memory this call's offloaded stores hold


def reset_host_budget() -> None:
    global _HOST_USED
    _HOST_USED = 0


# Share of the machine's RAM the offloaded K/V may hold. Pinned pages cannot be
# swapped, and the host still needs page cache and the training process's own
# memory: measured on a 117 GiB host, 28 GiB of pinned K/V ran fine while 56 GiB
# (48%) left the machine unusable and the GPU waiting on page faults.
HOST_BUDGET_FRACTION = 0.4


def _available_host_bytes() -> int | None:
    """Available host RAM (reclaimable page cache included on Linux), falling back to SC_AVPHYS_PAGES."""
    from palingenesis.accelerator import host_available_bytes

    avail = host_available_bytes()
    return avail if avail is not None else _host_bytes("SC_AVPHYS_PAGES")


def check_host_budget(need: int) -> None:
    """Raise unless `need` bytes of K/V can live in host memory on this machine."""
    total, available = _host_bytes("SC_PHYS_PAGES"), _available_host_bytes()
    limit = min(HOST_BUDGET_FRACTION * total if total else float("inf"), available or float("inf"))
    if need > limit:
        raise RuntimeError(
            f"memory.seco_kv_offload would hold {need / 2**30:.1f} GiB of K/V in host memory, over the "
            f"{limit / 2**30:.1f} GiB this machine can safely use ({(total or 0) / 2**30:.0f} GiB RAM, "
            f"{(available or 0) / 2**30:.0f} GiB free). Use a shorter sequence, a smaller batch, or turn "
            "offloading off (the K/V then stay on the GPU)."
        )


def _host_tensor(shape, dtype: torch.dtype) -> torch.Tensor:
    """Host memory for an offloaded store: pinned when possible (async copies).

    Offloading holds the whole sequence's K/V for EVERY attention layer, so the
    total is checked against the machine's RAM; going past it makes the host swap
    and everything crawls (the GPU then waits on page faults)."""
    global _HOST_USED
    from palingenesis.accelerator import should_pin_memory

    need = math.prod(shape) * torch.finfo(dtype).bits // 8
    total, available = _host_bytes("SC_PHYS_PAGES"), _available_host_bytes()
    limit = min(HOST_BUDGET_FRACTION * total if total else float("inf"), (available or float("inf")) + _HOST_USED)
    if _HOST_USED + need > limit:
        raise RuntimeError(
            f"memory.seco_kv_offload would hold {(_HOST_USED + need) / 2**30:.1f} GiB of K/V in host memory, over "
            f"the {limit / 2**30:.1f} GiB it can safely use on this machine "
            f"({(total or 0) / 2**30:.0f} GiB RAM, {(available or 0) / 2**30:.0f} GiB free). Use a shorter "
            "sequence, a smaller batch, or turn offloading off."
        )
    _HOST_USED += need
    pin = should_pin_memory()
    try:
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=pin)
    except RuntimeError as exc:  # pinning can fail (locked-memory limits): plain host memory still works
        logger.warning("SeCO: could not pin host memory for the K/V store (%s); using pageable memory", exc)
        return torch.empty(shape, dtype=dtype, device="cpu")


_COPY_STREAMS: dict[int, torch.cuda.Stream] = {}
_COPY_STREAMS_LOCK = threading.Lock()


def _copy_stream(device: torch.device) -> torch.cuda.Stream:
    """Dedicated CUDA stream per device for overlapping offloaded KV H2D prefetches with attention compute."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _COPY_STREAMS.get(idx)
    if stream is None:
        with _COPY_STREAMS_LOCK:
            stream = _COPY_STREAMS.get(idx)
            if stream is None:
                stream = torch.cuda.Stream(device=device)
                _COPY_STREAMS[idx] = stream
    return stream


class KVStore:
    """One attention layer's K/V for the whole sequence, [B, Hkv, S, D].

    Stage 1 writes each chunk's K/V; stage 2 reads prefixes block by block.
    With `offload`, the store lives in pinned CPU memory in sequence-major
    layout [S, B, Hkv, D] so every chunk write and prefix block load is a single
    contiguous async DMA transfer instead of a strided bounce-buffer copy, and
    `prefetch`/`wait_prefetch` overlap loading block b+1 on a dedicated CUDA
    copy stream while computing block b. The gradient buffer (stage 2) always
    lives on the compute device in [B, Hkv, S, D] — either monolithic (for
    tree sweeps) or per-chunk so each chunk's gradient buffer is freed as soon
    as stage 2 relays it backwards."""

    def __init__(self, like: torch.Tensor, seq_len: int, offload: bool):
        shape = (like.shape[0], like.shape[1], seq_len, like.shape[3])
        self.device, self.dtype = like.device, like.dtype
        self.batch_size = like.shape[0]
        self.offload = offload
        self._grad_shape = shape
        if not offload:
            self.k = torch.empty(shape, dtype=like.dtype, device=like.device)
            self.v = torch.empty(shape, dtype=like.dtype, device=like.device)
        else:
            host_shape = (seq_len, like.shape[0], like.shape[1], like.shape[3])
            self.k, self.v = _host_tensor(host_shape, like.dtype), _host_tensor(host_shape, like.dtype)
        self.grad_k: torch.Tensor | list[torch.Tensor | None] | None = None
        self.grad_v: torch.Tensor | list[torch.Tensor | None] | None = None
        self._grad_bounds: list[tuple[int, int]] | None = None
        self._grad_index: dict[tuple[int, int], int] = {}
        self._write_event: torch.cuda.Event | None = None

    def write(self, lo: int, k: torch.Tensor, v: torch.Tensor) -> None:
        n = k.shape[-2]
        if self.offload:
            if self.device.type == "cuda":
                stream = _copy_stream(self.device)
                compute = torch.cuda.current_stream(self.device)
                stream.wait_stream(compute)
                with torch.cuda.stream(stream):
                    k_src = k.detach().permute(2, 0, 1, 3).contiguous()
                    v_src = v.detach().permute(2, 0, 1, 3).contiguous()
                    self.k[lo : lo + n].copy_(k_src, non_blocking=True)
                    self.v[lo : lo + n].copy_(v_src, non_blocking=True)
                k.record_stream(stream)
                v.record_stream(stream)
                event = torch.cuda.Event()
                event.record(stream)
                self._write_event = event
            else:
                self.k[lo : lo + n].copy_(k.detach().permute(2, 0, 1, 3).contiguous(), non_blocking=True)
                self.v[lo : lo + n].copy_(v.detach().permute(2, 0, 1, 3).contiguous(), non_blocking=True)
        else:
            self.k[..., lo : lo + n, :].copy_(k.detach(), non_blocking=True)
            self.v[..., lo : lo + n, :].copy_(v.detach(), non_blocking=True)

    def load(self, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.offload:
            if self._write_event is not None:
                torch.cuda.current_stream(self.device).wait_event(self._write_event)
                self._write_event = None
            return (
                self.k[start:end].to(self.device, non_blocking=True).permute(1, 2, 0, 3),
                self.v[start:end].to(self.device, non_blocking=True).permute(1, 2, 0, 3),
            )
        return (
            self.k[..., start:end, :].to(self.device, non_blocking=True),
            self.v[..., start:end, :].to(self.device, non_blocking=True),
        )

    def prefetch(self, start: int, end: int):
        """Kick off an async H2D transfer for [start, end) on the copy stream when offloaded on CUDA."""
        if not (self.offload and self.device.type == "cuda"):
            return None
        stream = _copy_stream(self.device)
        compute = torch.cuda.current_stream(self.device)
        stream.wait_stream(compute)
        with torch.cuda.stream(stream):
            kb = self.k[start:end].to(self.device, non_blocking=True).permute(1, 2, 0, 3)
            vb = self.v[start:end].to(self.device, non_blocking=True).permute(1, 2, 0, 3)
        event = torch.cuda.Event()
        event.record(stream)
        return kb, vb, event

    def wait_prefetch(self, handle) -> tuple[torch.Tensor, torch.Tensor]:
        """Synchronize the current compute stream with a pending `prefetch` handle and hand off ownership."""
        kb, vb, event = handle
        compute = torch.cuda.current_stream(self.device)
        compute.wait_event(event)
        kb.record_stream(compute)
        vb.record_stream(compute)
        return kb, vb

    def start_gradients(self, chunk_bounds: list[tuple[int, int]] | None = None) -> None:
        if chunk_bounds is None:
            self._grad_bounds = None
            self._grad_index = {}
            self.grad_k = torch.zeros(self._grad_shape, dtype=self.dtype, device=self.device)
            self.grad_v = torch.zeros(self._grad_shape, dtype=self.dtype, device=self.device)
            return
        b, h, _, d = self._grad_shape
        self._grad_bounds = list(chunk_bounds)
        self._grad_index = {bounds: idx for idx, bounds in enumerate(self._grad_bounds)}
        self.grad_k = [
            torch.zeros((b, h, hi - lo, d), dtype=self.dtype, device=self.device) for lo, hi in self._grad_bounds
        ]
        self.grad_v = [
            torch.zeros((b, h, hi - lo, d), dtype=self.dtype, device=self.device) for lo, hi in self._grad_bounds
        ]

    def has_gradients(self) -> bool:
        if self.grad_k is None:
            return False
        return not isinstance(self.grad_k, list) or len(self.grad_k) > 0

    def _add_to(
        self,
        buf: torch.Tensor | list[torch.Tensor | None] | None,
        start: int,
        end: int,
        grad: torch.Tensor,
        row: slice | None = None,
    ) -> None:
        if buf is None:
            return
        if not isinstance(buf, list):
            dst = buf[row] if row is not None else buf
            dst[..., start:end, :].add_(grad)
            return
        for (c_lo, c_hi), chunk in zip(self._grad_bounds, buf):
            if c_hi <= start:
                continue
            if c_lo >= end:
                break
            if chunk is None:
                continue
            ov_lo = max(start, c_lo)
            ov_hi = min(end, c_hi)
            if ov_lo < ov_hi:
                dst = chunk[row] if row is not None else chunk
                dst[..., ov_lo - c_lo : ov_hi - c_lo, :].add_(grad[..., ov_lo - start : ov_hi - start, :])

    def add_grad_k(self, start: int, end: int, dk: torch.Tensor, row: slice | None = None) -> None:
        self._add_to(self.grad_k, start, end, dk, row=row)

    def add_grad_v(self, start: int, end: int, dv: torch.Tensor, row: slice | None = None) -> None:
        self._add_to(self.grad_v, start, end, dv, row=row)

    def add_grad(
        self, start: int, end: int, dk: torch.Tensor, dv: torch.Tensor, row: slice | None = None
    ) -> None:
        self._add_to(self.grad_k, start, end, dk, row=row)
        self._add_to(self.grad_v, start, end, dv, row=row)

    def pop_grad(self, lo: int, hi: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return (grad_k, grad_v) for chunk [lo, hi) and release the store's reference when chunked."""
        if self.grad_k is None:
            return None, None
        if not isinstance(self.grad_k, list):
            return self.grad_k[..., lo:hi, :], self.grad_v[..., lo:hi, :]
        idx = self._grad_index.get((lo, hi))
        if idx is None:
            return None, None
        gk, gv = self.grad_k[idx], self.grad_v[idx]
        self.grad_k[idx] = None
        self.grad_v[idx] = None
        return gk, gv

    def nbytes_on_device(self) -> int:
        if self.grad_k is None:
            grads = 0
        elif isinstance(self.grad_k, list):
            grads = sum(t.numel() * t.element_size() for t in self.grad_k if t is not None) + sum(
                t.numel() * t.element_size() for t in self.grad_v if t is not None
            )
        else:
            grads = 2 * self.grad_k.numel() * self.grad_k.element_size()
        store = 0 if self.k.device.type == "cpu" else 2 * self.k.numel() * self.k.element_size()
        return grads + store


# ── block kernels: (out, lse, aux) forward and (dq, dk, dv) backward ────────────


def _flash_ok(q: torch.Tensor, k: torch.Tensor) -> bool:
    return (
        q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[-1] % 8 == 0
        and q.shape[-1] <= 256
        and k.shape[-1] == q.shape[-1]
    )


def _block_forward(q, k, v, causal: bool, scale: float):
    if _flash_ok(q, k):
        out, lse, cq, ck, mq, mk, seed, offset, _ = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k, v, 0.0, causal, False, scale=scale
        )
        return out, lse, ("flash", cq, ck, mq, mk, seed, offset)
    groups = q.shape[1] // k.shape[1]
    kr, vr = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
    dtype = torch.promote_types(q.dtype, torch.float32)
    s = (q.to(dtype) @ kr.to(dtype).transpose(-1, -2)) * scale
    if causal:
        s = s.masked_fill(torch.ones_like(s, dtype=torch.bool).triu(1), float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    out = (torch.exp(s - lse.unsqueeze(-1)) @ vr.to(dtype)).to(q.dtype)
    if out.stride() != q.stride() and q.transpose(1, 2).is_contiguous():
        out = out.transpose(1, 2).contiguous().transpose(1, 2)
    return out, lse, ("math",)


def _block_backward(dout, q, k, v, out, lse, causal: bool, scale: float, aux):
    if aux[0] == "flash":
        _, cq, ck, mq, mk, seed, offset = aux
        return torch.ops.aten._scaled_dot_product_flash_attention_backward(
            dout, q, k, v, out, lse, cq, ck, mq, mk, 0.0, causal, seed, offset, scale=scale
        )
    groups = q.shape[1] // k.shape[1]
    dtype = torch.promote_types(q.dtype, torch.float32)
    qf, dof, of = q.to(dtype), dout.to(dtype), out.to(dtype)
    kr, vr = k.repeat_interleave(groups, 1).to(dtype), v.repeat_interleave(groups, 1).to(dtype)
    s = (qf @ kr.transpose(-1, -2)) * scale
    if causal:
        s = s.masked_fill(torch.ones_like(s, dtype=torch.bool).triu(1), float("-inf"))
    p = torch.exp(s - lse.to(dtype).unsqueeze(-1))  # probabilities under the MERGED normaliser
    dv = p.transpose(-1, -2) @ dof
    dp = dof @ vr.transpose(-1, -2)
    ds = p * (dp - (dof * of).sum(-1, keepdim=True))
    dq = (ds @ kr) * scale
    dk = (ds.transpose(-1, -2) @ qf) * scale
    if groups > 1:
        dk = dk.view(k.shape[0], k.shape[1], groups, *dk.shape[2:]).sum(2)
        dv = dv.view(v.shape[0], v.shape[1], groups, *dv.shape[2:]).sum(2)
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


def _merge_pair(out_acc: torch.Tensor, lse_acc: torch.Tensor, out: torch.Tensor, lse: torch.Tensor):
    out_f = out.to(out_acc.dtype)
    new = torch.logaddexp(lse_acc, lse)
    w_acc = torch.exp(lse_acc - new).unsqueeze(-1).to(out_acc.dtype)
    w_new = torch.exp(lse - new).unsqueeze(-1).to(out_acc.dtype)
    return out_acc * w_acc + out_f * w_new, new


_compiled_merge_pair = None
_merge_compile_failed = False


def _merge(out_acc, lse_acc, out, lse):
    """Online log-sum-exp combination of partial attention outputs (at least fp32)."""
    global _compiled_merge_pair, _merge_compile_failed
    if out_acc is None:
        return out.to(torch.promote_types(out.dtype, torch.float32)), lse
    if out.is_cuda and not _merge_compile_failed:
        try:
            if _compiled_merge_pair is None:
                _compiled_merge_pair = torch.compile(_merge_pair, dynamic=True)
            return _compiled_merge_pair(out_acc, lse_acc, out, lse)
        except Exception:  # noqa: BLE001 — eager math is identical
            _merge_compile_failed = True
    return _merge_pair(out_acc, lse_acc, out, lse)


class ChunkAttention(torch.autograd.Function):
    """softmax attention of chunk queries over [stored prefix; chunk] with causal
    masking inside the chunk. q: [B, H, L, D]; k/v: the chunk's own [B, Hkv, L, D].

    `prefix` is the stored prefix length, the same for every row, or one per row
    (branches of a tree continuing the stored trunk from different positions; the
    store then holds the trunk once, batch 1, and serves every row). Prefix blocks
    that every row covers are one call; a block that only some rows reach is
    computed row by row over each row's own keys."""

    @staticmethod
    def forward(ctx, q, k, v, store: KVStore, prefix, scale: float, block: int):
        rows = q.shape[0]
        prefixes = [prefix] * rows if isinstance(prefix, int) else list(prefix)
        max_p = max(prefixes, default=0)
        shared = store is not None and store.batch_size != rows  # one stored row serving every query row
        # Fast path: no stored prefix (first chunk) — skip fp32 promotion and _merge completely.
        if max_p == 0:
            out, lse, aux_local = _block_forward(q, k, v, True, scale)
            ctx.save_for_backward(q, k, v, out, lse)
            ctx.store, ctx.scale, ctx.parts, ctx.aux_local, ctx.shared = store, scale, [], aux_local, shared
            return out
        # When the store already lives on the compute device (no CPU offload) and every row shares
        # the full prefix, run the prefix in a single block instead of splitting by KV_BLOCK.
        eff_block = (
            max_p
            if (store is not None and store.k.device == q.device and not shared and all(p == max_p for p in prefixes))
            else block
        )
        out_acc = lse_acc = None
        parts = []
        blocks = [(start, min(start + eff_block, max_p)) for start in range(0, max_p, eff_block)]
        prefetched = store.prefetch(*blocks[0]) if blocks else None
        for bi, (start, end) in enumerate(blocks):
            kb, vb = store.wait_prefetch(prefetched) if prefetched is not None else store.load(start, end)
            prefetched = store.prefetch(*blocks[bi + 1]) if bi + 1 < len(blocks) else None
            valid = [min(max(p - start, 0), end - start) for p in prefixes]
            if all(n == end - start for n in valid):
                kx, vx = (_broadcast(kb, rows), _broadcast(vb, rows)) if shared else (kb, vb)
                out, lse, aux = _block_forward(q, kx, vx, False, scale)
                parts.append((start, end, None, aux))
            else:
                out = torch.zeros_like(q, dtype=torch.promote_types(q.dtype, torch.float32))
                lse = torch.full(
                    q.shape[:3], float("-inf"), dtype=torch.promote_types(q.dtype, torch.float32), device=q.device
                )
                per_row = []
                for b, n in enumerate(valid):
                    if n == 0:
                        continue
                    src = slice(0, 1) if shared else slice(b, b + 1)
                    o, l_, a = _block_forward(q[b : b + 1], kb[src][..., :n, :], vb[src][..., :n, :], False, scale)
                    out[b : b + 1], lse[b : b + 1] = o.to(out.dtype), l_.to(lse.dtype)
                    per_row.append((b, n, a))
                parts.append((start, end, per_row, None))
            del kb, vb
            out_acc, lse_acc = _merge(out_acc, lse_acc, out, lse)
        out, lse, aux_local = _block_forward(q, k, v, True, scale)
        out_acc, lse_acc = _merge(out_acc, lse_acc, out, lse)
        out = out_acc.to(q.dtype)
        ctx.save_for_backward(q, k, v, out, lse_acc)
        ctx.store, ctx.scale, ctx.parts, ctx.aux_local, ctx.shared = store, scale, parts, aux_local, shared
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse = ctx.saved_tensors
        dout = dout.to(q.dtype)
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        if not ctx.parts:
            dql, dkl, dvl = _block_backward(dout, q, k, v, out, lse, True, ctx.scale, ctx.aux_local)
            return dql, dkl, dvl, None, None, None, None
        store, rows = ctx.store, q.shape[0]
        has_grads = store.has_gradients()
        if len(ctx.parts) == 1:
            # Common non-offload (single prefix block) path: avoid allocating a separate fp32 `dq`
            # accumulator by accumulating the single prefix block straight into `dql`, while
            # overlapping any offloaded prefix prefetch with the local causal backward.
            start, end, per_row, aux = ctx.parts[0]
            prefetched = store.prefetch(start, end)
            dql, dkl, dvl = _block_backward(dout, q, k, v, out, lse, True, ctx.scale, ctx.aux_local)
            kb, vb = store.wait_prefetch(prefetched) if prefetched is not None else store.load(start, end)
            if per_row is None:
                kx, vx = (_broadcast(kb, rows), _broadcast(vb, rows)) if ctx.shared else (kb, vb)
                dqb, dkb, dvb = _block_backward(dout, q, kx, vx, out, lse, False, ctx.scale, aux)
                dql.add_(dqb)
                if has_grads:
                    if ctx.shared:
                        dkb, dvb = dkb.sum(0, keepdim=True), dvb.sum(0, keepdim=True)
                    store.add_grad(start, end, dkb, dvb)
            else:
                for b, n, a in per_row:
                    src = slice(0, 1) if ctx.shared else slice(b, b + 1)
                    r = slice(b, b + 1)
                    dqb, dkb, dvb = _block_backward(
                        dout[r], q[r], kb[src][..., :n, :], vb[src][..., :n, :], out[r], lse[r], False, ctx.scale, a
                    )
                    dql[r].add_(dqb)
                    if has_grads:
                        store.add_grad(start, start + n, dkb, dvb, row=src)
            del kb, vb
            return dql, dkl, dvl, None, None, None, None
        dq = torch.zeros(q.shape, dtype=torch.promote_types(q.dtype, torch.float32), device=q.device)
        prefetched = store.prefetch(ctx.parts[0][0], ctx.parts[0][1])
        for bi, (start, end, per_row, aux) in enumerate(ctx.parts):
            kb, vb = store.wait_prefetch(prefetched) if prefetched is not None else store.load(start, end)
            if bi + 1 < len(ctx.parts):
                prefetched = store.prefetch(ctx.parts[bi + 1][0], ctx.parts[bi + 1][1])
            else:
                prefetched = None
            if per_row is None:
                kx, vx = (_broadcast(kb, rows), _broadcast(vb, rows)) if ctx.shared else (kb, vb)
                dqb, dkb, dvb = _block_backward(dout, q, kx, vx, out, lse, False, ctx.scale, aux)
                dq += dqb
                if has_grads:
                    if ctx.shared:
                        dkb, dvb = dkb.sum(0, keepdim=True), dvb.sum(0, keepdim=True)
                    store.add_grad(start, end, dkb, dvb)
                del kb, vb
                continue
            for b, n, a in per_row:
                src = slice(0, 1) if ctx.shared else slice(b, b + 1)
                r = slice(b, b + 1)
                dqb, dkb, dvb = _block_backward(
                    dout[r], q[r], kb[src][..., :n, :], vb[src][..., :n, :], out[r], lse[r], False, ctx.scale, a
                )
                dq[r] += dqb
                if has_grads:
                    store.add_grad(start, start + n, dkb, dvb, row=src)
            del kb, vb
        dql, dkl, dvl = _block_backward(dout, q, k, v, out, lse, True, ctx.scale, ctx.aux_local)
        dq += dql
        return dq.to(q.dtype), dkl, dvl, None, None, None, None


def _broadcast(t: torch.Tensor, rows: int) -> torch.Tensor:
    """A stored [1, ...] block for `rows` query rows (the kernels need matching batch sizes)."""
    return t.expand(rows, *t.shape[1:]).contiguous()


def chunk_attention(q, k, v, store: KVStore, prefix: int, scale: float | None, block: int) -> torch.Tensor:
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    return ChunkAttention.apply(q, k, v, store, prefix, scale, block)


# ── cached attention outputs across full activation checkpointing ──────────────
# Under full activation checkpointing, the no-grad forward already computes the
# attention output `out` and log-sum-exp `lse` that FlashAttention's backward
# requires. Caching (out, lse, rng_state, unused) — on the GPU or streamed
# through HostArena — lets the recompute pass skip the O(L^2) attention forward
# completely while invoking the exact same backward kernel (bit-identical
# forward, exact grads). Exposed as `torch.library.custom_op` pairs so
# `torch.compile` traces straight through with zero graph breaks.


def _ensure_last_contig(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _dummy_flash_rng(device: torch.device, *, empty: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    fn = torch.empty if empty else torch.zeros
    if getattr(torch.version, "hip", None):
        return fn((), dtype=torch.int64, device=device), fn((), dtype=torch.int64, device=device)
    return fn((2,), dtype=torch.uint64, device=device), fn((), dtype=torch.uint64, device=device)


def _normalize_flash_rng(
    rng_state: torch.Tensor, unused: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    exp_dtype = torch.int64 if getattr(torch.version, "hip", None) else torch.uint64
    exp_rng_shape = () if getattr(torch.version, "hip", None) else (2,)
    if (
        rng_state.device == device
        and rng_state.dtype == exp_dtype
        and tuple(rng_state.shape) == exp_rng_shape
        and unused.device == device
        and unused.dtype == exp_dtype
        and tuple(unused.shape) == ()
    ):
        return rng_state, unused
    return _dummy_flash_rng(device)


def _varlen_flash_ok(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    return (
        q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[-1] % 8 == 0
        and q.shape[-1] <= 256
        and k.shape[-1] == q.shape[-1]
        and v.shape[-1] == q.shape[-1]
        and hasattr(torch.ops.aten, "_flash_attention_forward")
        and hasattr(torch.ops.aten, "_flash_attention_backward")
    )


def _match_layout(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if t.stride() != ref.stride() and t.ndim == 4 and ref.transpose(1, 2).is_contiguous():
        return t.transpose(1, 2).contiguous().transpose(1, 2)
    return t


def _math_causal_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float):
    groups = q.shape[1] // k.shape[1]
    kr = k.repeat_interleave(groups, 1) if groups > 1 else k
    vr = v.repeat_interleave(groups, 1) if groups > 1 else v
    dtype = torch.promote_types(q.dtype, torch.float32)
    s = (q.to(dtype) @ kr.to(dtype).transpose(-1, -2)) * scale
    s = s.masked_fill(torch.ones_like(s, dtype=torch.bool).triu(1), float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    out = _match_layout((torch.exp(s - lse.unsqueeze(-1)) @ vr.to(dtype)).to(q.dtype), q)
    return out, lse


def _math_causal_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
):
    groups = q.shape[1] // k.shape[1]
    dtype = torch.promote_types(q.dtype, torch.float32)
    qf, dof, of = q.to(dtype), dout.to(dtype), out.to(dtype)
    kr = k.repeat_interleave(groups, 1).to(dtype) if groups > 1 else k.to(dtype)
    vr = v.repeat_interleave(groups, 1).to(dtype) if groups > 1 else v.to(dtype)
    s = (qf @ kr.transpose(-1, -2)) * scale
    s = s.masked_fill(torch.ones_like(s, dtype=torch.bool).triu(1), float("-inf"))
    p = torch.exp(s - lse.to(dtype).unsqueeze(-1))
    dv = p.transpose(-1, -2) @ dof
    dp = dof @ vr.transpose(-1, -2)
    ds = p * (dp - (dof * of).sum(-1, keepdim=True))
    dq = (ds @ kr) * scale
    dk = (ds.transpose(-1, -2) @ qf) * scale
    if groups > 1:
        dk = dk.view(k.shape[0], k.shape[1], groups, *dk.shape[2:]).sum(2)
        dv = dv.view(v.shape[0], v.shape[1], groups, *dv.shape[2:]).sum(2)
    return (
        _match_layout(dq.to(q.dtype), q),
        _match_layout(dk.to(k.dtype), k),
        _match_layout(dv.to(v.dtype), v),
    )


def _dense_causal_forward_raw(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = _ensure_last_contig(q), _ensure_last_contig(k), _ensure_last_contig(v)
    if _flash_ok(q, k):
        out, lse, _, _, _, _, rng_state, unused, _ = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k, v, 0.0, True, False, scale=scale
        )
        rng_state, unused = _normalize_flash_rng(rng_state, unused, q.device)
        return out, lse, rng_state, unused
    out, lse = _math_causal_forward(q, k, v, scale)
    rng_state, unused = _dummy_flash_rng(q.device)
    return out, lse, rng_state, unused


def _dense_causal_backward_raw(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    rng_state: torch.Tensor,
    unused: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dout = _ensure_last_contig(dout.to(q.dtype))
    q, k, v, out = (
        _ensure_last_contig(q),
        _ensure_last_contig(k),
        _ensure_last_contig(v),
        _ensure_last_contig(out),
    )
    if _flash_ok(q, k):
        return torch.ops.aten._scaled_dot_product_flash_attention_backward(
            dout, q, k, v, out, lse, None, None, q.shape[2], k.shape[2], 0.0, True, rng_state, unused, scale=scale
        )
    return _math_causal_backward(dout, q, k, v, out, lse, scale)


def _varlen_causal_forward_raw(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_len: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = _ensure_last_contig(q), _ensure_last_contig(k), _ensure_last_contig(v)
    if _varlen_flash_ok(q, k, v):
        cu = (
            cu_seqlens
            if (cu_seqlens.device == q.device and cu_seqlens.dtype == torch.int32)
            else cu_seqlens.to(device=q.device, dtype=torch.int32)
        )
        out, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu, cu, max_len, max_len, 0.0, True, False, scale=scale
        )
        rng_state, unused = _normalize_flash_rng(rng_state, unused, q.device)
        return out, lse, rng_state, unused
    out = torch.zeros_like(q)
    lse_dtype = torch.promote_types(q.dtype, torch.float32)
    lse = torch.zeros((q.shape[1], q.shape[0]), dtype=lse_dtype, device=q.device)
    cu_list = cu_seqlens.tolist()
    for s, e in zip(cu_list[:-1], cu_list[1:]):
        if e <= s:
            continue
        qi = q[s:e].transpose(0, 1).unsqueeze(0)
        ki = k[s:e].transpose(0, 1).unsqueeze(0)
        vi = v[s:e].transpose(0, 1).unsqueeze(0)
        oi, lsei = _math_causal_forward(qi, ki, vi, scale)
        out[s:e] = oi[0].transpose(0, 1)
        lse[:, s:e] = lsei[0]
    rng_state, unused = _dummy_flash_rng(q.device)
    return out, lse, rng_state, unused


def _varlen_causal_backward_raw(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_len: int,
    rng_state: torch.Tensor,
    unused: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dout = _ensure_last_contig(dout.to(q.dtype))
    q, k, v, out = (
        _ensure_last_contig(q),
        _ensure_last_contig(k),
        _ensure_last_contig(v),
        _ensure_last_contig(out),
    )
    if _varlen_flash_ok(q, k, v):
        cu = (
            cu_seqlens
            if (cu_seqlens.device == q.device and cu_seqlens.dtype == torch.int32)
            else cu_seqlens.to(device=q.device, dtype=torch.int32)
        )
        return torch.ops.aten._flash_attention_backward(
            dout, q, k, v, out, lse, cu, cu, max_len, max_len, 0.0, True, rng_state, unused, scale=scale
        )
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    cu_list = cu_seqlens.tolist()
    for s, e in zip(cu_list[:-1], cu_list[1:]):
        if e <= s:
            continue
        douti = dout[s:e].transpose(0, 1).unsqueeze(0)
        qi = q[s:e].transpose(0, 1).unsqueeze(0)
        ki = k[s:e].transpose(0, 1).unsqueeze(0)
        vi = v[s:e].transpose(0, 1).unsqueeze(0)
        outi = out[s:e].transpose(0, 1).unsqueeze(0)
        lsei = lse[:, s:e].unsqueeze(0)
        dqi, dki, dvi = _math_causal_backward(douti, qi, ki, vi, outi, lsei, scale)
        dq[s:e] = dqi[0].transpose(0, 1)
        dk[s:e] = dki[0].transpose(0, 1)
        dv[s:e] = dvi[0].transpose(0, 1)
    return dq, dk, dv


class _CachedFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, out, lse, scale: float, aux):
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.scale = scale
        ctx.aux = aux
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse = ctx.saved_tensors
        dout = _ensure_last_contig(dout.to(q.dtype))
        dq, dk, dv = _block_backward(dout, q, k, v, out, lse, True, ctx.scale, ctx.aux)
        return dq, dk, dv, None, None, None, None


class _CachedVarlenFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, out, lse, rng_state, unused, max_len: int, scale: float):
        ctx.save_for_backward(q, k, v, cu_seqlens, out, lse, rng_state, unused)
        ctx.max_len = max_len
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, cu_seqlens, out, lse, rng_state, unused = ctx.saved_tensors
        dq, dk, dv = _varlen_causal_backward_raw(
            dout, q, k, v, out, lse, cu_seqlens, ctx.max_len, rng_state, unused, ctx.scale
        )
        return dq, dk, dv, None, None, None, None, None, None, None


_ATTN_CACHE = threading.local()


def attention_cache_active() -> bool:
    """True while running inside an `attention_output_cache` save/replay block on this thread."""
    return getattr(_ATTN_CACHE, "mode", None) is not None


@contextlib.contextmanager
def attention_output_cache(mode: str, store: list, *, offload_fn=None, fetch_fn=None):
    """Enable attention output caching (`mode='save'` or `'replay'`) for the current thread."""
    prev = (
        getattr(_ATTN_CACHE, "mode", None),
        getattr(_ATTN_CACHE, "store", None),
        getattr(_ATTN_CACHE, "offload_fn", None),
        getattr(_ATTN_CACHE, "fetch_fn", None),
    )
    _ATTN_CACHE.mode = mode
    _ATTN_CACHE.store = store
    _ATTN_CACHE.offload_fn = offload_fn
    _ATTN_CACHE.fetch_fn = fetch_fn
    try:
        yield
    finally:
        _ATTN_CACHE.mode, _ATTN_CACHE.store, _ATTN_CACHE.offload_fn, _ATTN_CACHE.fetch_fn = prev


def _save_or_replay(compute_fn):
    """Execute `compute_fn()` under `save` / `replay` cache semantics, inspecting `_ATTN_CACHE` eagerly."""
    mode = getattr(_ATTN_CACHE, "mode", None)
    store = getattr(_ATTN_CACHE, "store", None)
    if mode == "save" and store is not None:
        out, lse, rng_state, unused = compute_fn()
        offload_fn = getattr(_ATTN_CACHE, "offload_fn", None)
        if offload_fn is not None:
            saved_out = offload_fn(out)
            store.append(None if saved_out is None else (saved_out, lse, rng_state, unused))
        else:
            store.append((out, lse, rng_state, unused))
        return out, lse, rng_state, unused
    if mode == "replay" and store:
        entry = store.pop(0)
        if entry is None:
            return compute_fn()
        saved_out, lse, rng_state, unused = entry
        fetch_fn = getattr(_ATTN_CACHE, "fetch_fn", None)
        out = fetch_fn(saved_out) if (fetch_fn is not None and not isinstance(saved_out, torch.Tensor)) else saved_out
        return out, lse, rng_state, unused
    return compute_fn()


_HAS_CUSTOM_OP = hasattr(torch, "library") and hasattr(torch.library, "custom_op")

if _HAS_CUSTOM_OP:

    @torch.library.custom_op("palingenesis::cached_flash_fwd", mutates_args=())
    def _cached_flash_fwd_op(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _save_or_replay(lambda: _dense_causal_forward_raw(q, k, v, scale))

    @_cached_flash_fwd_op.register_fake
    def _cached_flash_fwd_fake(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = torch.empty_like(_ensure_last_contig(q))
        lse = torch.empty(
            (q.size(0), q.size(1), q.size(2)),
            dtype=torch.promote_types(q.dtype, torch.float32),
            device=q.device,
        )
        rng_state, unused = _dummy_flash_rng(q.device, empty=True)
        return out, lse, rng_state, unused

    @torch.library.custom_op("palingenesis::cached_flash_bwd", mutates_args=())
    def _cached_flash_bwd_op(
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        rng_state: torch.Tensor,
        unused: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _dense_causal_backward_raw(dout, q, k, v, out, lse, rng_state, unused, scale)

    @_cached_flash_bwd_op.register_fake
    def _cached_flash_bwd_fake(
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        rng_state: torch.Tensor,
        unused: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(_ensure_last_contig(q)),
            torch.empty_like(_ensure_last_contig(k)),
            torch.empty_like(_ensure_last_contig(v)),
        )

    def _cached_flash_setup_context(ctx, inputs, output):
        q, k, v, scale = inputs
        out, lse, rng_state, unused = output
        ctx.save_for_backward(q, k, v, out, lse, rng_state, unused)
        ctx.scale = scale

    def _cached_flash_autograd_bwd(ctx, grad_out, grad_lse, grad_rng, grad_unused):
        if grad_out is None:
            return None, None, None, None
        q, k, v, out, lse, rng_state, unused = ctx.saved_tensors
        dq, dk, dv = torch.ops.palingenesis.cached_flash_bwd(
            grad_out, q, k, v, out, lse, rng_state, unused, ctx.scale
        )
        return dq, dk, dv, None

    _cached_flash_fwd_op.register_autograd(_cached_flash_autograd_bwd, setup_context=_cached_flash_setup_context)

    @torch.library.custom_op("palingenesis::cached_varlen_flash_fwd", mutates_args=())
    def _cached_varlen_flash_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_len: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _save_or_replay(lambda: _varlen_causal_forward_raw(q, k, v, cu_seqlens, max_len, scale))

    @_cached_varlen_flash_fwd_op.register_fake
    def _cached_varlen_flash_fwd_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_len: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = torch.empty_like(q)
        lse_dtype = torch.promote_types(q.dtype, torch.float32)
        if getattr(torch.version, "hip", None):
            lse = torch.empty((cu_seqlens.size(0) - 1, q.size(1), max_len), dtype=lse_dtype, device=q.device)
        else:
            lse = torch.empty((q.size(1), q.size(0)), dtype=lse_dtype, device=q.device)
        rng_state, unused = _dummy_flash_rng(q.device, empty=True)
        return out, lse, rng_state, unused

    @torch.library.custom_op("palingenesis::cached_varlen_flash_bwd", mutates_args=())
    def _cached_varlen_flash_bwd_op(
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_len: int,
        rng_state: torch.Tensor,
        unused: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _varlen_causal_backward_raw(dout, q, k, v, out, lse, cu_seqlens, max_len, rng_state, unused, scale)

    @_cached_varlen_flash_bwd_op.register_fake
    def _cached_varlen_flash_bwd_fake(
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_len: int,
        rng_state: torch.Tensor,
        unused: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def _cached_varlen_flash_setup_context(ctx, inputs, output):
        q, k, v, cu_seqlens, max_len, scale = inputs
        out, lse, rng_state, unused = output
        ctx.save_for_backward(q, k, v, cu_seqlens, out, lse, rng_state, unused)
        ctx.max_len = max_len
        ctx.scale = scale

    def _cached_varlen_flash_autograd_bwd(ctx, grad_out, grad_lse, grad_rng, grad_unused):
        if grad_out is None:
            return None, None, None, None, None, None
        q, k, v, cu_seqlens, out, lse, rng_state, unused = ctx.saved_tensors
        dq, dk, dv = torch.ops.palingenesis.cached_varlen_flash_bwd(
            grad_out, q, k, v, out, lse, cu_seqlens, ctx.max_len, rng_state, unused, ctx.scale
        )
        return dq, dk, dv, None, None, None

    _cached_varlen_flash_fwd_op.register_autograd(
        _cached_varlen_flash_autograd_bwd, setup_context=_cached_varlen_flash_setup_context
    )


def cached_causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """Causal self-attention that caches (out, lse, rng_state, unused) during no-grad forward and replays
    it during checkpoint recompute. Graph-break-free under `torch.compile` via `torch.library.custom_op`."""
    if _HAS_CUSTOM_OP:
        return torch.ops.palingenesis.cached_flash_fwd(q, k, v, float(scale))[0]
    q, k, v = _ensure_last_contig(q), _ensure_last_contig(k), _ensure_last_contig(v)
    mode = getattr(_ATTN_CACHE, "mode", None)
    store = getattr(_ATTN_CACHE, "store", None)
    if mode == "save" and store is not None:
        out, lse, aux = _block_forward(q, k, v, True, scale)
        offload_fn = getattr(_ATTN_CACHE, "offload_fn", None)
        if offload_fn is not None:
            saved_out = offload_fn(out)
            store.append(None if saved_out is None else (saved_out, lse, aux))
        else:
            store.append((out, lse, aux))
        return out
    if mode == "replay" and store:
        entry = store.pop(0)
        if entry is None:
            return ChunkAttention.apply(q, k, v, None, 0, scale, 8192)
        saved_out, lse, aux = entry
        fetch_fn = getattr(_ATTN_CACHE, "fetch_fn", None)
        out = fetch_fn(saved_out) if (fetch_fn is not None and not isinstance(saved_out, torch.Tensor)) else saved_out
        return _CachedFlashAttention.apply(q, k, v, out, lse, scale, aux)
    return ChunkAttention.apply(q, k, v, None, 0, scale, 8192)


def cached_varlen_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_len: int,
    scale: float,
) -> torch.Tensor:
    """Variable-length packed causal self-attention (`[L, H, D]`) with save/replay caching across full GC.
    Graph-break-free under `torch.compile` via `torch.library.custom_op`."""
    if _HAS_CUSTOM_OP:
        return torch.ops.palingenesis.cached_varlen_flash_fwd(q, k, v, cu_seqlens, int(max_len), float(scale))[0]
    out, lse, rng_state, unused = _save_or_replay(
        lambda: _varlen_causal_forward_raw(q, k, v, cu_seqlens, int(max_len), float(scale))
    )
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return _CachedVarlenFlashAttention.apply(
            q, k, v, cu_seqlens, out, lse, rng_state, unused, int(max_len), float(scale)
        )
    return out
