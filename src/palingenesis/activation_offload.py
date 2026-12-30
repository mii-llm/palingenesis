"""Activation offload: the activations autograd saves for the backward wait in pinned host memory instead of GPU
memory. They are copied out during the forward and back during the backward on a side CUDA stream, overlapped with
the compute of other layers.

Design (after torchtune's OffloadActivations, BSD-3, and the layer-wise CPU offload of Megatron-LM / Transformer
Engine, Apache-2.0; re-implemented, no code copied):

- torch.autograd.graph.saved_tensors_hooks: every tensor autograd saves in the forward goes through `pack`, which
  starts a device-to-host copy of a large activation on the side stream and returns a handle; `unpack` returns the
  tensor on the GPU in the backward.
- The transformer layer is the unit of scheduling, as in Megatron: forward pre-hooks tag each saved tensor with its
  layer. In the forward, a layer's copies may stay in flight while the next `in_flight` layers compute; then the
  compute stream waits for them and their GPU memory is released. In the backward, reaching layer i fetches the
  saved tensors of layers i-1 ... i-`prefetch` on the side stream while layer i's backward runs.
- Not offloaded: the last `keep_last` layers (their backward comes first: a copy would only add a stall), tensors
  saved outside the layers (embeddings, final norm, loss), parameters and their casts, expanded (stride-0) views,
  tensor subclasses, and tensors smaller than `min_bytes`.
- With activation checkpointing autograd saves only each layer's inputs (full), or its inputs plus the outputs that
  selective checkpointing keeps (selective, on torch versions whose checkpoint routes them through saved-tensor
  hooks: `respect_saved_tensors_hooks`): those are what moves. `boundaries_only` moves the layer inputs alone.
- Host memory comes from a pinned arena of 256 MiB chunks that every step reuses (torch's caching host allocator
  rounds each request up to a power of two, up to twice the memory), bounded by a share of the machine's RAM and
  by what the machine has available when a chunk is added (a tenth of its RAM stays free): past either, an error.
- A tensor saved by several ops (a layer input read by a norm and by the residual) is copied once.

The values come back bit-identical, so the gradients are those of a run without offload.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import weakref
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

MiB = 1 << 20
ARENA_CHUNK = 256 * MiB
_ARENA_ALIGN = 512  # bytes: each offloaded tensor starts at an address that is a multiple of 512


@dataclass(frozen=True)
class OffloadOptions:
    """min_bytes: smallest tensor moved (smaller ones stay on the GPU: the copy costs more than it frees).
    in_flight: layers whose device-to-host copies may still run while a later layer computes (>= 1); each one keeps
               its activations on the GPU until its copies finish.
    prefetch: layers fetched ahead of the backward (0: a layer's tensors are fetched when its backward needs them).
    boundaries_only: offload only the tensors a checkpointed layer saves at its boundary (its inputs); what
               selective checkpointing keeps stays on the GPU.
    keep_last: final layers never offloaded."""

    min_bytes: int = MiB
    in_flight: int = 1
    prefetch: int = 1
    boundaries_only: bool = False
    keep_last: int = 1

    def __post_init__(self):
        if self.min_bytes < 0:
            raise ValueError(f"min_bytes must be >= 0, got {self.min_bytes}")
        if self.in_flight < 1:
            raise ValueError(f"in_flight must be >= 1, got {self.in_flight}")
        if self.prefetch < 0:
            raise ValueError(f"prefetch must be >= 0, got {self.prefetch}")
        if self.keep_last < 0:
            raise ValueError(f"keep_last must be >= 0, got {self.keep_last}")


def _in_backward() -> bool:
    """Whether this thread is running an autograd backward (where checkpointing recomputes layer forwards)."""
    task = getattr(torch._C, "_current_graph_task_id", None)
    return task is not None and task() != -1


def module_has_active_dropout(module: nn.Module) -> bool:
    """Whether `module` has any active dropout or router jitter requiring RNG preservation across recompute."""
    for m in module.modules():
        if isinstance(
            m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)
        ):
            if float(getattr(m, "p", 0.0) or 0.0) > 0.0:
                return True
        for attr in (
            "attention_dropout",
            "dropout",
            "hidden_dropout",
            "resid_pdrop",
            "attn_pdrop",
            "dropout_p",
            "drop_path_rate",
            "jitter_noise",
        ):
            val = getattr(m, attr, None)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0.0:
                return True
        cfg = getattr(m, "config", None)
        if cfg is not None:
            for attr in (
                "attention_dropout",
                "dropout",
                "hidden_dropout",
                "resid_pdrop",
                "attn_pdrop",
                "router_jitter_noise",
            ):
                val = getattr(cfg, attr, None)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0.0:
                    return True
    return False


def host_limit_bytes() -> int | None:
    """Pinned host memory this process may hold for offloaded activations: the share of RAM SeCO's K/V offload may
    use (palingenesis.seco_attention.HOST_BUDGET_FRACTION), split between the processes of this node."""
    from palingenesis.seco_attention import HOST_BUDGET_FRACTION, _host_bytes

    total = _host_bytes("SC_PHYS_PAGES")
    if not total:
        return None
    ranks = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    return int(HOST_BUDGET_FRACTION * total / ranks)


HOST_HEADROOM_FRACTION = 0.1  # of the machine's RAM: what must stay available after a chunk is pinned


def host_headroom_bytes() -> int | None:
    """Host memory that must stay available (the kernel's MemAvailable) after the arena pins another chunk. The
    share-of-RAM limit alone does not see what other processes, tmpfs files or this process's own model copy hold:
    pinning past what is available gets the process killed by the kernel instead of an error."""
    from palingenesis.seco_attention import _host_bytes

    total = _host_bytes("SC_PHYS_PAGES")
    return int(HOST_HEADROOM_FRACTION * total) if total else None


def _host_available_bytes() -> int | None:
    from palingenesis.accelerator import host_available_bytes

    return host_available_bytes()


# ----------------------------------------------------------------------------------------------------------------
# Host memory
# ----------------------------------------------------------------------------------------------------------------


class _Chunk:
    """`size` usable bytes of `buf` from its first byte at an aligned address (`start`); `offset` is the bump
    pointer, an index into `buf`."""

    __slots__ = ("buf", "size", "start", "offset", "live")

    def __init__(self, buf: torch.Tensor, size: int):
        start = -buf.data_ptr() % _ARENA_ALIGN
        if start + size > buf.numel():
            raise ValueError(f"a buffer of {buf.numel()} bytes has no {size} bytes from an aligned address")
        self.buf, self.size, self.start, self.offset, self.live = buf, size, start, start, 0

    @property
    def free(self) -> int:
        return self.start + self.size - self.offset


class HostArena:
    """Host buffers for offloaded tensors, carved from large (pinned) chunks with a bump pointer. A chunk's pointer
    rewinds when the last tensor carved from it is released, so a training step reuses the previous step's memory."""

    def __init__(
        self,
        pin: bool,
        limit_bytes: int | None = None,
        chunk_bytes: int = ARENA_CHUNK,
        headroom_bytes: int | None = None,
        available=_host_available_bytes,
    ):
        """limit_bytes: the most the arena may reserve. headroom_bytes: host memory that must stay available
        (`available()`, bytes or None when unknown) after a new chunk; None: not checked."""
        self.pin = pin
        self.limit_bytes = limit_bytes
        self.chunk_bytes = chunk_bytes
        self.headroom_bytes = headroom_bytes
        self._available = available
        self._chunks: list[_Chunk] = []
        # Releases come from the autograd engine's threads, and from the garbage collector, which may free a graph
        # (its handles) inside take() on the thread that holds the lock: reentrant.
        self._lock = threading.RLock()

    @property
    def reserved_bytes(self) -> int:
        return sum(c.size for c in self._chunks)

    def _allocate(self, size: int) -> torch.Tensor:
        """A uint8 buffer with `size` bytes from an aligned address. Pinned (page-locked) memory starts on a page;
        pageable memory from the C allocator need not start on a multiple of the alignment (glibc: 64 bytes), and
        then the buffer is taken one alignment longer, so the chunk can start at its first aligned byte."""
        buf = torch.empty(size, dtype=torch.uint8, pin_memory=self.pin)
        if buf.data_ptr() % _ARENA_ALIGN:
            del buf
            buf = torch.empty(size + _ARENA_ALIGN, dtype=torch.uint8, pin_memory=self.pin)
        return buf

    def can_take(self, nbytes: int) -> bool:
        """Whether `nbytes` can be carved from existing chunks or a new chunk within host limits."""
        need = -(-nbytes // _ARENA_ALIGN) * _ARENA_ALIGN
        with self._lock:
            if any(c.free >= need for c in self._chunks):
                return True
            size = self.chunk_bytes if need <= self.chunk_bytes else 1 << (need - 1).bit_length()
            if self.limit_bytes is not None and self.reserved_bytes + size > self.limit_bytes:
                return False
            if self.headroom_bytes is not None:
                available = self._available()
                if available is not None and available - size < self.headroom_bytes:
                    return False
            return True

    def take(self, nbytes: int) -> tuple[torch.Tensor, _Chunk]:
        need = -(-nbytes // _ARENA_ALIGN) * _ARENA_ALIGN
        with self._lock:
            chunk = next((c for c in self._chunks if c.free >= need), None)
            if chunk is None:
                size = self.chunk_bytes if need <= self.chunk_bytes else 1 << (need - 1).bit_length()
                if self.limit_bytes is not None and self.reserved_bytes + size > self.limit_bytes:
                    raise RuntimeError(
                        f"memory.activation_offload needs more than {(self.reserved_bytes + size) / 2**30:.2f} GiB of "
                        f"pinned host memory for one micro-batch's activations, over the {self.limit_bytes / 2**30:.2f}"
                        " GiB this process may hold (a share of the machine's RAM, split between the GPUs of the "
                        "node). Use gradient checkpointing (full keeps only each layer's input), "
                        "memory.activation_offload_boundaries_only, a shorter sequence or a smaller batch."
                    )
                available = self._available() if self.headroom_bytes is not None else None
                if available is not None and available - size < self.headroom_bytes:
                    raise RuntimeError(
                        f"memory.activation_offload needs another {size / 2**30:.2f} GiB of pinned host memory "
                        f"(it holds {self.reserved_bytes / 2**30:.2f} GiB), but the machine has "
                        f"{available / 2**30:.2f} GiB available and {self.headroom_bytes / 2**30:.2f} GiB must stay "
                        "free. Free host memory, or move less: gradient checkpointing (full keeps only each "
                        "layer's input), memory.activation_offload_boundaries_only, a shorter sequence or a "
                        "smaller batch."
                    )
                buf = self._allocate(size)
                # the allocation may have run the garbage collector, and with it release(): look again
                chunk = next((c for c in self._chunks if c.free >= need), None)
                if chunk is None:
                    chunk = _Chunk(buf, size)
                    self._chunks.append(chunk)
            # book the range before anything else allocates: a release() of this chunk's other tensors that the
            # garbage collector runs from here on finds it live and does not rewind it under the new view
            start = chunk.offset
            chunk.offset += need
            chunk.live += 1
            return chunk.buf[start : start + nbytes], chunk

    def release(self, chunk: _Chunk) -> None:
        with self._lock:
            chunk.live -= 1
            if chunk.live <= 0:
                chunk.live, chunk.offset = 0, chunk.start

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()


# ----------------------------------------------------------------------------------------------------------------
# Copies: a side CUDA stream, or synchronous copies (CPU; tests)
# ----------------------------------------------------------------------------------------------------------------


class StreamCopies:
    """Device <-> host copies on a side CUDA stream, ordered after the compute stream's work so far."""

    def __init__(self, device: torch.device):
        self.device = device
        self.stream = torch.cuda.Stream(device)

    def to_host(self, src: torch.Tensor, dst: torch.Tensor):
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            dst.copy_(src, non_blocking=True)
        return self.stream.record_event()

    def to_device(self, pairs: list[tuple[torch.Tensor, torch.Tensor]], *, record_stream: bool = True):
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            for host, dev in pairs:
                dev.copy_(host, non_blocking=True)
        if record_stream:
            for _, dev in pairs:
                # dev belongs to the compute stream's pool: if it is freed before anything waited for the copy (a
                # prefetched tensor whose graph is dropped), the allocator must not reuse it while the copy runs
                dev.record_stream(self.stream)
        return self.stream.record_event()

    def to_device_each(self, pairs: list[tuple[torch.Tensor, torch.Tensor]], *, record_stream: bool = True) -> list:
        """Copy each (host, dev) pair on the side stream, recording a separate event per tensor so earlier
        tensors (e.g. boundary hidden_states) unblock compute while later ones (e.g. cached attn_out) finish H2D."""
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        events = []
        with torch.cuda.stream(self.stream):
            for host, dev in pairs:
                dev.copy_(host, non_blocking=True)
                events.append(self.stream.record_event())
        if record_stream:
            for _, dev in pairs:
                dev.record_stream(self.stream)
        return events

    def wait(self, event) -> None:
        if event is not None:
            torch.cuda.current_stream(self.device).wait_event(event)


class SyncCopies:
    """Synchronous copies (no streams): the CPU path, and what the tests run."""

    def to_host(self, src: torch.Tensor, dst: torch.Tensor):
        dst.copy_(src)
        return None

    def to_device(self, pairs: list[tuple[torch.Tensor, torch.Tensor]], *, record_stream: bool = True):
        for host, dev in pairs:
            dev.copy_(host)
        return None

    def to_device_each(self, pairs: list[tuple[torch.Tensor, torch.Tensor]], *, record_stream: bool = True) -> list:
        return [self.to_device([(host, dev)]) for host, dev in pairs]

    def wait(self, event) -> None:
        return None


# ----------------------------------------------------------------------------------------------------------------
# The offloader
# ----------------------------------------------------------------------------------------------------------------


class _Saved:
    """An offloaded tensor: its host copy, and its device copy while fetched."""

    __slots__ = ("group", "host", "chunk", "arena", "dtype", "shape", "stride", "device", "dev", "event", "refs")
    __slots__ += ("__weakref__",)

    def __init__(self, group, host, chunk, arena, dtype, shape, stride, device):
        self.group, self.host, self.chunk, self.arena = group, host, chunk, arena
        self.dtype, self.shape, self.stride, self.device = dtype, shape, stride, device
        self.dev, self.event, self.refs = None, None, 1

    def __del__(self):
        arena = getattr(self, "arena", None)
        if arena is not None:
            try:
                arena.release(self.chunk)
            except Exception:  # noqa: BLE001 - interpreter shutdown
                pass


def _layout(t: torch.Tensor) -> tuple[int, ...]:
    """The strides a copy of `t` keeps: its own when it is dense and non-overlapping (a permuted tensor: the copies
    are plain memcpys and the backward sees the layout the forward saved), contiguous otherwise."""
    if t.is_contiguous():
        return torch.empty(t.shape, device="meta").stride()
    kept = torch.empty_like(t, device="meta").stride()  # preserve_format keeps the strides of dense tensors only
    return tuple(t.stride()) if tuple(kept) == tuple(t.stride()) else torch.empty(t.shape, device="meta").stride()


def _tensors(*trees) -> list[torch.Tensor]:
    from torch.utils._pytree import tree_leaves

    return [x for x in tree_leaves(trees) if isinstance(x, torch.Tensor)]


class ActivationOffloader:
    """Moves the activations saved inside `layers` to host memory while their backward is not running (module doc).

    Use `saving()` around the forward (it may also cover the backward: SeCO runs both per chunk); the hooks on the
    layers stay until `close()`."""

    def __init__(
        self,
        layers: Sequence[nn.Module],
        device: torch.device | str,
        options: OffloadOptions | None = None,
        *,
        params: Iterable[torch.Tensor] = (),
        copies=None,
        arena: HostArena | None = None,
    ):
        self.options = options or OffloadOptions()
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:  # tensors report an indexed device
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.layers = list(layers)
        self._index = {id(m): i for i, m in enumerate(self.layers)}
        self._first_kept = len(self.layers) - self.options.keep_last
        cuda = self.device.type == "cuda"
        self.copies = copies if copies is not None else (StreamCopies(self.device) if cuda else SyncCopies())
        if arena is not None:
            self.arena = arena
        else:
            from palingenesis.accelerator import should_pin_memory

            self.arena = HostArena(
                pin=cuda and should_pin_memory(self.device),
                limit_bytes=host_limit_bytes(),
                headroom_bytes=host_headroom_bytes() if cuda else None,
            )
        # 2-D trained weights, by shape: a cast copy of one (fp32 masters under autocast, inside a compiled graph)
        # is not an activation
        shapes = {tuple(p.shape) for p in params if p.ndim == 2 and p.requires_grad}
        self._weight_shapes = shapes | {s[::-1] for s in shapes}
        self._group: int | None = None
        self._inputs: set[int] = set()
        self._phase = "idle"
        self._groups: dict[int, list] = {}
        self._pending: deque = deque()  # [group, [GPU tensors being copied], last event], oldest first
        self._seen: dict[int, tuple] = {}
        self._entered: set[int] = set()
        self.tensors = 0  # offloaded in the current pass
        self.bytes = 0
        self.last_pass_tensors = 0
        self.last_pass_bytes = 0
        enter, leave = self._enter, self._leave
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
            # compiled layers (model.compile) run these hooks eagerly: a graph break before and after each layer
            enter, leave = torch.compiler.disable(enter), torch.compiler.disable(leave)
        self._hooks = [m.register_forward_pre_hook(enter, with_kwargs=True) for m in self.layers]
        self._hooks += [m.register_forward_hook(leave) for m in self.layers]

    # -- context ---------------------------------------------------------------------------------------------------

    @contextlib.contextmanager
    def saving(self):
        """Offload what the forward inside this context saves."""
        self._new_pass()
        self._group = None  # a forward that raised inside a layer never reached the layer's exit hook
        with torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack):
            yield self

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._finalize(None)
        self.arena.clear()

    def stats(self) -> dict:
        return {
            "tensors": self.last_pass_tensors,
            "gb": self.last_pass_bytes / 2**30,
            "host_reserved_gb": self.arena.reserved_bytes / 2**30,
        }

    # -- layer boundaries --------------------------------------------------------------------------------------------

    def _enter(self, module, args, kwargs):
        if _in_backward() or not torch.is_grad_enabled():
            return None  # checkpointing's recompute, evaluation
        group = self._index.get(id(module))
        self._group = group
        if group is None:
            return None
        if self.options.boundaries_only:
            self._inputs = {t.untyped_storage().data_ptr() for t in _tensors(args, kwargs)}
        self._finalize(group - self.options.in_flight)
        return None

    def _leave(self, module, args, output):
        if not _in_backward():
            self._group = None
        return None

    # -- pack / unpack ---------------------------------------------------------------------------------------------

    def _new_pass(self) -> None:
        self._finalize(None)  # a pass that ended in an exception may have left copies in flight
        self.tensors = self.bytes = 0
        self._groups.clear()
        self._seen.clear()
        self._entered.clear()
        self._phase = "forward"

    def _finalize(self, before: int | None) -> None:
        """The compute stream waits for the copies of the layers before `before` (all: None); their GPU tensors are
        released."""
        while self._pending and (before is None or self._pending[0][0] < before):
            _, _, event = self._pending.popleft()
            self.copies.wait(event)

    def _is_weight(self, t: torch.Tensor) -> bool:
        base = t._base if t._base is not None else t
        if base.is_leaf:
            return base.requires_grad  # a parameter (or another trained leaf)
        fn = base.grad_fn
        if fn is not None and type(fn).__name__ == "ToCopyBackward0":  # an autocast copy of a parameter
            nxt = fn.next_functions
            if nxt and nxt[0][0] is not None and type(nxt[0][0]).__name__ == "AccumulateGrad":
                return True
        return not t.requires_grad and t.ndim == 2 and tuple(t.shape) in self._weight_shapes

    def _offloadable(self, t: torch.Tensor) -> bool:
        if type(t) is not torch.Tensor or t.layout != torch.strided or t.device != self.device:
            return False
        nbytes = t.numel() * t.element_size()
        if nbytes < max(self.options.min_bytes, 1) or nbytes > t.untyped_storage().nbytes():
            return False  # small, or an expanded view (its copy would be larger than what it frees)
        if self._is_weight(t):
            return False
        return not self.options.boundaries_only or t.untyped_storage().data_ptr() in self._inputs

    def _pack(self, t: torch.Tensor):
        if _in_backward():
            return t  # recompute or a custom backward that saves tensors: not part of the forward's schedule
        if self._phase == "backward":
            self._new_pass()  # the next forward after a backward (SeCO chunks, gradient accumulation)
        group = self._group
        if group is None or group >= self._first_kept or not self._offloadable(t):
            return t
        seen = self._seen.get(id(t))
        if seen is not None and seen[0]() is t:
            seen[1].refs += 1
            return seen[1]
        nbytes = t.numel() * t.element_size()
        buf, chunk = self.arena.take(nbytes)
        stride = _layout(t)
        host = buf.view(t.dtype).as_strided(t.shape, stride)
        event = self.copies.to_host(t, host)
        handle = _Saved(group, host, chunk, self.arena, t.dtype, t.shape, stride, t.device)
        if self._pending and self._pending[-1][0] == group:
            self._pending[-1][1].append(t)
            self._pending[-1][2] = event
        else:
            self._pending.append([group, [t], event])
        self._groups.setdefault(group, []).append(weakref.ref(handle))
        self._seen[id(t)] = (weakref.ref(t), handle)
        self.tensors += 1
        self.bytes += nbytes
        return handle

    def _fetch(self, handles: list[_Saved]) -> None:
        pairs = [(h.host, torch.empty_strided(h.shape, h.stride, dtype=h.dtype, device=h.device)) for h in handles]
        event = self.copies.to_device(pairs)
        for h, (_, dev) in zip(handles, pairs):
            h.dev, h.event = dev, event

    def _fetch_group(self, group: int) -> None:
        handles = [h for h in (r() for r in self._groups.get(group, ())) if h is not None and h.dev is None]
        if handles:
            self._fetch(handles)

    def _unpack(self, handle):
        if not isinstance(handle, _Saved):
            return handle
        if self._phase != "backward":
            self._finalize(None)  # the backward reads what the forward copied out
            self._phase = "backward"
            self._entered.clear()
            self._seen.clear()
            self.last_pass_tensors, self.last_pass_bytes = self.tensors, self.bytes
        group = handle.group
        if group not in self._entered:
            self._entered.add(group)
            for k in range(self.options.prefetch + 1):  # this layer, then the next ones the backward reaches
                self._fetch_group(group - k)
        if handle.dev is None:  # not in a fetched group, or unpacked again (retain_graph)
            self._fetch([handle])
        self.copies.wait(handle.event)
        dev = handle.dev
        handle.refs -= 1
        if handle.refs <= 0:
            handle.dev, handle.event = None, None  # the host copy stays until the graph is freed
        return dev


def describe(
    options: OffloadOptions,
    checkpointing: str,
    sac_hooks: bool,
    *,
    boundary_wrapper: bool = False,
) -> str:
    """One line for the log: what is offloaded under this checkpointing mode."""
    if checkpointing == "full":
        what = (
            "each layer's boundary input via OffloadedCheckpointFunction (no saved-tensor hooks)"
            if boundary_wrapper
            else "each layer's input (full checkpointing saves nothing else)"
        )
    elif checkpointing == "selective":
        what = (
            "each layer's input"
            if options.boundaries_only or not sac_hooks
            else "each layer's input and the outputs selective checkpointing keeps"
        )
    else:
        what = "every activation the layers save"
    return (
        f"activation offload: {what}, tensors >= {options.min_bytes / MiB:g} MiB; {options.in_flight} layer(s) in "
        f"flight, {options.prefetch} prefetched; the last {options.keep_last} layer(s) stay on the GPU"
    )


# ----------------------------------------------------------------------------------------------------------------
# Boundary-offloading checkpoint wrapper (full GC + activation offload, zero saved-tensor hooks / zero graph breaks)
# ----------------------------------------------------------------------------------------------------------------

AUTO_OFFLOAD_MIN_SEQ_LENGTH = 32768


def resolve_activation_offload(
    setting: bool | str,
    *,
    max_seq_length: int,
    unified_memory: bool = False,
    is_cuda: bool = True,
) -> bool:
    """Resolve `memory.activation_offload` (`bool` or `"auto"`) to an effective boolean.

    `"auto"` enables boundary activation offload on discrete CUDA GPUs when
    `max_seq_length >= 32768` and never on unified-memory GPUs (e.g. DGX Spark GB10).
    """
    if isinstance(setting, bool):
        return setting
    if setting == "auto":
        return bool(is_cuda and not unified_memory and max_seq_length >= AUTO_OFFLOAD_MIN_SEQ_LENGTH)
    raise ValueError(f"memory.activation_offload must be true, false, or 'auto', got {setting!r}")


class _BoundaryHandle:
    """An offloaded layer-boundary input: host copy in HostArena, transient device copy during backward prefetch."""

    __slots__ = (
        "layer_idx",
        "host",
        "chunk",
        "arena",
        "dtype",
        "shape",
        "stride",
        "device",
        "dev",
        "event",
        "_stream",
        "__weakref__",
    )

    def __init__(self, layer_idx, host, chunk, arena, dtype, shape, stride, device):
        self.layer_idx = layer_idx
        self.host = host
        self.chunk = chunk
        self.arena = arena
        self.dtype = dtype
        self.shape = shape
        self.stride = stride
        self.device = device
        self.dev: torch.Tensor | None = None
        self.event = None
        self._stream = None

    def __del__(self):
        dev = getattr(self, "dev", None)
        stream = getattr(self, "_stream", None)
        if dev is not None and stream is not None:
            try:
                # Abandoned prefetch (graph dropped before fetch() waited on event): guard reuse.
                dev.record_stream(stream)
            except Exception:  # noqa: BLE001 - interpreter shutdown
                pass
        arena = getattr(self, "arena", None)
        if arena is not None:
            try:
                arena.release(self.chunk)
            except Exception:  # noqa: BLE001 - interpreter shutdown
                pass


class BoundaryOffloadManager:
    """Schedules async D2H offload and backward H2D prefetch for `OffloadedCheckpointWrapper` layers.

    Reuses `HostArena` and `StreamCopies` without `torch.autograd.graph.saved_tensors_hooks` or
    `torch.compiler.disable` layer hooks, keeping `torch.compile` intact inside every wrapped layer.
    """

    def __init__(
        self,
        num_layers: int,
        device: torch.device | str,
        options: OffloadOptions | None = None,
        *,
        copies=None,
        arena: HostArena | None = None,
        offload_boundaries: bool = True,
        cache_attention: bool = False,
        offload_attention: bool = False,
    ):
        self.options = options or OffloadOptions()
        self.offload_boundaries = offload_boundaries
        self.cache_attention = cache_attention
        self.offload_attention = offload_attention
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.num_layers = num_layers
        self._first_kept = max(0, num_layers - self.options.keep_last)
        cuda = self.device.type == "cuda"
        self.copies = copies if copies is not None else (StreamCopies(self.device) if cuda else SyncCopies())
        if arena is not None:
            self.arena = arena
        else:
            from palingenesis.accelerator import should_pin_memory

            self.arena = HostArena(
                pin=cuda and should_pin_memory(self.device),
                limit_bytes=host_limit_bytes(),
                headroom_bytes=host_headroom_bytes() if cuda else None,
            )
        self._phase = "idle"
        self._pending: deque = deque()  # (layer_idx, src_gpu_tensor, d2h_event)
        self._pass_handles: dict[int, list[weakref.ref]] = {}
        self.tensors = 0
        self.bytes = 0
        self.last_pass_tensors = 0
        self.last_pass_bytes = 0

    @contextlib.contextmanager
    def saving(self):
        """Reset per-pass scheduling state around a forward pass (no saved_tensors_hooks)."""
        self._new_pass()
        yield self

    def close(self) -> None:
        self.finalize(None)
        self._pass_handles.clear()
        self.arena.clear()

    def stats(self) -> dict:
        return {
            "tensors": self.last_pass_tensors,
            "gb": self.last_pass_bytes / 2**30,
            "host_reserved_gb": self.arena.reserved_bytes / 2**30,
        }

    def _new_pass(self) -> None:
        self.finalize(None)
        self.tensors = self.bytes = 0
        self._pass_handles.clear()
        self._phase = "forward"

    def finalize(self, before: int | None) -> None:
        """Wait for D2H copies of layers `< before` (or all when `before is None`) and drop their GPU refs."""
        while self._pending and (before is None or self._pending[0][0] < before):
            _, _, event = self._pending.popleft()
            self.copies.wait(event)

    def should_offload(self, layer_idx: int, t: torch.Tensor) -> bool:
        if not self.offload_boundaries:
            return False
        return self._eligible_for_offload(layer_idx, t)

    def _eligible_for_offload(self, layer_idx: int, t: torch.Tensor) -> bool:
        if layer_idx >= self._first_kept:
            return False
        if type(t) is not torch.Tensor or t.layout != torch.strided or t.device != self.device:
            return False
        nbytes = t.numel() * t.element_size()
        return max(self.options.min_bytes, 1) <= nbytes <= t.untyped_storage().nbytes()

    def try_offload_aux(self, layer_idx: int, t: torch.Tensor) -> _BoundaryHandle | torch.Tensor | None:
        """Offload an auxiliary cached tensor (e.g. attention output) when host budget permits.

        Returns a `_BoundaryHandle` if offloaded, `t` itself if kept on GPU (last layer or small tensor),
        or `None` when the host arena would exceed its budget (caller falls back to recomputation)."""
        if not self.offload_attention or not self._eligible_for_offload(layer_idx, t):
            return t
        nbytes = t.numel() * t.element_size()
        if not self.arena.can_take(nbytes):
            return None
        return self.offload(layer_idx, t)

    def offload(self, layer_idx: int, t: torch.Tensor) -> _BoundaryHandle:
        if self._phase == "backward":
            self._new_pass()
        # Keep at most `in_flight - 1` earlier layers pending before queueing `layer_idx` so total
        # in-flight layers never exceed `in_flight` (e.g. `in_flight=1` holds at most 1 layer on GPU).
        self.finalize(layer_idx - self.options.in_flight + 1)
        nbytes = t.numel() * t.element_size()
        buf, chunk = self.arena.take(nbytes)
        stride = _layout(t)
        host = buf.view(t.dtype).as_strided(t.shape, stride)
        event = self.copies.to_host(t, host)
        handle = _BoundaryHandle(layer_idx, host, chunk, self.arena, t.dtype, t.shape, stride, t.device)
        self._pending.append((layer_idx, t, event))
        self._pass_handles.setdefault(layer_idx, []).append(weakref.ref(handle))
        self.tensors += 1
        self.bytes += nbytes
        return handle

    def _fetch(self, handles: list[_BoundaryHandle]) -> None:
        pairs = [(h.host, torch.empty_strided(h.shape, h.stride, dtype=h.dtype, device=h.device)) for h in handles]
        # Separate event per tensor so boundary `h_i` unblocks layer recompute while `attn_out_i` finishes H2D.
        # Skip unconditional record_stream(self.stream): fetch() orders compute_stream via wait_event(event)
        # before releasing dev, avoiding cross-stream allocator pinning across pipelined layers; abandoned
        # handles guard dev in _BoundaryHandle.__del__.
        if isinstance(self.copies, StreamCopies):
            events = self.copies.to_device_each(pairs, record_stream=False)
        elif hasattr(self.copies, "to_device_each"):
            events = self.copies.to_device_each(pairs)
        else:
            events = [self.copies.to_device([(host, dev)]) for host, dev in pairs]
        stream = getattr(self.copies, "stream", None)
        for h, (_, dev), event in zip(handles, pairs, events):
            h.dev, h.event, h._stream = dev, event, stream

    def _prefetch_layer(self, layer_idx: int) -> None:
        stack = self._pass_handles.get(layer_idx)
        if not stack:
            return
        live: list[weakref.ref] = []
        to_fetch: list[_BoundaryHandle] = []
        for ref in stack:
            h = ref()
            if h is not None:
                live.append(ref)
                if h.dev is None:
                    to_fetch.append(h)
        stack[:] = live
        if to_fetch:
            self._fetch(to_fetch)

    def enter_backward(self, layer_idx: int, handle: _BoundaryHandle | None) -> None:
        if self._phase != "backward":
            self.finalize(None)
            self._phase = "backward"
            self.last_pass_tensors, self.last_pass_bytes = self.tensors, self.bytes
        if handle is not None:
            stack = self._pass_handles.get(layer_idx)
            if stack:
                stack[:] = [ref for ref in stack if ref() is not None and ref() is not handle]
        for k in range(1, self.options.prefetch + 1):
            target = layer_idx - k
            if target >= 0:
                self._prefetch_layer(target)

    def fetch(self, handle: _BoundaryHandle) -> torch.Tensor:
        if handle.dev is None:
            self._fetch([handle])
        self.copies.wait(handle.event)
        dev = handle.dev
        # Clear device refs immediately so the GPU buffer frees as soon as this layer's backward finishes.
        handle.dev, handle.event, handle._stream = None, None, None
        stack = self._pass_handles.get(handle.layer_idx)
        if stack:
            stack[:] = [ref for ref in stack if ref() is not None and ref() is not handle]
        return dev


def _capture_rng(device: torch.device):
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return cpu_state, cuda_state


@contextlib.contextmanager
def _restore_rng(device: torch.device, rng_state):
    cpu_state, cuda_state = rng_state
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices, enabled=True):
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
        yield


def _capture_autocast(device: torch.device):
    cuda_on = torch.is_autocast_enabled("cuda") if device.type == "cuda" else False
    cuda_dtype = torch.get_autocast_dtype("cuda") if cuda_on else None
    cpu_on = torch.is_autocast_enabled("cpu")
    cpu_dtype = torch.get_autocast_dtype("cpu") if cpu_on else None
    return cuda_on, cuda_dtype, cpu_on, cpu_dtype


@contextlib.contextmanager
def _restore_autocast(device: torch.device, state):
    cuda_on, cuda_dtype, cpu_on, cpu_dtype = state
    cuda_ctx = (
        torch.amp.autocast("cuda", dtype=cuda_dtype, enabled=cuda_on)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    cpu_ctx = torch.amp.autocast("cpu", dtype=cpu_dtype, enabled=cpu_on)
    with cuda_ctx, cpu_ctx:
        yield


class OffloadedCheckpointFunction(torch.autograd.Function):
    """Full-layer activation checkpoint that offloads the boundary `hidden_states` to `HostArena`."""

    @staticmethod
    def forward(
        ctx,
        module: nn.Module,
        manager: BoundaryOffloadManager,
        layer_idx: int,
        context_fn,
        preserve_rng_state: bool,
        in_spec,
        tensor_positions: tuple[int, ...],
        template_leaves: list,
        primary_idx: int,
        has_dummy: bool,
        out_meta: dict,
        *tensor_args: torch.Tensor,
    ):
        from torch.utils._pytree import tree_flatten, tree_unflatten

        real_tensors = tensor_args[:-1] if has_dummy else tensor_args
        device = real_tensors[primary_idx].device if primary_idx >= 0 else manager.device

        ctx.module = module
        ctx.manager = manager
        ctx.layer_idx = layer_idx
        ctx.preserve_rng_state = preserve_rng_state
        ctx.in_spec = in_spec
        ctx.tensor_positions = tensor_positions
        ctx.template_leaves = template_leaves
        ctx.primary_idx = primary_idx
        ctx.has_dummy = has_dummy
        ctx.tensor_requires_grad = tuple(t.requires_grad for t in real_tensors)
        ctx.rng_state = _capture_rng(device) if preserve_rng_state else None
        ctx.autocast_state = _capture_autocast(device)
        ctx.device = device

        if primary_idx >= 0 and manager.should_offload(layer_idx, real_tensors[primary_idx]):
            handle = manager.offload(layer_idx, real_tensors[primary_idx])
            saved = [None if i == primary_idx else t for i, t in enumerate(real_tensors)]
        else:
            manager.finalize(layer_idx - manager.options.in_flight + 1)
            handle = None
            saved = list(real_tensors)
        ctx.handle = handle
        ctx.save_for_backward(*saved)

        leaves = list(template_leaves)
        for pos, t in zip(tensor_positions, real_tensors):
            leaves[pos] = t
        args, kwargs = tree_unflatten(leaves, in_spec)

        fwd_ctx, bwd_ctx = (
            context_fn() if context_fn is not None else (contextlib.nullcontext(), contextlib.nullcontext())
        )
        ctx.bwd_ctx = bwd_ctx
        if manager.cache_attention:
            from palingenesis.seco_attention import attention_output_cache

            attn_store: list = []
            offload_fn = (lambda t: manager.try_offload_aux(layer_idx, t)) if manager.offload_attention else None
            with torch.no_grad(), fwd_ctx, attention_output_cache("save", attn_store, offload_fn=offload_fn):
                out = module(*args, **kwargs)
            ctx.attn_store = attn_store
        else:
            ctx.attn_store = None
            with torch.no_grad(), fwd_ctx:
                out = module(*args, **kwargs)
        # Free GPU refs for layers whose D2H has overlapped with `in_flight` layer forwards
        # (for `in_flight=1`, layer `layer_idx`'s D2H ran during this layer's compute and frees now).
        manager.finalize(layer_idx - manager.options.in_flight + 2)

        if isinstance(out, torch.Tensor):
            out_meta["single"] = True
            ctx.out_is_single = True
            return out

        out_leaves, out_spec = tree_flatten(out)
        out_tensor_positions = tuple(i for i, v in enumerate(out_leaves) if isinstance(v, torch.Tensor))
        out_tensors = tuple(out_leaves[i] for i in out_tensor_positions)
        out_template = [None if isinstance(v, torch.Tensor) else v for v in out_leaves]
        out_meta["single"] = False
        out_meta["spec"] = out_spec
        out_meta["tensor_positions"] = out_tensor_positions
        out_meta["template"] = out_template
        ctx.out_is_single = False
        ctx.out_tensor_positions = out_tensor_positions
        non_diff = tuple(t for t in out_tensors if not t.is_floating_point() and not t.is_complex())
        if non_diff:
            ctx.mark_non_differentiable(*non_diff)
        return out_tensors

    @staticmethod
    def backward(ctx, *grad_outputs):
        from torch.utils._pytree import tree_flatten, tree_unflatten

        ctx.manager.enter_backward(ctx.layer_idx, ctx.handle)
        saved = list(ctx.saved_tensors)
        if ctx.handle is not None:
            saved[ctx.primary_idx] = ctx.manager.fetch(ctx.handle)

        recompute_tensors = [
            t.detach().requires_grad_(req) if (t is not None and req) else (t.detach() if t is not None else None)
            for t, req in zip(saved, ctx.tensor_requires_grad)
        ]
        # Drop handle-restored reference from `saved` immediately so it only lives in `recompute_tensors`.
        saved.clear()

        leaves = list(ctx.template_leaves)
        for pos, t in zip(ctx.tensor_positions, recompute_tensors):
            leaves[pos] = t
        args, kwargs = tree_unflatten(leaves, ctx.in_spec)

        rng_ctx = _restore_rng(ctx.device, ctx.rng_state) if ctx.preserve_rng_state else contextlib.nullcontext()
        if ctx.attn_store:
            from palingenesis.seco_attention import attention_output_cache

            attn_ctx = attention_output_cache("replay", ctx.attn_store, fetch_fn=ctx.manager.fetch)
        else:
            attn_ctx = contextlib.nullcontext()
        with torch.enable_grad(), rng_ctx, _restore_autocast(ctx.device, ctx.autocast_state), ctx.bwd_ctx, attn_ctx:
            out = ctx.module(*args, **kwargs)
        ctx.attn_store = None

        if ctx.out_is_single:
            out_tensors = (out,)
        else:
            out_leaves, _ = tree_flatten(out)
            out_tensors = tuple(out_leaves[i] for i in ctx.out_tensor_positions)

        from torch.autograd.graph import get_gradient_edge

        grad_targets = []
        grad_values = []
        for o, g in zip(out_tensors, grad_outputs):
            if isinstance(o, torch.Tensor) and o.requires_grad and g is not None:
                grad_targets.append(get_gradient_edge(o))
                grad_values.append(g)
        # Release the recomputed layer output buffer before backward differentiates through the layer.
        del out, out_tensors
        if grad_targets:
            torch.autograd.backward(grad_targets, grad_values)

        in_grads = tuple(
            t.grad if (t is not None and req) else None for t, req in zip(recompute_tensors, ctx.tensor_requires_grad)
        )
        del recompute_tensors, grad_targets, grad_values
        if ctx.has_dummy:
            in_grads = (*in_grads, None)
        return (None,) * 11 + in_grads


class OffloadedCheckpointWrapper(nn.Module):
    """Per-layer wrapper using `OffloadedCheckpointFunction` under `full` GC + activation offload.

    Stores the wrapped layer under `_checkpoint_wrapped_module` (matching PyTorch's
    `CheckpointWrapper`), so state-dict unwrapping, checkpointing, and per-layer compilation
    handle it uniformly. Sets `_compile_inner = True` so `compile_layers` compiles the inner
    layer with zero internal graph breaks.
    """

    _compile_inner = True

    def __init__(
        self,
        module: nn.Module,
        manager: BoundaryOffloadManager,
        layer_idx: int,
        *,
        preserve_rng_state: bool | None = None,
        context_fn=None,
    ):
        super().__init__()
        self._checkpoint_wrapped_module = module
        self._offload_manager = manager
        self._layer_idx = layer_idx
        self._preserve_rng_state = (
            module_has_active_dropout(module) if preserve_rng_state is None else preserve_rng_state
        )
        self._context_fn = context_fn
        if manager.cache_attention:
            for sub in module.modules():
                if sub is not module and (hasattr(sub, "layer_idx") or "attn" in type(sub).__name__.lower()):
                    sub._pgs_cache_attn = True

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._checkpoint_wrapped_module, name)

    def forward(self, *args, **kwargs):
        if not torch.is_grad_enabled():
            return self._checkpoint_wrapped_module(*args, **kwargs)

        from torch.utils._pytree import tree_flatten, tree_unflatten

        leaves, in_spec = tree_flatten((args, kwargs))
        tensor_positions = tuple(i for i, v in enumerate(leaves) if isinstance(v, torch.Tensor))
        tensors = [leaves[i] for i in tensor_positions]
        template_leaves = [None if isinstance(v, torch.Tensor) else v for v in leaves]

        primary_idx = -1
        if args and isinstance(args[0], torch.Tensor):
            primary_idx = 0
        elif isinstance(kwargs.get("hidden_states"), torch.Tensor):
            target_h = kwargs["hidden_states"]
            for idx, t in enumerate(tensors):
                if t is target_h:
                    primary_idx = idx
                    break

        any_in_grad = any(t.requires_grad for t in tensors)
        has_dummy = False
        if not any_in_grad:
            if not any(p.requires_grad for p in self._checkpoint_wrapped_module.parameters()):
                return self._checkpoint_wrapped_module(*args, **kwargs)
            ref_device = tensors[primary_idx].device if primary_idx >= 0 else self._offload_manager.device
            tensors.append(torch.zeros((), device=ref_device, requires_grad=True))
            has_dummy = True

        out_meta: dict = {}
        result = OffloadedCheckpointFunction.apply(
            self._checkpoint_wrapped_module,
            self._offload_manager,
            self._layer_idx,
            self._context_fn,
            self._preserve_rng_state,
            in_spec,
            tensor_positions,
            template_leaves,
            primary_idx,
            has_dummy,
            out_meta,
            *tensors,
        )
        if out_meta.get("single", True):
            return result
        out_leaves = list(out_meta["template"])
        for pos, t in zip(out_meta["tensor_positions"], result):
            out_leaves[pos] = t
        return tree_unflatten(out_leaves, out_meta["spec"])
