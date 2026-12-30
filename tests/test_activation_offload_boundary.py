"""Unit tests for `BoundaryOffloadManager` scheduling & dropout-free RNG skipping:
- `in_flight` exact bound: `in_flight=1` frees layer `i` at end of layer `i` (never pins 2 layers)
- Separate per-tensor H2D completion events in `_fetch` / `_prefetch_layer`
- Skipping `preserve_rng_state` when checkpointed layers have no active dropout
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
from seco_archs import VOCAB, build

from palingenesis.activation_offload import (
    BoundaryOffloadManager,
    HostArena,
    OffloadedCheckpointWrapper,
    OffloadOptions,
    SyncCopies,
    module_has_active_dropout,
)
from palingenesis.distributed import _find_transformer_layers
from palingenesis.kernels import apply_activation_checkpointing
from palingenesis.seco_attention import cached_causal_attention


class _EventRecorder(SyncCopies):
    def __init__(self):
        self.events = 0
        self.log: list[tuple] = []

    def to_host(self, src, dst):
        super().to_host(src, dst)
        self.events += 1
        self.log.append(("d2h", tuple(src.shape), self.events))
        return self.events

    def to_device(self, pairs, *, record_stream: bool = True):
        super().to_device(pairs)
        self.events += 1
        self.log.append(("h2d", len(pairs), self.events))
        return self.events

    def wait(self, event):
        if event is not None:
            self.log.append(("wait", event))


@pytest.mark.parametrize("in_flight", [1, 2])
def test_boundary_offload_in_flight_exact_gpu_pinning_bound(in_flight):
    """`in_flight=1` frees layer `i`'s GPU copy at the end of layer `i` (peak pending layers == 1);
    `in_flight=2` keeps at most 2 layers pending."""

    class _Block(nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.lin = nn.Linear(d, d)

        def forward(self, x):
            return x + torch.tanh(self.lin(x))

    torch.manual_seed(0)
    n_layers = 5
    layers = nn.ModuleList([_Block() for _ in range(n_layers)])
    rec = _EventRecorder()
    mgr = BoundaryOffloadManager(
        n_layers,
        "cpu",
        OffloadOptions(min_bytes=0, in_flight=in_flight, prefetch=1, keep_last=1),
        copies=rec,
    )
    wrapped = nn.ModuleList([OffloadedCheckpointWrapper(m, mgr, i) for i, m in enumerate(layers)])

    max_pending_layers = 0
    pending_after_layer: list[int] = []

    for i, w in enumerate(wrapped):

        def _pre(_m, _inp, _i=i):
            nonlocal max_pending_layers
            distinct_layers = {entry[0] for entry in mgr._pending}
            max_pending_layers = max(max_pending_layers, len(distinct_layers))

        def _post(_m, _inp, _out, _i=i):
            pending_after_layer.append(len({entry[0] for entry in mgr._pending}))

        w._checkpoint_wrapped_module.register_forward_pre_hook(_pre)
        w.register_forward_hook(_post)

    x = torch.randn(2, 8, 16, requires_grad=True)
    with mgr.saving():
        h = x
        for w in wrapped:
            h = w(h)
    h.sum().backward()

    assert max_pending_layers <= in_flight
    if in_flight == 1:
        # After every layer's forward completes, its D2H has been finalized and GPU ref dropped.
        assert pending_after_layer == [0, 0, 0, 0, 0]
    else:
        # Layers 0..3 are offloaded; each layer leaves at most `in_flight - 1` (1) layer pending.
        assert all(p <= in_flight - 1 for p in pending_after_layer)
    mgr.close()


def test_boundary_offload_separate_events_per_tensor():
    """Prefetching a layer with both boundary `h_i` and cached `attn_out_i` assigns distinct H2D
    events so `h_i` unblocks compute before `attn_out_i` completes."""
    torch.manual_seed(1)
    B, H, Hkv, L, D = 2, 4, 2, 8, 8
    scale = D**-0.5

    class _AttnBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = nn.Linear(H * D, H * D, bias=False)
            self.wk = nn.Linear(H * D, Hkv * D, bias=False)
            self.wv = nn.Linear(H * D, Hkv * D, bias=False)
            self.wo = nn.Linear(H * D, H * D, bias=False)

        def forward(self, x):
            b, s, _ = x.shape
            q = self.wq(x).view(b, s, H, D).transpose(1, 2)
            k = self.wk(x).view(b, s, Hkv, D).transpose(1, 2)
            v = self.wv(x).view(b, s, Hkv, D).transpose(1, 2)
            o = cached_causal_attention(q, k, v, scale).transpose(1, 2).reshape(b, s, H * D)
            return x + self.wo(o)

    rec = _EventRecorder()
    arena = HostArena(pin=False, limit_bytes=1 << 20, chunk_bytes=1 << 16)
    mgr = BoundaryOffloadManager(
        num_layers=2,
        device="cpu",
        options=OffloadOptions(min_bytes=1, keep_last=1, in_flight=1, prefetch=1),
        copies=rec,
        arena=arena,
        offload_boundaries=True,
        cache_attention=True,
        offload_attention=True,
    )
    l0 = OffloadedCheckpointWrapper(_AttnBlock(), mgr, layer_idx=0)
    l1 = OffloadedCheckpointWrapper(_AttnBlock(), mgr, layer_idx=1)

    x = torch.randn(B, L, H * D, requires_grad=True)
    with mgr.saving():
        y = l1(l0(x))
    y.sum().backward()

    h2d_events = [entry for entry in rec.log if entry[0] == "h2d"]
    # Layer 0 offloaded 2 tensors (`h_0` and `attn_0`); prefetch issued 2 separate 1-tensor H2D events.
    assert len(h2d_events) == 2
    assert all(count == 1 for _, count, _ in h2d_events)
    ev0, ev1 = h2d_events[0][2], h2d_events[1][2]
    assert ev0 != ev1
    waits = [entry[1] for entry in rec.log if entry[0] == "wait"]
    assert ev0 in waits and ev1 in waits
    assert waits.index(ev0) < waits.index(ev1)
    mgr.close()


def test_skip_preserve_rng_state_when_no_active_dropout():
    """Checkpoint wrappers disable `preserve_rng_state` on dropout-free layers and keep it enabled
    whenever any dropout or nonzero `attention_dropout` attribute is present."""
    model = build("qwen3", dtype=torch.float32)
    model.config.use_cache = False
    layers = _find_transformer_layers(model)
    assert all(not module_has_active_dropout(layer) for layer in layers)

    # Synthetic checks
    clean = nn.Sequential(nn.Linear(8, 8), nn.Dropout(p=0.0))
    assert not module_has_active_dropout(clean)
    with_drop = nn.Sequential(nn.Linear(8, 8), nn.Dropout(p=0.1))
    assert module_has_active_dropout(with_drop)
    with_attn_drop = nn.Linear(8, 8)
    with_attn_drop.attention_dropout = 0.05
    assert module_has_active_dropout(with_attn_drop)

    # 1. Dropout-free model under BoundaryOffloadManager + full GC -> preserve_rng_state=False
    m_off = copy.deepcopy(model)
    mgr = BoundaryOffloadManager(len(layers), "cpu", OffloadOptions(min_bytes=0))
    apply_activation_checkpointing(m_off, mode="full", offload_manager=mgr)
    assert all(w._preserve_rng_state is False for w in _find_transformer_layers(m_off))
    mgr.close()

    # 2. Model with active dropout under full GC -> preserve_rng_state=True and exact gradients
    class _DropLayer(nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.lin = nn.Linear(d, d)
            self.drop = nn.Dropout(p=0.25)

        def forward(self, x):
            return x + self.drop(self.lin(x))

    drop_layer = _DropLayer()
    assert module_has_active_dropout(drop_layer)
    mgr_d = BoundaryOffloadManager(1, "cpu", OffloadOptions(min_bytes=0, keep_last=0))
    wrapped_d = OffloadedCheckpointWrapper(drop_layer, mgr_d, layer_idx=0)
    assert wrapped_d._preserve_rng_state is True

    # Verify dropout mask is identically replayed across forward and backward recompute
    x = torch.randn(4, 16, requires_grad=True)
    torch.manual_seed(42)
    y_ref = drop_layer(x)
    y_ref.sum().backward()
    ref_g = drop_layer.lin.weight.grad.clone()

    drop_layer.zero_grad(set_to_none=True)
    x2 = x.detach().clone().requires_grad_(True)
    torch.manual_seed(42)
    with mgr_d.saving():
        y_w = wrapped_d(x2)
    y_w.sum().backward()
    assert torch.equal(y_w, y_ref)
    assert torch.equal(drop_layer.lin.weight.grad, ref_g)
    mgr_d.close()

    # 3. Verify `apply_activation_checkpointing` with full & selective ptd_checkpoint_wrapper runs cleanly
    ids = torch.randint(3, VOCAB, (2, 16), generator=torch.Generator().manual_seed(0))
    for mode in ("full", "selective"):
        m = copy.deepcopy(model)
        apply_activation_checkpointing(m, mode=mode)
        m(input_ids=ids, labels=ids, use_cache=False).loss.backward()
