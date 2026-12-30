"""Unit tests for `palingenesis.seco_attention`, `palingenesis.seco`, and `palingenesis.fast_gated_deltanet`:
- Custom op registration & FakeTensor tracing (dense + varlen cached flash attention)
- Varlen packed causal attention caching (save, replay, HostArena offload, tight-budget fallback)
- Zero graph breaks under `torch.compile(..., fullgraph=True)` for dense, varlen, and tagged attention modules
- Avoiding unconditional `.contiguous()` copies on transposed `[B, H, L, D]` views
- `ChunkAttention.backward` single-part fast path exact parity (uniform & per-row prefixes)
- `fast_gated_deltanet.source_sha256` LRU caching
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode

from palingenesis import fast_gated_deltanet as fgd
from palingenesis.activation_offload import (
    BoundaryOffloadManager,
    HostArena,
    OffloadedCheckpointWrapper,
    OffloadOptions,
    SyncCopies,
)
from palingenesis.seco import _use_cached_attn
from palingenesis.seco_attention import (
    KVStore,
    _ensure_last_contig,
    attention_output_cache,
    cached_causal_attention,
    cached_varlen_causal_attention,
    chunk_attention,
)


def test_custom_ops_registered_and_fake_tensor_tracing():
    assert hasattr(torch.ops.palingenesis, "cached_flash_fwd")
    assert hasattr(torch.ops.palingenesis, "cached_flash_bwd")
    assert hasattr(torch.ops.palingenesis, "cached_varlen_flash_fwd")
    assert hasattr(torch.ops.palingenesis, "cached_varlen_flash_bwd")

    with FakeTensorMode():
        # Typical HF layout: [B, H, L, D] transposed view of contiguous [B, L, H, D]
        q_base = torch.empty((2, 16, 4, 32), dtype=torch.bfloat16, device="cpu")
        q = q_base.transpose(1, 2)
        k = torch.empty((2, 16, 2, 32), dtype=torch.bfloat16, device="cpu").transpose(1, 2)
        v = torch.empty((2, 16, 2, 32), dtype=torch.bfloat16, device="cpu").transpose(1, 2)
        out, lse, rng, unused = torch.ops.palingenesis.cached_flash_fwd(q, k, v, 0.125)
        assert out.shape == q.shape and out.dtype == q.dtype
        assert out.transpose(1, 2).is_contiguous()
        assert lse.shape == (2, 4, 16) and lse.dtype == torch.float32
        assert rng.device == q.device and unused.device == q.device

        dq, dk, dv = torch.ops.palingenesis.cached_flash_bwd(out, q, k, v, out, lse, rng, unused, 0.125)
        assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape

        # Varlen layout: [L, H, D]
        qv = torch.empty((20, 4, 32), dtype=torch.bfloat16, device="cpu")
        kv = torch.empty((20, 2, 32), dtype=torch.bfloat16, device="cpu")
        vv = torch.empty((20, 2, 32), dtype=torch.bfloat16, device="cpu")
        cu = torch.tensor([0, 7, 20], dtype=torch.int32, device="cpu")
        out_v, lse_v, rng_v, unused_v = torch.ops.palingenesis.cached_varlen_flash_fwd(qv, kv, vv, cu, 13, 0.125)
        assert out_v.shape == qv.shape and out_v.dtype == qv.dtype
        assert lse_v.shape == (4, 20) and lse_v.dtype == torch.float32
        dqv, dkv, dvv = torch.ops.palingenesis.cached_varlen_flash_bwd(
            out_v, qv, kv, vv, out_v, lse_v, cu, 13, rng_v, unused_v, 0.125
        )
        assert dqv.shape == qv.shape and dkv.shape == kv.shape and dvv.shape == vv.shape


def test_cached_varlen_causal_attention_exact_fp64_and_offload_fallback(monkeypatch):
    """Varlen packed causal self-attention matches per-document causal attention in fp64, skips
    forward attention during checkpoint recompute, and falls back gracefully on tight host budgets."""
    torch.manual_seed(11)
    H, Hkv, D = 4, 2, 16
    cu_list = [0, 5, 5, 11, 15]  # includes an empty segment [5, 5) to verify edge handling
    L = cu_list[-1]
    max_len = 6
    scale = D**-0.5
    cu = torch.tensor(cu_list, dtype=torch.int32)

    class _ToyVarlenAttnLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = nn.Linear(H * D, H * D, bias=False, dtype=torch.float64)
            self.wk = nn.Linear(H * D, Hkv * D, bias=False, dtype=torch.float64)
            self.wv = nn.Linear(H * D, Hkv * D, bias=False, dtype=torch.float64)
            self.wo = nn.Linear(H * D, H * D, bias=False, dtype=torch.float64)

        def forward(self, x):
            q = self.wq(x).view(L, H, D)
            k = self.wk(x).view(L, Hkv, D)
            v = self.wv(x).view(L, Hkv, D)
            o = cached_varlen_causal_attention(q, k, v, cu, max_len, scale).reshape(1, L, H * D)
            return x + self.wo(o)

    layer = _ToyVarlenAttnLayer()
    x_ref = torch.randn(1, L, H * D, dtype=torch.float64, requires_grad=True)
    dy = torch.randn_like(x_ref)

    # Independent per-document ground-truth reference
    q_r = layer.wq(x_ref).view(L, H, D)
    k_r = layer.wk(x_ref).view(L, Hkv, D)
    v_r = layer.wv(x_ref).view(L, Hkv, D)
    outs = []
    for s, e in zip(cu_list[:-1], cu_list[1:]):
        if e <= s:
            continue
        qi = q_r[s:e].transpose(0, 1).unsqueeze(0)
        ki = k_r[s:e].transpose(0, 1).unsqueeze(0).repeat_interleave(H // Hkv, 1)
        vi = v_r[s:e].transpose(0, 1).unsqueeze(0).repeat_interleave(H // Hkv, 1)
        scores = (qi @ ki.transpose(-1, -2)) * scale
        scores = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), float("-inf"))
        oi = (torch.softmax(scores, dim=-1) @ vi)[0].transpose(0, 1)
        outs.append(oi)
    y_ref = x_ref + layer.wo(torch.cat(outs, dim=0).reshape(1, L, H * D))
    y_ref.backward(dy)
    ref_xg = x_ref.grad.clone()
    ref_pg = {n: p.grad.clone() for n, p in layer.named_parameters()}

    # Count actual varlen forward kernel invocations to prove recompute skips attention forward
    import palingenesis.seco_attention as sa

    orig_raw = sa._varlen_causal_forward_raw
    raw_calls = [0]

    def counting_raw(*args, **kwargs):
        raw_calls[0] += 1
        return orig_raw(*args, **kwargs)

    monkeypatch.setattr(sa, "_varlen_causal_forward_raw", counting_raw)

    # 1. With HostArena offload
    arena = HostArena(pin=False, limit_bytes=1 << 20, chunk_bytes=1 << 16)
    mgr = BoundaryOffloadManager(
        num_layers=2,
        device="cpu",
        options=OffloadOptions(min_bytes=1, keep_last=0, in_flight=1, prefetch=1),
        copies=SyncCopies(),
        arena=arena,
        offload_boundaries=True,
        cache_attention=True,
        offload_attention=True,
    )
    wrapped = OffloadedCheckpointWrapper(layer, mgr, layer_idx=0, preserve_rng_state=False)
    layer.zero_grad(set_to_none=True)
    x_c = x_ref.detach().clone().requires_grad_(True)
    with mgr.saving():
        y_c = wrapped(x_c)
    y_c.backward(dy)
    assert raw_calls[0] == 1, f"Expected 1 varlen attention forward (recompute skipped), got {raw_calls[0]}"
    assert torch.allclose(y_ref, y_c, atol=1e-12, rtol=1e-12)
    assert torch.allclose(ref_xg, x_c.grad, atol=1e-11, rtol=1e-11)
    for n, p in layer.named_parameters():
        assert torch.allclose(ref_pg[n], p.grad, atol=1e-11, rtol=1e-11), n
    assert mgr.last_pass_tensors == 2
    mgr.close()

    # 2. Tight host budget: falls back to recomputing varlen attention (2 forward calls) with exact grads
    raw_calls[0] = 0
    tiny_arena = HostArena(pin=False, limit_bytes=16, chunk_bytes=16)
    mgr_tiny = BoundaryOffloadManager(
        num_layers=2,
        device="cpu",
        options=OffloadOptions(min_bytes=1, keep_last=0),
        copies=SyncCopies(),
        arena=tiny_arena,
        offload_boundaries=False,
        cache_attention=True,
        offload_attention=True,
    )
    wrapped_tiny = OffloadedCheckpointWrapper(layer, mgr_tiny, layer_idx=0, preserve_rng_state=False)
    layer.zero_grad(set_to_none=True)
    x_t = x_ref.detach().clone().requires_grad_(True)
    with mgr_tiny.saving():
        y_t = wrapped_tiny(x_t)
    y_t.backward(dy)
    assert raw_calls[0] == 2
    assert torch.allclose(y_ref, y_t, atol=1e-12, rtol=1e-12)
    assert torch.allclose(ref_xg, x_t.grad, atol=1e-11, rtol=1e-11)
    mgr_tiny.close()


def test_cached_attention_compile_zero_graph_breaks():
    """Both dense and varlen cached attention compile with `fullgraph=True` (zero graph breaks)
    and no `threading.local()` branch leaks into Dynamo."""
    torch.manual_seed(12)
    B, H, Hkv, L, D = 2, 4, 2, 10, 16
    scale = D**-0.5

    class _DenseLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self._pgs_cache_attn = True
            self.wq = nn.Linear(H * D, H * D, bias=False)
            self.wk = nn.Linear(H * D, Hkv * D, bias=False)
            self.wv = nn.Linear(H * D, Hkv * D, bias=False)
            self.wo = nn.Linear(H * D, H * D, bias=False)

        def forward(self, x):
            b, s, _ = x.shape
            q = self.wq(x).view(b, s, H, D).transpose(1, 2)
            k = self.wk(x).view(b, s, Hkv, D).transpose(1, 2)
            v = self.wv(x).view(b, s, Hkv, D).transpose(1, 2)
            assert _use_cached_attn(self) is True
            o = cached_causal_attention(q, k, v, scale).transpose(1, 2).reshape(b, s, H * D)
            return x + self.wo(o)

    class _VarlenLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self._pgs_cache_attn = True
            self.wq = nn.Linear(H * D, H * D, bias=False)
            self.wk = nn.Linear(H * D, Hkv * D, bias=False)
            self.wv = nn.Linear(H * D, Hkv * D, bias=False)
            self.wo = nn.Linear(H * D, H * D, bias=False)

        def forward(self, x, cu):
            q = self.wq(x).view(L, H, D)
            k = self.wk(x).view(L, Hkv, D)
            v = self.wv(x).view(L, Hkv, D)
            assert _use_cached_attn(self) is True
            o = cached_varlen_causal_attention(q, k, v, cu, 6, scale).reshape(1, L, H * D)
            return x + self.wo(o)

    dense = _DenseLayer()
    varlen = _VarlenLayer()
    try:
        compiled_dense = torch.compile(dense, backend="aot_eager", fullgraph=True)
        compiled_varlen = torch.compile(varlen, backend="aot_eager", fullgraph=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"torch.compile unavailable: {exc}")

    # Dense: save under no_grad, replay under grad
    x = torch.randn(B, L, H * D, requires_grad=True)
    dy = torch.randn_like(x)
    y_ref = dense(x)
    y_ref.backward(dy)
    ref_g = x.grad.clone()

    dense.zero_grad(set_to_none=True)
    x2 = x.detach().clone().requires_grad_(True)
    store: list = []
    with torch.no_grad(), attention_output_cache("save", store):
        y_fwd = compiled_dense(x2)
    assert len(store) == 1
    with attention_output_cache("replay", store):
        y_rep = compiled_dense(x2)
    assert len(store) == 0
    y_rep.backward(dy)
    torch.testing.assert_close(y_fwd, y_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(x2.grad, ref_g, rtol=1e-5, atol=1e-6)

    # Varlen: save under no_grad, replay under grad
    cu = torch.tensor([0, 4, L], dtype=torch.int32)
    xv = torch.randn(1, L, H * D, requires_grad=True)
    dyv = torch.randn_like(xv)
    yv_ref = varlen(xv, cu)
    yv_ref.backward(dyv)
    ref_gv = xv.grad.clone()

    varlen.zero_grad(set_to_none=True)
    xv2 = xv.detach().clone().requires_grad_(True)
    store_v: list = []
    with torch.no_grad(), attention_output_cache("save", store_v):
        yv_fwd = compiled_varlen(xv2, cu)
    assert len(store_v) == 1
    with attention_output_cache("replay", store_v):
        yv_rep = compiled_varlen(xv2, cu)
    assert len(store_v) == 0
    yv_rep.backward(dyv)
    torch.testing.assert_close(yv_fwd, yv_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(xv2.grad, ref_gv, rtol=1e-5, atol=1e-6)
    torch._dynamo.reset()


def test_ensure_last_contig_avoids_copy_on_transposed_bhld():
    base = torch.randn(2, 16, 4, 8)
    bhld = base.transpose(1, 2)  # stride(-1) == 1, is_contiguous() == False
    assert not bhld.is_contiguous() and bhld.stride(-1) == 1
    assert _ensure_last_contig(bhld) is bhld

    non_unit_last = base.transpose(2, 3)  # stride(-1) != 1
    assert non_unit_last.stride(-1) != 1
    fixed = _ensure_last_contig(non_unit_last)
    assert fixed.is_contiguous() and torch.equal(fixed, non_unit_last)


@pytest.mark.parametrize("prefix", [6, [6, 3]])
def test_chunk_attention_single_part_backward_matches_exact_fp64(prefix):
    """ChunkAttention single-part backward fast path (no fp32 `dq` accumulator) is exact in fp64
    for both uniform and per-row prefixes."""
    torch.manual_seed(13)
    B, H, Hkv, L, D = 2, 4, 2, 5, 8
    max_p = prefix if isinstance(prefix, int) else max(prefix)
    scale = 1.0 / math.sqrt(D)

    kp = torch.randn(B, Hkv, max_p, D, dtype=torch.float64, requires_grad=True)
    vp = torch.randn(B, Hkv, max_p, D, dtype=torch.float64, requires_grad=True)
    q = torch.randn(B, H, L, D, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, Hkv, L, D, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, Hkv, L, D, dtype=torch.float64, requires_grad=True)

    store = KVStore(kp, max_p, offload=False)
    store.write(0, kp, vp)
    store.start_gradients()

    out = chunk_attention(q, k, v, store, prefix, scale, block=32)
    dout = torch.randn_like(out)
    out.backward(dout)

    # Exact reference per row
    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    kp_r = kp.detach().clone().requires_grad_(True)
    vp_r = vp.detach().clone().requires_grad_(True)
    prefixes = [prefix] * B if isinstance(prefix, int) else prefix
    outs_r = []
    for b, p_len in enumerate(prefixes):
        kb = torch.cat([kp_r[b : b + 1, :, :p_len, :], k_r[b : b + 1]], dim=2).repeat_interleave(H // Hkv, 1)
        vb = torch.cat([vp_r[b : b + 1, :, :p_len, :], v_r[b : b + 1]], dim=2).repeat_interleave(H // Hkv, 1)
        s = (q_r[b : b + 1] @ kb.transpose(-1, -2)) * scale
        mask = torch.ones((L, p_len + L), dtype=torch.bool).triu(p_len + 1)
        s = s.masked_fill(mask, float("-inf"))
        outs_r.append(torch.softmax(s, dim=-1) @ vb)
    out_r = torch.cat(outs_r, dim=0)
    out_r.backward(dout)

    assert torch.allclose(out, out_r, rtol=1e-12, atol=1e-12)
    assert torch.allclose(q.grad, q_r.grad, rtol=1e-11, atol=1e-11)
    assert torch.allclose(k.grad, k_r.grad, rtol=1e-11, atol=1e-11)
    assert torch.allclose(v.grad, v_r.grad, rtol=1e-11, atol=1e-11)
    assert torch.allclose(store.grad_k, kp_r.grad, rtol=1e-11, atol=1e-11)
    assert torch.allclose(store.grad_v, vp_r.grad, rtol=1e-11, atol=1e-11)


def test_fast_gated_deltanet_source_sha256_is_lru_cached():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    assert hasattr(fgd.source_sha256, "cache_info")
    fgd.source_sha256.cache_clear()
    first = fgd.source_sha256(Qwen3_5GatedDeltaNet)
    second = fgd.source_sha256(Qwen3_5GatedDeltaNet)
    assert first == second == fgd.SOURCE_SHA256
    info = fgd.source_sha256.cache_info()
    assert info.misses == 1 and info.hits >= 1
