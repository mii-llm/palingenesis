"""Unit tests for Phase 1 & Phase 2 performance and memory optimizations."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from palingenesis.distill.chunked import chunked_rows_loss
from palingenesis.kernels import apply_activation_checkpointing, layer_has_custom_graph_break
from palingenesis.logits import PostProcessedHead
from palingenesis.loss import (
    FUSED_CE_TARGET_BYTES,
    IGNORE_INDEX,
    _fused_ce_target_bytes,
    _fused_chunked_linear_ce,
    _unwrap_linear_head,
    chunked_cross_entropy_loss,
)
from palingenesis.memory import GradientRelease
from palingenesis.packing import packed_forward_kwargs
from palingenesis.tiled_mlp import apply_tiled_mlp, auto_tile_tokens


@pytest.mark.parametrize("with_post", [False, True])
@pytest.mark.parametrize("with_weights", [False, True])
@pytest.mark.parametrize("all_valid", [True, False])
def test_fused_chunked_linear_ce_matches_eager(with_post, with_weights, all_valid):
    torch.manual_seed(0)
    b, s, d, v = 2, 11, 16, 47
    h_ref = torch.randn(b, s, d, requires_grad=True)
    h_fused = h_ref.detach().clone().requires_grad_(True)
    linear_ref = nn.Linear(d, v, bias=False)
    linear_fused = copy.deepcopy(linear_ref)

    head_ref: nn.Module = PostProcessedHead(linear_ref, multiplier=0.75, softcap=12.0) if with_post else linear_ref
    head_fused: nn.Module = (
        PostProcessedHead(linear_fused, multiplier=0.75, softcap=12.0) if with_post else linear_fused
    )

    labels = torch.randint(0, v, (b, s))
    if not all_valid:
        labels[0, 3] = IGNORE_INDEX
        labels[1, 0] = IGNORE_INDEX
        labels[1, -1] = IGNORE_INDEX

    weights = torch.rand(b, s) + 0.2 if with_weights else None
    valid_mask = labels != IGNORE_INDEX
    denom = float(valid_mask.sum().item())

    # Eager reference
    logits_ref = head_ref(h_ref).float()
    per_tok = F.cross_entropy(logits_ref.reshape(-1, v), labels.reshape(-1), ignore_index=IGNORE_INDEX, reduction="none")
    if weights is not None:
        per_tok = per_tok * weights.reshape(-1)
    loss_ref = per_tok.sum() / denom
    loss_ref.backward()

    # Fused chunked linear CE (plain-torch slice kernel on CPU; Triton on CUDA uses identical math)
    unwrapped = _unwrap_linear_head(head_fused)
    assert unwrapped is not None
    head_lin, mult, cap = unwrapped
    flat = h_fused.detach().reshape(-1, d)
    flat_labels = labels.reshape(-1)
    if all_valid:
        rows = None
        targets = flat_labels
        row_w = weights.reshape(-1) if weights is not None else None
    else:
        rows = torch.nonzero(flat_labels != IGNORE_INDEX).flatten()
        targets = flat_labels.index_select(0, rows)
        row_w = weights.reshape(-1).index_select(0, rows) if weights is not None else None

    loss_fused = _fused_chunked_linear_ce(
        h_fused, flat, targets, rows, all_valid, row_w, head_lin, mult, cap, 1.0, denom, use_triton=False
    )
    loss_fused.backward()

    assert torch.allclose(loss_fused, loss_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(h_fused.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    assert torch.allclose(linear_fused.weight.grad, linear_ref.weight.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("with_post", [False, True])
@pytest.mark.parametrize("tied_weights", [False, True])
@pytest.mark.parametrize("all_valid", [True, False])
def test_fused_chunked_linear_ce_in_place_weight_grad_ga(with_post, tied_weights, all_valid):
    """GA micro-batches 2..N accumulate dW in-place into w.grad without allocating a second [V, H] grad."""
    torch.manual_seed(7)
    b, s, d, v = 2, 9, 16, 43
    ga = 3

    emb_ref = nn.Embedding(v, d)
    emb_ip = copy.deepcopy(emb_ref)
    lin_ref = nn.Linear(d, v, bias=False)
    lin_ip = copy.deepcopy(lin_ref)
    if tied_weights:
        lin_ref.weight = emb_ref.weight
        lin_ip.weight = emb_ip.weight

    head_ref: nn.Module = PostProcessedHead(lin_ref, multiplier=0.8, softcap=15.0) if with_post else lin_ref
    head_ip: nn.Module = PostProcessedHead(lin_ip, multiplier=0.8, softcap=15.0) if with_post else lin_ip

    # Additive aux parameter to verify loss = ce_loss + aux_loss keeps d(loss)/d(ce_loss) == 1.0
    aux_ref = nn.Parameter(torch.randn(d))
    aux_ip = nn.Parameter(aux_ref.detach().clone())

    first_grad_ptr = None
    for mb in range(ga):
        toks = torch.randint(0, v, (b, s))
        labels = torch.randint(0, v, (b, s))
        if not all_valid:
            labels[0, 2] = IGNORE_INDEX
            labels[1, -1] = IGNORE_INDEX
        denom = float((labels != IGNORE_INDEX).sum().item() * ga)

        h_ref = emb_ref(toks) + aux_ref
        logits_ref = head_ref(h_ref).float()
        loss_ref = (
            F.cross_entropy(logits_ref.reshape(-1, v), labels.reshape(-1), ignore_index=IGNORE_INDEX, reduction="sum")
            / denom
            + 0.05 * aux_ref.pow(2).sum()
        )
        loss_ref.backward()

        h_ip = emb_ip(toks) + aux_ip
        ce_ip = chunked_cross_entropy_loss(
            h_ip,
            labels,
            head_ip,
            num_chunks=2,
            global_valid_tokens=denom,
            all_valid=all_valid,
            in_place_weight_grad=True,
        )
        loss_ip = ce_ip + 0.05 * aux_ip.pow(2).sum()
        loss_ip.backward()

        assert torch.allclose(loss_ip, loss_ref, rtol=1e-5, atol=1e-5)
        if mb == 0:
            assert lin_ip.weight.grad is not None
            first_grad_ptr = lin_ip.weight.grad.data_ptr()
        else:
            # In-place accumulation reuses the exact same [V, H] gradient buffer
            assert lin_ip.weight.grad.data_ptr() == first_grad_ptr

    assert torch.allclose(lin_ip.weight.grad, lin_ref.weight.grad, rtol=1e-5, atol=1e-5)
    assert torch.allclose(emb_ip.weight.grad, emb_ref.weight.grad, rtol=1e-5, atol=1e-5)
    assert torch.allclose(aux_ip.grad, aux_ref.grad, rtol=1e-5, atol=1e-5)


def test_fused_chunked_linear_ce_in_place_respects_grad_hooks():
    """Parameters with backward / post-accumulate-grad hooks fall back to autograd so hooks still fire."""
    torch.manual_seed(8)
    head = nn.Linear(8, 17, bias=False)
    hook_calls = []
    handle = head.weight.register_post_accumulate_grad_hook(lambda p: hook_calls.append(p.grad.detach().clone()))
    try:
        for _ in range(2):
            h = torch.randn(2, 5, 8, requires_grad=True)
            labels = torch.randint(0, 17, (2, 5))
            loss = chunked_cross_entropy_loss(h, labels, head, global_valid_tokens=10.0, in_place_weight_grad=True)
            loss.backward()
        assert len(hook_calls) == 2
    finally:
        handle.remove()


def test_fused_ce_target_bytes_vram_scaling(monkeypatch):
    import palingenesis.loss as L

    assert _fused_ce_target_bytes(torch.device("cpu")) == FUSED_CE_TARGET_BYTES == 128 * (1 << 20)

    class _Props:
        def __init__(self, gb: int):
            self.total_memory = gb * (1 << 30)

    for gb, expected_mib in [(4, 64), (8, 128), (12, 192), (24, 320), (80, 320)]:
        L._FUSED_CE_TARGET_CACHE.clear()
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx, _g=gb: _Props(_g))
        assert _fused_ce_target_bytes(torch.device("cuda", 0)) == expected_mib * (1 << 20)

    # Fallback on query failure
    L._FUSED_CE_TARGET_CACHE.clear()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: (_ for _ in ()).throw(RuntimeError("no gpu")))
    assert _fused_ce_target_bytes(torch.device("cuda", 0)) == FUSED_CE_TARGET_BYTES
    L._FUSED_CE_TARGET_CACHE.clear()


@pytest.mark.parametrize("vocab", [19, 64, 173])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
@pytest.mark.parametrize("with_weights", [False, True])
@pytest.mark.parametrize("compute_grad", [True, False])
def test_vectorized_pass1_lse_emulation_matches_pytorch(vocab, softcap, with_weights, compute_grad):
    """Emulate the vectorized per-lane online LSE + exp2 kernel across V < BLOCK, V == BLOCK, V > BLOCK."""
    torch.manual_seed(9)
    log2e = 1.4426950408889634
    block = 64
    rows = 5
    multiplier = 0.7 if softcap else 1.0
    inv_scale = 1.0 / 7.0
    z_orig = torch.randn(rows, vocab, dtype=torch.float32) * 3.0
    targets = torch.randint(0, vocab, (rows,))
    targets[2] = IGNORE_INDEX
    weights = (torch.rand(rows) + 0.3) if with_weights else None

    def transform(z):
        y = z * multiplier
        if softcap:
            x = y / softcap
            e = torch.exp2(-2.0 * x.abs() * log2e)
            t = (1.0 - e) / (1.0 + e)
            y = softcap * torch.where(x >= 0.0, t, -t)
        return y

    # Emulate _ce_fwd_bwd_inplace_kernel per row
    z_out = z_orig.clone()
    losses = torch.zeros(rows, dtype=torch.float32)
    offsets = torch.arange(block)
    for r in range(rows):
        m_vec = torch.full((block,), float("-inf"), dtype=torch.float32)
        s_vec = torch.zeros((block,), dtype=torch.float32)
        for start in range(0, vocab, block):
            cols = start + offsets
            valid = cols < vocab
            z_val = torch.where(valid, z_orig[r, cols.clamp(max=vocab - 1)], torch.zeros(block))
            y = torch.where(valid, transform(z_val), torch.full((block,), float("-inf")))
            m_new = torch.maximum(m_vec, y)
            resc = torch.where(m_vec == float("-inf"), torch.zeros_like(m_vec), torch.exp2((m_vec - m_new) * log2e))
            e = torch.where(valid, torch.exp2((y - m_new) * log2e), torch.zeros_like(y))
            s_vec = s_vec * resc + e
            m_vec = m_new
        m = m_vec.max()
        s = torch.where(m_vec == float("-inf"), torch.zeros_like(s_vec), s_vec * torch.exp2((m_vec - m) * log2e)).sum()
        lse = m + torch.log(s)
        lse_log2 = lse * log2e

        tgt = int(targets[r].item())
        valid_tgt = 0 <= tgt < vocab
        y_tgt = transform(z_orig[r, tgt if valid_tgt else 0])
        w = float(weights[r].item()) if with_weights else 1.0
        g = w * inv_scale if valid_tgt else 0.0
        losses[r] = (lse - y_tgt) * g if valid_tgt else 0.0

        if compute_grad:
            for start in range(0, vocab, block):
                cols = start + offsets
                valid = cols < vocab
                c = cols[valid]
                y = transform(z_orig[r, c])
                p = torch.exp2(y * log2e - lse_log2)
                grad = g * (p - (c == tgt).float())
                if softcap:
                    grad = grad * (1.0 - (y / softcap).square())
                z_out[r, c] = grad * multiplier

    # PyTorch reference
    z_ref = z_orig.clone().requires_grad_(True)
    y_ref = z_ref * multiplier
    if softcap:
        y_ref = torch.tanh(y_ref / softcap) * softcap
    per_tok = F.cross_entropy(y_ref, targets, ignore_index=IGNORE_INDEX, reduction="none")
    if with_weights:
        per_tok = per_tok * weights
    ref_losses = per_tok * inv_scale
    assert torch.allclose(losses, ref_losses, rtol=1e-5, atol=1e-5)
    if compute_grad:
        ref_losses.sum().backward()
        assert torch.allclose(z_out, z_ref.grad, rtol=1e-5, atol=1e-5)
    else:
        assert torch.equal(z_out, z_orig)


def test_gradient_release_matches_adamw_without_syncs():
    torch.manual_seed(1)
    m_ref = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 8))
    m_gr = copy.deepcopy(m_ref)
    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-2, weight_decay=0.01)
    opt_gr = torch.optim.AdamW(m_gr.parameters(), lr=1e-2, weight_decay=0.01)

    gr = GradientRelease(m_gr, opt_gr)
    gr.enable()
    try:
        for _ in range(3):
            x = torch.randn(4, 16)
            m_ref(x).pow(2).mean().backward()
            expected_norm = sum(p.grad.float().norm().item() ** 2 for p in m_ref.parameters()) ** 0.5
            opt_ref.step()
            opt_ref.zero_grad(set_to_none=True)

            m_gr(x).pow(2).mean().backward()
            got_norm = gr.last_grad_norm
            assert got_norm == pytest.approx(expected_norm, rel=1e-4)
            assert all(p.grad is None for p in m_gr.parameters())
            # Reading last_grad_norm twice stays stable
            assert gr.last_grad_norm == pytest.approx(got_norm)

        for p_ref, p_gr in zip(m_ref.parameters(), m_gr.parameters()):
            assert torch.allclose(p_ref, p_gr, rtol=1e-5, atol=1e-5)
    finally:
        gr.disable()


def test_packed_forward_kwargs_cpu_matches_default():
    pos = torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2, 3], [0, 1, 0, 1, 2, 3, 4, 0, 1]])
    ref = packed_forward_kwargs(pos, flatten=True)
    got = packed_forward_kwargs(pos, flatten=True, cpu_position_ids=pos.clone())
    assert torch.equal(ref["cu_seq_lens_q"], got["cu_seq_lens_q"])
    assert torch.equal(ref["seq_idx"], got["seq_idx"])
    assert ref["max_length_q"] == got["max_length_q"]


def test_chunked_rows_loss_batches_tensor_stats():
    torch.manual_seed(2)
    head = nn.Linear(8, 16, bias=False)
    h = torch.randn(2, 5, 8, requires_grad=True)
    rows = torch.tensor([0, 2, 4, 7, 9])
    stats: dict[str, float] = {}

    def fn(logits, a, b):
        loss = logits.pow(2).sum()
        return loss, {"t_stat": logits.detach().abs().sum(), "f_stat": float(b - a)}

    out = chunked_rows_loss(h, rows, head, fn, denom=5.0, slice_rows=2, stats=stats)
    out.backward()
    assert stats["f_stat"] == pytest.approx(5.0)
    assert stats["t_stat"] > 0.0
    assert h.grad is not None and h.grad.dtype == h.dtype


def test_keep_layers_and_custom_graph_break_detection():
    class _DenseLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Linear(8, 8)
            self.mlp = nn.Linear(8, 8)

        def forward(self, x):
            return self.mlp(self.self_attn(x))

    class _HybridLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = nn.Linear(8, 8)
            self.mlp = nn.Linear(8, 8)

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_DenseLayer() for _ in range(4)])

    m = _FakeModel()
    assert not layer_has_custom_graph_break(m.model.layers[0])
    assert layer_has_custom_graph_break(_HybridLayer())

    apply_activation_checkpointing(m, mode="selective", keep_layers=2)
    assert hasattr(m.model.layers[0], "_checkpoint_wrapped_module")
    assert hasattr(m.model.layers[1], "_checkpoint_wrapped_module")
    assert not hasattr(m.model.layers[2], "_checkpoint_wrapped_module")
    assert not hasattr(m.model.layers[3], "_checkpoint_wrapped_module")


def test_tiled_mlp_matches_untiled_forward_and_backward():
    class _SwiGLU(nn.Module):
        def __init__(self, d=16, inter=48):
            super().__init__()
            self.gate_proj = nn.Linear(d, inter, bias=False)
            self.up_proj = nn.Linear(d, inter, bias=False)
            self.down_proj = nn.Linear(inter, d, bias=False)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _SwiGLU()

        def forward(self, x):
            return self.mlp(x)

    torch.manual_seed(3)
    ref = _Wrap()
    tiled = copy.deepcopy(ref)
    assert apply_tiled_mlp(tiled, tile_tokens=7) == 1
    assert auto_tile_tokens(14336) >= 1024

    x_ref = torch.randn(2, 19, 16, requires_grad=True)
    x_tiled = x_ref.detach().clone().requires_grad_(True)
    y_ref = ref(x_ref)
    y_tiled = tiled(x_tiled)
    assert torch.allclose(y_tiled, y_ref, rtol=1e-5, atol=1e-5)

    y_ref.sum().backward()
    y_tiled.sum().backward()
    assert torch.allclose(x_tiled.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    for p_ref, p_tiled in zip(ref.parameters(), tiled.parameters()):
        assert torch.allclose(p_tiled.grad, p_ref.grad, rtol=1e-5, atol=1e-5)
