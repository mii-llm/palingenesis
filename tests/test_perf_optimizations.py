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
from palingenesis.loss import IGNORE_INDEX, _fused_chunked_linear_ce, _unwrap_linear_head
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
