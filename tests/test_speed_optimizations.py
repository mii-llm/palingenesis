"""Tests for 0.3.7 speed and memory optimizations:
- Frozen-head single-pass dH in RL (_LinearTargetLogProbs) and DPO (padded & tree-packed)
- Full-GC FlashAttention output caching (GPU & HostArena offload + graceful host-budget fallback)
- BoundaryOffloadManager cross-stream handle cleanup & config validation
"""

import pytest
import torch
import torch.nn as nn

from palingenesis.activation_offload import (
    BoundaryOffloadManager,
    HostArena,
    OffloadedCheckpointWrapper,
    OffloadOptions,
    SyncCopies,
)
from palingenesis.config import Config, ConfigError
from palingenesis.dpo import PackedPairs, preference_step
from palingenesis.opd.fused_rkl import Head
from palingenesis.rl.losses import _LinearTargetLogProbs
from palingenesis.seco_attention import cached_causal_attention


@pytest.mark.parametrize("softcap,mult", [(None, 1.0), (30.0, 1.0), (None, 0.5)])
@pytest.mark.parametrize("entropy", [False, True])
def test_rl_frozen_head_single_pass_exact_fp64(softcap, mult, entropy):
    torch.manual_seed(0)
    v_size, hidden_dim, n_tok = 97, 32, 23
    head_mod = nn.Linear(hidden_dim, v_size, bias=False, dtype=torch.float64)
    head_mod.weight.requires_grad_(False)
    h_ref = torch.randn(n_tok, hidden_dim, dtype=torch.float64, requires_grad=True)
    h_opt = h_ref.detach().clone().requires_grad_(True)
    targets = torch.randint(0, v_size, (n_tok,))
    g = torch.randn(n_tok, dtype=torch.float64)

    z = (h_ref @ head_mod.weight.T) * mult
    if softcap:
        z = softcap * torch.tanh(z / softcap)
    lse = z.logsumexp(-1)
    lp_ref = z.gather(1, targets[:, None]).squeeze(1) - lse
    p = (z - lse[:, None]).exp()
    ent_ref = lse - (p * z).sum(-1)
    lp_ref.backward(g)

    head = Head(head_mod.weight, mult, softcap)
    lp_opt, ent_opt = _LinearTargetLogProbs.apply(
        h_opt, head_mod.weight, targets, head, head_mod.weight.detach(), 7, entropy
    )
    lp_opt.backward(g)

    assert torch.allclose(lp_ref, lp_opt, atol=1e-12, rtol=1e-12)
    if entropy:
        assert torch.allclose(ent_ref, ent_opt, atol=1e-12, rtol=1e-12)
    else:
        assert ent_opt.numel() == 0
    assert torch.allclose(h_ref.grad, h_opt.grad, atol=1e-11, rtol=1e-11)


def test_rl_frozen_head_empty_batch():
    head_mod = nn.Linear(16, 32, bias=False, dtype=torch.float32)
    head_mod.weight.requires_grad_(False)
    h = torch.empty((0, 16), dtype=torch.float32, requires_grad=True)
    targets = torch.empty((0,), dtype=torch.long)
    head = Head(head_mod.weight, 1.0, None)
    lp, ent = _LinearTargetLogProbs.apply(h, head_mod.weight, targets, head, head_mod.weight.detach(), 8, True)
    assert lp.shape == (0,)
    assert ent.shape == (0,)
    lp.sum().backward()
    assert h.grad is not None and h.grad.shape == (0, 16)


@pytest.mark.parametrize("use_packed", [False, True])
def test_dpo_frozen_head_single_pass_exact_fp64(use_packed):
    torch.manual_seed(1)
    v_size, hidden_dim, num_pairs, seq_len = 64, 24, 3, 14
    head_frozen = nn.Linear(hidden_dim, v_size, bias=False, dtype=torch.float64)
    head_frozen.weight.requires_grad_(False)
    head_train = nn.Linear(hidden_dim, v_size, bias=False, dtype=torch.float64)
    head_train.weight.data.copy_(head_frozen.weight.data)

    ids = torch.randint(4, v_size, (2 * num_pairs, seq_len))
    for i in range(num_pairs):
        ids[i + num_pairs, :5] = ids[i, :5]
    attn = torch.ones(2 * num_pairs, seq_len, dtype=torch.long)
    attn[0, -2:] = 0
    attn[num_pairs + 1, -3:] = 0
    labels = ids.clone()
    labels[:, :5] = -100
    labels[attn == 0] = -100
    ref_lp = torch.randn(2 * num_pairs, seq_len, dtype=torch.float64) * 0.1

    packed = PackedPairs.build(ids, attn, labels, share=True) if use_packed else None
    shape = (1, packed.row.num_tokens, hidden_dim) if use_packed else (2 * num_pairs, seq_len, hidden_dim)
    h_f = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    h_t = h_f.detach().clone().requires_grad_(True)

    res_f = preference_step(
        h_f, labels, head_frozen, ref_lp, num_pairs, sft_weight=0.25, ld_alpha=0.5, num_chunks=2, packed=packed
    )
    res_f.loss.backward()
    res_t = preference_step(
        h_t, labels, head_train, ref_lp, num_pairs, sft_weight=0.25, ld_alpha=0.5, num_chunks=2, packed=packed
    )
    res_t.loss.backward()

    assert abs(res_f.loss.item() - res_t.loss.item()) < 1e-12
    assert torch.allclose(h_f.grad, h_t.grad, atol=1e-11, rtol=1e-11)


def test_dpo_frozen_head_all_masked_returns_zero_grad():
    head_frozen = nn.Linear(16, 32, bias=False, dtype=torch.float32)
    head_frozen.weight.requires_grad_(False)
    h = torch.randn(2, 6, 16, requires_grad=True)
    labels = torch.full((2, 6), -100, dtype=torch.long)
    ref_lp = torch.zeros(2, 6)
    res = preference_step(h, labels, head_frozen, ref_lp, 1)
    res.loss.backward()
    assert h.grad is not None and torch.all(h.grad == 0)


def test_cached_causal_attention_exact_fp64_and_host_offload_fallback():
    torch.manual_seed(2)
    B, H, Hkv, L, D = 2, 4, 2, 12, 16
    scale = D**-0.5

    class ToyAttnLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = nn.Linear(H * D, H * D, bias=False, dtype=torch.float64)
            self.wk = nn.Linear(H * D, Hkv * D, bias=False, dtype=torch.float64)
            self.wv = nn.Linear(H * D, Hkv * D, bias=False, dtype=torch.float64)
            self.wo = nn.Linear(H * D, H * D, bias=False, dtype=torch.float64)

        def forward(self, x):
            b, s, _ = x.shape
            q = self.wq(x).view(b, s, H, D).transpose(1, 2)
            k = self.wk(x).view(b, s, Hkv, D).transpose(1, 2)
            v = self.wv(x).view(b, s, Hkv, D).transpose(1, 2)
            o = cached_causal_attention(q, k, v, scale).transpose(1, 2).reshape(b, s, H * D)
            return x + self.wo(o)

    layer = ToyAttnLayer()
    x_ref = torch.randn(B, L, H * D, dtype=torch.float64, requires_grad=True)
    dy = torch.randn_like(x_ref)

    # Reference without caching
    y_ref = layer(x_ref)
    y_ref.backward(dy)
    ref_xg = x_ref.grad.clone()
    ref_pg = {n: p.grad.clone() for n, p in layer.named_parameters()}

    # 1. With OffloadedCheckpointWrapper + cache_attention + HostArena offload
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
    assert torch.allclose(y_ref, y_c, atol=1e-12, rtol=1e-12)
    assert torch.allclose(ref_xg, x_c.grad, atol=1e-11, rtol=1e-11)
    for n, p in layer.named_parameters():
        assert torch.allclose(ref_pg[n], p.grad, atol=1e-11, rtol=1e-11)
    assert mgr.last_pass_tensors == 2  # boundary input + attention output both offloaded
    mgr.close()

    # 2. Tight host budget: try_offload_aux returns None and falls back to exact recomputation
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
    assert torch.allclose(y_ref, y_t, atol=1e-12, rtol=1e-12)
    assert torch.allclose(ref_xg, x_t.grad, atol=1e-11, rtol=1e-11)
    mgr_tiny.close()


def test_config_cache_attention_outputs_validation():
    for val in (True, False, "auto"):
        cfg = Config()
        cfg.memory.cache_attention_outputs = val
        cfg.validate()
    cfg = Config()
    cfg.memory.cache_attention_outputs = "always"
    with pytest.raises(ConfigError, match="cache_attention_outputs"):
        cfg.validate()
