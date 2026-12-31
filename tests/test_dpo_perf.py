"""Unit tests for DPO performance & memory optimizations:
- Fused chunked linear logps & weighted-logp backward (plain Linear, PostProcessedHead, multi-chunk,
  in-place weight grad GA, bias/hook fallback, float64/float32/bfloat16)
- Zero-sync precomputed `rows`, `PackedPairs.build(..., device=...)`, `sft_token_mask(..., shifted_labels_cpu=...)`
- Deferred DPO metrics (`defer_metrics=True`, `accumulate_dpo_metrics`, `finalize_dpo_metrics`)
- Zero-sync right-padded causal mask dropping in `logits.py` (`is_right_padded`, `final_hidden_states`)
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import palingenesis.dpo as dpo_mod  # noqa: E402
from palingenesis.data import IGNORE_INDEX  # noqa: E402
from palingenesis.dpo import (  # noqa: E402
    PackedPairs,
    _FusedHeadWorkspace,
    _weighted_logp_backward,
    accumulate_dpo_metrics,
    finalize_dpo_metrics,
    preference_step,
    reference_logps,
    sft_token_mask,
    token_logps,
)
from palingenesis.logits import PostProcessedHead, final_hidden_states, is_right_padded  # noqa: E402
from palingenesis.loss import shift_labels  # noqa: E402


def _make_batch(num_pairs: int = 2, seq: int = 16, vocab: int = 47, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(2, vocab, (2 * num_pairs, seq), generator=g)
    mask = torch.ones_like(ids)
    labels = torch.full_like(ids, IGNORE_INDEX)
    for b in range(2 * num_pairs):
        real_len = seq - (b % 4)
        mask[b, real_len:] = 0
        prompt_len = 4 + (b % 2)
        labels[b, prompt_len:real_len] = ids[b, prompt_len:real_len]
    return ids, mask, labels


# ==============================================================================
# 1. Fused chunked linear logps & weighted-logp backward parity
# ==============================================================================


@pytest.mark.parametrize("with_post", [False, True])
@pytest.mark.parametrize("all_valid", [False, True])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_fused_token_logps_and_weighted_backward_match_eager(with_post, all_valid, dtype, monkeypatch):
    """Force multi-chunk execution (chunk_rows=7) and check exact parity with eager full-logits autograd."""
    monkeypatch.setattr(dpo_mod, "_fused_dpo_chunk_rows", lambda n, v, dt, dev: min(7, max(n, 1)))
    torch.manual_seed(11)
    b, s, d, v = 4, 13, 16, 43
    h_ref = torch.randn(b, s, d, dtype=dtype, requires_grad=True)
    h_fused = h_ref.detach().clone().requires_grad_(True)
    lin_ref = nn.Linear(d, v, bias=False).to(dtype)
    lin_fused = copy.deepcopy(lin_ref)
    head_ref: nn.Module = PostProcessedHead(lin_ref, multiplier=0.75, softcap=12.0) if with_post else lin_ref
    head_fused: nn.Module = PostProcessedHead(lin_fused, multiplier=0.75, softcap=12.0) if with_post else lin_fused

    shifted = torch.randint(0, v, (b, s))
    if not all_valid:
        shifted[:, :3] = IGNORE_INDEX
        shifted[1, -2:] = IGNORE_INDEX
        shifted[3, -4:] = IGNORE_INDEX
    # Signed per-token weights (chosen negative, rejected positive, matching DPO)
    weights = torch.randn(b, s, dtype=dtype)
    weights = torch.where(shifted != IGNORE_INDEX, weights, torch.zeros_like(weights))

    # Eager reference
    logits_ref = head_ref(h_ref)
    lp_all = torch.log_softmax(logits_ref, dim=-1).gather(-1, shifted.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    lp_ref = torch.where(shifted != IGNORE_INDEX, lp_all, torch.zeros_like(lp_all))
    (lp_ref * weights).sum().backward()

    # Fused token_logps + _weighted_logp_backward
    rows = None if all_valid else torch.nonzero(shifted.reshape(-1) != IGNORE_INDEX).flatten()
    lp_fused = token_logps(h_fused.detach(), shifted, head_fused, num_chunks=3, rows=rows, all_valid=all_valid)
    dummy_loss = torch.tensor(1.25, dtype=dtype)
    out = _weighted_logp_backward(
        h_fused, shifted, head_fused, weights, dummy_loss, num_chunks=3, rows=rows, all_valid=all_valid
    )
    out.backward()

    tol = 1e-11 if dtype == torch.float64 else 1e-5
    assert torch.allclose(lp_fused, lp_ref.detach(), rtol=tol, atol=tol)
    assert torch.allclose(h_fused.grad, h_ref.grad, rtol=tol, atol=tol)
    assert torch.allclose(lin_fused.weight.grad, lin_ref.weight.grad, rtol=tol, atol=tol)


def test_fused_bf16_hidden_with_fp32_master_weight_matches_eager(monkeypatch):
    """bf16 hidden states with fp32 master head weights (mixed-precision training layout)."""
    monkeypatch.setattr(dpo_mod, "_fused_dpo_chunk_rows", lambda n, v, dt, dev: min(9, max(n, 1)))
    torch.manual_seed(17)
    b, s, d, v = 4, 10, 16, 37
    h_ref = torch.randn(b, s, d, dtype=torch.bfloat16, requires_grad=True)
    h_fused = h_ref.detach().clone().requires_grad_(True)
    lin_ref = nn.Linear(d, v, bias=False, dtype=torch.float32)
    lin_fused = copy.deepcopy(lin_ref)
    shifted = torch.randint(0, v, (b, s))
    shifted[:, :2] = IGNORE_INDEX
    weights = torch.randn(b, s, dtype=torch.float32)
    weights = torch.where(shifted != IGNORE_INDEX, weights, torch.zeros_like(weights))

    # Reference cast to bf16 for projection, fp32 log_softmax
    logits_ref = F.linear(h_ref, lin_ref.weight.to(torch.bfloat16)).float()
    lp_ref = torch.log_softmax(logits_ref, dim=-1).gather(-1, shifted.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    lp_ref = torch.where(shifted != IGNORE_INDEX, lp_ref, torch.zeros_like(lp_ref))
    (lp_ref * weights).sum().backward()

    lp_fused = token_logps(h_fused.detach(), shifted, lin_fused, num_chunks=2)
    out = _weighted_logp_backward(h_fused, shifted, lin_fused, weights, torch.tensor(0.5), num_chunks=2)
    out.backward()

    assert torch.allclose(lp_fused, lp_ref.detach(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(h_fused.grad.float(), h_ref.grad.float(), rtol=3e-2, atol=3e-2)
    assert torch.allclose(lin_fused.weight.grad, lin_ref.weight.grad, rtol=3e-2, atol=3e-2)


def test_bias_and_hooks_fall_back_cleanly():
    """Heads with bias or module hooks fall back to the general path and still match eager gradients."""
    torch.manual_seed(23)
    b, s, d, v = 4, 9, 12, 31
    shifted = torch.randint(0, v, (b, s))
    shifted[:, :2] = IGNORE_INDEX
    weights = torch.where(shifted != IGNORE_INDEX, torch.randn(b, s), torch.zeros(b, s))

    # 1) Linear with bias=True
    h_ref = torch.randn(b, s, d, dtype=torch.float64, requires_grad=True)
    h_got = h_ref.detach().clone().requires_grad_(True)
    head_ref = nn.Linear(d, v, bias=True, dtype=torch.float64)
    head_got = copy.deepcopy(head_ref)

    lp_ref = torch.log_softmax(head_ref(h_ref), dim=-1).gather(-1, shifted.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    lp_ref = torch.where(shifted != IGNORE_INDEX, lp_ref, 0.0)
    (lp_ref * weights.double()).sum().backward()

    lp_got = token_logps(h_got.detach(), shifted, head_got, num_chunks=2)
    _weighted_logp_backward(h_got, shifted, head_got, weights.double(), torch.tensor(1.0), num_chunks=2).backward()
    assert torch.allclose(lp_got, lp_ref.detach(), rtol=1e-11, atol=1e-11)
    assert torch.allclose(h_got.grad, h_ref.grad, rtol=1e-11, atol=1e-11)
    assert torch.allclose(head_got.weight.grad, head_ref.weight.grad, rtol=1e-11, atol=1e-11)
    assert torch.allclose(head_got.bias.grad, head_ref.bias.grad, rtol=1e-11, atol=1e-11)

    # 2) Bias-free linear with a forward hook registered
    hook_calls = 0

    def fwd_hook(_mod, _inp, _out):
        nonlocal hook_calls
        hook_calls += 1

    head_hook = nn.Linear(d, v, bias=False, dtype=torch.float64)
    handle = head_hook.register_forward_hook(fwd_hook)
    try:
        h2 = torch.randn(b, s, d, dtype=torch.float64, requires_grad=True)
        token_logps(h2.detach(), shifted, head_hook, num_chunks=1)
        assert hook_calls >= 1
        before = hook_calls
        _weighted_logp_backward(h2, shifted, head_hook, weights.double(), torch.tensor(1.0), num_chunks=1).backward()
        assert hook_calls > before
    finally:
        handle.remove()


def test_empty_valid_tokens_edge_case():
    """All-IGNORE_INDEX labels return zero logps and zero gradients without crashing."""
    h = torch.randn(2, 6, 8, requires_grad=True)
    head = nn.Linear(8, 19, bias=False)
    labels = torch.full((2, 6), IGNORE_INDEX)
    ref_logps = token_logps(h.detach(), shift_labels(labels), head)
    assert torch.equal(ref_logps, torch.zeros(2, 6))
    step = preference_step(h, labels, head, ref_logps, num_pairs=1)
    step.loss.backward()
    assert torch.equal(h.grad, torch.zeros_like(h))


def test_scaled_loss_backward_scales_both_hidden_and_head_grads():
    """When `in_place_weight_grad=False`, `(step.loss / 4).backward()` scales both h.grad and head.weight.grad."""
    torch.manual_seed(31)
    ids, _, labels = _make_batch(num_pairs=2, seq=12, vocab=29)
    h1 = torch.randn(4, 12, 16, dtype=torch.float64, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    head1 = nn.Linear(16, 29, bias=False, dtype=torch.float64)
    head2 = copy.deepcopy(head1)
    ref_lp = token_logps(h1.detach(), shift_labels(labels), head1) - 0.1

    s1 = preference_step(h1, labels, head1, ref_lp, num_pairs=2, sft_weight=0.2)
    s1.loss.backward()
    s2 = preference_step(h2, labels, head2, ref_lp, num_pairs=2, sft_weight=0.2)
    (s2.loss / 4.0).backward()

    assert torch.allclose(h2.grad, h1.grad / 4.0, rtol=1e-11, atol=1e-11)
    assert torch.allclose(head2.weight.grad, head1.weight.grad / 4.0, rtol=1e-11, atol=1e-11)


# ==============================================================================
# 2. In-place weight gradient accumulation across GA micro-batches
# ==============================================================================


@pytest.mark.parametrize("with_post", [False, True])
@pytest.mark.parametrize("tied_weights", [False, True])
@pytest.mark.parametrize("use_packed", [False, True])
def test_dpo_in_place_weight_grad_ga(with_post, tied_weights, use_packed):
    """GA micro-batches 2..N accumulate dW in-place into lm_head.weight.grad (same data_ptr) with exact parity."""
    torch.manual_seed(41)
    d, v, ga = 16, 43, 3

    emb_ref = nn.Embedding(v, d)
    emb_ip = copy.deepcopy(emb_ref)
    lin_ref = nn.Linear(d, v, bias=False)
    lin_ip = copy.deepcopy(lin_ref)
    if tied_weights:
        lin_ref.weight = emb_ref.weight
        lin_ip.weight = emb_ip.weight
    head_ref: nn.Module = PostProcessedHead(lin_ref, multiplier=0.8, softcap=15.0) if with_post else lin_ref
    head_ip: nn.Module = PostProcessedHead(lin_ip, multiplier=0.8, softcap=15.0) if with_post else lin_ip

    first_grad_ptr = None
    for mb in range(ga):
        ids, mask, labels = _make_batch(num_pairs=2, seq=14, vocab=v, seed=100 + mb)
        packed = PackedPairs.build(ids, mask, labels, share=True) if use_packed else None

        if packed is None:
            h_ref = emb_ref(ids)
            h_ip = emb_ip(ids)
            ref_lp = token_logps(h_ref.detach(), shift_labels(labels), head_ref) - 0.15
        else:
            row_ids = torch.from_numpy(packed.row.tokens).unsqueeze(0)
            h_ref = emb_ref(row_ids)
            h_ip = emb_ip(row_ids)
            ref_lp = packed.token_logps(h_ref.detach(), head_ref) - 0.15

        s_ref = preference_step(
            h_ref,
            labels,
            head_ref,
            ref_lp,
            num_pairs=2,
            sft_weight=0.2,
            pair_denom=2 * ga,
            chosen_token_denom=30.0,
            packed=packed,
            in_place_weight_grad=False,
        )
        s_ref.loss.backward()

        s_ip = preference_step(
            h_ip,
            labels,
            head_ip,
            ref_lp,
            num_pairs=2,
            sft_weight=0.2,
            pair_denom=2 * ga,
            chosen_token_denom=30.0,
            packed=packed,
            in_place_weight_grad=True,
        )
        s_ip.loss.backward()

        assert torch.allclose(s_ip.loss, s_ref.loss, rtol=1e-5, atol=1e-5)
        if mb == 0:
            assert lin_ip.weight.grad is not None
            first_grad_ptr = lin_ip.weight.grad.data_ptr()
        else:
            assert lin_ip.weight.grad.data_ptr() == first_grad_ptr

    assert torch.allclose(lin_ip.weight.grad, lin_ref.weight.grad, rtol=1e-5, atol=1e-5)
    assert torch.allclose(emb_ip.weight.grad, emb_ref.weight.grad, rtol=1e-5, atol=1e-5)


def test_dpo_in_place_weight_grad_respects_post_accumulate_hooks():
    """Parameters with post-accumulate hooks fall back to autograd so hooks fire on every micro-batch."""
    torch.manual_seed(43)
    ids, _, labels = _make_batch(num_pairs=2, seq=10, vocab=23)
    head = nn.Linear(8, 23, bias=False)
    hook_calls = 0

    def hook(_p):
        nonlocal hook_calls
        hook_calls += 1

    handle = head.weight.register_post_accumulate_grad_hook(hook)
    try:
        for _ in range(2):
            h = torch.randn(4, 10, 8, requires_grad=True)
            ref_lp = token_logps(h.detach(), shift_labels(labels), head) - 0.1
            step = preference_step(h, labels, head, ref_lp, num_pairs=2, in_place_weight_grad=True)
            step.loss.backward()
        assert hook_calls == 2
    finally:
        handle.remove()


# ==============================================================================
# 3. Shared workspace reuse & zero redundant nonzero() / syncs
# ==============================================================================


@pytest.mark.parametrize("use_packed", [False, True])
def test_preference_step_reuses_single_workspace_and_releases(use_packed, monkeypatch):
    """Pass 1 and Pass 2 share ONE _FusedHeadWorkspace (single weight cast & logit buffer) and release it."""
    created: list[_FusedHeadWorkspace] = []
    orig_init = _FusedHeadWorkspace.__init__

    def tracked_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        created.append(self)

    monkeypatch.setattr(_FusedHeadWorkspace, "__init__", tracked_init)

    ids, mask, labels = _make_batch(num_pairs=2, seq=12, vocab=31)
    head = nn.Linear(12, 31, bias=False)
    packed = PackedPairs.build(ids, mask, labels, share=True) if use_packed else None
    h = torch.randn((1, packed.row.num_tokens, 12) if packed is not None else (4, 12, 12), requires_grad=True)
    ref_lp = torch.zeros(4, 12)

    step = preference_step(h, labels, head, ref_lp, num_pairs=2, packed=packed)
    step.loss.backward()

    assert len(created) == 1
    assert created[0].w_compute is None
    assert created[0].logit_buf is None
    assert created[0].loss_buf is None


@pytest.mark.parametrize("frozen_head", [False, True])
def test_precomputed_rows_eliminate_nonzero_calls(frozen_head, monkeypatch):
    """Passing precomputed `rows` to `reference_logps` + `preference_step` triggers ZERO `torch.nonzero` calls."""
    ids, mask, labels = _make_batch(num_pairs=2, seq=12, vocab=29)
    shifted = shift_labels(labels)
    rows = torch.nonzero(shifted.reshape(-1) != IGNORE_INDEX).flatten()

    head = nn.Linear(12, 29, bias=False)
    if frozen_head:
        head.weight.requires_grad_(False)
    h = torch.randn(4, 12, 12, requires_grad=True)

    nonzero_calls = 0
    orig_nonzero = torch.nonzero

    def tracked_nonzero(*args, **kwargs):
        nonlocal nonzero_calls
        nonzero_calls += 1
        return orig_nonzero(*args, **kwargs)

    monkeypatch.setattr(torch, "nonzero", tracked_nonzero)

    ref_lp = reference_logps(
        model := nn.Identity(),
        lambda _m, _ids, _mask: h.detach(),
        lambda _m: head,
        ids,
        None,
        labels,
        rows=rows,
    )
    step = preference_step(
        h,
        labels,
        head,
        ref_lp,
        num_pairs=2,
        sft_weight=0.2,
        chosen_token_denom=10.0,
        rows=rows,
    )
    step.loss.backward()
    assert nonzero_calls == 0

    # Without precomputed `rows`, `preference_step` still computes `nonzero` only ONCE (shared by Pass 1 & Pass 2)
    h2 = torch.randn(4, 12, 12, requires_grad=True)
    step2 = preference_step(h2, labels, head, ref_lp, num_pairs=2, sft_weight=0.2, chosen_token_denom=10.0)
    step2.loss.backward()
    assert nonzero_calls == 1
    _ = model


# ==============================================================================
# 4. Deferred DPO metrics (zero per-microbatch .tolist()/.item() syncs)
# ==============================================================================


@pytest.mark.parametrize("sft_weight", [0.0, 0.3])
@pytest.mark.parametrize("use_packed", [False, True])
def test_deferred_dpo_metrics_zero_sync_and_exact_parity(sft_weight, use_packed, monkeypatch):
    """`defer_metrics=True` avoids .tolist()/.item() on micro-batches and matches eager metrics identically."""
    torch.manual_seed(53)
    head = nn.Linear(12, 31, bias=False, dtype=torch.float64)
    ga_batches = [_make_batch(num_pairs=2 + mb, seq=12 + mb, vocab=31, seed=200 + mb) for mb in range(3)]
    total_pairs = sum(ids.shape[0] // 2 for ids, _, _ in ga_batches)
    total_chosen = sum(
        int((shift_labels(labels[: ids.shape[0] // 2]) != IGNORE_INDEX).sum().item()) for ids, _, labels in ga_batches
    )

    accum_eager: dict = {}
    accum_defer: dict = {}
    orig_tolist = torch.Tensor.tolist
    orig_item = torch.Tensor.item

    for ids, mask, labels in ga_batches:
        num_pairs = ids.shape[0] // 2
        local_chosen = int((shift_labels(labels[:num_pairs]) != IGNORE_INDEX).sum().item())
        packed = PackedPairs.build(ids, mask, labels, share=True) if use_packed else None
        h = torch.randn(
            (1, packed.row.num_tokens, 12) if packed is not None else (2 * num_pairs, ids.shape[1], 12),
            dtype=torch.float64,
            requires_grad=True,
        )
        ref_lp = (
            packed.token_logps(h.detach(), head)
            if packed is not None
            else token_logps(h.detach(), shift_labels(labels), head)
        ) - 0.05
        rows = None if packed is not None else torch.nonzero(shift_labels(labels).reshape(-1) != IGNORE_INDEX).flatten()

        # Eager metrics path
        s_eager = preference_step(
            h.detach().clone().requires_grad_(True),
            labels,
            head,
            ref_lp,
            num_pairs,
            sft_weight=sft_weight,
            pair_denom=total_pairs,
            chosen_token_denom=total_chosen,
            packed=packed,
            rows=rows,
            defer_metrics=False,
        )
        accumulate_dpo_metrics(accum_eager, s_eager, num_pairs, local_chosen)

        # Deferred metrics path: verify ZERO .tolist() / .item() calls
        syncs = 0

        def count_tolist(self, *args, **kwargs):
            nonlocal syncs
            syncs += 1
            return orig_tolist(self, *args, **kwargs)

        def count_item(self, *args, **kwargs):
            nonlocal syncs
            syncs += 1
            return orig_item(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "tolist", count_tolist)
        monkeypatch.setattr(torch.Tensor, "item", count_item)
        try:
            s_defer = preference_step(
                h.detach().clone().requires_grad_(True),
                labels,
                head,
                ref_lp,
                num_pairs,
                sft_weight=sft_weight,
                pair_denom=total_pairs,
                chosen_token_denom=total_chosen,
                packed=packed,
                rows=rows,
                defer_metrics=True,
            )
            accumulate_dpo_metrics(accum_defer, s_defer, num_pairs, local_chosen)
        finally:
            monkeypatch.setattr(torch.Tensor, "tolist", orig_tolist)
            monkeypatch.setattr(torch.Tensor, "item", orig_item)

        assert syncs == 0
        assert s_defer.deferred_metrics is not None
        assert ("dpo/forwarded_share" in s_defer.metrics) == use_packed

    m_eager = finalize_dpo_metrics(accum_eager, total_pairs, total_chosen, torch.device("cpu"))
    m_defer = finalize_dpo_metrics(accum_defer, total_pairs, total_chosen, torch.device("cpu"))
    assert m_eager.keys() == m_defer.keys()
    for k in m_eager:
        assert m_defer[k] == pytest.approx(m_eager[k], rel=1e-12, abs=1e-12), k


# ==============================================================================
# 5. PackedPairs.build(..., device=...) & sft_token_mask(..., shifted_labels_cpu=...)
# ==============================================================================


def test_packed_pairs_build_with_explicit_device_and_cpu_tensors():
    """`PackedPairs.build` accepts CPU tensors + explicit `device=` and matches default build identically."""
    ids, mask, labels = _make_batch(num_pairs=3, seq=16, vocab=47, seed=7)
    # Give each pair a shared prefix so tree packing actually shares tokens
    for p in range(3):
        ids[p + 3, :6] = ids[p, :6]
    p_default = PackedPairs.build(ids, mask, labels, share=True)
    p_explicit = PackedPairs.build(ids, mask, labels, share=True, device=torch.device("cpu"))

    assert p_explicit.row.num_tokens == p_default.row.num_tokens
    assert torch.equal(p_explicit.valid, p_default.valid)
    assert torch.equal(p_explicit.positions, p_default.positions)
    assert torch.equal(p_explicit.targets, p_default.targets)
    assert torch.equal(p_explicit.inverse, p_default.inverse)
    assert torch.equal(p_explicit.valid_flat, p_default.valid_flat)


def test_sft_token_mask_edits_uses_shifted_labels_cpu_without_device_copy(monkeypatch):
    """When `shifted_labels_cpu` is provided for `scope='edits'`, `shifted_labels.cpu()` is not called."""
    ids, _, labels = _make_batch(num_pairs=2, seq=14, vocab=47, seed=9)
    # Make rejected close to chosen so edits diff exercises partial mask
    labels[2] = labels[0].clone()
    labels[2, 7] = (labels[0, 7] + 1) % 47
    shifted = shift_labels(labels)
    expected = sft_token_mask(shifted, 2, scope="edits", window=1)

    orig_cpu = torch.Tensor.cpu
    cpu_calls = 0

    def tracked_cpu(self, *args, **kwargs):
        nonlocal cpu_calls
        cpu_calls += 1
        return orig_cpu(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", tracked_cpu)
    got = sft_token_mask(shifted, 2, scope="edits", window=1, shifted_labels_cpu=shifted)
    assert cpu_calls == 0
    assert torch.equal(got, expected)


# ==============================================================================
# 6. logits.py right-padded causal mask dropping (eliminates transformers sync)
# ==============================================================================


def test_is_right_padded_cases():
    assert is_right_padded(torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])) is True
    assert is_right_padded(torch.ones((2, 5), dtype=torch.long)) is True
    assert is_right_padded(torch.zeros((2, 5), dtype=torch.long)) is True
    assert is_right_padded(torch.ones((2, 1), dtype=torch.long)) is True
    assert is_right_padded(torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])) is False  # left-padded
    assert is_right_padded(torch.tensor([[1, 0, 1, 0], [1, 1, 1, 1]])) is False  # interior hole
    assert is_right_padded(torch.ones((2, 1, 4, 4), dtype=torch.bool)) is False  # 4D mask
    assert is_right_padded(None) is False


def test_final_hidden_states_drops_right_padded_cpu_mask_without_sdpa_bool_sync(monkeypatch):
    """Right-padded 2D CPU mask on causal SDPA Qwen2 triggers 0 Tensor.__bool__ calls inside transformers
    and matches explicit-mask hidden states exactly on all real tokens; left-padded masks are preserved."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen2ForCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (2, 16))
    right_mask = torch.ones((2, 16), dtype=torch.long)
    right_mask[0, 10:] = 0

    # Reference directly via backbone with explicit mask
    with torch.no_grad():
        ref_hidden = model.model(input_ids=ids, attention_mask=right_mask).last_hidden_state

    # Count Tensor.__bool__ inside transformers during final_hidden_states
    orig_bool = torch.Tensor.__bool__
    tf_bool_calls = 0

    def tracked_bool(self):
        nonlocal tf_bool_calls
        import traceback

        if any("transformers" in f.filename for f in traceback.extract_stack()[-6:-1]):
            tf_bool_calls += 1
        return orig_bool(self)

    monkeypatch.setattr(torch.Tensor, "__bool__", tracked_bool)
    with torch.no_grad():
        got_hidden = final_hidden_states(model, ids, right_mask)
    assert tf_bool_calls == 0
    assert torch.allclose(got_hidden[0, :10], ref_hidden[0, :10], atol=1e-6, rtol=1e-6)
    assert torch.allclose(got_hidden[1], ref_hidden[1], atol=1e-6, rtol=1e-6)

    # Left-padded mask MUST be preserved (real tokens cannot attend to left padding)
    monkeypatch.setattr(torch.Tensor, "__bool__", orig_bool)
    left_mask = torch.ones((2, 16), dtype=torch.long)
    left_mask[0, :5] = 0
    with torch.no_grad():
        ref_left = model.model(input_ids=ids, attention_mask=left_mask).last_hidden_state
        got_left = final_hidden_states(model, ids, left_mask)
    assert torch.allclose(got_left[0, 5:], ref_left[0, 5:], atol=1e-6, rtol=1e-6)
    # Sanity check: without the left mask the output would differ
    with torch.no_grad():
        no_mask_left = model.model(input_ids=ids, attention_mask=None).last_hidden_state
    assert (no_mask_left[0, 5:] - ref_left[0, 5:]).abs().max().item() > 1e-3
