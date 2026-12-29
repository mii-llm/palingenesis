"""Tests for engineering optimizations & numerical fixes audited against TRL v1.21.0."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch


def test_tree_chain_decomposition_halves_kv_rows_and_partitions_tokens():
    """Heavy-path chain decomposition covers every token exactly once and cuts K/V rows ~2x on deep trees."""
    from palingenesis.tree_packing import PackedRow

    rng = np.random.default_rng(42)
    held = rng.integers(10, 10000, size=64, dtype=np.int64)
    seqs = []
    for _ in range(32):
        held = np.concatenate([held, rng.integers(10, 10000, size=32, dtype=np.int64)])
        ans = rng.integers(10, 10000, size=16, dtype=np.int64)
        reason = rng.integers(10, 10000, size=24, dtype=np.int64)
        seqs.append(np.concatenate([held, reason, ans]))
        held = np.concatenate([held, ans])

    row = PackedRow.build(seqs, share=True)
    q_idx, kv_idx, cu_q, cu_k, max_q, max_k = row.attention_chains("cpu")

    # Every packed token appears in q_idx exactly once (bijection)
    if q_idx is not None:
        assert sorted(q_idx.tolist()) == list(range(row.num_tokens))
    assert int(cu_q[-1]) == row.num_tokens
    assert int(cu_k[-1]) == len(kv_idx) == row.chain_gathered_tokens
    assert max_q > 0 and max_k >= max_q

    # Every chain's trailing Q tokens must match its K/V path suffix (bottom-right causal alignment invariant)
    q_order = list(range(row.num_tokens)) if q_idx is None else q_idx.tolist()
    kv_list = kv_idx.tolist()
    for i in range(len(cu_q) - 1):
        q_slice = q_order[int(cu_q[i]) : int(cu_q[i + 1])]
        k_slice = kv_list[int(cu_k[i]) : int(cu_k[i + 1])]
        assert len(k_slice) >= len(q_slice)
        assert k_slice[-len(q_slice) :] == q_slice

    # Deep 32-turn branching tree cuts gathered K/V rows nearly in half
    assert row.chain_gathered_tokens < row.gathered_tokens * 0.6


def test_rl_losses_nan_safe_on_overflowed_clipped_ratios():
    """Overflowed log_ratio (+100 -> exp=inf) on clipped tokens must yield 0.0, never 0.0 * inf = NaN."""
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.losses import policy_loss

    for kind in ("icepop", "decoupled", "gspo", "masked_is"):
        cfg = RLConfig().loss
        cfg.type = kind
        if kind == "decoupled":
            cfg.behaviour_weight = "mask"
        lp = torch.tensor([-0.5, -0.5, -0.5, -0.5], dtype=torch.float32, requires_grad=True)
        # Token 0 has log_ratio = +100.0 -> ratio = +inf (must be clipped cleanly to 0.0, not NaN!)
        behaviour = torch.tensor([-100.5, -0.5, -0.5, -0.5], dtype=torch.float32)
        adv = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float32)
        weight = torch.ones_like(lp)
        seq = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        seq_len = torch.tensor([2.0, 2.0], dtype=torch.float32)
        proximal = torch.tensor([-100.5, -0.5, -0.5, -0.5], dtype=torch.float32) if kind == "decoupled" else None

        loss, _stats = policy_loss(lp, behaviour, adv, weight, seq, 2, seq_len, cfg, proximal=proximal)
        assert torch.isfinite(loss), f"{kind} produced non-finite loss: {loss}"
        loss.backward()
        assert torch.isfinite(lp.grad).all(), f"{kind} produced non-finite grad: {lp.grad}"


def test_tied_group_rewards_produce_exact_zero_advantages():
    """Identical rewards like [0.3, 0.3, 0.3] must produce exact 0.0 advantages, not IEEE-754 rounding noise."""
    from palingenesis.rl.losses import assign_advantages

    for r_val in (0.3, 0.1, 1e6 + 0.3):
        group = [
            SimpleNamespace(scored=True, reward=r_val, advantage=99.0, turn_advantages=[], row={})
            for _ in range(3)
        ]
        assign_advantages([group], std="group", eps=1e-18, floor=0.0)
        assert all(t.advantage == 0.0 for t in group), [t.advantage for t in group]


def test_vllm_colocate_resets_mm_cache_on_weight_and_adapter_sync(monkeypatch):
    """VLLMColocateRollout resets both prefix cache and multimodal encoder cache on weight sync."""
    from palingenesis.opd.rollout import VLLMColocateRollout

    calls: list[str] = []

    class FakeLLM:
        def apply_model(self, fn):
            calls.append("apply_model")

        def reset_prefix_cache(self):
            calls.append("reset_prefix_cache")

        def reset_mm_cache(self):
            calls.append("reset_mm_cache")

    eng = object.__new__(VLLMColocateRollout)
    eng.llm = FakeLLM()
    eng.version = 0
    eng.track_tokens = False
    eng.update_weights([("w", torch.zeros(1))], version=1)
    assert calls == ["apply_model", "reset_prefix_cache", "reset_mm_cache"]
    assert eng.version == 1


def test_fused_chunked_linear_ce_is_compiler_disabled():
    """_fused_chunked_linear_ce must be marked torch.compiler.disable to avoid PyTorch 2.11 Dynamo slice bugs."""
    from palingenesis.loss import _fused_chunked_linear_ce

    assert getattr(_fused_chunked_linear_ce, "_torchdynamo_disable", False) is True
