"""CPU tests for 2-level Cascade tree attention, model-aware min_saved, hard budget invariants,
and packed ReferencePolicy / AdapterFreeReference."""

import random

import numpy as np
import pytest
import torch
import torch.nn as nn

from palingenesis.rl.adapters import PolicyAdapters
from palingenesis.rl.config import RLConfig
from palingenesis.rl.reference import AdapterFreeReference, ReferencePolicy
from palingenesis.rl.trajectory import Trajectory
from palingenesis.tree_packing import (
    TREE_MIN_SAVED,
    PackedRow,
    _cascade_math_attention,
    _compute_min_saved,
    _math_attention,
    _Trie,
    pack_amortized,
    plan,
    prepare_model,
)


def _tiny_qwen3(seed: int = 0, dtype=torch.float64):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    return Qwen3ForCausalLM(cfg).to(dtype).eval()


def _tiny_gdn(seed: int = 0, n_linear: int = 2, n_attn: int = 1, hidden: int = 32):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(seed)
    layer_types = ["linear_attention"] * n_linear + ["full_attention"] * n_attn
    cfg = Qwen3_5TextConfig(
        vocab_size=97,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        max_position_embeddings=512,
        attention_dropout=0.0,
    )
    return Qwen3_5ForCausalLM(cfg).eval()


# ── 1. Cascade layout & exact forward/backward parity ──────────────────────────


@pytest.mark.parametrize(
    "name,seqs",
    [
        (
            "single_group_grpo",
            [
                [1, 2, 3, 4, 5, 10, 11, 12],
                [1, 2, 3, 4, 5, 20, 21],
                [1, 2, 3, 4, 5, 30],  # 1-token leaf
                [1, 2, 3, 4, 5, 40, 41, 42, 43],
            ],
        ),
        (
            "multi_root_with_interleaved_childless",
            [
                [80, 81, 82],  # childless root before parent roots
                [1, 2, 3, 4, 10, 11],
                [1, 2, 3, 4, 12],  # 1-token leaf
                [90],  # 1-token childless root between parent roots
                [50, 51, 52, 60, 61, 62],
                [50, 51, 52, 70],  # 1-token leaf on second parent root
                [50, 51, 52, 71, 72],
                [95, 96],  # childless root after parent roots
            ],
        ),
        (
            "strict_prefix_and_single_token_root",
            [
                [7],
                [7, 8, 9],
                [7, 10],
                [20, 21, 22, 23],
                [20, 21],  # ends inside parent root
                [20, 21, 30],
            ],
        ),
        (
            "dpo_pairs_side_by_side",
            [
                [1, 2, 3, 4, 5, 6, 10, 11],
                [1, 2, 3, 4, 5, 6, 20, 21, 22],
                [30, 31, 32, 33, 40],
                [30, 31, 32, 33, 41, 42],
                [60, 61, 62],  # identical pair -> childless root
                [60, 61, 62],
            ],
        ),
    ],
)
@pytest.mark.parametrize("heads,kv_heads", [(4, 4), (4, 2), (6, 2)])
def test_cascade_math_attention_matches_full_mask_forward_and_backward(name, seqs, heads, kv_heads):
    row = PackedRow.build(seqs, share=True)
    assert len(row.levels) == 2 and row.cascade_eligible
    cu_seg, cu_q_c, cu_k_c, max_seg, max_q_c, max_k_c, n_root, n_parent_root = row.cascade_tensors("cpu")
    assert n_parent_root > 0 and n_parent_root <= n_root < row.num_tokens
    assert int(cu_k_c[-1]) == n_parent_root
    assert int(cu_q_c[-1]) == row.num_tokens - n_root
    assert int(cu_seg[-1]) == row.num_tokens
    assert max_seg >= 1 and max_q_c >= 1 and max_k_c >= 1

    # Verify every sequence still recovers identically after level-0 parent-first sorting
    for i, s in enumerate(seqs):
        pos = row.positions(i)
        assert row.tokens[pos].tolist() == s
        assert row.position_ids[pos].tolist() == list(range(len(s)))

    gen = torch.Generator().manual_seed(42)
    n, d, scale = row.num_tokens, 16, 0.25
    q0 = torch.randn(n, heads, d, generator=gen, dtype=torch.float64)
    k0 = torch.randn(n, kv_heads, d, generator=gen, dtype=torch.float64)
    v0 = torch.randn(n, kv_heads, d, generator=gen, dtype=torch.float64)
    dout = torch.randn(n, heads, d, generator=gen, dtype=torch.float64)

    q_c, k_c, v_c = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    out_c = _cascade_math_attention(q_c, k_c, v_c, row, scale)
    dq_c, dk_c, dv_c = torch.autograd.grad(out_c, (q_c, k_c, v_c), dout)

    q_m, k_m, v_m = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    out_m = _math_attention(q_m, k_m, v_m, row.attention_mask("cpu"), scale)
    dq_m, dk_m, dv_m = torch.autograd.grad(out_m, (q_m, k_m, v_m), dout)

    assert torch.allclose(out_c, out_m, atol=1e-12, rtol=1e-12), (name, (out_c - out_m).abs().max())
    assert torch.allclose(dq_c, dq_m, atol=1e-12, rtol=1e-12), (name, (dq_c - dq_m).abs().max())
    assert torch.allclose(dk_c, dk_m, atol=1e-12, rtol=1e-12), (name, (dk_c - dk_m).abs().max())
    assert torch.allclose(dv_c, dv_m, atol=1e-12, rtol=1e-12), (name, (dv_c - dv_m).abs().max())


def test_cascade_not_eligible_on_flat_and_three_level_trees():
    flat = PackedRow.build([[1, 2, 3], [4, 5, 6]], share=True)
    assert flat.flat and not flat.cascade_eligible

    deep = PackedRow.build(
        [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 7, 8], [1, 2, 9, 10]],
        share=True,
    )
    assert len(deep.levels) == 3 and not deep.cascade_eligible


def test_trie_two_level_tracking_matches_exact_layout_depth():
    """_Trie.two_level and _probe_impl's stays_two_level match len(PackedRow._layout(trie, 0).levels) <= 2."""
    rng = random.Random(17)
    for _ in range(50):
        seqs = []
        for _ in range(rng.randint(2, 10)):
            if seqs and rng.random() < 0.75:
                base = rng.choice(seqs)
                cut = rng.randint(1, len(base))
                seqs.append(base[:cut] + [rng.randrange(1, 5) for _ in range(rng.randint(0, 5))])
            else:
                seqs.append([rng.randrange(1, 5) for _ in range(rng.randint(1, 8))])
        arrays = [np.asarray(s, dtype=np.int64) for s in seqs]
        trie = _Trie(arrays, share=True)
        for i, arr in enumerate(arrays):
            _, _, predicted_two = trie._probe_impl(arr)
            trie.insert(i)
            assert trie.two_level == predicted_two
            row = PackedRow.build(seqs[: i + 1], share=True)
            assert trie.two_level == (len(row.levels) <= 2)


# ── 2. Cascade gather_budget exemption & hard row.num_tokens <= budget ─────────


def test_plan_cascade_exempts_two_level_trees_but_bounds_three_level_trees():
    rng = random.Random(7)
    prompt = [rng.randrange(1, 90) for _ in range(200)]
    seqs_2lvl = [prompt + [90 + i] + [rng.randrange(1, 90) for _ in range(9)] for i in range(16)]
    groups, trained = [0] * 16, [10] * 16

    # Without cascade: gather_budget=1500 splits the 16-completion group across multiple micro-batches
    bins_no_cascade = plan(seqs_2lvl, groups, trained, budget=600, share=True, gather_budget=1500, cascade=False)
    assert len(bins_no_cascade) > 1

    # With cascade=True: 2-level tree needs ZERO K/V gather -> whole group fits in 1 micro-batch!
    bins_cascade = plan(seqs_2lvl, groups, trained, budget=600, share=True, gather_budget=1500, cascade=True)
    assert len(bins_cascade) == 1 and sorted(bins_cascade[0]) == list(range(16))

    # 3-level tree (root=prompt, level-1=branch_a/branch_b, level-2=leaves): gather_budget STILL applies
    branch_a = prompt + [100, 101, 102, 103]
    branch_b = prompt + [200, 201, 202, 203]
    seqs_3lvl = [
        (branch_a if i < 8 else branch_b) + [110 + i] + [rng.randrange(1, 90) for _ in range(5)]
        for i in range(16)
    ]
    assert len(PackedRow.build(seqs_3lvl, share=True).levels) == 3
    bins_3lvl = plan(seqs_3lvl, groups, trained, budget=600, share=True, gather_budget=1500, cascade=True)
    assert len(bins_3lvl) > 1


@pytest.mark.parametrize("min_saved", [64, 512, 2048, 8192])
def test_plan_enforces_hard_budget_invariant_when_min_saved_unshares_nodes(min_saved):
    """Even when min_saved un-shares short shared prefixes (or flattens a bin), every multi-sequence bin
    returned by plan() strictly satisfies pack_amortized(..., min_saved=min_saved).num_tokens <= budget."""
    rng = random.Random(min_saved)
    seqs, groups, trained = [], [], []
    # Mix of short-prompt groups (un-shared at large min_saved), medium-prompt groups, and 3-level branches
    for g in range(8):
        p_len = rng.choice([25, 45, 90])
        prompt = [100 + g] + [rng.randrange(1, 90) for _ in range(p_len - 1)]
        for k in range(6):
            agreed = [91, 92, 93] if k < 3 else [94, 95]
            tail = agreed + [rng.randrange(1, 90) for _ in range(rng.randint(15, 35))]
            seqs.append(prompt + tail)
            groups.append(g)
            trained.append(len(tail))

    budget = 300
    bins = plan(seqs, groups, trained, budget, share=True, min_saved=min_saved)
    assert sorted(i for b in bins for i in b) == list(range(len(seqs)))
    for b in bins:
        row = pack_amortized([seqs[i] for i in b], share=True, min_saved=min_saved)
        if len(b) > 1:
            assert row.num_tokens <= budget, (min_saved, len(b), row.num_tokens, budget)
        assert sum(trained[i] for i in b) <= budget or len(b) == 1


# ── 3. Model-aware min_saved in PackingSupport ─────────────────────────────────


def test_model_aware_min_saved_for_pure_attention_and_hybrid_models():
    assert TREE_MIN_SAVED == 2048  # sanity check: default production cap

    # Pure-attention model (Qwen3): zero DeltaNet layers -> min_saved = 64
    qwen3 = _tiny_qwen3()
    support_attn = prepare_model(qwen3)
    assert len(support_attn.linear) == 0
    assert support_attn.min_saved == 64
    assert support_attn.cascade is False  # CPU

    # Hybrid DeltaNet model: min_saved > 64 when small, scales down with parameter count
    gdn = _tiny_gdn(n_linear=2, n_attn=1)
    support_gdn = prepare_model(gdn)
    assert len(support_gdn.linear) == 2
    assert support_gdn.min_saved == max(64, min(2048, round(2048 * (2 / 18) / 0.25)))

    # Verify scaling formula directly across simulated model scales (0.8B, 4B, 9B, 27B, MoE)
    class _StubModel(nn.Module):
        def __init__(self, n_params: int, config=None):
            super().__init__()
            self.w = nn.Parameter(torch.empty(n_params, device="meta"))
            self.config = config

    m_08b = _StubModel(int(0.8e9))
    m_4b = _StubModel(int(4.0e9))
    m_9b = _StubModel(int(9.0e9))
    m_27b = _StubModel(int(27.0e9))

    assert _compute_min_saved(m_08b, n_linear=0) == 64
    assert _compute_min_saved(m_08b, n_linear=18) == 2048
    ms_4b = _compute_min_saved(m_4b, n_linear=24)
    ms_9b = _compute_min_saved(m_9b, n_linear=24)
    ms_27b = _compute_min_saved(m_27b, n_linear=48)
    assert 64 < ms_27b < ms_9b < ms_4b < 2048

    # MoE hybrid model: uses active params, not total params
    class _MoECfg:
        num_experts = 64
        num_experts_per_tok = 8

    class _MoEStub(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _MoECfg()
            self.shared = nn.Parameter(torch.empty(int(1.0e9), device="meta"))
            self.experts_w = nn.Parameter(torch.empty(int(16.0e9), device="meta"))  # 16B * 8/64 = 2B active -> 3B total

    ms_moe = _compute_min_saved(_MoEStub(), n_linear=24)
    ms_dense_3b = _compute_min_saved(_StubModel(int(3.0e9)), n_linear=24)
    assert ms_moe == ms_dense_3b


# ── 4. Packed ReferencePolicy & AdapterFreeReference parity ───────────────────


def _make_trajectories(seed: int = 0) -> list[Trajectory]:
    rng = random.Random(seed)
    trajs = []
    for g in range(3):
        prompt = [rng.randrange(2, 90) for _ in range(rng.randint(24, 48))]
        for k in range(4):
            t = Trajectory({}, g, list(prompt), [])
            # Multi-turn: sampled tokens, non-trained context tokens, then more sampled tokens
            first = [rng.randrange(2, 90) for _ in range(rng.randint(4, 10))]
            t.append_generated(first, [-1.0] * len(first), 0)
            if k % 2 == 0:
                t.append_context([rng.randrange(2, 90) for _ in range(5)])
                second = [rng.randrange(2, 90) for _ in range(rng.randint(3, 9))]
                t.append_generated(second, [-1.0] * len(second), 0)
            trajs.append(t)
    # Include a trajectory with 0 trained tokens to test edge-case handling
    empty_mask = Trajectory({}, 99, [5, 6, 7, 8], [])
    empty_mask.append_context([9, 10, 11])
    trajs.append(empty_mask)
    return trajs


@pytest.mark.parametrize("packing", ["varlen", "tree"])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_packed_reference_policy_matches_padded_exactly(packing, temperature, monkeypatch):
    monkeypatch.setattr("palingenesis.tree_packing.TREE_MIN_SAVED", 8)
    model = _tiny_qwen3(seed=3, dtype=torch.float64)
    support = prepare_model(model)
    trajs = _make_trajectories(seed=5)

    padded_ref = ReferencePolicy.of(model, "cpu", pad_id=0, micro_tokens=128, temperature=temperature)
    packed_ref = ReferencePolicy.of(
        model,
        "cpu",
        pad_id=0,
        micro_tokens=128,
        temperature=temperature,
        packing=packing,
        packing_support=support,
    )

    want = padded_ref.logprobs(trajs)
    got = packed_ref.logprobs(trajs)
    assert set(got.keys()) == set(want.keys()) == {id(t) for t in trajs}
    for t in trajs:
        a, b = got[id(t)], want[id(t)]
        assert a.shape == b.shape
        if a.numel() > 0:
            assert torch.allclose(a, b, atol=1e-11, rtol=1e-11), (a - b).abs().max()

    # Empty input returns empty dict cleanly
    assert packed_ref.logprobs([]) == {}
    assert padded_ref.logprobs([]) == {}


def test_packed_adapter_free_reference_matches_padded_base_model(monkeypatch):
    monkeypatch.setattr("palingenesis.tree_packing.TREE_MIN_SAVED", 8)
    base = _tiny_qwen3(seed=11, dtype=torch.float64)
    model = _tiny_qwen3(seed=11, dtype=torch.float64)
    cfg = RLConfig()
    cfg.set("lora.rank", 4)
    cfg.set("lora.alpha", 8)
    cfg.set("lora.targets", ["q_proj", "v_proj"])
    adapters = PolicyAdapters(cfg)
    model = adapters.apply(model)
    # Perturb LoRA B weights so adapters actually change outputs when enabled
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.2)
    model.double().train()

    support = prepare_model(model)
    trajs = _make_trajectories(seed=9)

    # Reference against the untouched base model (padded)
    base_ref = ReferencePolicy.of(base, "cpu", pad_id=0, micro_tokens=160, temperature=0.8)
    want = base_ref.logprobs(trajs)

    # AdapterFreeReference with tree packing reuses policy's packing_support and disables adapters
    af_ref = AdapterFreeReference(
        model,
        adapters,
        "cpu",
        pad_id=0,
        micro_tokens=160,
        temperature=0.8,
        packing="tree",
        packing_support=support,
    )
    got = af_ref.logprobs(trajs)
    assert model.training  # training mode restored after eval()
    for t in trajs:
        a, b = got[id(t)], want[id(t)]
        assert a.shape == b.shape
        if a.numel() > 0:
            assert torch.allclose(a, b, atol=1e-11, rtol=1e-11), (a - b).abs().max()

    # Standalone ReferencePolicy from disk with packing="tree" prepares its own model automatically
    assert af_ref.packing_support is support


def test_standalone_reference_policy_prepares_packing_automatically(tmp_path, monkeypatch):
    monkeypatch.setattr("palingenesis.tree_packing.TREE_MIN_SAVED", 8)
    model = _tiny_qwen3(seed=21, dtype=torch.float32)
    ckpt = tmp_path / "ref_ckpt"
    model.save_pretrained(ckpt)

    padded_ref = ReferencePolicy(str(ckpt), "cpu", pad_id=0, micro_tokens=160, temperature=1.0, packing="padded")
    tree_ref = ReferencePolicy(str(ckpt), "cpu", pad_id=0, micro_tokens=160, temperature=1.0, packing="tree")
    assert padded_ref.packing_support is None
    assert tree_ref.packing_support is not None and len(tree_ref.packing_support.attention) == 2

    trajs = _make_trajectories(seed=13)
    want = padded_ref.logprobs(trajs)
    got = tree_ref.logprobs(trajs)
    for t in trajs:
        a, b = got[id(t)], want[id(t)]
        assert a.shape == b.shape
        if a.numel() > 0:
            assert torch.allclose(a, b, atol=2e-2, rtol=2e-2), (a - b).abs().max()
