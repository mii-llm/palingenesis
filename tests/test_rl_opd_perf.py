"""CPU-only unit tests for zero-sync, concurrent forking, indexed renorm, and fused RKL optimizations."""

from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from palingenesis.distill.config import DistillConfig, TeacherSpec
from palingenesis.distill.distiller import Distiller, TeacherRows, TeacherTargets
from palingenesis.logits import PostProcessedHead
from palingenesis.opd import fused_rkl
from palingenesis.opd.rollout import Candidates
from palingenesis.rl.config import RLConfig
from palingenesis.rl.losses import (
    LowPrecisionWeight,
    SamplerCandidates,
    _GatheredLogits,
    candidate_logits,
    sampled_logprobs,
)
from palingenesis.rl.pipeline import RLPipeline
from palingenesis.rl.trajectory import Trajectory

# ------------------------------------------------------------------ rl/losses.py


def test_sampler_candidates_all_present_skips_nonzero(monkeypatch):
    torch.manual_seed(0)
    n, v, h = 6, 32, 16
    weight = torch.randn(v, h, requires_grad=True)
    head = nn.Linear(h, v, bias=False)
    with torch.no_grad():
        head.weight.copy_(weight)
    hidden = torch.randn(n, h, requires_grad=True)

    rows = [([0, 3, 7, 11][: (i % 3) + 2], [-0.5, -1.2, -2.0, -3.0][: (i % 3) + 2]) for i in range(n)]
    parts = [Candidates.from_rows(rows)]
    sampler = SamplerCandidates.build(parts, requested=8, support=True, device="cpu")
    assert sampler.all_present is True

    targets = torch.tensor([r[0][0] for r in rows], dtype=torch.long)

    # Reference without all_present shortcut (all_present=None)
    sampler_ref = SamplerCandidates(
        sampler.ids, sampler.logprobs, sampler.support, sampler.complete, sampler.present, all_present=None
    )
    ref = sampled_logprobs(hidden, head, targets, sampler_ref, entropy=True, scale=1.25)

    # With all_present=True, forward must not invoke Tensor.nonzero at all.
    orig_nonzero = torch.Tensor.nonzero

    def forbid_nonzero(self, *args, **kwargs):
        raise AssertionError("sampled_logprobs called .nonzero() when sampler.all_present is True")

    monkeypatch.setattr(torch.Tensor, "nonzero", forbid_nonzero)
    got = sampled_logprobs(hidden, head, targets, sampler, entropy=True, scale=1.25)
    monkeypatch.setattr(torch.Tensor, "nonzero", orig_nonzero)

    torch.testing.assert_close(got.lp, ref.lp, atol=0, rtol=0)
    torch.testing.assert_close(got.entropy, ref.entropy, atol=0, rtol=0)
    torch.testing.assert_close(got.candidate_lp, ref.candidate_lp, atol=0, rtol=0)
    assert torch.equal(got.valid, ref.valid)

    # Mixed forced (0 candidates) + sampled sets all_present=False and matches reference.
    mixed_rows = [([], []), *rows[1:]]
    mixed = SamplerCandidates.build([Candidates.from_rows(mixed_rows)], requested=8, support=True, device="cpu")
    assert mixed.all_present is False
    out_mixed = sampled_logprobs(hidden, head, targets, mixed, entropy=True)
    assert not mixed.present[0] and mixed.present[1:].all()
    assert out_mixed.valid[0]

    # Empty batch is safe and sets all_present=True.
    empty = SamplerCandidates.build([], requested=8, support=True, device="cpu")
    assert empty.all_present is True
    out_empty = sampled_logprobs(hidden[:0], head, targets[:0], empty, entropy=True)
    assert out_empty.lp.shape == (0,) and out_empty.entropy.shape == (0,)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("sparse_pattern", ["heavy_pad", "dense", "all_zero", "token_zero_active"])
def test_gathered_logits_backward_parity_and_weight_dtype(dtype, sparse_pattern):
    torch.manual_seed(42)
    n, j, v, h = 12, 8, 25, 10
    hidden = torch.randn(n, h, dtype=dtype, requires_grad=True)
    weight = torch.randn(v, h, dtype=dtype, requires_grad=True)
    head = nn.Linear(h, v, bias=False)
    head.weight = nn.Parameter(weight.detach().clone())

    # Include repeated IDs and padded id=0 slots
    ids = torch.randint(1, v, (n, j))
    grad_z = torch.randn(n, j, dtype=torch.float64 if dtype == torch.float64 else torch.float32)
    if sparse_pattern == "heavy_pad":
        # 75% padded slots pointing to row 0 with zero gradient
        ids[:, 2:] = 0
        grad_z[:, 2:] = 0.0
        # Also simulate clipped RL tokens (entire rows zeroed)
        grad_z[::3, :] = 0.0
    elif sparse_pattern == "all_zero":
        ids[:, 1:] = 0
        grad_z.zero_()
    elif sparse_pattern == "token_zero_active":
        # Token 0 appears both as a REAL active candidate AND as padded zero-grad slots
        ids[:, 0] = 0
        ids[:, 4:] = 0
        grad_z[:, 4:] = 0.0

    # Reference computation via standard autograd in promoted compute dtype
    calc_dtype = torch.promote_types(dtype, torch.float32)
    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = head.weight.detach().clone().requires_grad_(True)
    z_ref = torch.bmm(w_ref[ids].to(calc_dtype), h_ref.to(calc_dtype).unsqueeze(-1)).squeeze(-1)
    gh_ref, gw_ref = torch.autograd.grad(z_ref, [h_ref, w_ref], grad_z.to(calc_dtype))

    # _GatheredLogits path (also test multi-slice by passing tiny rows=5)
    h_got = hidden.detach().clone().requires_grad_(True)
    w_got = head.weight.detach().clone().requires_grad_(True)
    w_low = LowPrecisionWeight().get(w_got)
    z_got = _GatheredLogits.apply(h_got, w_got, ids, w_low, 5)
    torch.testing.assert_close(z_got, z_ref)

    gh_got, gw_got = torch.autograd.grad(z_got, [h_got, w_got], grad_z.to(calc_dtype))
    assert gw_got.dtype == dtype
    assert gh_got.dtype == dtype

    atol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    rtol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(gh_got, gh_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(gw_got, gw_ref, atol=atol, rtol=rtol)

    if sparse_pattern == "heavy_pad":
        # Token 0 only occurred in padded zero-grad positions -> row 0 gradient is identically zero
        assert (gw_got[0] == 0).all()


def test_gathered_logits_frozen_head_and_frozen_hidden():
    torch.manual_seed(7)
    n, j, v, h = 6, 4, 20, 8
    ids = torch.randint(0, v, (n, j))
    head = nn.Linear(h, v, bias=False)
    head.weight.requires_grad_(False)
    hidden = torch.randn(n, h, requires_grad=True)
    out = candidate_logits(hidden, head, ids, scale=0.5)
    (gh,) = torch.autograd.grad(out.sum(), [hidden])
    ref = (hidden.detach() @ head.weight.T).gather(1, ids) * 0.5
    torch.testing.assert_close(out, ref)
    assert gh.shape == hidden.shape and gh.abs().sum() > 0

    head.weight.requires_grad_(True)
    hidden_frozen = torch.randn(n, h, requires_grad=False)
    out2 = candidate_logits(hidden_frozen, head, ids)
    (gw,) = torch.autograd.grad(out2.sum(), [head.weight])
    assert gw.shape == head.weight.shape and gw.abs().sum() > 0


# ------------------------------------------------------------------ rl/pipeline.py


def _failed_multiturn_trajectory(row_id: int, gid: int) -> Trajectory:
    prompt = [{"role": "user", "content": f"task {row_id}"}]
    traj = Trajectory(
        row={"messages": prompt, "id": row_id},
        group=gid,
        prompt_ids=[1, 2],
        messages=[
            *prompt,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "error"},
        ],
    )
    traj.scored = True
    traj.reward = 0.0
    traj.info["raw_reward"] = 0.0
    traj.info["prompt"] = prompt
    traj.info["timing"] = {"turns": [{"tools": [{"failed": False}]}, {"tools": [{"failed": True}]}]}
    return traj


def test_branch_from_errors_runs_multiple_forks_concurrently_and_in_order():
    cfg = RLConfig()
    cfg.rollout.branch_at_error = True
    cfg.rollout.branch_max_forks = 3
    cfg.rollout.branch_size = 2
    cfg.data.success_threshold = 0.5

    pipe = object.__new__(RLPipeline)
    pipe.config = cfg
    pipe.env_pool = None
    pipe.group_ids = iter(range(100, 120))

    active = 0
    peak_active = 0
    all_started = asyncio.Event()

    async def fake_episode(row, gid, temperature, training, skip=False, replay_prefix=None):
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        if active >= 6:  # 3 fork groups * 2 episodes each running concurrently
            all_started.set()
        await asyncio.wait_for(all_started.wait(), timeout=2.0)
        active -= 1
        t = Trajectory(row=dict(row), group=gid, prompt_ids=[1], messages=[])
        t.scored = True
        t.reward = 1.0
        return t, None

    async def fake_score(group, envs):
        return None

    pipe._episode = fake_episode  # type: ignore[method-assign]
    pipe._score = fake_score  # type: ignore[method-assign]

    group = [_failed_multiturn_trajectory(i, 1) for i in range(3)]
    fork_groups = asyncio.run(pipe._branch_from_errors(group, temperature=0.7))

    assert peak_active == 6
    assert len(fork_groups) == 3
    # Deterministic prefix order and group_id assignment preserved
    assert [fg[0].row["id"] for fg in fork_groups] == [0, 1, 2]
    assert [fg[0].group for fg in fork_groups] == [100, 101, 102]


def test_collect_submits_forks_into_in_flight_and_skips_when_full():
    async def _run():
        # Case 1: Fork runs concurrently with remaining in-flight primary group (does not block _collect serially).
        cfg = RLConfig()
        cfg.rollout.branch_at_error = True
        cfg.rollout.branch_max_forks = 1
        cfg.rollout.branch_size = 2
        cfg.rollout.group_size = 2
        cfg.rollout.max_refill = 2.0
        cfg.rollout.max_staleness = 0
        cfg.data.success_threshold = 0.5
        cfg.logging.dump_trajectories = 0
        cfg.logging.behavior_metrics = False

        pipe = object.__new__(RLPipeline)
        pipe.config = cfg
        pipe.env_pool = SimpleNamespace(release=lambda env: asyncio.sleep(0))
        pipe.carry = []
        pipe.continuing = set()
        pipe.drop_rate = 0.0
        pipe.batches = 0
        pipe.dropped = []
        pipe.allowance = None
        pipe.duet = None
        pipe.weights = SimpleNamespace(version=1)
        pipe.group_ids = iter(range(10, 50))
        pipe._metrics_executor = None

        draw_idx = iter(range(20))
        pipe.sampler = SimpleNamespace(draw=lambda ver: (next(draw_idx), {"id": ver}))

        primary1_done = asyncio.Event()
        fork_started = asyncio.Event()
        overlap_observed = False

        async def fake_group_tagged(index, row, temperature, n, training=True, revisit=False):
            if index == 0:
                # Finishes immediately with all-failed multi-turn trajectories -> triggers a fork
                return [_failed_multiturn_trajectory(0, 1), _failed_multiturn_trajectory(0, 1)]
            # Second primary waits until the fork has actually started running -> proves non-blocking submission!
            await asyncio.wait_for(fork_started.wait(), timeout=2.0)
            primary1_done.set()
            t0 = Trajectory(row={"id": index}, group=2, prompt_ids=[1], messages=[])
            t0.append_generated([3], [-0.1], 1)
            t0.scored, t0.reward = True, 1.0
            t1 = Trajectory(row={"id": index}, group=2, prompt_ids=[1], messages=[])
            t1.append_generated([4], [-0.1], 1)
            t1.scored, t1.reward = True, 0.0
            return [t0, t1]

        async def fake_episode(row, gid, temperature, training, skip=False, replay_prefix=None):
            nonlocal overlap_observed
            fork_started.set()
            await asyncio.wait_for(primary1_done.wait(), timeout=2.0)
            overlap_observed = True
            t = Trajectory(row=dict(row), group=gid, prompt_ids=[1], messages=[])
            t.append_generated([5], [-0.1], 1)
            t.scored = True
            t.reward = 1.0 if gid % 2 == 0 else 0.0
            return t, None

        async def fake_score(group, envs):
            # Make fork group informative (1.0 vs 0.0)
            if len(group) == 2:
                group[0].reward = 1.0
                group[1].reward = 0.0

        pipe._group_tagged = fake_group_tagged  # type: ignore[method-assign]
        pipe._episode = fake_episode  # type: ignore[method-assign]
        pipe._score = fake_score  # type: ignore[method-assign]
        pipe._group_stats = lambda ts: {}  # type: ignore[method-assign]
        pipe._outcome_stats = lambda gs: {}  # type: ignore[method-assign]

        kept, _ = await pipe._collect(target=2, temperature=0.7)
        assert overlap_observed, "Fork task did not overlap concurrently with in-flight primary group"
        assert len(kept) == 2

        # Case 2: Once kept reaches target (from an informative group in `done`), do NOT launch forks.
        fork_calls = 0
        pipe.carry = []
        pipe.continuing = set()
        pipe.drop_rate = 0.0
        draw_idx2 = iter(range(10))
        pipe.sampler = SimpleNamespace(draw=lambda ver: (next(draw_idx2), {"id": ver}))

        async def fake_group_full(index, row, temperature, n, training=True, revisit=False):
            # Informative group with one failed multi-turn trajectory + one passing trajectory
            t_fail = _failed_multiturn_trajectory(index, 1)
            t_fail.append_generated([3], [-0.1], 1)
            t_pass = Trajectory(row={"id": index}, group=1, prompt_ids=[1], messages=[])
            t_pass.append_generated([4], [-0.1], 1)
            t_pass.scored, t_pass.reward = True, 1.0
            t_pass.info["raw_reward"] = 1.0
            return [t_fail, t_pass]

        async def counting_episode(*args, **kwargs):
            nonlocal fork_calls
            fork_calls += 1
            return _failed_multiturn_trajectory(99, 99), None

        pipe._group_tagged = fake_group_full  # type: ignore[method-assign]
        pipe._episode = counting_episode  # type: ignore[method-assign]

        kept2, _ = await pipe._collect(target=1, temperature=0.7)
        assert len(kept2) == 1
        assert fork_calls == 0, f"Expected 0 forks once target reached, got {fork_calls}"

    asyncio.run(_run())


# ------------------------------------------------------------------ distill/distiller.py


class _DummyCache:
    def __init__(self, temperature: float = 1.0, k: int = 8):
        self.meta = SimpleNamespace(temperature=temperature)
        self.k = k


def _make_cached_targets(
    n: int,
    vocab: int,
    k: int,
    *,
    partial_cover: bool = False,
    all_covered: bool = False,
    include_gold_lp: bool = True,
    two_teachers: bool = False,
    seed: int = 0,
) -> tuple[TeacherTargets, dict[str, _DummyCache]]:
    g = torch.Generator().manual_seed(seed)
    rows = torch.arange(n, dtype=torch.long)
    gold = torch.randint(0, vocab, (n,), generator=g)
    token_weights = torch.rand(n, generator=g) + 0.1

    def build_teacher(name: str, weight: float, cover: torch.Tensor, flag: bool) -> TeacherRows:
        ids = torch.stack([torch.randperm(vocab, generator=g)[:k] for _ in range(n)])
        lp = F.log_softmax(torch.randn(n, k, generator=g), -1)
        if include_gold_lp:
            gold_lp = torch.randn(n, generator=g) - 5.0
            gold_lp[::3] = float("nan")  # mix known & unknown gold_lp
            # Force some rows to have gold already in top-k
            ids[0, 0] = gold[0]
        else:
            gold_lp = None
        return TeacherRows(name, weight, cover, ids=ids, lp=lp, gold_lp=gold_lp, all_covered=flag)

    cover_a = torch.ones(n, dtype=torch.bool)
    if partial_cover:
        cover_a[1::3] = False
    teachers = {"a": build_teacher("a", 1.0, cover_a, all_covered and not partial_cover)}
    caches = {"a": _DummyCache(temperature=1.5, k=k)}
    if two_teachers:
        cover_b = torch.ones(n, dtype=torch.bool)
        cover_b[::2] = False
        teachers["b"] = build_teacher("b", 2.5, cover_b, False)
        caches["b"] = _DummyCache(temperature=1.5, k=k)
    return TeacherTargets(rows=rows, gold=gold, token_weights=token_weights, teachers=teachers, seq_len=n), caches


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("post_proc", [None, (0.25, None), (1.0, 15.0)])
@pytest.mark.parametrize("divergence", ["forward_kl", "reverse_kl", "jsd", "tvd"])
@pytest.mark.parametrize("partial_cover", [False, True])
def test_distiller_indexed_renorm_matches_dense_chunked_exactly(bias, post_proc, divergence, partial_cover):
    torch.manual_seed(11)
    n, h, vocab, k = 10, 16, 128, 6  # (k + 1) * 4 = 28 < 128 -> indexed renorm triggers
    hidden = torch.randn(1, n, h)
    base_linear = nn.Linear(h, vocab, bias=bias)
    head_dense: nn.Module = base_linear
    if post_proc is not None:
        head_dense = PostProcessedHead(base_linear, post_proc[0], post_proc[1])

    # Deep copy head for indexed path
    base_idx = nn.Linear(h, vocab, bias=bias)
    with torch.no_grad():
        base_idx.weight.copy_(base_linear.weight)
        if bias:
            base_idx.bias.copy_(base_linear.bias)
    head_idx: nn.Module = base_idx if post_proc is None else PostProcessedHead(base_idx, post_proc[0], post_proc[1])

    targets, caches = _make_cached_targets(
        n, vocab, k, partial_cover=partial_cover, all_covered=not partial_cover, two_teachers=partial_cover, seed=5
    )
    cfg = DistillConfig(
        enabled=True,
        kd_weight=1.0,
        ce_weight=0.0,
        topk_mode="renorm",
        divergence=divergence,
        temperature=2.0,
        temperature_scale=True,
        rows_per_slice=4,
    )
    d_idx = Distiller(cfg, [], {}, caches)
    d_ref = Distiller(cfg, [], {}, caches)
    assert d_idx._can_indexed_renorm(targets, head_idx) is not None

    # Force reference through full chunked_rows_loss by attaching a no-op forward hook
    hook = head_dense.register_forward_hook(lambda m, inp, out: out)
    assert d_ref._can_indexed_renorm(targets, head_dense) is None

    # Ensure indexed path NEVER calls full head.forward (no [m, V] projection!)
    orig_forward = head_idx.forward

    def forbid_full_forward(*args, **kwargs):
        raise AssertionError("Indexed renorm path must not invoke full-vocab head.forward")

    head_idx.forward = forbid_full_forward  # type: ignore[method-assign]

    h_idx = hidden.clone().requires_grad_(True)
    h_ref = hidden.clone().requires_grad_(True)
    loss_idx, _ = d_idx.loss(h_idx, targets, head_idx, denom=float(n))
    loss_idx.backward()

    loss_ref, _ = d_ref.loss(h_ref, targets, head_dense, denom=float(n))
    loss_ref.backward()
    hook.remove()
    head_idx.forward = orig_forward  # type: ignore[method-assign]

    torch.testing.assert_close(loss_idx, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_idx.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(base_idx.weight.grad, base_linear.weight.grad, atol=1e-5, rtol=1e-5)
    if bias:
        torch.testing.assert_close(base_idx.bias.grad, base_linear.bias.grad, atol=1e-5, rtol=1e-5)

    m_idx = d_idx.pop_metrics()
    m_ref = d_ref.pop_metrics()
    assert "train/gold_ce" not in m_idx  # skipped full-vocab CE when ce_weight == 0
    for key in ("train/kd_loss", "train/kd_coverage", "train/kd/a"):
        assert m_idx[key] == pytest.approx(m_ref[key], rel=1e-5, abs=1e-6)


def test_distiller_indexed_renorm_guards_and_zero_sync(monkeypatch):
    torch.manual_seed(3)
    n, h, vocab, k = 8, 12, 128, 6
    hidden = torch.randn(1, n, h, requires_grad=True)
    head = nn.Linear(h, vocab, bias=False)
    targets, caches = _make_cached_targets(n, vocab, k, partial_cover=True, seed=9)

    # Guard 1: ce_weight > 0 falls back to full projection
    d_ce = Distiller(DistillConfig(enabled=True, kd_weight=1.0, ce_weight=0.5, topk_mode="renorm"), [], {}, caches)
    assert d_ce._can_indexed_renorm(targets, head) is None

    # Guard 2: topk_mode == "tail" falls back to full projection
    d_tail = Distiller(
        DistillConfig(enabled=True, kd_weight=1.0, ce_weight=0.0, topk_mode="tail", temperature=1.5), [], {}, caches
    )
    assert d_tail._can_indexed_renorm(targets, head) is None

    # Guard 3: custom wrapper module (non-Linear) falls back
    class WrappedHead(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.weight = inner.weight

        def forward(self, x):
            return self.inner(x)

    d_renorm = Distiller(DistillConfig(enabled=True, kd_weight=1.0, ce_weight=0.0, topk_mode="renorm"), [], {}, caches)
    assert d_renorm._can_indexed_renorm(targets, WrappedHead(head)) is None

    # Zero host syncs during Distiller.loss across BOTH indexed renorm AND full chunked tail paths!
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    orig_nonzero = torch.Tensor.nonzero

    def forbid(name):
        def _fn(self, *args, **kwargs):
            raise AssertionError(f"Unexpected host sync Tensor.{name}() during Distiller.loss")

        return _fn

    for distiller in (d_renorm, d_tail):
        head.zero_grad(set_to_none=True)
        h_in = hidden.detach().clone().requires_grad_(True)
        monkeypatch.setattr(torch.Tensor, "item", forbid("item"))
        monkeypatch.setattr(torch.Tensor, "tolist", forbid("tolist"))
        monkeypatch.setattr(torch.Tensor, "nonzero", forbid("nonzero"))
        try:
            loss, _ = distiller.loss(h_in, targets, head, denom=float(n))
        finally:
            monkeypatch.setattr(torch.Tensor, "item", orig_item)
            monkeypatch.setattr(torch.Tensor, "tolist", orig_tolist)
            monkeypatch.setattr(torch.Tensor, "nonzero", orig_nonzero)
        loss.backward()
        metrics = distiller.pop_metrics()
        assert metrics["train/kd_loss"] >= 0.0
        assert 0.0 < metrics["train/kd_coverage"] <= 1.0


def test_distiller_empty_rows_and_bf16_indexed_renorm():
    torch.manual_seed(0)
    n, h, vocab, k = 6, 16, 128, 6
    head = nn.Linear(h, vocab, bias=False, dtype=torch.bfloat16)
    targets, caches = _make_cached_targets(n, vocab, k, all_covered=True, seed=2)
    cfg = DistillConfig(enabled=True, kd_weight=1.0, ce_weight=0.0, topk_mode="renorm", temperature=1.5)
    d = Distiller(cfg, [], {}, caches)

    # bf16 forward & backward
    hidden = torch.randn(1, n, h, dtype=torch.bfloat16, requires_grad=True)
    loss, _ = d.loss(hidden, targets, head, denom=float(n))
    loss.backward()
    assert torch.isfinite(loss) and hidden.grad is not None and head.weight.grad is not None
    assert head.weight.grad.dtype == torch.bfloat16

    # Empty rows (n == 0)
    empty = targets.subset(torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))
    hidden2 = torch.randn(1, n, h, dtype=torch.bfloat16, requires_grad=True)
    loss_empty, _ = d.loss(hidden2, empty, head, denom=1.0)
    loss_empty.backward()
    assert float(loss_empty.detach()) == 0.0
    assert hidden2.grad is not None and (hidden2.grad == 0).all()


def test_distiller_online_all_covered_skips_nonzero_and_missing_sync(monkeypatch):
    torch.manual_seed(1)
    n, h, vocab = 6, 8, 24
    head = nn.Linear(h, vocab, bias=False)
    t_head = nn.Linear(h, vocab, bias=False)

    class _FakeTeacher:
        def __init__(self):
            self.spec = TeacherSpec(name="t", model="dummy")
            self.bridge = SimpleNamespace(shared_vocab_size=vocab, swap={})

        def hidden_states(self, ids, kwargs, compute_dtype, autocast):
            return torch.randn(ids.shape[0], ids.shape[1], h)

        def logits(self, th):
            return t_head(th)

    cfg = DistillConfig(enabled=True, kd_weight=1.0, ce_weight=0.5, missing="error", rows_per_slice=3)
    teacher = _FakeTeacher()
    d = Distiller(cfg, [teacher.spec], {"t": teacher}, {})

    ids = torch.randint(0, vocab, (1, n))
    labels = ids.clone()
    targets = d.targets({}, ids, labels, {"attention_mask": None})
    assert targets.teachers["t"].all_covered is True

    # No host syncs during Distiller.loss for all-covered online teacher
    orig_item, orig_tolist, orig_nonzero = torch.Tensor.item, torch.Tensor.tolist, torch.Tensor.nonzero
    monkeypatch.setattr(torch.Tensor, "item", lambda self: (_ for _ in ()).throw(AssertionError("item")))
    monkeypatch.setattr(torch.Tensor, "tolist", lambda self: (_ for _ in ()).throw(AssertionError("tolist")))
    monkeypatch.setattr(torch.Tensor, "nonzero", lambda self, *a, **kw: (_ for _ in ()).throw(AssertionError("nz")))
    hidden = torch.randn(1, n, h, requires_grad=True)
    try:
        loss, _ = d.loss(hidden, targets, head, denom=float(n))
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)
        monkeypatch.setattr(torch.Tensor, "tolist", orig_tolist)
        monkeypatch.setattr(torch.Tensor, "nonzero", orig_nonzero)
    loss.backward()
    m = d.pop_metrics()
    assert m["train/kd_coverage"] == pytest.approx(1.0)
    assert m["train/gold_ce"] > 0.0 and m["train/kd_loss"] >= 0.0


# ------------------------------------------------------------------ opd/fused_rkl.py


def _per_lane_online_stats_sim(
    zs: torch.Tensor,
    zt: torch.Tensor,
    targets: torch.Tensor,
    n_shared: int,
    student: fused_rkl.Head,
    teacher: fused_rkl.Head,
    block: int,
) -> torch.Tensor:
    """Exact PyTorch simulation of `_stats_kernel`'s vectorized per-lane online reduction + exp2."""
    log2e = 1.4426950408889634
    rows, v_s = zs.shape
    v_t = zt.shape[1]
    v_max = max(v_s, v_t)
    out = torch.empty((rows, 5), dtype=torch.float32)

    def transform(z: torch.Tensor, valid: torch.Tensor, head: fused_rkl.Head) -> torch.Tensor:
        y = z * head.multiplier
        if head.softcap > 0:
            y = head.softcap * torch.tanh(y / head.softcap)
        return torch.where(valid, y, torch.tensor(-float("inf"), dtype=torch.float32))

    for r in range(rows):
        m_s = torch.full((block,), -float("inf"), dtype=torch.float32)
        l_s = torch.zeros((block,), dtype=torch.float32)
        m_t = torch.full((block,), -float("inf"), dtype=torch.float32)
        l_t = torch.zeros((block,), dtype=torch.float32)
        a = torch.zeros((block,), dtype=torch.float32)
        b = torch.zeros((block,), dtype=torch.float32)
        for start in range(0, v_max, block):
            cols = start + torch.arange(block)
            valid_s = cols < v_s
            valid_t = cols < v_t
            zs_blk = torch.where(valid_s, zs[r, cols.clamp(max=max(v_s - 1, 0))], torch.zeros(block))
            zt_blk = torch.where(valid_t, zt[r, cols.clamp(max=max(v_t - 1, 0))], torch.zeros(block))
            ys = transform(zs_blk, valid_s, student)
            yt = transform(zt_blk, valid_t, teacher)
            new_m_s = torch.maximum(m_s, ys)
            scale_s = torch.where(m_s > -float("inf"), torch.exp2((m_s - new_m_s) * log2e), torch.zeros_like(m_s))
            e_s = torch.where(ys > -float("inf"), torch.exp2((ys - new_m_s) * log2e), torch.zeros_like(ys))
            shared = (cols < n_shared) & (ys > -float("inf")) & (yt > -float("inf"))
            l_s = l_s * scale_s + e_s
            a = a * scale_s + torch.where(shared, e_s * (ys - yt), torch.zeros_like(e_s))
            b = b * scale_s + torch.where(shared, e_s, torch.zeros_like(e_s))
            m_s = new_m_s

            new_m_t = torch.maximum(m_t, yt)
            scale_t = torch.where(m_t > -float("inf"), torch.exp2((m_t - new_m_t) * log2e), torch.zeros_like(m_t))
            e_t = torch.where(yt > -float("inf"), torch.exp2((yt - new_m_t) * log2e), torch.zeros_like(yt))
            l_t = l_t * scale_t + e_t
            m_t = new_m_t

        row_m_s = m_s.max()
        final_scale_s = torch.where(m_s > -float("inf"), torch.exp2((m_s - row_m_s) * log2e), torch.zeros_like(m_s))
        row_l_s = (l_s * final_scale_s).sum()
        row_a = (a * final_scale_s).sum()
        row_b = (b * final_scale_s).sum()

        row_m_t = m_t.max()
        final_scale_t = torch.where(m_t > -float("inf"), torch.exp2((m_t - row_m_t) * log2e), torch.zeros_like(m_t))
        row_l_t = (l_t * final_scale_t).sum()

        lse_s = row_m_s + torch.log(row_l_s)
        lse_t = row_m_t + torch.log(row_l_t)
        mass = row_b / row_l_s
        kl = row_a / row_l_s + mass * (lse_t - lse_s)
        tgt = int(targets[r].item())
        ys_t = transform(zs[r, tgt : tgt + 1], torch.tensor([True]), student)[0]
        yt_t = transform(zt[r, tgt : tgt + 1], torch.tensor([True]), teacher)[0]
        k1 = (ys_t - lse_s) - (yt_t - lse_t)
        out[r] = torch.stack([lse_s, lse_t, kl, mass, k1])
    return out


@pytest.mark.parametrize(
    "v_s, v_t, n_shared, block, transforms",
    [
        (7, 7, 7, 16, ((1.0, 0.0), (1.0, 0.0))),  # v_s < BLOCK (many -inf lanes)
        (11, 25, 11, 16, ((1.0, 0.0), (1.0, 0.0))),  # v_s < BLOCK < v_t
        (37, 13, 10, 16, ((0.25, 0.0), (0.5, 0.0))),  # v_t < BLOCK < v_s, n_shared < v_t
        (50, 50, 0, 16, ((1.0, 0.0), (1.0, 0.0))),  # n_shared == 0
        (65, 65, 65, 16, ((1.0, 3.0), (1.3, 2.5))),  # softcap on both sides
    ],
)
def test_fused_rkl_per_lane_online_algorithm_edge_cases(v_s, v_t, n_shared, block, transforms):
    torch.manual_seed(123)
    rows = 5
    (m_s, c_s), (m_t, c_t) = transforms
    student = fused_rkl.Head(None, m_s, c_s)
    teacher = fused_rkl.Head(None, m_t, c_t)
    zs = torch.randn(rows, v_s, dtype=torch.float32) * 4.0
    zt = torch.randn(rows, v_t, dtype=torch.float32) * 4.0
    # Extreme logits on row 1 (large negative) and row 2 (large positive)
    zs[1] -= 1000.0
    zt[1] -= 1000.0
    zs[2] += 80.0
    zt[2] += 80.0
    targets = torch.randint(0, min(v_s, v_t), (rows,))
    weights = torch.rand(rows, dtype=torch.float32)

    got = _per_lane_online_stats_sim(zs, zt, targets, n_shared, student, teacher, block)
    ref, _ = fused_rkl._slice_torch(
        zs.double(), zt.double(), targets, weights.double(), n_shared, None, student, teacher
    )

    assert torch.isfinite(got).all()
    torch.testing.assert_close(got.double(), ref, rtol=1e-5, atol=2e-5)
    if n_shared == 0:
        assert (got[:, 2] == 0).all() and (got[:, 3] == 0).all()


def test_fused_rkl_triton_kernels_have_single_final_reduction_and_exp2():
    if fused_rkl.triton is None:
        pytest.skip("triton not installed")
    stats_src = inspect.getsource(fused_rkl._stats_kernel.fn)
    grad_src = inspect.getsource(fused_rkl._grad_kernel.fn)
    # Loop body must not call tl.max or tl.sum; reductions happen only once after the loop
    loop_part, after_loop = stats_src.split("row_m_s = tl.max(m_s, 0)", 1)
    assert "tl.max(" not in loop_part
    assert "tl.sum(" not in loop_part
    assert "tl.math.exp2" in loop_part and "tl.math.exp2" in after_loop
    assert "LOG2E" in stats_src
    assert "tl.math.exp2" in grad_src and "LOG2E" in grad_src
