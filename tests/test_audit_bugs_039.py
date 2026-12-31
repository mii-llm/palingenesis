"""Regression tests for bugs found and fixed during the 0.3.8+ deep engineering audit."""

from __future__ import annotations

import asyncio
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, "src")

torch = pytest.importorskip("torch")


def test_float_qat_latent_export_with_quantized_export_succeeds(tmp_path):
    """FloatQAT(export='latent', quantized_export='auto') must not crash during write_checkpoint."""
    from palingenesis.hooks import PluginContext
    from palingenesis.qat import FloatQAT

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = torch.nn.Linear(32, 32, bias=False)
            self.lm_head = torch.nn.Linear(32, 16, bias=False)

        def forward(self, x):
            return self.lm_head(self.w1(x))

    m = Tiny()
    plugin = FloatQAT(format="nvfp4", include=[".*"], export="latent", quantized_export="auto")
    ctx = PluginContext(config=SimpleNamespace(), device="cpu", rank=0, world_size=1)
    plugin.transform_model(m, ctx)

    state = {k: v.detach().clone() for k, v in m.state_dict().items() if not k.endswith("strength")}
    exported = plugin.export_state_dict(state, m, ctx)
    # _pending[key][0] must match what was actually exported (latent weight), not dequantized weight
    assert "w1.weight" in plugin._pending
    expected_on_disk, _ = plugin._pending["w1.weight"]
    assert torch.equal(expected_on_disk, exported["w1.weight"])


def test_float_qat_refreshes_cache_on_after_optimizer_step():
    """FloatQAT.on_after_optimizer_step must refresh cached _wq even when weight._version did not bump."""
    from palingenesis.hooks import PluginContext
    from palingenesis.qat import FloatQAT

    m = torch.nn.Sequential(torch.nn.Linear(32, 32, bias=False))
    plugin = FloatQAT(format="nvfp4", include=[".*"])
    ctx = PluginContext(config=SimpleNamespace(), device="cpu", rank=0, world_size=1, step=0)
    plugin.transform_model(m, ctx)
    plugin.on_train_start(m, ctx)
    plugin.on_forward_start(m, {}, ctx)
    qmod = next(iter(plugin.modules.values()))
    wq_before = qmod._wq.clone()

    # Simulate an in-place kernel update that does not increment _version (e.g., Triton fused optimizer)
    with torch.no_grad():
        qmod.weight.data.add_(0.5)
    plugin.on_after_optimizer_step(m, None, ctx)
    assert not torch.equal(qmod._wq, wq_before)


def test_dora_preserves_bf16_activation_dtype_and_mixed_dtype_lora_no_autocast():
    """DoRA must not promote full [B, S, out] activations to fp32; LoRALinear must not crash on mixed dtype."""
    from palingenesis.lora import LoRALinear

    base = torch.nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    dora = LoRALinear(base, rank=4, alpha=8.0, dora=True)
    x_bf16 = torch.randn(2, 8, 32, dtype=torch.bfloat16)
    y = dora(x_bf16)
    assert y.dtype == torch.bfloat16 and torch.isfinite(y).all()

    # Mixed dtype without autocast (e.g., fp32 norm output into bf16 LoRALinear)
    lora = LoRALinear(torch.nn.Linear(32, 64, bias=False, dtype=torch.bfloat16), rank=4, alpha=8.0, dora=False)
    x_fp32 = torch.randn(2, 8, 32, dtype=torch.float32)
    y2 = lora(x_fp32)
    assert y2.dtype == torch.bfloat16 and torch.isfinite(y2).all()


def test_fused_chunked_linear_ce_cpu_fp32_weight_bf16_hidden():
    """chunked_cross_entropy_loss must handle CPU fp32 head weight + bf16 hidden without NotImplementedError."""
    from palingenesis.loss import chunked_cross_entropy_loss

    torch.manual_seed(0)
    head = torch.nn.Linear(16, 32, bias=False, dtype=torch.float32)
    h = torch.randn(1, 8, 16, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, 32, (1, 8))
    loss = chunked_cross_entropy_loss(h, targets, head, global_valid_tokens=8.0)
    loss.backward()
    assert h.grad is not None and head.weight.grad is not None
    assert torch.isfinite(head.weight.grad).all()


def test_dpo_pair_batches_forwards_set_epoch():
    """PairBatches.set_epoch must propagate to the underlying PreferenceDataset."""
    from palingenesis.dpo import PairBatches

    class FakeDS:
        def __init__(self):
            self.epoch = 0

        def set_epoch(self, ep: int):
            self.epoch = ep

        def __iter__(self):
            return iter([])

    ds = FakeDS()
    pb = PairBatches(ds, budget=1024, collate=lambda x: x)
    pb.set_epoch(3)
    assert pb.epoch == 3
    assert ds.epoch == 3


def test_optim_llrd_no_embed_decay_and_sage_bf16_ema_moves():
    """LLRD must not weight-decay embeddings; SAGE s_ema must live in fp32 so bf16 EMA decays."""
    from palingenesis.optim import SAGE, _build_llrd_groups

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(16, 8)
            self.layers = torch.nn.ModuleList([torch.nn.Linear(8, 8)])
            self.lm_head = torch.nn.Linear(8, 16, bias=False)

    m = Toy()
    groups = _build_llrd_groups(m, lr=1e-4, weight_decay=0.1, decay=0.9)
    for g in groups:
        for p in g["params"]:
            if p is m.embed_tokens.weight:
                assert g["weight_decay"] == 0.0

    p = torch.nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16))
    opt = SAGE([p], lr=1e-3, beta1=0.9, beta2=0.99)
    p.grad = torch.ones_like(p)
    opt.step()
    assert opt.state[p]["s_ema"].dtype == torch.float32
    s1 = opt.state[p]["s_ema"].clone()
    p.grad = torch.zeros_like(p)
    opt.step()
    assert (opt.state[p]["s_ema"] < s1).all()


def test_rl_turn_rewards_no_1e6_explosion_on_tied_group():
    """Tied episode rewards with turn_rewards must not divide by eps=1e-6."""
    from palingenesis.rl.losses import assign_advantages
    from palingenesis.rl.trajectory import Trajectory

    t0 = Trajectory({}, 0, [1], [], tokens=[2, 3], mask=[True, True], logprobs=[-0.5, -0.5])
    t1 = Trajectory({}, 0, [1], [], tokens=[2, 3], mask=[True, True], logprobs=[-0.5, -0.5])
    t0.reward = t1.reward = 0.0
    t0.scored = t1.scored = True
    t0.turn_rewards = [-0.1]
    t1.turn_rewards = [0.0]

    for std_mode in ("group", "batch"):
        assign_advantages([[t0, t1]], std_mode)
        assert abs(t0.turn_advantages[0] - (-0.1)) < 1e-6
        assert t1.turn_advantages[0] == 0.0


def test_rl_stale_mask_excludes_stale_tokens_from_decoupled_and_gspo():
    """Stale tokens (~fresh) must not corrupt decoupled log_u or dilute GSPO seq_len."""
    from palingenesis.rl.config import RLLossConfig
    from palingenesis.rl.losses import policy_loss

    lp = torch.tensor([-1.0, -1.0, -10.0, -10.0], requires_grad=True)
    beh = torch.tensor([-1.0, -1.0, -1.0, -1.0])
    prox = torch.tensor([-1.0, -1.0, -50.0, -50.0])  # huge stale proximal mismatch that would overflow exp(40)
    adv = torch.tensor([1.0, 1.0, 1.0, 1.0])
    w = torch.ones(4)
    seq = torch.tensor([0, 0, 0, 0])
    seq_len = torch.tensor([4.0])
    fresh = torch.tensor([True, True, False, False])

    loss_d, stats_d = policy_loss(
        lp, beh, adv, w, seq, 1, seq_len, RLLossConfig(type="decoupled", seq_mask=0.0), proximal=prox, fresh=fresh
    )
    assert torch.isfinite(loss_d)
    assert float(stats_d["proximal_dev"]) == pytest.approx(0.0, abs=1e-6)
    assert float(stats_d["behaviour_capped"]) == 0.0

    # GSPO: 2 active tokens out of 4 -> seq_len denominator must be 2, not 4
    lp2 = torch.tensor([-1.0, -1.0, -1.0, -1.0], requires_grad=True)
    loss_g, _ = policy_loss(
        lp2, lp2.detach(), adv, w, seq, 1, seq_len, RLLossConfig(type="gspo", seq_mask=0.0), fresh=fresh
    )
    loss_g.backward()
    assert torch.allclose(lp2.grad[:2], torch.full((2,), -0.5))
    assert torch.allclose(lp2.grad[2:], torch.zeros(2))


def test_judge_reward_prefers_explicit_score_over_prose_fraction():
    """judge_reward must read 'Score: 2' instead of an incidental '1/2' fraction in the explanation."""
    from palingenesis.rl import rewards as rw

    orig_chat = rw._chat

    async def fake_chat(*args, **kwargs):
        return "The answer misses 1/2 of the proof steps and cites 05/2026.\nScore: 2"

    rw._chat = fake_chat
    try:
        val = asyncio.run(
            rw.judge_reward(
                prompt=[{"role": "user", "content": "Prove it"}],
                completion="...",
                url="http://unused",
                model="judge",
                max_score=10.0,
            )
        )
        assert val == pytest.approx(0.2)
    finally:
        rw._chat = orig_chat


def test_loops_view_subcommand_with_no_change_text_is_not_flagged():
    """A first-time read-only command='view' on a file mentioning 'nothing changed' is not a loop."""
    import json

    from palingenesis.audit.view import from_messages
    from palingenesis.loops import repeating_calls

    msgs = [
        {"role": "user", "content": "Inspect test.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "str_replace_based_edit_tool",
                        "arguments": json.dumps({"command": "view", "path": "test.py"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "assert 'nothing changed' in output"},
    ]
    t = from_messages(msgs)
    assert repeating_calls(t) == []


def test_seco_thread_local_active_isolation():
    """Concurrent threads must have isolated seco._ACTIVE and seco._BIASES dicts."""
    from palingenesis import seco

    seco._ACTIVE.clear()
    seco._ACTIVE[0] = ("main", 10, 8192)
    seen_in_worker = {}

    def worker():
        seen_in_worker["before"] = seco._ACTIVE.get(0)
        seco._ACTIVE[0] = ("worker", 20, 8192)
        seco._ACTIVE.clear()
        seen_in_worker["after_clear"] = seco._ACTIVE.get(0)

    th = threading.Thread(target=worker)
    th.start()
    th.join()
    assert seen_in_worker["before"] is None
    assert seen_in_worker["after_clear"] is None
    assert seco._ACTIVE.get(0) == ("main", 10, 8192)
    seco._ACTIVE.clear()


def test_merge_materialize_preserves_tied_head_under_stochastic_rounding(tmp_path):
    """materialize() with stochastic rounding must use embed_key as seed for tied lm_head."""
    from palingenesis.precision import cast_tensor

    w = torch.randn(32, 16, dtype=torch.float32)
    a = cast_tensor(w, torch.bfloat16, "stochastic", 42, "model.embed_tokens.weight")
    b = cast_tensor(w, torch.bfloat16, "stochastic", 42, "lm_head.weight")
    # Different names produce different stochastic rounding; using embed_key for both guarantees bit-equality.
    assert not torch.equal(a, b)
    c = cast_tensor(w, torch.bfloat16, "stochastic", 42, "model.embed_tokens.weight")
    assert torch.equal(a, c)


def test_sdk_opd_check_local_path_and_lora_dedup(tmp_path):
    """OPD.check(data=True) catches missing local paths with '/', and SFT(lora_rank=N) deduplicates LoRA."""
    import palingenesis as pgs

    opd = pgs.OPD(
        student="Qwen/Qwen2.5-0.5B-Instruct",
        overrides={
            "teachers.t.model": "Qwen/Qwen2.5-0.5B-Instruct",
            "sources.s.path": str(tmp_path / "does_not_exist.jsonl"),
        },
    )
    rep = opd.check(data=True)
    assert not rep.ok
    assert any("does not exist" in e for e in rep.errors)

    cfg = pgs.Config()
    cfg.model.name_or_path = "Qwen/Qwen2.5-0.5B-Instruct"
    cfg.plugins.custom = [{"class": "palingenesis.lora:LoRA", "args": {"rank": 8, "alpha": 16}}]
    sft = pgs.SFT(cfg, lora_rank=16)
    lora_entries = [e for e in sft.config.plugins.custom if "lora" in str(e).lower()]
    assert len(lora_entries) == 1
    assert lora_entries[0]["args"]["rank"] == 16


def test_distiller_dense_multi_source_eos_map_accumulates_logsumexp():
    """Multiple source EOS tokens mapped to the same target must accumulate via logsumexp, not overwrite."""
    from palingenesis.config import DistillConfig
    from palingenesis.distill.distiller import Distiller

    d = Distiller.__new__(Distiller)
    d.temperature = 1.0
    d.config = DistillConfig()
    z = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0]])  # 5 tokens, uniform log_p = -log(5)
    t_logits = torch.zeros(1, 3)
    teacher = SimpleNamespace(bridge=SimpleNamespace(shared_vocab_size=3, swap={3: 0, 4: 0}))
    _, lq, _ = d._dense(z, t_logits, teacher)
    # Token 0 should combine mass of tokens 0, 3, 4 -> 3/5
    assert torch.exp(lq[0, 0]).item() == pytest.approx(3.0 / 5.0, rel=1e-6)
    assert torch.exp(lq[0]).sum().item() == pytest.approx(1.0, rel=1e-6)


def test_config_validates_ga_ramp_needs_max_steps_and_cpu_offload_rejects_bnb():
    """Config.validate catches ga_ramp_start without max_steps and cpu_offload with bitsandbytes 8-bit optimizers."""
    from palingenesis.config import Config, ConfigError

    c1 = Config()
    c1.train.gradient_accumulation_steps = 8
    c1.train.ga_ramp_start = 2
    c1.train.max_steps = 0
    with pytest.raises(ConfigError, match="ga_ramp_start"):
        c1.validate()

    c2 = Config()
    c2.parallel.cpu_offload = True
    c2.train.optimizer = "lion8bit"
    with pytest.raises(ConfigError, match="lion8bit"):
        c2.validate()


def test_async_eval_finish_syncs_when_client_missing(tmp_path):
    """Under FSDP, AsyncEval.finish must agree on whether to iterate `named` so non-main ranks never hang."""
    from palingenesis.eval.async_eval import AsyncEval, RunInfo
    from palingenesis.eval.config import EvalTasksConfig

    spec = EvalTasksConfig(tasks=["gsm8k"], placement="async", transport="push", final=True, final_timeout_s=0)
    info = RunInfo(trainer="train", model="m", output_dir=str(tmp_path), every=10, total_steps=100)
    # Non-main rank sees agree(False) -> must NOT iterate `named` (which would block on FSDP gather)
    iterated = False

    def named():
        nonlocal iterated
        iterated = True
        yield "w", torch.zeros(1)

    ev = AsyncEval(spec, info, main=False, agree=lambda _flag: False)
    ev.finish(10, named=named())
    assert not iterated


def test_health_monitor_zero_intervals_disable_tier2_and_tier3():
    """HealthMonitor(tier2_every=0, tier3_every=0) must cleanly disable tier2/3 without ZeroDivisionError."""
    from palingenesis.health import HealthMonitor

    m = torch.nn.Linear(8, 8)
    hm = HealthMonitor(m, tier2_every=0, tier3_every=0)
    out = hm.on_step(1, m)
    assert isinstance(out, dict)
    assert hm.on_step(10, m) == out


def test_vllm_colocate_rollout_merges_engine_kwargs_without_duplicate_kwarg(monkeypatch):
    """Passing enforce_eager or max_num_seqs in engine_kwargs must override defaults, not raise TypeError."""
    import types

    from palingenesis.opd import rollout as rmod

    captured = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_vllm = types.SimpleNamespace(LLM=FakeLLM, SamplingParams=object)
    monkeypatch.setattr(rmod, "_import_vllm", lambda: fake_vllm)
    monkeypatch.setattr(rmod, "restore_native_configs", lambda: None)

    rmod.VLLMColocateRollout(
        model="dummy",
        stop_ids=(),
        gpu_memory_utilization=0.35,
        max_model_len=1024,
        enforce_eager=False,
        seed=0,
        sleep_mode=False,
        max_num_seqs=64,
        engine_kwargs={"enforce_eager": True, "max_num_seqs": 16},
    )
    assert captured["enforce_eager"] is True
    assert captured["max_num_seqs"] == 16
