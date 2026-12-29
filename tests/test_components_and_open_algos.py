"""Tests for Step 3: unified components resolver, open algorithm contracts, B4 schedules, E11 ctx.log, check_component."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
import torch

# --------------------------------------------------------------------------- 5.3 Unified components.py + CLI


def test_components_cli_and_lazy_import():
    """`pgs components --json` lists all extensible kinds without importing torch."""
    code = (
        "import sys, palingenesis.components as c\n"
        "rows = c.list_components()\n"
        "assert 'torch' not in sys.modules\n"
        "kinds = {r['kind'] for r in rows}\n"
        "assert {'rl_objectives', 'divergences', 'sandboxes', 'optimizers', 'token_gates', 'lr_schedules'} <= kinds\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    cli_res = subprocess.run(
        [sys.executable, "-m", "palingenesis.cli", "components", "--json"], capture_output=True, text=True
    )
    assert cli_res.returncode == 0, cli_res.stderr
    parsed = json.loads(cli_res.stdout)
    assert any(r["kind"] == "rl_objectives" and "masked_is" in r["builtins"] for r in parsed)


def test_components_resolver_supports_file_module_and_fuzzy_error(tmp_path):
    from palingenesis.components import ComponentError, resolve_component

    mod_file = tmp_path / "my_custom.py"
    mod_file.write_text("def my_div(lp, lq, mask, beta):\n    return (lp.exp() - lq.exp()).pow(2).sum(-1)\n")
    fn = resolve_component("divergences", f"{mod_file}:my_div")
    assert callable(fn)

    with pytest.raises(ComponentError, match="did you mean 'forward_kl'"):
        resolve_component("divergences", "forwrd_kl")


# --------------------------------------------------------------------------- 5.3 Open RL objectives (gradient parity!)


def test_open_rl_objectives_match_builtins_to_float32_rounding():
    """Rewriting masked_is, cispo (with/without floor), aspo, icepop, ipo, reinforce via TokenContext
    matches policy_loss gradients to float32 rounding and produces identical clip counts (Section 5.3)."""
    from palingenesis.rl.config import RLLossConfig
    from palingenesis.rl.losses import TokenContext, policy_loss

    def custom_masked_is(t: TokenContext):
        c = t.config
        clipped = ((t.advantage > 0) & (t.ratio > 1 + c.eps_high)) | ((t.advantage < 0) & (t.ratio < 1 - c.eps_low))
        return (~clipped).float() * t.ratio.clamp(max=c.is_cap), clipped

    def custom_cispo(t: TokenContext):
        c = t.config
        capped = t.ratio.clamp(max=c.is_cap)
        if c.is_floor > 0:
            neg_low = (t.advantage < 0) & (t.ratio < c.is_floor)
            return (~neg_low).float() * capped, (t.ratio > c.is_cap) | neg_low
        return capped, t.ratio > c.is_cap

    def custom_aspo(t: TokenContext):
        c = t.config
        inv = 1.0 / t.ratio.clamp(min=1e-6)
        lo, hi = 1.0 - c.eps_low, 1.0 + c.eps_high
        pos_w = inv.clamp(min=lo, max=hi)
        neg_low = (t.advantage < 0) & (t.ratio < lo)
        pos_clip = (t.advantage > 0) & ((inv < lo) | (inv > hi))
        clipped = pos_clip | neg_low | ((t.advantage < 0) & (t.ratio > c.is_cap))
        factor = torch.where(t.advantage > 0, pos_w, (~neg_low).float() * t.ratio.clamp(max=c.is_cap))
        return factor, clipped

    def custom_icepop(t: TokenContext):
        c = t.config
        clipped = (t.ratio < c.icepop_low) | (t.ratio > c.icepop_high)
        return (~clipped).float() * t.ratio, clipped

    def custom_ipo(t: TokenContext):
        c = t.config
        clipped = (t.p - t.q).abs() > c.ipo_eps
        return (~clipped).float() * t.ratio.clamp(max=c.is_cap), clipped

    def custom_reinforce(t: TokenContext):
        return torch.ones_like(t.ratio), torch.zeros_like(t.ratio, dtype=torch.bool)

    torch.manual_seed(7)
    b, t_len = 8, 64
    n = b * t_len
    lp0 = torch.randn(n)
    beh = lp0 + 0.3 * torch.randn(n)
    adv = torch.randn(n)
    w = torch.ones(n)
    seq = torch.arange(b).repeat_interleave(t_len)
    seq_len = torch.full((b,), float(t_len))

    cases = [
        ("masked_is", {}, custom_masked_is),
        ("cispo", {"is_floor": 0.0}, custom_cispo),
        ("cispo", {"is_floor": 0.8}, custom_cispo),
        ("aspo", {}, custom_aspo),
        ("icepop", {}, custom_icepop),
        ("ipo", {}, custom_ipo),
        ("reinforce", {}, custom_reinforce),
    ]
    for name, extra, custom_fn in cases:
        lp_a = lp0.clone().requires_grad_(True)
        lp_b = lp0.clone().requires_grad_(True)
        cfg_a = RLLossConfig(type=name, **extra)
        cfg_b = RLLossConfig(**extra)
        cfg_b.type = custom_fn
        loss_a, stats_a = policy_loss(lp_a, beh, adv, w, seq, b, seq_len, cfg_a)
        loss_b, stats_b = policy_loss(lp_b, beh, adv, w, seq, b, seq_len, cfg_b)
        loss_a.backward()
        loss_b.backward()
        rel_err = (lp_a.grad - lp_b.grad).abs().max() / lp_a.grad.abs().max().clamp(min=1e-12)
        assert float(rel_err) < 1e-6, f"{name} ({extra}): grad rel_err={float(rel_err)}"
        assert float(stats_a["clipped"]) == float(stats_b["clipped"]), f"{name} clip count mismatch"


# --------------------------------------------------------------------------- 5.3 Open divergences, sandboxes, optimizers, token gates


def test_open_divergences_sandboxes_optimizers_and_token_gates(tmp_path):
    import palingenesis as pgs
    from palingenesis.distill.losses import divergence
    from palingenesis.plugins import GateChunk, TokenGate, chunked_gated_loss
    from palingenesis.rl.sandbox import ExecJob, ExecResult

    # 1. Custom divergence loaded from file:attr
    div_file = tmp_path / "custom_div.py"
    div_file.write_text(
        "import torch\n"
        "def hellinger(lp, lq, mask, beta):\n"
        "    diff = (lp.exp().sqrt() - lq.exp().sqrt()).pow(2)\n"
        "    return 0.5 * (diff if mask is None else diff * mask).sum(-1)\n"
    )
    div_spec = f"{div_file}:hellinger"
    rep_div = pgs.testing.check_component(div_spec, "divergences")
    assert rep_div.ok, rep_div.errors
    cfg_kd = pgs.Config.from_dict(
        {
            "distill": {
                "enabled": True,
                "divergence": div_spec,
                "teachers": {"t": {"model": "org/teacher"}},
            }
        }
    )
    cfg_kd.validate()
    val = divergence(torch.log_softmax(torch.randn(3, 8), -1), torch.log_softmax(torch.randn(3, 8), -1), None, div_spec)
    assert val.shape == (3,) and torch.isfinite(val).all()

    # 2. Custom sandbox loaded from file:attr
    sb_file = tmp_path / "custom_sb.py"
    sb_file.write_text(
        "from palingenesis.rl.sandbox import ExecResult\n"
        "class ToySandbox:\n"
        "    def __init__(self, config):\n"
        "        self.closed = False\n"
        "    async def run(self, jobs):\n"
        "        return [ExecResult('ok', stdout=f'ran:{j.files}', exit_code=0) for j in jobs]\n"
        "    async def close(self):\n"
        "        self.closed = True\n"
    )
    sb_spec = f"{sb_file}:ToySandbox"
    rep_sb = pgs.testing.check_component(sb_spec, "sandboxes")
    assert rep_sb.ok, rep_sb.errors
    rl_cfg = pgs.RLConfig.from_dict(
        {"model": {"policy": "org/m"}, "data": {"dataset": "d.jsonl"}, "sandbox": {"backend": sb_spec}}
    )
    rl_cfg.validate(python_rewards=True)
    assert ExecJob and ExecResult

    # 3. Custom optimizer factory (named_params, config) -> Optimizer
    opt_file = tmp_path / "custom_opt.py"
    opt_file.write_text(
        "import torch\n"
        "def sgd_factory(named_params, cfg):\n"
        "    return torch.optim.SGD([p for _, p in named_params], lr=cfg['lr'], weight_decay=cfg['weight_decay'])\n"
    )
    opt_spec = f"{opt_file}:sgd_factory"
    rep_opt = pgs.testing.check_component(opt_spec, "optimizers")
    assert rep_opt.ok, rep_opt.errors
    sft_cfg = pgs.Config.from_dict({"train": {"optimizer": opt_spec}})
    sft_cfg.validate()

    # 4. Custom two-phase SFT TokenGate (prepare + finalize + gate)
    class MeanNormGate(TokenGate):
        def prepare(self, chunk: GateChunk, state: dict) -> None:
            w = torch.where(chunk.valid, chunk.p_t, torch.zeros_like(chunk.p_t))
            state["sum"] = state.get("sum", 0.0) + float(w.sum())
            state["n"] = state.get("n", 0) + int(chunk.valid.sum())

        def finalize(self, state: dict) -> float:
            return max(state["sum"] / max(state["n"], 1), 1e-6)

        def gate(self, chunk: GateChunk, mean_p: float) -> torch.Tensor:
            return chunk.p_t / mean_p

    rep_gate = pgs.testing.check_component(MeanNormGate(), "token_gates")
    assert rep_gate.ok, rep_gate.errors
    # Also 1-phase stateless gate callable
    rep_gate1 = pgs.testing.check_component(lambda c: c.p_t.clamp(min=0.1), "token_gates")
    assert rep_gate1.ok, rep_gate1.errors
    assert chunked_gated_loss is not None


# --------------------------------------------------------------------------- B4 Shared LR schedules


def test_b4_shared_lr_schedule_preserves_trainer_defaults_and_supports_custom():
    import palingenesis as pgs
    from palingenesis.optim import build_scheduler, lr_scale_at

    # SFT default: warmup step 0 -> 0.0; step 1 -> 1/warmup
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([p], lr=1e-4)
    sched = build_scheduler(opt, "cosine", num_steps=100, warmup_ratio=0.1, min_lr_ratio=0.1)
    assert sched.get_last_lr()[0] == pytest.approx(0.0)
    opt.step()
    sched.step()
    assert sched.get_last_lr()[0] == pytest.approx(1e-5)

    # RL / OPD default: warmup step 0 -> 1/warmup, cosine decays to 0.0
    assert lr_scale_at(0, 100, "cosine", warmup_steps=10, min_lr_ratio=0.0, warmup_first_step="one") == pytest.approx(
        0.1
    )
    assert lr_scale_at(100, 100, "cosine", warmup_steps=10, min_lr_ratio=0.0, warmup_first_step="one") == pytest.approx(
        0.0
    )

    # Custom LR schedule via check_component
    def linear_down(step: int, total: int) -> float:
        return max(0.0, 1.0 - step / max(total, 1))

    assert pgs.testing.check_component(linear_down, "lr_schedules").ok is True
    assert lr_scale_at(5, 10, linear_down) == pytest.approx(0.5)


# --------------------------------------------------------------------------- E11 Per-plugin ctx.log prefixing


def test_e11_plugin_ctx_log_keys_are_namespaced_and_never_clobber():
    from palingenesis.hooks import PluginContext, PluginManager, TrainerPlugin

    class PluginA(TrainerPlugin):
        name = "alpha"

        def on_forward_start(self, model, batch, ctx):
            ctx.log("scale", 1.5)

    class PluginB(TrainerPlugin):
        name = "beta"

        def on_forward_start(self, model, batch, ctx):
            ctx.log("scale", 2.5)

    pm = PluginManager([PluginA(), PluginB()], PluginContext(config=None))
    pm.on_forward_start(None, {})
    m = pm.metrics(None)
    assert m["plugins/alpha/scale"] == pytest.approx(1.5)
    assert m["plugins/beta/scale"] == pytest.approx(2.5)
    # Legacy key kept for first owner without silently overwriting alpha with beta
    assert m["scale"] == pytest.approx(1.5)


# --------------------------------------------------------------------------- 5.4 check_component catches bad user code


def test_check_component_catches_nan_shape_and_float_stats():
    import palingenesis as pgs

    # NaN at ratio=0 caught
    def bad_obj(t):
        return 1.0 / t.ratio  # explodes at ratio=0

    rep = pgs.testing.check_component(bad_obj, "rl_objectives")
    assert not rep.ok
    assert any("NaN or Inf" in e for e in rep.errors)

    # Whole-sequence objective returning Python float stat caught
    def bad_whole(lp, beh, adv, w, seq, n_seq, seq_len, cfg, **_kw):
        return -(w * adv * lp).sum(), {"clipped": 0.0}  # Python float hides sync!

    bad_whole.whole_sequence = True
    rep2 = pgs.testing.check_component(bad_whole, "rl_objectives")
    assert not rep2.ok
    assert any("0-d tensor" in e for e in rep2.errors)

    # Bad divergence that turns -1e30 into NaN caught
    def bad_div(lp, lq, mask, beta):
        return (lp - lq).sum(-1) * float("nan")

    rep3 = pgs.testing.check_component(bad_div, "divergences")
    assert not rep3.ok
    assert any("NaN/Inf" in e for e in rep3.errors)
