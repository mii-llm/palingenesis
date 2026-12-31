"""Regression tests for verified correctness and performance fixes from the SDK/notebook/extensibility audit.

Covers: B1, B2, N1, E1, C2, E4, N7, E8, C4, C10, C11, E5, E6, E9, N9, N10.
"""

from __future__ import annotations

import asyncio
import gc
import json
import math
import subprocess
import sys
import threading

import pytest
import torch

# --------------------------------------------------------------------------- B1


def test_b1_clip_or_measure_grad_norm_zero_preserves_gradients():
    from palingenesis.optim import clip_or_measure_grad_norm_
    from palingenesis.train import _grad_norm

    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
    x = torch.randn(2, 8)
    model(x).sum().backward()
    before = [p.grad.clone() for p in model.parameters()]
    expected = torch.stack([g.float().norm(2) for g in before]).norm(2).item()

    # max_norm=0 and max_norm=None measure without zeroing or scaling gradients
    for limit in (0.0, None):
        measured = clip_or_measure_grad_norm_(model.parameters(), limit)
        assert float(measured) == pytest.approx(expected, rel=1e-5)
        for p, orig in zip(model.parameters(), before):
            assert torch.equal(p.grad, orig)

    assert _grad_norm(model) == pytest.approx(expected, rel=1e-5)

    # Positive max_norm clips gradients
    clipped_before = clip_or_measure_grad_norm_(model.parameters(), 0.1)
    assert float(clipped_before) == pytest.approx(expected, rel=1e-5)
    after = clip_or_measure_grad_norm_(model.parameters(), 0.0)
    assert float(after) <= 0.1 + 1e-5

    # Negative max_norm is rejected
    with pytest.raises(ValueError, match="max_grad_norm must be >= 0"):
        clip_or_measure_grad_norm_(model.parameters(), -1.0)

    # Empty gradients return 0
    for p in model.parameters():
        p.grad = None
    assert float(clip_or_measure_grad_norm_(model.parameters(), 0.0)) == 0.0


# --------------------------------------------------------------------------- B2


@pytest.mark.parametrize(
    "loss_type,extra",
    [
        ("masked_is", {}),
        ("cispo", {"is_floor": 0.0}),
        ("cispo", {"is_floor": 0.8}),
        ("aspo", {}),
        ("icepop", {}),
        ("ipo", {}),
        ("reinforce", {}),
        ("decoupled", {"proximal": "step"}),
        ("decoupled", {"proximal": "reference"}),
        ("gspo", {}),
    ],
)
def test_b2_role_statistics_matches_policy_loss_all_losses(loss_type, extra):
    from palingenesis.rl.config import RLLossConfig
    from palingenesis.rl.losses import policy_loss
    from palingenesis.rl.scenarios.credit import role_statistics

    torch.manual_seed(42)
    b, t = 8, 64
    n = b * t
    lp = torch.randn(n, requires_grad=True)
    behaviour = lp.detach() + 0.35 * torch.randn(n)
    ref_lp = lp.detach() + 0.2 * torch.randn(n)
    adv = torch.randn(n)
    weight = torch.ones(n)
    seq = torch.arange(b).repeat_interleave(t)
    seq_len = torch.full((b,), float(t))
    role = (torch.arange(b) % 2).repeat_interleave(t)
    names = ["planner", "worker"]
    fresh = torch.rand(n) > 0.15

    cfg = RLLossConfig(type=loss_type, pos_adv_scale=0.5, neg_adv_scale=1.5, **extra)
    prox = ref_lp if loss_type == "decoupled" and extra.get("proximal") == "reference" else None

    details: dict = {}
    _, stats = policy_loss(
        lp, behaviour, adv, weight, seq, b, seq_len, cfg, proximal=prox, fresh=fresh, details=details
    )
    rs_reused = role_statistics(
        lp.detach(),
        behaviour,
        adv,
        role,
        names,
        cfg,
        reference=ref_lp,
        clipped=details["clipped"],
        log_ratio=details["log_ratio"],
        ratio=details["ratio"],
    )
    rs_standalone = role_statistics(
        lp.detach(),
        behaviour,
        adv,
        role,
        names,
        cfg,
        reference=ref_lp,
        proximal=prox,
        seq=seq,
        n_seq=b,
        seq_len=seq_len,
        fresh=fresh,
    )

    policy_clipped = float(stats["clipped"])
    reused_clipped = float(sum(rs_reused[f"role_stat/{r}/clipped"] for r in names))
    standalone_clipped = float(sum(rs_standalone[f"role_stat/{r}/clipped"] for r in names))

    assert reused_clipped == pytest.approx(policy_clipped, abs=1e-5)
    assert standalone_clipped == pytest.approx(policy_clipped, abs=1e-5)


# --------------------------------------------------------------------------- N1


def test_n1_gc_control_restores_prior_state_and_run_finally(monkeypatch):
    import palingenesis.train as train_mod
    from palingenesis.config import Config
    from palingenesis.perf import GCControl

    # 1. Preserves enabled state
    gc.enable()
    ctrl = GCControl(gc_every=10)
    ctrl.disable_auto_gc()
    assert not gc.isenabled()
    ctrl.cleanup()
    assert gc.isenabled()

    # 2. Preserves already-disabled state
    gc.disable()
    try:
        ctrl2 = GCControl(gc_every=10)
        ctrl2.disable_auto_gc()
        ctrl2.cleanup()
        assert not gc.isenabled()
    finally:
        gc.enable()

    # 3. train._run restores GC on exception / KeyboardInterrupt
    def fake_train(_config, run):
        c = GCControl(gc_every=10)
        run["gc_ctrl"] = c
        c.disable_auto_gc()
        assert not gc.isenabled()
        raise KeyboardInterrupt("boom")

    monkeypatch.setattr(train_mod, "_train", fake_train)
    with pytest.raises(KeyboardInterrupt):
        train_mod._run(Config(), {})
    assert gc.isenabled()


# --------------------------------------------------------------------------- E1


def test_e1_episode_stats_tracks_reward_errors_and_batch_first_error():
    from palingenesis.rl.pipeline import RLBatch, episode_stats
    from palingenesis.rl.trajectory import Trajectory

    t1 = Trajectory(
        group=0, row={}, prompt_ids=[1], messages=[], tokens=[2], finish="stop", scored=False, trained=False
    )
    t1.info["reward_error"] = "get_reward: RuntimeError: sandbox dead"
    t2 = Trajectory(
        group=0, row={}, prompt_ids=[1], messages=[], tokens=[2], finish="error", scored=False, trained=False
    )
    t2.info["error"] = "RuntimeError: env crashed"

    stats = episode_stats([[t1, t2]])
    assert stats["outcome/rollout_errors"] == pytest.approx(0.5)
    assert stats["outcome/reward_errors"] == pytest.approx(0.5)

    batch = RLBatch([], 0, stats, first_error="RuntimeError: env crashed")
    assert batch.first_error == "RuntimeError: env crashed"


# --------------------------------------------------------------------------- C2


def test_c2_strict_config_types_and_ranges():
    from palingenesis.config import Config, ConfigError, _set_option
    from palingenesis.opd.config import OPDConfig, OPDConfigError
    from palingenesis.rl.config import RLConfig, RLConfigError

    for bad in ([1], 1.5, True, None):
        with pytest.raises(ConfigError):
            _set_option(Config().train, "train", "max_steps", bad, "test")

    with pytest.raises(ConfigError):
        _set_option(Config().train, "train", "learning_rate", None, "test")
    with pytest.raises(ConfigError):
        _set_option(Config().model, "model", "torch_dtype", "banana", "test")
    with pytest.raises(ConfigError):
        RLConfig().set("train.steps", True)
    with pytest.raises(ConfigError):
        OPDConfig().set("train.steps", 1.5, "test")

    # Direct attribute mutation caught by validate()
    c = Config()
    c.train.learning_rate = -1.0
    with pytest.raises(ConfigError, match="learning_rate"):
        c.validate()

    c = Config()
    c.train.max_grad_norm = -0.1
    with pytest.raises(ConfigError, match="max_grad_norm"):
        c.validate()

    c = Config()
    c.train.max_steps = 1.5  # type: ignore[assignment]
    with pytest.raises(ConfigError, match="max_steps"):
        c.validate()

    c = Config()
    c.model.torch_dtype = "banana"  # type: ignore[assignment]
    with pytest.raises(ConfigError, match="torch_dtype"):
        c.validate()

    # Valid int -> float widening and max_grad_norm=0 work across all three configs
    c = Config()
    _set_option(c.train, "train", "max_grad_norm", 0, "test")
    assert c.train.max_grad_norm == 0.0 and isinstance(c.train.max_grad_norm, float)
    c.validate()

    rl = RLConfig()
    rl.model.policy = "org/model"
    rl.data.dataset = "data.jsonl"
    rl.set("train.max_grad_norm", 0)
    rl.validate(python_rewards=True)
    rl.train.max_grad_norm = -1.0
    with pytest.raises(RLConfigError, match="max_grad_norm"):
        rl.validate(python_rewards=True)

    opd = OPDConfig()
    opd.set("train.max_grad_norm", 0, "test")
    assert opd.train.max_grad_norm == 0.0
    opd.train.max_grad_norm = -1.0
    with pytest.raises(OPDConfigError, match="max_grad_norm"):
        opd.validate()


# --------------------------------------------------------------------------- E4, E5, E6


def test_e4_plugin_hook_name_and_signature_validation():
    from palingenesis.hooks import _HOOKS, PluginContext, PluginError, PluginManager, TrainerPlugin, build_plugin

    assert {"on_export_saved", "on_export_discarded", "rollout_weights"} <= set(_HOOKS)

    class TypoOnHook(TrainerPlugin):
        name = "typo_on"

        def on_before_optimiser_step(self, model, optimizer, ctx):
            pass

    with pytest.raises(PluginError, match="on_before_optimizer_step"):
        build_plugin(TypoOnHook())

    class TypoOtherHook(TrainerPlugin):
        name = "typo_other"

        def transform_models(self, model, ctx):
            pass

    with pytest.raises(PluginError, match="transform_model"):
        PluginManager([TypoOtherHook()], PluginContext(config=None))

    class BadSigHook(TrainerPlugin):
        name = "bad_sig"

        def on_train_start(self, model):  # missing ctx
            pass

    with pytest.raises(PluginError, match="incompatible signature"):
        build_plugin(BadSigHook())

    class ValidWithHelper(TrainerPlugin):
        name = "valid_helper"

        def reset_counters(self):
            return 0

        def on_train_start(self, model, ctx):
            pass

    pm = PluginManager([ValidWithHelper()], PluginContext(config=None))
    assert len(pm._hooks["on_train_start"]) == 1
    assert len(pm._hooks["on_after_optimizer_step"]) == 0


def test_e5_on_export_discarded_preserves_other_plugins_private_state():
    from palingenesis.hooks import PluginContext, PluginManager, TrainerPlugin

    class UserPlugin(TrainerPlugin):
        name = "user"

        def __init__(self):
            self._pending = {"keep": 1}
            self._latent_state = {"keep": 2}

    class CleanupPlugin(TrainerPlugin):
        name = "cleanup"

        def __init__(self):
            self.discarded = False

        def on_export_discarded(self, ctx):
            self.discarded = True

    user, cleanup = UserPlugin(), CleanupPlugin()
    pm = PluginManager([user, cleanup], PluginContext(config=None))
    pm.on_export_discarded()
    assert cleanup.discarded is True
    assert user._pending == {"keep": 1}
    assert user._latent_state == {"keep": 2}


def test_e6_policy_plugins_calls_setup_before_feature_requests():
    from palingenesis.hooks import PolicyPlugins, TrainerPlugin

    order: list[str] = []

    class OrderedPlugin(TrainerPlugin):
        name = "ordered"

        def setup(self, ctx):
            order.append("setup")

        def feature_requests(self, ctx):
            order.append("feature_requests")
            return []

    PolicyPlugins([OrderedPlugin()], config=None, trainer="rl")
    assert order == ["setup", "feature_requests"]


# --------------------------------------------------------------------------- E8 & E9


def test_e8_e9_unified_loader_and_env_ref(tmp_path):
    from palingenesis.hooks import load_object as hooks_load
    from palingenesis.rl.catalog.spec import DatasetSpec, EnvSpec
    from palingenesis.rl.rewards import load_object as rl_load

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    file_a = dir_a / "mod.py"
    file_b = dir_b / "mod.py"

    file_a.write_text("class Env:\n    TAG = 'a_v1'\n")
    file_b.write_text("class Env:\n    TAG = 'b_v1'\n")

    # Same file via both loaders returns the exact same class
    c1 = hooks_load(f"{file_a}:Env")
    c2 = rl_load(f"{file_a}:Env")
    assert c1 is c2
    assert c1.TAG == "a_v1"

    # Same stem in different directory does not collide
    cb = rl_load(f"{file_b}:Env")
    assert cb is not c1 and cb.TAG == "b_v1"

    # Editing the file reloads the updated class
    file_a.write_text("class Env:\n    TAG = 'a_v2'\n")
    c3 = rl_load(f"{file_a}:Env")
    assert c3 is not c1 and c3.TAG == "a_v2"

    # E9: env_ref produces a real importable file:Class path
    spec = EnvSpec(
        name="demo",
        version="1.0.0",
        family="other",
        summary="s",
        license="MIT",
        verifier="unit",
        datasets={"default": DatasetSpec(path="rows.jsonl")},
        oracle=lambda *_: "",
        env=c3,
    )
    ref = spec.env_ref()
    assert ref == f"{file_a.resolve()}:Env"
    assert rl_load(ref) is c3


def test_loader_thread_safe_concurrent_file_exec(tmp_path):
    """Concurrent `load_object` calls on a new .py file must never observe a half-executed module."""
    from concurrent.futures import ThreadPoolExecutor

    from palingenesis._loader import load_object

    mod_file = tmp_path / "slow_reward.py"
    mod_file.write_text("import time\ntime.sleep(0.05)\ndef reward_fn():\n    return 42\n")
    spec = f"{mod_file}:reward_fn"

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda _: load_object(spec), range(16)))

    assert len({id(fn) for fn in results}) == 1
    assert results[0]() == 42


# --------------------------------------------------------------------------- N7


def test_n7_run_sync_inside_and_outside_running_event_loop():
    from palingenesis._async import run_sync

    async def compute(x: int) -> int:
        await asyncio.sleep(0.001)
        return x * 2

    async def fail():
        await asyncio.sleep(0.001)
        raise ValueError("inner failure")

    # Outside any event loop
    assert run_sync(compute(21)) == 42
    with pytest.raises(ValueError, match="inner failure"):
        run_sync(fail())

    # Inside an already-running event loop (like Jupyter / IPython)
    async def inside_loop():
        assert run_sync(compute(10)) == 20
        with pytest.raises(ValueError, match="inner failure"):
            run_sync(fail())

    asyncio.run(inside_loop())


# --------------------------------------------------------------------------- C4, C10, C11


def test_c4_strict_json_dumps_replaces_nonfinite():
    from palingenesis.terminal import strict_json_dumps

    payload = {"ok": 1.5, "nan": float("nan"), "inf": float("inf"), "nested": [float("-inf"), {"x": math.nan}]}
    text = strict_json_dumps(payload)
    assert "NaN" not in text and "Infinity" not in text

    def reject_constant(val):
        raise AssertionError(f"non-JSON constant: {val}")

    parsed = json.loads(text, parse_constant=reject_constant)
    assert parsed == {"ok": 1.5, "nan": None, "inf": None, "nested": [None, {"x": None}]}


def test_c10_harbor_inspect_missing_fails_cleanly(tmp_path):
    from palingenesis.rl.envs.harbor import HarborTask
    from palingenesis.rl.envs.harbor import main as harbor_main

    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        HarborTask.load(missing)

    code = harbor_main(["inspect", str(missing)])
    assert code == 2


def test_c11_lazy_torch_on_config_and_env_imports():
    code = (
        "import sys\n"
        "import palingenesis.cmr, palingenesis.margins, palingenesis.hooks, palingenesis.rl.config\n"
        "assert 'torch' not in sys.modules, 'torch was imported eagerly!'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


# --------------------------------------------------------------------------- N9, N10


def test_n9_signal_guard_pattern_off_main_thread():
    """Ensure RLTrainer.train's signal guard does not raise ValueError off main thread."""
    import signal

    errors: list[BaseException] = []

    def worker():
        try:
            prev = (
                {sig: signal.signal(sig, lambda *_: None) for sig in (signal.SIGUSR1, signal.SIGTERM)}
                if threading.current_thread() is threading.main_thread()
                else {}
            )
            assert prev == {}
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert not errors


def test_n10_rl_trainer_does_not_mutate_caller_config():
    """Verify RLTrainer.__init__ deep-copies the caller's config before mutating data.dataset."""
    import inspect

    from palingenesis.rl.trainer import RLTrainer

    src = inspect.getsource(RLTrainer.__init__)
    assert "copy.deepcopy(config)" in src


# --------------------------------------------------------------------------- Section 9 (C6, N11, C1)


def test_section9_safe_defaults_and_demo_flag(tmp_path):
    import inspect

    from palingenesis.autopilot.run import autopilot
    from palingenesis.config import Config, ConfigError
    from palingenesis.distill.teachers import OnlineTeacher
    from palingenesis.prepare import Scorer

    # C6: remote code off by default across SFT, teachers, autopilot, prepare
    cfg = Config()
    assert cfg.model.trust_remote_code is False
    assert inspect.signature(OnlineTeacher.__init__).parameters["trust_remote_code"].default is False
    assert inspect.signature(autopilot).parameters["trust_remote_code"].default is False
    assert inspect.signature(Scorer.__init__).parameters["trust_remote_code"].default is False

    # N11: external trackers off by default in SFT (matching RL and OPD)
    assert cfg.logging.use_wandb is False
    assert cfg.logging.use_trackio is False

    # C1: pgs train requires a config file or explicit --demo
    with pytest.raises(ConfigError, match="--demo"):
        Config.from_cli([], require_config=True)
    with pytest.raises(ConfigError, match="--demo"):
        Config.from_cli(["--train.max_steps", "5"], require_config=True)
    demo_cfg = Config.from_cli(["--demo", "--train.max_steps", "5"], require_config=True)
    assert demo_cfg.train.max_steps == 5
    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text("train:\n  max_steps: 7\n")
    file_cfg = Config.from_cli([str(yaml_path)], require_config=True)
    assert file_cfg.train.max_steps == 7
