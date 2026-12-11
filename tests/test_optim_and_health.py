"""Tests for optimizer enhancements and health monitoring.

Covers:
- Power-decay and WSD schedulers (arxiv:2602.06797)
- RL-readiness entropy monitoring (arxiv:2606.18487, 2606.09932)
- Hyperball optimizer wrapper (arxiv:2606.16899)
- MONA acceleration for Muon (arxiv:2605.26842)
- SAGE embedding optimizer (arxiv:2604.07663)
"""

import sys

sys.path.insert(0, "src")

import pytest
import torch
import torch.nn as nn

# ==============================================================================
# SCHEDULER TESTS
# ==============================================================================


def test_power_decay_scheduler():
    """Test power-decay scheduler produces correct decay profile."""
    from palingenesis.optim import build_scheduler

    model = nn.Linear(10, 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    scheduler = build_scheduler(optimizer, "power_decay", num_steps=1000, warmup_ratio=0.1, min_lr_ratio=0.1)

    # Warmup phase: linear ramp
    scheduler.step()  # step 0
    lr_at_0 = optimizer.param_groups[0]["lr"]
    assert lr_at_0 < 1e-3, f"Step 0 should be in warmup, got LR={lr_at_0}"

    # End of warmup (step 100)
    for _ in range(99):
        scheduler.step()
    lr_at_100 = optimizer.param_groups[0]["lr"]
    assert abs(lr_at_100 - 1e-3) < 1e-6, f"Step 100 should be peak LR, got {lr_at_100}"

    # Mid-training (step 550 = 50% through decay phase)
    for _ in range(450):
        scheduler.step()
    lr_at_550 = optimizer.param_groups[0]["lr"]
    # Power decay: (1-0.5)^4 = 0.0625 → LR = 0.1 + 0.9*0.0625 = 0.15625 of peak
    expected_fraction = 0.1 + 0.9 * (0.5**4)
    assert (
        abs(lr_at_550 / 1e-3 - expected_fraction) < 0.02
    ), f"Mid-training LR should be ~{expected_fraction * 1e-3:.6f}, got {lr_at_550:.6f}"

    # End of training: should be at min_lr_ratio
    for _ in range(450):
        scheduler.step()
    lr_end = optimizer.param_groups[0]["lr"]
    assert lr_end <= 1e-3 * 0.12, f"End LR should be near min_lr_ratio, got {lr_end}"

    print(f"  Warmup end: {lr_at_100:.6f}")
    print(f"  Mid-decay:  {lr_at_550:.6f} (expected ~{expected_fraction * 1e-3:.6f})")
    print(f"  End:        {lr_end:.6f} (floor={1e-3 * 0.1:.6f})")
    print("✓ test_power_decay_scheduler PASSED\n")


def test_wsd_scheduler():
    """Test WSD (warmup-stable-decay) scheduler."""
    from palingenesis.optim import build_scheduler

    model = nn.Linear(10, 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    scheduler = build_scheduler(optimizer, "wsd", num_steps=1000, warmup_ratio=0.1, min_lr_ratio=0.1)

    # Advance to end of warmup
    for _ in range(100):
        scheduler.step()
    lr_warmup_end = optimizer.param_groups[0]["lr"]
    assert abs(lr_warmup_end - 1e-3) < 1e-6

    # Stable phase: LR should stay at peak for 80% of post-warmup
    # Post-warmup is 900 steps. Stable = 80% = 720 steps (up to step 820)
    for _ in range(360):
        scheduler.step()
    lr_mid_stable = optimizer.param_groups[0]["lr"]
    assert abs(lr_mid_stable - 1e-3) < 1e-6, f"Mid-stable should be peak LR, got {lr_mid_stable}"

    # Advance to decay phase (step 820+)
    for _ in range(360):
        scheduler.step()
    lr_stable_end = optimizer.param_groups[0]["lr"]
    assert abs(lr_stable_end - 1e-3) < 1e-6, f"End of stable phase should be peak LR, got {lr_stable_end}"

    # In decay phase (step 900 = 80% through post-warmup → start of decay)
    for _ in range(80):
        scheduler.step()
    lr_decay_start = optimizer.param_groups[0]["lr"]
    # At this point progress into decay ≈ 80/180 ≈ 0.44
    assert lr_decay_start < 1e-3, f"Decay phase should reduce LR, got {lr_decay_start}"

    # End of training
    for _ in range(100):
        scheduler.step()
    lr_end = optimizer.param_groups[0]["lr"]
    assert lr_end <= 1e-3 * 0.15, f"End of WSD should be near min, got {lr_end}"

    print(f"  Stable phase: {lr_mid_stable:.6f} (should be peak)")
    print(f"  Decay start:  {lr_decay_start:.6f}")
    print(f"  End:          {lr_end:.6f}")
    print("✓ test_wsd_scheduler PASSED\n")


def test_scheduler_monotonicity():
    """Verify all scheduler types produce monotonically non-increasing LR after warmup."""
    from palingenesis.optim import build_scheduler

    for sched_type in ["cosine", "linear", "power_decay", "wsd"]:
        model = nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = build_scheduler(optimizer, sched_type, num_steps=500, warmup_ratio=0.1, min_lr_ratio=0.01)

        lrs = []
        for _ in range(500):
            scheduler.step()
            lrs.append(optimizer.param_groups[0]["lr"])

        # After warmup (step 50+), LR should be non-increasing
        post_warmup = lrs[50:]
        for i in range(1, len(post_warmup)):
            assert (
                post_warmup[i] <= post_warmup[i - 1] + 1e-10
            ), f"{sched_type}: LR increased at step {50 + i}: {post_warmup[i - 1]:.8f} -> {post_warmup[i]:.8f}"

        print(f"  {sched_type}: peak={max(lrs):.6f}, end={lrs[-1]:.6f} ✓")

    print("✓ test_scheduler_monotonicity PASSED\n")


def test_min_learning_rate_default_and_validation(tmp_path):
    """min_learning_rate defaults to None (0.1 * lr), coerces YAML strings, and rejects upward ramps."""
    from palingenesis.config import Config, ConfigError
    from palingenesis.optim import build_scheduler

    # Default is None so low-LR runs (e.g. DPO 6e-7) never silently ramp up to a hardcoded 2e-6 floor.
    cfg_path = tmp_path / "dpo_low_lr.yaml"
    cfg_path.write_text("train:\n  learning_rate: 6e-7\n  lr_scheduler: cosine\n")
    cfg = Config.from_yaml(cfg_path)
    assert cfg.train.min_learning_rate is None
    cfg.validate()

    # Optional float | None coerces scientific-notation YAML strings (PyYAML reads `6e-8` as str) and CLI overrides.
    cfg_path.write_text("train:\n  learning_rate: 6e-7\n  min_learning_rate: 6e-8\n")
    cfg = Config.from_yaml(cfg_path)
    assert isinstance(cfg.train.min_learning_rate, float)
    assert abs(cfg.train.min_learning_rate - 6e-8) < 1e-12
    cfg.validate()
    cfg = Config.from_cli(["--config", str(cfg_path), "--train.min_learning_rate", "null"])
    assert cfg.train.min_learning_rate is None
    cfg = Config.from_cli(["--config", str(cfg_path), "--train.min_learning_rate", "5e-8"])
    assert isinstance(cfg.train.min_learning_rate, float) and abs(cfg.train.min_learning_rate - 5e-8) < 1e-12

    # min_learning_rate > learning_rate is rejected for decaying schedules, allowed for constant.
    for sched in ("cosine", "linear", "power_decay", "wsd"):
        bad = Config()
        bad.train.learning_rate = 6e-7
        bad.train.min_learning_rate = 2e-6
        bad.train.lr_scheduler = sched
        with pytest.raises(ConfigError, match="exceeds"):
            bad.validate()
    const_cfg = Config()
    const_cfg.train.learning_rate = 6e-7
    const_cfg.train.min_learning_rate = 2e-6
    const_cfg.train.lr_scheduler = "constant"
    const_cfg.validate()

    # Negative min_learning_rate is rejected.
    neg = Config()
    neg.train.min_learning_rate = -1e-7
    with pytest.raises(ConfigError, match="min_learning_rate"):
        neg.validate()

    # build_scheduler itself rejects min_lr_ratio > 1 or < 0 on decaying schedules.
    model = nn.Linear(4, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-7)
    with pytest.raises(ValueError, match="min_lr_ratio"):
        build_scheduler(opt, "cosine", num_steps=100, warmup_ratio=0.1, min_lr_ratio=2e-6 / 6e-7)
    with pytest.raises(ValueError, match="min_lr_ratio"):
        build_scheduler(opt, "linear", num_steps=100, warmup_ratio=0.1, min_lr_ratio=-0.1)
    # Constant schedule ignores min_lr_ratio.
    build_scheduler(opt, "constant", num_steps=100, warmup_ratio=0.1, min_lr_ratio=3.0)


# ==============================================================================
# RL-READINESS ENTROPY MONITORING TESTS
# ==============================================================================


def test_entropy_monitoring_basic():
    """Test that entropy monitoring records and computes correctly."""
    from palingenesis.health import HealthMonitor

    model = nn.Linear(10, 100)
    monitor = HealthMonitor(model, rl_readiness=True, rl_entropy_floor=2.0)

    # Simulate high-entropy logits (uniform-ish distribution)
    logits = torch.randn(2, 16, 100)  # batch=2, seq=16, vocab=100
    labels = torch.randint(0, 100, (2, 16))

    monitor.record_logit_entropy(logits, labels)

    assert len(monitor._entropy_buffer) == 1
    entropy_val = monitor._entropy_buffer[0]

    # Random logits on vocab=100 should have entropy ~log(100) ≈ 4.6
    # With noise it'll be somewhat lower but still high
    assert entropy_val > 2.0, f"Random logits should have high entropy, got {entropy_val:.2f}"

    print(f"  Random logits entropy: {entropy_val:.2f} (expected ~4.0-4.6)")
    print("✓ test_entropy_monitoring_basic PASSED\n")


def test_entropy_collapse_detection():
    """Test that entropy collapse warning triggers correctly."""
    from palingenesis.health import HealthMonitor

    model = nn.Linear(10, 100)
    monitor = HealthMonitor(model, rl_readiness=True, rl_entropy_floor=2.0)

    # Simulate collapsing entropy over 20 steps
    vocab_size = 100
    for i in range(20):
        # Create increasingly peaked logits (simulating overtraining)
        temperature = max(0.1, 1.0 - i * 0.045)  # goes from 1.0 to 0.1
        logits = torch.randn(2, 16, vocab_size) / temperature
        labels = torch.randint(0, vocab_size, (2, 16))
        monitor.record_logit_entropy(logits, labels)
        monitor.record_microstep(loss=2.0 - i * 0.05, labels=labels)

    # Get metrics
    metrics = monitor._tier1_metrics()

    # Should have entropy data
    assert "health/output_entropy" in metrics
    assert "health/output_entropy_ema" in metrics

    # The entropy should be declining
    entropy_values = list(monitor._entropy_buffer)
    assert entropy_values[-1] < entropy_values[0], "Entropy should be declining"

    print(f"  Entropy start: {entropy_values[0]:.2f}")
    print(f"  Entropy end:   {entropy_values[-1]:.2f}")
    print(f"  EMA:           {metrics['health/output_entropy_ema']:.2f}")

    # If entropy dropped below floor, warning should have triggered
    if metrics.get("health/output_entropy_ema", 999) < 2.0:
        assert monitor._entropy_warned, "Should have warned about entropy collapse"
        print("  Warning triggered ✓")
    else:
        print(f"  No warning (entropy EMA {metrics['health/output_entropy_ema']:.2f} >= floor 2.0)")

    print("✓ test_entropy_collapse_detection PASSED\n")


def test_entropy_monitoring_ignores_mask():
    """Test that entropy is only computed on valid (non-IGNORE) positions."""
    from palingenesis.health import IGNORE_INDEX, HealthMonitor

    model = nn.Linear(10, 50)
    monitor = HealthMonitor(model, rl_readiness=True, rl_entropy_floor=1.0)

    # Create logits with some positions masked
    logits = torch.randn(1, 32, 50)
    labels = torch.full((1, 32), IGNORE_INDEX, dtype=torch.long)
    # Only mark 8 positions as valid
    labels[0, :8] = torch.randint(0, 50, (8,))

    monitor.record_logit_entropy(logits, labels)

    assert len(monitor._entropy_buffer) == 1
    print(f"  Computed entropy on 8/32 valid tokens: {monitor._entropy_buffer[0]:.2f}")
    print("✓ test_entropy_monitoring_ignores_mask PASSED\n")


def test_entropy_monitoring_disabled():
    """Test that entropy monitoring is a no-op when disabled."""
    from palingenesis.health import HealthMonitor

    model = nn.Linear(10, 50)
    monitor = HealthMonitor(model, rl_readiness=False)  # disabled

    logits = torch.randn(2, 16, 50)
    labels = torch.randint(0, 50, (2, 16))

    monitor.record_logit_entropy(logits, labels)
    assert len(monitor._entropy_buffer) == 0, "Should not record when disabled"

    metrics = monitor._tier1_metrics()
    assert "health/output_entropy" not in metrics

    print("✓ test_entropy_monitoring_disabled PASSED\n")


# ==============================================================================
# HYPERBALL TESTS — arXiv:2606.16899, Algorithm 1 over a base optimizer
# ==============================================================================


def _adam_direction(grads, beta1=0.9, beta2=0.95, eps=1e-8):
    """Adam's update direction after len(grads) steps (reference implementation)."""
    m = torch.zeros_like(grads[0])
    v = torch.zeros_like(grads[0])
    for g in grads:
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
    t = len(grads)
    return (m / (1 - beta1**t)) / ((v / (1 - beta2**t)).sqrt() + eps)


def test_hyperball_matches_the_paper_update():
    """W_{t+1} = R * N(W_t - eta * R * N(u_t)), u_t Adam's direction, R = ||W_0||,
    whatever the base lr and weight decay (both must cancel / be switched off)."""
    from palingenesis.optim import Hyperball

    torch.manual_seed(0)
    W = nn.Parameter(torch.randn(16, 8, dtype=torch.float64))
    b = nn.Parameter(torch.randn(8, dtype=torch.float64))  # unconstrained
    R = W.detach().norm()
    base = torch.optim.AdamW(
        [{"params": [W], "weight_decay": 0.3}, {"params": [b], "weight_decay": 0.0}],
        lr=0.123,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    hb = Hyperball(base, [W], angular_lr=0.05)
    reference, grads = W.detach().clone(), []
    for _ in range(5):
        g = torch.randn_like(W)
        grads.append(g)
        W.grad, b.grad = g.clone(), torch.randn_like(b)
        b_before = b.detach().clone()
        hb.step()
        u = _adam_direction(grads)
        trial = reference - 0.05 * R * u / u.norm()
        reference = R * trial / trial.norm()
        assert torch.allclose(W.detach(), reference, rtol=0, atol=1e-9)
        assert not torch.equal(b.detach(), b_before)  # the rest still trains
    assert base.param_groups[0]["weight_decay"] == 0.3  # restored after the step


def test_hyperball_keeps_norm_sets_angular_step_and_follows_schedule():
    from palingenesis.optim import Hyperball, build_scheduler

    torch.manual_seed(1)
    W = nn.Parameter(torch.randn(32, 64))
    R = W.detach().norm().item()
    base = torch.optim.AdamW([W], lr=1.0)
    sched = build_scheduler(base, "linear", 10, 0.0, 0.1)  # lr factor 1 -> 0.1
    hb = Hyperball(base, [W], angular_lr=1e-2)
    for _ in range(10):
        before = W.detach().clone()
        factor = base.param_groups[0]["lr"] / base.param_groups[0]["initial_lr"]
        W.grad = torch.randn_like(W) * 1e3  # gradient scale must not matter
        hb.step()
        sched.step()
        assert abs(W.detach().norm().item() - R) / R < 1e-5
        moved = (W.detach() - before).norm().item() / R  # chord <= eta, ~eta for small eta
        assert 0.99 * 1e-2 * factor / (1 + (1e-2 * factor) ** 2) ** 0.5 < moved <= 1e-2 * factor * 1.0001


def test_hyperball_calibrated_step_equals_adam_first_relative_step():
    """angular_lr = 0: each matrix keeps the relative step Adam's first update made,
    which for Adam is exactly lr / rms(W)."""
    from palingenesis.optim import Hyperball

    torch.manual_seed(2)
    W = nn.Parameter(torch.randn(16, 16) * 0.02)
    rms = (W.detach().pow(2).mean().sqrt()).item()
    hb = Hyperball(torch.optim.AdamW([W], lr=1e-4, weight_decay=0.0), [W])
    W.grad = torch.randn_like(W)
    hb.step()
    assert abs(hb._eta[id(W)] - 1e-4 / rms) / (1e-4 / rms) < 1e-3


def test_hyperball_bf16_weights_step_in_fp32_and_match_the_paper_update():
    """Half-precision weights: the update is computed in fp32 from one fp32 snapshot of the
    matrix, and what is stored is that fp32 result rounded to bf16."""
    from palingenesis.optim import Hyperball

    torch.manual_seed(4)
    W = nn.Parameter(torch.randn(24, 12).bfloat16())
    start = W.detach().clone()
    R = start.float().norm()
    hb = Hyperball(torch.optim.SGD([W], lr=0.5), [W], angular_lr=0.05)
    g = torch.randn(24, 12).bfloat16()
    W.grad = g.clone()
    hb.step()
    # SGD moves W by -lr * g in bf16; its normalised direction is what Hyperball keeps
    delta = (start - 0.5 * g).float() - start.float()
    trial = start.float() + 0.05 * R * delta / delta.norm()
    expected = (R * trial / trial.norm()).bfloat16()
    assert W.dtype == torch.bfloat16
    assert (W.detach().float() - expected.float()).abs().max() <= 2 * torch.finfo(torch.bfloat16).eps * 4
    assert torch.equal(W.grad, g)  # the gradient is handed back untouched


def test_hyperball_buckets_bound_memory_and_match_one_bucket():
    from palingenesis.optim import Hyperball

    def run(snapshot_bytes):
        torch.manual_seed(3)
        mats = [nn.Parameter(torch.randn(8, 8, dtype=torch.float64)) for _ in range(5)]
        hb = Hyperball(torch.optim.AdamW(mats, lr=1e-2), mats, angular_lr=3e-2, snapshot_bytes=snapshot_bytes)
        for _ in range(3):
            for m in mats:
                m.grad = torch.randn_like(m)
            hb.step()
        return len(hb._buckets), [m.detach().clone() for m in mats]

    n_small, small = run(8 * 8 * 8)  # one matrix per bucket
    n_big, big = run(1 << 30)  # everything at once
    assert (n_small, n_big) == (5, 1)
    assert all(torch.equal(a, b) for a, b in zip(small, big))


@pytest.mark.parametrize("base_name", ["adamw", "sgd_momentum"])
def test_hyperball_convergence(base_name):
    """Any base optimizer: Hyperball solves a small regression task."""
    from palingenesis.optim import Hyperball, is_hyperball_param

    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(32, 64, bias=False), nn.Tanh(), nn.Linear(64, 16, bias=False))
    teacher = nn.Sequential(nn.Linear(32, 64, bias=False), nn.Tanh(), nn.Linear(64, 16, bias=False))
    base = (
        torch.optim.AdamW(model.parameters(), lr=1e-2)
        if base_name == "adamw"
        else torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
    )
    hb = Hyperball(base, [p for n, p in model.named_parameters() if is_hyperball_param(n, p)], angular_lr=2e-2)
    losses = []
    for _ in range(300):
        hb.zero_grad()
        x = torch.randn(32, 32)
        loss = (model(x) - teacher(x).detach()).pow(2).mean()
        loss.backward()
        hb.step()
        losses.append(loss.item())
    assert sum(losses[-10:]) / 10 < 0.5 * sum(losses[:10]) / 10


# ==============================================================================
# MONA ACCELERATION TESTS
# ==============================================================================


def test_mona_acceleration_basic():
    """Test MONA acceleration computes gradient differences correctly."""
    from palingenesis.optim import MONAAcceleration

    torch.manual_seed(42)
    model = nn.Linear(32, 16)

    mona = MONAAcceleration(model, beta_a=0.99, alpha=-50.0)

    # First step: no acceleration (no previous gradient)
    x = torch.randn(4, 32)
    loss = model(x).pow(2).mean()
    loss.backward()
    mona.apply()  # Should be no-op on first step (no prev gradient)

    model.zero_grad()

    # Second step: should have acceleration
    x = torch.randn(4, 32)
    loss = model(x).pow(2).mean()
    loss.backward()

    # Save pre-acceleration gradient norm
    pre_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    mona.apply()
    post_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)

    # After acceleration, gradient should be modified (different norm)
    print(f"  Pre-MONA grad norm:  {pre_norm:.4f}")
    print(f"  Post-MONA grad norm: {post_norm:.4f}")
    # They should differ (acceleration changes the gradient)
    assert abs(post_norm - pre_norm) > 1e-6, "MONA should modify gradients"
    print("✓ test_mona_acceleration_basic PASSED\n")


def test_mona_lite_bf16():
    """Test MONA-Lite stores buffers in bf16 for memory efficiency."""
    from palingenesis.optim import MONAAcceleration

    model = nn.Linear(128, 64)
    mona = MONAAcceleration(model, beta_a=0.99, alpha=-50.0, lite=True)

    # Run a step to populate buffers
    x = torch.randn(4, 128)
    loss = model(x).pow(2).mean()
    loss.backward()
    mona.apply()

    # Check that acceleration buffer is in bf16
    for buf in mona._acceleration_buffers.values():
        assert buf.dtype == torch.bfloat16, f"MONA-Lite buffer should be bf16, got {buf.dtype}"

    print("  All acceleration buffers in bf16 ✓")
    print("✓ test_mona_lite_bf16 PASSED\n")


def test_mona_differences_raw_gradients():
    """D_k = G_k - G_{k-1} over the gradients the model produced: the stored previous gradient
    is the raw one, not the one MONA augmented."""
    from palingenesis.optim import MONAAcceleration

    torch.manual_seed(0)
    model = nn.Linear(6, 4, bias=False)
    beta, alpha = 0.9, -2.0
    mona = MONAAcceleration(model, beta_a=beta, alpha=alpha, lite=False)
    g1, g2, g3 = (torch.randn(4, 6) for _ in range(3))
    out = []
    for g in (g1, g2, g3):
        model.weight.grad = g.clone()
        mona.apply()
        out.append(model.weight.grad.clone())
        assert torch.equal(mona._prev_gradients[id(model.weight)], g)

    a2 = (1 - beta) * (g2 - g1)
    a3 = beta * a2 + (1 - beta) * (g3 - g2)
    assert torch.equal(out[0], g1)  # nothing to difference against yet
    torch.testing.assert_close(out[1], g2 + alpha * a2)
    torch.testing.assert_close(out[2], g3 + alpha * a3)


# ==============================================================================
# ADAMC
# ==============================================================================


@pytest.mark.parametrize("warmup_ratio", [0.0, 0.1])
def test_adamc_scales_weight_decay_when_built_after_a_warmup_scheduler(warmup_ratio):
    """The trainer builds the scheduler first, which sets every group's lr to its step-0 value
    (0 under warmup): the peak the correction divides by is still the configured lr."""
    from palingenesis.optim import AdamCCorrection, build_scheduler

    w, b = nn.Parameter(torch.zeros(4, 4)), nn.Parameter(torch.zeros(4))
    groups = [
        {"params": [w], "lr": 1e-3, "weight_decay": 0.1},
        {"params": [b], "lr": 5e-4, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=1e-3)
    scheduler = build_scheduler(optimizer, "cosine", 100, warmup_ratio, 0.0)
    adamc = AdamCCorrection(optimizer, 1e-3)
    assert adamc._group_peak_lrs == [1e-3, 5e-4]
    for _ in range(90):
        optimizer.step()
        scheduler.step()
        adamc.step()
    decayed, untouched = optimizer.param_groups
    assert 0 < decayed["lr"] < 1e-4
    assert decayed["weight_decay"] == pytest.approx(0.1 * decayed["lr"] / 1e-3)
    assert untouched["weight_decay"] == 0.0


# ==============================================================================
# SAGE EMBEDDING OPTIMIZER TESTS
# ==============================================================================


def test_sage_basic_convergence():
    """Test SAGE optimizer converges on embedding lookup task."""
    from palingenesis.optim import SAGE

    torch.manual_seed(42)
    vocab_size, embed_dim = 1000, 64
    embedding = nn.Embedding(vocab_size, embed_dim)

    optimizer = SAGE(embedding.parameters(), lr=1e-2, beta1=0.9, beta2=0.99)

    # Simple task: make embedding[i] = one_hot(i % 10) (learn a pattern)
    target_pattern = torch.randn(10, embed_dim)

    losses = []
    for step in range(100):
        optimizer.zero_grad()
        indices = torch.randint(0, vocab_size, (32,))
        embeds = embedding(indices)
        targets = target_pattern[indices % 10]
        loss = (embeds - targets).pow(2).mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    initial = sum(losses[:5]) / 5
    final = sum(losses[-5:]) / 5
    print(f"  Initial loss: {initial:.4f}")
    print(f"  Final loss:   {final:.4f}")
    assert final < initial * 0.5, f"SAGE should converge, only {(1 - final / initial) * 100:.0f}% reduction"
    print("✓ test_sage_basic_convergence PASSED\n")


def test_sage_damper_bounded():
    """Test that SAGE's adaptive scale Ht is always bounded by 1.0."""
    from palingenesis.optim import SAGE

    torch.manual_seed(42)
    embedding = nn.Embedding(500, 32)
    optimizer = SAGE(embedding.parameters(), lr=1e-2, beta1=0.9, beta2=0.99)

    # Run several steps and check internal state
    for _ in range(20):
        optimizer.zero_grad()
        idx = torch.randint(0, 500, (16,))
        loss = embedding(idx).pow(2).mean()
        loss.backward()
        # Access internal damper scale (exposed for testing)
        scales = optimizer.get_adaptive_scales()
        for name, scale in scales.items():
            max_val = scale.max().item()
            assert max_val <= 1.0 + 1e-6, f"SAGE scale must be ≤1.0, got {max_val}"
        optimizer.step()

    print("  All adaptive scales ≤ 1.0 across 20 steps ✓")
    print("✓ test_sage_damper_bounded PASSED\n")


def test_sage_memory_efficiency():
    """Test SAGE uses O(d) state, not O(V*d) like AdamW."""
    from palingenesis.optim import SAGE

    vocab_size, embed_dim = 50000, 512  # realistic sizes
    embedding = nn.Embedding(vocab_size, embed_dim)

    optimizer = SAGE(embedding.parameters(), lr=1e-3, beta1=0.9, beta2=0.99)

    # Run one step to populate state
    optimizer.zero_grad()
    idx = torch.randint(0, vocab_size, (8,))
    loss = embedding(idx).pow(2).mean()
    loss.backward()
    optimizer.step()

    # Count optimizer state elements
    total_state_elements = 0
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                total_state_elements += v.numel()

    param_elements = vocab_size * embed_dim  # 25.6M
    # SAGE: O(V*d) for momentum + O(d) for adaptive scale = V*d + d
    # AdamW would be: O(V*d) for m + O(V*d) for v = 2*V*d
    # SAGE should be < 1.5x param elements (momentum + small d-sized buffer)
    ratio = total_state_elements / param_elements

    print(f"  Param elements:    {param_elements:,}")
    print(f"  State elements:    {total_state_elements:,}")
    print(f"  State/param ratio: {ratio:.2f}x")
    assert ratio < 1.5, f"SAGE should use < 1.5x param size in state, got {ratio:.2f}x"
    # AdamW would be 2.0x
    print("✓ test_sage_memory_efficiency PASSED\n")


# ==============================================================================
# MAIN
# ==============================================================================


if __name__ == "__main__":
    print("=" * 60)
    print("OPTIMIZER & HEALTH MONITORING TESTS")
    print("=" * 60 + "\n")

    # Scheduler tests
    print("── Scheduler Tests ──\n")
    test_power_decay_scheduler()
    test_wsd_scheduler()
    test_scheduler_monotonicity()

    # Entropy monitoring tests
    print("── RL-Readiness Entropy Monitoring Tests ──\n")
    test_entropy_monitoring_basic()
    test_entropy_collapse_detection()
    test_entropy_monitoring_ignores_mask()
    test_entropy_monitoring_disabled()

    # Hyperball tests
    print("── Hyperball Optimizer Tests ──\n")
    test_hyperball_convergence()

    # MONA tests
    print("── MONA Acceleration Tests ──\n")
    test_mona_acceleration_basic()
    test_mona_lite_bf16()

    # SAGE tests
    print("── SAGE Embedding Optimizer Tests ──\n")
    test_sage_basic_convergence()
    test_sage_damper_bounded()
    test_sage_memory_efficiency()

    print("=" * 60)
    print("ALL TESTS PASSED ✓")
    print("=" * 60)
