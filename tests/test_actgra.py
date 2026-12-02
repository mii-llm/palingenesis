"""ActGRA (palingenesis.actgra): the hooks accumulate exactly the projected gradient (with and without activation
checkpointing), the bases are orthonormal and refits carry the momentum, the update is the projected row-wise Adam
step with Kahan-compensated (or low-bit remainder) bf16 weights, clipping covers both parts, frozen embeddings still
let the gradient reach the first layers, the state round-trips, and the RL trainer runs and resumes with it."""

import io
import json
import math

import pytest
import torch
import transformers

from palingenesis.actgra import ActGRA, _half_ulp, _pack4, _unpack4, projected_linears, state_bytes


def _model(dtype=torch.float32, layers=2, seed=0):
    torch.manual_seed(seed)
    config = transformers.Qwen3Config(
        vocab_size=97,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    config.use_cache = False  # as the trainer forwards (a cache would grow in checkpointing's recomputation)
    return transformers.Qwen3ForCausalLM(config).to(dtype)


def _batch(seed=1, rows=3, length=20):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 97, (rows, length), generator=g)


def _loss(model, ids):
    logits = model(input_ids=ids).logits[:, :-1].float()
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))


def _calibrate(opt, model, ids):
    def forward():
        for row in ids:
            if opt.sketch_done():
                break
            model(input_ids=row[None])

    opt.refit(forward)


def test_selects_decoder_linears_larger_than_the_rank():
    model = _model()
    names = set(projected_linears(model, rank=8))
    assert names == {
        f"model.layers.{i}.{part}"
        for i in range(2)
        for part in ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    } | {f"model.layers.{i}.self_attn.{p}" for i in range(2) for p in ("k_proj", "v_proj")}
    assert set(projected_linears(model, rank=30)) == {  # k / v (48 -> 24) are not larger than 30
        f"model.layers.{i}.{part}"
        for i in range(2)
        for part in ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    }


@pytest.mark.parametrize("checkpointing", ["none", "full", "selective"])
def test_hooks_accumulate_the_projected_gradient(checkpointing):
    """Over two micro-batches, each layer's accumulator equals (dense weight gradient) @ basis^T; activation
    checkpointing's recomputation adds nothing."""
    from palingenesis.kernels import apply_activation_checkpointing

    reference = _model()
    model = _model()
    if checkpointing != "none":
        apply_activation_checkpointing(model, mode=checkpointing)
    model.train()
    opt = ActGRA(model, lr=1e-3, rank=8, sketch_tokens=40)
    _calibrate(opt, model, _batch(seed=5))
    for seed in (1, 2):
        _loss(model, _batch(seed)).backward()
        _loss(reference, _batch(seed)).backward()
    dense = dict(reference.named_modules())
    for name, layer in opt.layers.items():
        expected = dense[name].weight.grad @ layer.basis.T
        assert torch.allclose(layer.gradient, expected, rtol=1e-4, atol=1e-6), name
        assert not layer.module.weight.requires_grad and layer.module.weight.grad is None
    # the other parameters (embeddings, norms) get ordinary gradients
    trained = {n for n, p in model.named_parameters() if p.grad is not None}
    assert any("embed_tokens" in n for n in trained) and any("norm" in n for n in trained)


def test_no_capture_without_a_basis_outside_grad_or_during_calibration():
    model = _model()
    opt = ActGRA(model, lr=1e-3, rank=8, sketch_tokens=40)
    _loss(model, _batch()).backward()  # no basis yet: nothing captured
    assert all(layer.gradient is None for layer in opt.layers.values())
    _calibrate(opt, model, _batch(seed=5))
    with torch.no_grad():
        _loss(model, _batch())
    assert all(layer.gradient is None for layer in opt.layers.values())


def test_bases_are_orthonormal_and_fit_the_activations():
    """The basis captures more of the activations than a random subspace of the same rank."""
    model = _model()
    opt = ActGRA(model, lr=1e-3, rank=8, sketch_tokens=60)
    ids = _batch(seed=5, rows=4)
    _calibrate(opt, model, ids)
    assert opt.refitted_at == 0 and not opt.needs_refit
    captured = {}

    def keep(name):
        def hook(_module, inputs):
            captured[name] = inputs[0].reshape(-1, inputs[0].shape[-1])  # returns None: the input is unchanged

        return hook

    handles = [layer.module.register_forward_pre_hook(keep(name)) for name, layer in opt.layers.items()]
    with torch.no_grad():
        model(input_ids=ids)
    for h in handles:
        h.remove()
    for name, layer in opt.layers.items():
        q = layer.basis
        assert torch.allclose(q @ q.T, torch.eye(8), atol=1e-5), name
        x = captured[name]
        kept = float((x @ q.T).square().sum() / x.square().sum())
        assert kept > 1.5 * 8 / q.shape[1], (name, kept)  # random init: near-isotropic activations


def test_refit_schedule_and_momentum_transport():
    model = _model()
    opt = ActGRA(model, lr=1e-3, rank=8, refresh=2, sketch_tokens=40)
    assert opt.needs_refit
    _calibrate(opt, model, _batch(seed=5))
    for step in range(3):
        _loss(model, _batch(seed=step)).backward()
        opt.clip_grad_norm_(1.0)
        opt.step()
        opt.zero_grad()
        assert opt.needs_refit == (step == 1)
        if opt.needs_refit:
            layer = next(iter(opt.layers.values()))
            lifted = layer.momentum @ layer.basis  # the momentum in weight space
            old_basis = layer.basis
            _calibrate(opt, model, _batch(seed=9))
            # the new momentum is the old one's projection onto the new subspace
            expected = lifted @ layer.basis.T
            assert torch.allclose(layer.momentum, expected, atol=1e-6)
            assert not torch.allclose(layer.basis, old_basis)
    assert opt.updates == 3 and opt.refitted_at == 2


def test_step_is_projected_row_adam():
    """One step: W <- W - lr sqrt(in / r) * m_hat / (sqrt(v_hat) + eps) @ Q, with the row-wise second moment."""
    model = _model()
    lr, eps = 1e-2, 1e-8
    opt = ActGRA(model, lr=lr, rank=8, sketch_tokens=40, eps=eps)
    _calibrate(opt, model, _batch(seed=5))
    _loss(model, _batch()).backward()
    layer = opt.layers["model.layers.0.mlp.down_proj"]
    g = layer.gradient.clone()
    before = layer.module.weight.detach().clone()
    opt.step()
    m_hat = g  # (1 - beta1) g / (1 - beta1)
    v_hat = g.square().mean(dim=1, keepdim=True)
    width = before.shape[1]
    expected = before - lr * math.sqrt(width / 8) * (m_hat / (v_hat.sqrt() + eps)) @ layer.basis
    assert torch.allclose(layer.module.weight, expected, atol=1e-6)


def test_kahan_keeps_updates_far_below_a_bf16_ulp():
    """bf16 weights: 500 updates of about 1/50 of an ulp per weight (an RL step's size) move weight + compensation as
    the fp32 sum does (within 5%), where nearest rounding alone drops most of them."""
    model = _model(torch.bfloat16)
    opt = ActGRA(model, lr=1e-3, rank=8, sketch_tokens=40)
    _calibrate(opt, model, _batch(seed=5))
    layer = opt.layers["model.layers.0.mlp.up_proj"]
    weight = layer.module.weight
    start = weight.detach().float().clone()
    torch.manual_seed(3)
    direction = torch.randn(weight.shape[0], 8)
    lifted = direction @ layer.basis
    ulp = start.abs().clamp_min(1e-3) * 2.0**-8
    size = float((ulp / 50).mean() / lifted.abs().mean())  # mean per-weight update: 1/50 of the mean ulp
    for _ in range(500):
        ActGRA._apply(layer, direction, size, 1.0)
    moved = weight.float() + layer.compensation.float() - start
    expected = -500 * size * lifted
    kahan_error = float((moved - expected).norm() / expected.norm())
    assert kahan_error < 0.05
    plain = start.clone()
    for _ in range(500):
        plain = (plain - size * lifted).to(torch.bfloat16).float()
    plain_error = float((plain - start - expected).norm() / expected.norm())
    assert plain_error > 0.5 and plain_error > 10 * kahan_error  # nearest rounding alone drops most updates
    assert (weight.float() != start).any()  # the compensation carried into the stored weight


def test_half_ulp_and_four_bit_packing():
    values = torch.tensor([1.0, 1.5, 3.0, 0.75, 1e-3, 123.0, 2.0**-100]).to(torch.bfloat16)
    above = (values.view(torch.int16) + 1).view(torch.bfloat16)  # the next bf16 value up (positive normals)
    assert torch.equal(_half_ulp(values.float()), (above.float() - values.float()) / 2)
    assert torch.equal(_half_ulp(-values.float()), _half_ulp(values.float()))
    tiny = torch.tensor([0.0, 2.0**-130, 2.0**-126])  # zero, a subnormal, the smallest normal: spacing 2^-133
    assert torch.equal(_half_ulp(tiny), torch.full((3,), 2.0**-134))
    codes = torch.randint(-7, 8, (7, 3)).float()
    assert torch.equal(_unpack4(_pack4(codes), codes.numel()).reshape(7, 3), codes)  # odd count: one padding nibble


@pytest.mark.parametrize("rounding,bound", [("remainder8", 0.02), ("remainder4", 0.15)])
def test_remainder_keeps_updates_far_below_a_bf16_ulp(rounding, bound):
    """As the Kahan test, with a stochastically rounded low-bit remainder: the effective weight (bf16 + remainder)
    follows the fp32 sum, unbiased (the mean error is far smaller than the noise), with 4-bit noise below 15%."""
    model = _model(torch.bfloat16)
    opt = ActGRA(model, lr=1e-3, rank=8, sketch_tokens=40, rounding=rounding)
    _calibrate(opt, model, _batch(seed=5))
    name = "model.layers.0.mlp.up_proj"
    layer = opt.layers[name]
    assert layer.compensation is None and layer.remainder is not None
    start = layer.module.weight.detach().float().clone()
    torch.manual_seed(3)
    direction = torch.randn(start.shape[0], 8)
    lifted = direction @ layer.basis
    ulp = start.abs().clamp_min(1e-3) * 2.0**-8
    size = float((ulp / 50).mean() / lifted.abs().mean())
    for _ in range(500):
        ActGRA._apply(layer, direction, size, 1.0, opt._round_rng)
    moved = opt.effective_weight(name) - start
    expected = -500 * size * lifted
    error = moved - expected
    assert float(error.norm() / expected.norm()) < bound
    assert abs(float(error.mean())) < 0.1 * float(error.std()) + 1e-12  # unbiased
    assert (layer.module.weight.float() != start).any()


def test_remainder_noise_at_rl_step_sizes():
    """An RL-like sequence: a fresh update direction every step, each update 1/100 of an ulp, 78 steps. Kahan follows
    the exact sum; the 8-bit remainder adds small noise; the 4-bit remainder's stochastic rounding noise (variance
    about update x code step per step) is larger than the summed update itself: it is not faithful at RL learning
    rates."""
    errors = {}
    for rounding in ("kahan", "remainder8", "remainder4"):
        model = _model(torch.bfloat16)
        opt = ActGRA(model, lr=1e-3, rank=8, sketch_tokens=40, rounding=rounding)
        _calibrate(opt, model, _batch(seed=5))
        name = "model.layers.0.mlp.up_proj"
        layer = opt.layers[name]
        start = layer.module.weight.detach().float().clone()
        ulp = 2 * _half_ulp(start).mean()
        expected = torch.zeros_like(start)
        g = torch.Generator().manual_seed(11)
        for _ in range(78):
            direction = torch.randn(start.shape[0], 8, generator=g)
            lifted = direction @ layer.basis
            size = float(ulp / 100 / lifted.abs().mean())
            ActGRA._apply(layer, direction, size, 1.0, opt._round_rng)
            expected -= size * lifted
        errors[rounding] = float((opt.effective_weight(name) - start - expected).norm() / expected.norm())
    assert errors["kahan"] < 0.05
    assert errors["remainder8"] < 0.3
    assert errors["remainder4"] > 3 * errors["remainder8"] and errors["remainder4"] > 0.5


def test_frozen_embeddings_still_train_the_first_layers():
    """train_embeddings=False: the tied embedding / head stays fixed and is not in the dense part, and the first
    layer's projections still receive gradients, even with every other dense parameter frozen too."""
    model = _model()
    for n, p in model.named_parameters():
        if "norm" in n:
            p.requires_grad_(False)  # nothing upstream of the decoder needs a gradient but the anchor
    embedding = model.get_input_embeddings().weight
    before = embedding.detach().clone()
    opt = ActGRA(model, lr=1e-3, rank=8, sketch_tokens=40, train_embeddings=False)
    assert not embedding.requires_grad and all(p is not embedding for p in opt._dense_params())
    _calibrate(opt, model, _batch(seed=5))
    _loss(model, _batch()).backward()
    assert opt.layers["model.layers.0.self_attn.q_proj"].gradient is not None
    opt.clip_grad_norm_(1.0)
    q = opt.layers["model.layers.0.self_attn.q_proj"].module.weight.detach().clone()
    opt.step()
    assert torch.equal(embedding, before)
    assert not torch.equal(opt.layers["model.layers.0.self_attn.q_proj"].module.weight, q)


def test_clipping_covers_projected_and_dense_gradients():
    model = _model()
    opt = ActGRA(model, lr=1e-3, rank=8, sketch_tokens=40)
    _calibrate(opt, model, _batch(seed=5))
    (100 * _loss(model, _batch())).backward()
    projected = sum(float(layer.gradient.square().sum()) for layer in opt.layers.values())
    dense = sum(float(p.grad.square().sum()) for p in opt._dense_params() if p.grad is not None)
    total = opt.clip_grad_norm_(0.5)
    assert float(total) == pytest.approx(math.sqrt(projected + dense), rel=1e-5)
    clipped = sum(float(p.grad.square().sum()) for p in opt._dense_params() if p.grad is not None)
    assert math.sqrt(clipped) == pytest.approx(math.sqrt(dense) * 0.5 / float(total), rel=1e-4)
    assert opt._clip == pytest.approx(0.5 / float(total), rel=1e-4)


@pytest.mark.parametrize("rounding", ["kahan", "remainder4", "remainder8"])
def test_state_round_trip_continues_identically(rounding):
    def run(opt, model, seeds):
        for s in seeds:
            if opt.needs_refit:
                _calibrate(opt, model, _batch(seed=100 + s))
            _loss(model, _batch(seed=s)).backward()
            opt.clip_grad_norm_(1.0)
            opt.step()
            opt.zero_grad()

    model_a = _model(torch.bfloat16)
    opt_a = ActGRA(model_a, lr=1e-3, rank=8, refresh=2, sketch_tokens=40, rounding=rounding)
    run(opt_a, model_a, [0, 1, 2])
    saved = io.BytesIO()
    torch.save(opt_a.state_dict(), saved)  # as a checkpoint does (the live state dict holds the optimizer's tensors)
    saved.seek(0)
    state = torch.load(saved, weights_only=False)
    weights = {k: v.clone() for k, v in model_a.state_dict().items()}
    run(opt_a, model_a, [3, 4])

    model_b = _model(torch.bfloat16, seed=7)
    model_b.load_state_dict(weights)
    opt_b = ActGRA(model_b, lr=1e-3, rank=8, refresh=2, sketch_tokens=40, rounding=rounding)
    opt_b.load_state_dict(state)
    run(opt_b, model_b, [3, 4])
    for (name, a), b in zip(model_a.state_dict().items(), model_b.state_dict().values()):
        assert torch.equal(a, b), name


def test_trains_a_toy_task():
    model = _model()
    opt = ActGRA(model, lr=3e-3, rank=8, refresh=4, sketch_tokens=40)
    ids = _batch(seed=3, rows=4, length=16)
    losses = []
    for _ in range(40):
        if opt.needs_refit:
            _calibrate(opt, model, ids)
        loss = _loss(model, ids)
        loss.backward()
        opt.clip_grad_norm_(1.0)
        opt.step()
        opt.zero_grad()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.7 * losses[0]
    assert state_bytes(opt) > 0


def test_rl_config_validation():
    from palingenesis.rl.config import RLConfig, RLConfigError

    def config(**sets):
        c = RLConfig()
        for key, value in {"model.policy": "x", "data.dataset": "d.jsonl", "rewards.m.fn": "math",
                           "train.optimizer": "actgra", **sets}.items():  # fmt: skip
            c.set(key, value)
        return c

    config().validate()
    for key, value, match in [
        ("train.fsdp", True, "actgra"),
        ("lora.rank", 16, "actgra"),
        ("train.prompt_sharing", "on", "prompt_sharing"),
        ("train.actgra_sketch_tokens", 4, "actgra_sketch_tokens"),
        ("train.actgra_rounding", "stochastic", "actgra_rounding"),
    ]:
        with pytest.raises(RLConfigError, match=match):
            config(**{key: value}).validate()


@pytest.mark.parametrize("lean", [False, True], ids=["default", "remainder4_frozen_embeddings"])
def test_rl_trainer_end_to_end_and_resume(tmp_path, lean):
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.trainer import TRAINER_STATE_FILE, RLTrainer
    from tests.test_rl import tiny_policy

    rows = [{"prompt": f"What is {i} plus {i + 1}?", "answer": str(2 * i + 1)} for i in range(30)]
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    policy = tiny_policy(tmp_path)

    def make(steps, resume=""):
        config = RLConfig()
        for key, value in {
            "model.policy": policy,
            "model.use_liger_kernel": False,
            "model.chat_template_kwargs": {"enable_thinking": False},
            "model.gradient_checkpointing": "full",
            "data.dataset": str(tmp_path / "data.jsonl"),
            "data.eval_size": 3,
            "rollout.backend": "hf",
            "rollout.batch_prompts": 3,
            "rollout.group_size": 3,
            "rollout.max_new_tokens": 8,
            "rewards.m.fn": "math",
            "rewards.m.weight": 0.0,
            "train.output_dir": str(tmp_path / "run"),
            "train.steps": steps,
            "train.learning_rate": 1e-3,
            "train.warmup_steps": 1,
            "train.save_steps": 2,
            "train.resume_from": resume,
            "train.optimizer": "actgra",
            "train.actgra_rank": 4,
            "train.actgra_refresh": 2,
            "train.actgra_sketch_tokens": 64,
            "train.actgra_rounding": "remainder4" if lean else "kahan",
            "train.actgra_train_embeddings": not lean,
            "loss.overlong_buffer": 2,
        }.items():
            config.set(key, value)
        return RLTrainer(config, rewards=[lambda completion: len(completion) / 40])

    trainer = make(3)
    assert isinstance(trainer.opt, ActGRA)
    projected = {id(layer.module.weight) for layer in trainer.opt.layers.values()}
    before = {n: p.detach().clone() for n, p in trainer.model.named_parameters()}
    trainer.train()
    moved = [n for n, p in trainer.model.named_parameters() if not torch.equal(p, before[n])]
    assert any(id(dict(trainer.model.named_parameters())[n]) in projected for n in moved)
    assert trainer.opt.updates == 3 and trainer.opt.refitted_at == 2
    embedding = trainer.model.get_input_embeddings().weight
    embedding_name = next(n for n, p in trainer.model.named_parameters() if p is embedding)
    assert torch.equal(embedding, before[embedding_name]) == lean
    assert (tmp_path / "run" / "step_2" / TRAINER_STATE_FILE).exists()

    resumed = make(4, resume="auto")
    # saved after two updates, before the third step's refit: the resumed run refits first, as the first one did
    assert resumed.start_step == 2 and resumed.opt.updates == 2 and resumed.opt.refitted_at == 0
    assert resumed.opt.needs_refit
    resumed.train()
    assert resumed.opt.updates == 4 and resumed.opt.refitted_at == 2


def test_warns_when_a_layer_is_bypassed(caplog):
    """A forward that uses a projected weight without calling its module (a fused kernel) leaves that layer without
    gradient: the step says so."""
    model = _model()
    opt = ActGRA(model, lr=1e-3, rank=8, sketch_tokens=40)
    _calibrate(opt, model, _batch(seed=5))
    mlp = model.model.layers[0].mlp
    mlp.forward = lambda x: torch.nn.functional.linear(  # gate / up / down read directly
        torch.nn.functional.silu(torch.nn.functional.linear(x, mlp.gate_proj.weight))
        * torch.nn.functional.linear(x, mlp.up_proj.weight),
        mlp.down_proj.weight,
    )
    _loss(model, _batch()).backward()
    with caplog.at_level("WARNING", logger="palingenesis.actgra"):
        opt.step()
    assert "3 of 14 projected layers received no gradient" in caplog.text


def test_refit_basis_is_close_to_the_activations_top_directions():
    """With activations whose spectrum decays (as real ones do), the two-pass randomized PCA keeps nearly as much of
    them as their exact top-r eigenvectors (the best any rank-r basis can); the inputs reach each layer through its
    module call, as in a forward."""
    model = _model()
    opt = ActGRA(model, lr=1e-3, rank=8, sketch_tokens=600)
    g = torch.Generator().manual_seed(0)
    inputs = {}
    for name, layer in opt.layers.items():
        width = layer.width
        scales = torch.arange(1, width + 1, dtype=torch.float32) ** -1.0  # a power-law spectrum
        rotation, _ = torch.linalg.qr(torch.randn(width, width, generator=g))
        inputs[name] = (torch.randn(600, width, generator=g) * scales) @ rotation.T

    def forward():
        with torch.no_grad():
            for name, layer in opt.layers.items():
                for chunk in inputs[name].split(200):
                    layer.module(chunk[None])

    opt.refit(forward)
    for name, layer in opt.layers.items():
        x = inputs[name].double()
        best = torch.linalg.eigvalsh(x.T @ x)[-8:].sum()
        kept = (x @ layer.basis.double().T).square().sum()
        assert float(kept / best) > 0.95, (name, float(kept / best))


def test_raises_when_every_projected_layer_is_bypassed():
    model = _model()
    opt = ActGRA(model, lr=1e-3, rank=8, sketch_tokens=40)
    _calibrate(opt, model, _batch(seed=5))
    opt.remove_hooks()  # as a forward that never calls the projected modules
    _loss(model, _batch()).backward()
    with pytest.raises(RuntimeError, match="no projected layer received a gradient"):
        opt.step()


def test_trainer_refit_waits_for_a_batch_with_sequences():
    """A step whose batch has nothing to train on (every group had one reward, the task learned) keeps the bases and
    refits at the next step with sequences, instead of failing on an empty calibration."""
    from types import SimpleNamespace

    from palingenesis.rl.trainer import RLTrainer

    model = _model()
    opt = ActGRA(model, lr=1e-3, rank=8, sketch_tokens=40)
    trainer = SimpleNamespace(opt=opt, model=model, device="cpu")
    assert RLTrainer._refit_projection(trainer, []) == {} and opt.needs_refit
    trajectory = SimpleNamespace(images=None, prompt_ids=list(range(5, 25)), tokens=list(range(30, 50)))
    metrics = RLTrainer._refit_projection(trainer, [[trajectory, trajectory]])
    assert "time/actgra_refit" in metrics and not opt.needs_refit and model.training
