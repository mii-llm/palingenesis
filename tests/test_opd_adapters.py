"""Multi-adapter MOPD tests: heterogeneous frozen PEFT adapters, shared-base HF teachers,
zero-copy student LoRA sharing, shared multi-LoRA vLLM servers, and end-to-end OPD training.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from palingenesis.hooks import PluginContext
from palingenesis.lora import (
    BASE,
    LoRA,
    attach_frozen_adapter,
    fold_weight,
    inspect_peft_adapter,
    use_adapter,
)
from palingenesis.opd.config import OPDConfig, OPDConfigError
from palingenesis.opd.teachers import vllm_lora_rank
from palingenesis.opd.trainer import OPDTrainer

VOCAB = 128


def _tiny_llama(seed: int = 0, dtype: torch.dtype = torch.float32) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=VOCAB,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=False,
        )
    )
    model.config.use_cache = False
    model.config._attn_implementation = "sdpa"
    return model.to(dtype)


def _write_adapter(
    base_model: LlamaForCausalLM,
    dest: Path,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    rslora: bool = False,
    dora: bool = False,
    targets: list[str] | None = None,
    seed: int = 1,
    base_name: str = "tiny",
    default_key_style: bool = False,
    fan_in_fan_out: bool = False,
) -> Path:
    """Create a non-zero PEFT LoRA/DoRA adapter on `base_model` and write it in standard PEFT layout."""
    import copy

    m = copy.deepcopy(base_model).float()
    plugin = LoRA(rank=rank, alpha=alpha, rslora=rslora, dora=dora, targets=targets)
    ctx = PluginContext(config=type("C", (), {"model": type("M", (), {"student": base_name})()})())
    m = plugin.transform_model(m, ctx)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mod in plugin.modules.values():
            mod.lora_A.normal_(std=0.2, generator=g)
            mod.lora_B.normal_(std=0.2, generator=g)
            if mod.lora_magnitude is not None:
                mod.lora_magnitude.mul_(1.0 + 0.1 * torch.randn(mod.lora_magnitude.shape, generator=g))
    plugin.save_adapter(dest, ctx)

    if default_key_style or fan_in_fan_out:
        st_path = dest / "adapter_model.safetensors"
        tensors = load_file(str(st_path))
        rewritten = {}
        for k, v in tensors.items():
            if fan_in_fan_out and (".lora_A." in k or ".lora_B." in k):
                v = v.T.contiguous()
            if default_key_style:
                k = k.replace(".lora_A.weight", ".lora_A.default.weight").replace(
                    ".lora_B.weight", ".lora_B.default.weight"
                )
            rewritten[k] = v
        save_file(rewritten, str(st_path), metadata={"format": "pt"})
        if fan_in_fan_out:
            cfg = json.loads((dest / "adapter_config.json").read_text())
            cfg["fan_in_fan_out"] = True
            (dest / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return dest


def _folded_reference(base_model: LlamaForCausalLM, adapter_dir: Path) -> LlamaForCausalLM:
    """Fold a PEFT adapter into a fresh copy of `base_model` in float32 for exact numerical comparison."""
    import copy

    info = inspect_peft_adapter(adapter_dir)
    saved = load_file(str(adapter_dir / "adapter_model.safetensors"))
    ref = copy.deepcopy(base_model).float().eval()
    mods = dict(ref.named_modules())
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in saved.items():
        clean = k.removeprefix("base_model.model.")
        for suffix in (".lora_A.default.weight", ".lora_A.weight"):
            if clean.endswith(suffix):
                grouped.setdefault(clean[: -len(suffix)], {})["A"] = v.T if info.fan_in_fan_out else v
        for suffix in (".lora_B.default.weight", ".lora_B.weight"):
            if clean.endswith(suffix):
                grouped.setdefault(clean[: -len(suffix)], {})["B"] = v.T if info.fan_in_fan_out else v
        if clean.endswith(".lora_magnitude_vector"):
            grouped.setdefault(clean[: -len(".lora_magnitude_vector")], {})["M"] = v
    with torch.no_grad():
        for name, parts in grouped.items():
            a, b = parts["A"], parts["B"]
            r = a.shape[0]
            scaling = info.alpha / ((r**0.5) if info.rslora else r)
            mods[name].weight.copy_(fold_weight(mods[name].weight, a, b, scaling, parts.get("M")))
    return ref


# ── 1. Heterogeneous frozen PEFT adapters in lora.py ──────────────────────────


def test_heterogeneous_frozen_adapters_exact_parity_and_disjoint_targets(tmp_path):
    """Multiple frozen adapters with different ranks, scalings, rsLoRA, DoRA, and disjoint target modules
    on ONE base model match independently folded models and never bleed across adapters."""
    base = _tiny_llama(seed=0)
    a_math = _write_adapter(base, tmp_path / "math", rank=4, alpha=12.0, targets=["q_proj", "v_proj"], seed=10)
    a_code = _write_adapter(
        base,
        tmp_path / "code",
        rank=8,
        alpha=16.0,
        rslora=True,
        targets=["k_proj", "o_proj", "down_proj"],
        seed=20,
        default_key_style=True,
        fan_in_fan_out=True,
    )
    a_dora = _write_adapter(
        base, tmp_path / "dora", rank=4, alpha=8.0, dora=True, targets=["q_proj", "gate_proj"], seed=30
    )

    shared = _tiny_llama(seed=0).eval().requires_grad_(False)
    attach_frozen_adapter(shared, "math", a_math, dtype=torch.float32)
    attach_frozen_adapter(shared, "code", a_code, dtype=torch.float32)
    attach_frozen_adapter(shared, "dora", a_dora, dtype=torch.float32)

    # All attached teacher parameters must be frozen
    assert all(not p.requires_grad for p in shared.parameters())

    ids = torch.randint(0, VOCAB, (2, 16))
    with torch.no_grad():
        ref_base = _tiny_llama(seed=0).eval()(input_ids=ids).logits
        ref_math = _folded_reference(base, a_math)(input_ids=ids).logits
        ref_code = _folded_reference(base, a_code)(input_ids=ids).logits
        ref_dora = _folded_reference(base, a_dora)(input_ids=ids).logits

        # Default forward on has_default=False wrapper equals plain base
        got_default = shared(input_ids=ids).logits
        with use_adapter(BASE):
            got_base = shared(input_ids=ids).logits
        with use_adapter("math"):
            got_math = shared(input_ids=ids).logits
        with use_adapter("code"):
            got_code = shared(input_ids=ids).logits
        with use_adapter("dora"):
            got_dora = shared(input_ids=ids).logits

    torch.testing.assert_close(got_default, ref_base, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_base, ref_base, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_math, ref_math, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_code, ref_code, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_dora, ref_dora, rtol=1e-5, atol=1e-5)

    # Confirm all 4 outputs are genuinely distinct
    assert (got_math - got_base).abs().max() > 1e-2
    assert (got_code - got_math).abs().max() > 1e-2
    assert (got_dora - got_base).abs().max() > 1e-2


def test_attach_frozen_adapter_on_lora_student_isolates_disjoint_targets(tmp_path):
    """When a teacher adapter targets `k_proj` and the LoRA student targets `q_proj`, activating the teacher
    must NOT apply the student's `q_proj` adapter, and student forward must NOT apply the teacher's `k_proj`."""
    base = _tiny_llama(seed=0)
    a_teacher = _write_adapter(base, tmp_path / "teacher", rank=4, alpha=8.0, targets=["k_proj"], seed=42)

    student = _tiny_llama(seed=0)
    plugin = LoRA(rank=4, alpha=8.0, targets=["q_proj"])
    ctx = PluginContext(config=type("C", (), {})())
    student = plugin.transform_model(student, ctx)
    with torch.no_grad():
        for m in plugin.modules.values():
            m.lora_B.normal_(std=0.3)

    attach_frozen_adapter(student, "__teacher_t", a_teacher, dtype=torch.float32)

    ids = torch.randint(0, VOCAB, (2, 12))
    ref_teacher = _folded_reference(base, a_teacher)
    with torch.no_grad():
        with use_adapter("__teacher_t"):
            got_teacher = student(input_ids=ids).logits
        got_student = student(input_ids=ids).logits
        ref_t_logits = ref_teacher(input_ids=ids).logits
    torch.testing.assert_close(got_teacher, ref_t_logits, rtol=1e-5, atol=1e-5)
    assert (got_student - got_teacher).abs().max() > 1e-2


def test_attach_frozen_adapter_validation_errors(tmp_path):
    """Clear ValueError on unsupported PEFT options (bias, modules_to_save, lm_head, shape mismatch)."""
    base = _tiny_llama(seed=0)
    good = _write_adapter(base, tmp_path / "good", rank=4, targets=["q_proj"], seed=1)

    # 1. bias != none
    bad_bias = tmp_path / "bad_bias"
    bad_bias.mkdir()
    cfg = json.loads((good / "adapter_config.json").read_text())
    cfg["bias"] = "all"
    (bad_bias / "adapter_config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="bias"):
        inspect_peft_adapter(bad_bias)

    # 2. modules_to_save
    bad_mts = tmp_path / "bad_mts"
    bad_mts.mkdir()
    cfg = json.loads((good / "adapter_config.json").read_text())
    cfg["modules_to_save"] = ["lm_head"]
    (bad_mts / "adapter_config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="modules_to_save"):
        inspect_peft_adapter(bad_mts)

    # 3. lm_head adapter refused
    bad_head = tmp_path / "bad_head"
    bad_head.mkdir()
    cfg = json.loads((good / "adapter_config.json").read_text())
    (bad_head / "adapter_config.json").write_text(json.dumps(cfg))
    save_file(
        {
            "base_model.model.lm_head.lora_A.weight": torch.zeros(4, 32),
            "base_model.model.lm_head.lora_B.weight": torch.zeros(VOCAB, 4),
        },
        str(bad_head / "adapter_model.safetensors"),
    )
    with pytest.raises(ValueError, match="output head"):
        attach_frozen_adapter(_tiny_llama(seed=0), "bad", bad_head)

    # 4. Shape mismatch refused
    bad_shape = tmp_path / "bad_shape"
    bad_shape.mkdir()
    (bad_shape / "adapter_config.json").write_text(json.dumps(cfg))
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(4, 99),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(32, 4),
        },
        str(bad_shape / "adapter_model.safetensors"),
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        attach_frozen_adapter(_tiny_llama(seed=0), "bad", bad_shape)


# ── 2. OPDConfig validation for lora: and teachers.<name>.adapter ─────────────


def test_opd_config_lora_and_adapter_validation():
    def _base_cfg():
        cfg = OPDConfig()
        cfg.model.student = "Qwen/Qwen3-0.6B"
        cfg.set("teachers.math.model", "self")
        cfg.set("teachers.math.adapter", "/tmp/math_adapter")
        cfg.set("sources.s.path", "/tmp/prompts.jsonl")
        return cfg

    # Valid with full student + adapter teacher
    cfg = _base_cfg()
    cfg.validate()
    assert cfg.teachers["math"].model == "Qwen/Qwen3-0.6B"
    assert cfg.teachers["math"].adapter == "/tmp/math_adapter"

    # Valid with LoRA student
    cfg = _base_cfg()
    cfg.lora.rank = 16
    cfg.lora.alpha = 32.0
    cfg.validate()

    # Invalid: lora.alpha changed without lora.rank
    cfg = _base_cfg()
    cfg.lora.alpha = 64.0
    with pytest.raises(OPDConfigError, match="lora.rank"):
        cfg.validate()

    # Invalid: lora + muon
    cfg = _base_cfg()
    cfg.lora.rank = 16
    cfg.train.optimizer = "muon"
    with pytest.raises(OPDConfigError, match="muon"):
        cfg.validate()

    # Invalid: rollout.push native without lora.rank / with dora / without vllm (valid with sleep: level-1 offload)
    cfg = _base_cfg()
    cfg.rollout.push = "native"
    with pytest.raises(OPDConfigError, match="lora.rank"):
        cfg.validate()

    cfg = _base_cfg()
    cfg.lora.rank = 16
    cfg.rollout.backend = "vllm"
    cfg.rollout.sleep = True
    cfg.rollout.push = "native"
    cfg.validate()  # valid: VLLMColocateRollout uses level-1 sleep to preserve base weights

    cfg.rollout.sleep = False
    cfg.validate()  # valid!

    cfg.lora.dora = True
    with pytest.raises(OPDConfigError, match="dora"):
        cfg.validate()


# ── 3. End-to-end MOPD: shared teacher base AND zero-copy student sharing ────


class _FakeTokenizer:
    name_or_path = "tiny"
    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = 2
    bos_token_id = None
    all_special_ids = [0, 1, 2]
    added_tokens_decoder = {}

    def __len__(self):
        return VOCAB

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_):
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if "</assistant>" in text:
            return [1]
        ids = [3 + (ord(c) % (VOCAB - 4)) for c in text]
        return ids or [3]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids if not (skip_special_tokens and int(i) in (0, 1, 2)))

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 1

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)


def _write_prompts_jsonl(path: Path, n: int = 8) -> Path:
    rows = [{"messages": [{"role": "user", "content": f"Question number {i} solve it"}]} for i in range(n)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def _setup_tiny_opd_env(tmp_path: Path, monkeypatch):
    import palingenesis.opd.trainer as trainer_mod

    base_model = _tiny_llama(seed=0)
    model_dir = tmp_path / "base_model"
    base_model.save_pretrained(model_dir)
    a_math = _write_adapter(
        base_model,
        tmp_path / "a_math",
        rank=4,
        alpha=8.0,
        targets=["q_proj", "v_proj"],
        seed=11,
        base_name=str(model_dir),
    )
    a_code = _write_adapter(
        base_model,
        tmp_path / "a_code",
        rank=8,
        alpha=16.0,
        targets=["k_proj", "o_proj"],
        seed=22,
        base_name=str(model_dir),
    )
    p_math = _write_prompts_jsonl(tmp_path / "math.jsonl", n=6)
    p_code = _write_prompts_jsonl(tmp_path / "code.jsonl", n=6)
    p_base = _write_prompts_jsonl(tmp_path / "base.jsonl", n=6)

    tok = _FakeTokenizer()
    monkeypatch.setattr(trainer_mod.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    return base_model, model_dir, a_math, a_code, p_math, p_code, p_base


def test_mopd_zero_copy_shared_student_and_teachers_train_save_resume(tmp_path, monkeypatch):
    """LoRA student + 3 teachers (2 specialist adapters + unadapted base) on the SAME base model:
    - zero extra base copies (all teachers share trainer.student and trainer.head)
    - gradient_checkpointing works (eval() during teacher scoring, enable_input_require_grads for student)
    - student LoRA weights update while base + frozen teacher adapters remain bit-identical
    - save() writes clean folded HF weights + PEFT adapter/ with ZERO teacher `.roles.` leaked
    - resume restores student adapter cleanly
    """
    base_model, model_dir, a_math, a_code, p_math, p_code, p_base = _setup_tiny_opd_env(tmp_path, monkeypatch)

    cfg = OPDConfig()
    cfg.model.student = str(model_dir)
    cfg.model.use_liger_kernel = False
    cfg.model.gradient_checkpointing = True
    cfg.lora.rank = 4
    cfg.lora.alpha = 8.0
    cfg.lora.targets = ["q_proj", "v_proj"]
    cfg.set("teachers.math.model", "self")
    cfg.set("teachers.math.adapter", str(a_math))
    cfg.set("teachers.code.model", "self")
    cfg.set("teachers.code.adapter", str(a_code))
    cfg.set("teachers.base.model", "self")
    cfg.set("sources.math.path", str(p_math))
    cfg.set("sources.math.teacher", "math")
    cfg.set("sources.math.max_new_tokens", 8)
    cfg.set("sources.math.dev_size", 1)
    cfg.set("sources.code.path", str(p_code))
    cfg.set("sources.code.teacher", "code")
    cfg.set("sources.code.max_new_tokens", 8)
    cfg.set("sources.code.dev_size", 1)
    cfg.set("sources.base.path", str(p_base))
    cfg.set("sources.base.teacher", "base")
    cfg.set("sources.base.max_new_tokens", 8)
    cfg.set("sources.base.dev_size", 1)
    cfg.rollout.backend = "hf"
    cfg.rollout.batch_prompts = 3
    cfg.rollout.group_size = 1
    cfg.rollout.max_model_len = 128
    cfg.train.steps = 2
    cfg.train.eval_every = 0
    cfg.train.save_steps = 1
    cfg.train.learning_rate = 5e-3
    cfg.train.output_dir = str(tmp_path / "run")
    cfg.train.packing = "tree"

    trainer = OPDTrainer(cfg)

    # 1. Verify zero-copy sharing: ALL 3 teachers share trainer.student and trainer.head!
    for tname in ("math", "code", "base"):
        teacher = trainer.routes[tname].teacher
        assert teacher.model is trainer.student
        assert teacher.head is trainer.head
        assert teacher.shared_with_student is True
        assert teacher.packing_support is trainer.packing_support

    # 2. Snapshot frozen weights + frozen teacher adapters + student adapters before training
    frozen_snap = {n: p.detach().clone() for n, p in trainer.student.named_parameters() if not p.requires_grad}
    student_snap = {n: p.detach().clone() for n, p in trainer.student.named_parameters() if p.requires_grad}
    assert any("__teacher_math" in n for n in frozen_snap)
    assert any("__teacher_code" in n for n in frozen_snap)
    assert all("__teacher_" not in n for n in student_snap)

    # 3. Verify each shared teacher scores identically to its independently folded reference
    from palingenesis.opd.align import TeacherView

    view = TeacherView(input_ids=[3, 4, 5, 6, 7, 8, 9, 10, 11, 12], prompt_len=5)
    for tname, adir in (("math", a_math), ("code", a_code), ("base", None)):
        sc = trainer.routes[tname].teacher.score([view], top_k=0)[0]
        ref_m = (_folded_reference(base_model, adir) if adir else base_model.float()).to(trainer.device).eval()
        with torch.no_grad():
            ids_t = torch.tensor([view.input_ids[:-1]], device=trainer.device)
            logits = ref_m(input_ids=ids_t).logits[0, view.prompt_len - 1 :].float()
            targets = torch.tensor(view.input_ids[view.prompt_len :], device=trainer.device)
            ref_lp = torch.log_softmax(logits, -1).gather(1, targets[:, None]).squeeze(1).cpu()
        torch.testing.assert_close(sc.token_lp, ref_lp, rtol=2e-2, atol=2e-2)  # bf16 base vs fp32 ref

    # 4. Run 2 real MOPD steps
    trainer.train()

    # Frozen base + frozen teacher adapters must be bit-identical
    for n, old in frozen_snap.items():
        cur = dict(trainer.student.named_parameters())[n]
        torch.testing.assert_close(cur, old, rtol=0, atol=0, msg=f"frozen param {n} mutated!")

    # Student trainable LoRA must have moved
    student_delta = max(
        (dict(trainer.student.named_parameters())[n] - old).abs().max().item() for n, old in student_snap.items()
    )
    assert student_delta > 1e-5

    # 5. Saved checkpoint & final export must NOT leak any teacher `.roles.` keys
    final_dir = tmp_path / "run" / "final"
    assert (final_dir / "adapter" / "adapter_model.safetensors").is_file()
    saved_adapter = load_file(str(final_dir / "adapter" / "adapter_model.safetensors"))
    assert all("__teacher_" not in k and ".roles." not in k for k in saved_adapter)
    reloaded = LlamaForCausalLM.from_pretrained(final_dir)
    assert all(".roles." not in k and "lora_" not in k for k in reloaded.state_dict())

    # 6. Resume from step_1 works cleanly
    cfg2 = OPDConfig()
    cfg2.model.student = str(model_dir)
    cfg2.model.use_liger_kernel = False
    cfg2.lora.rank = 4
    cfg2.lora.alpha = 8.0
    cfg2.lora.targets = ["q_proj", "v_proj"]
    cfg2.set("teachers.math.model", "self")
    cfg2.set("teachers.math.adapter", str(a_math))
    cfg2.set("sources.math.path", str(p_math))
    cfg2.set("sources.math.teacher", "math")
    cfg2.set("sources.math.max_new_tokens", 8)
    cfg2.set("sources.math.dev_size", 1)
    cfg2.rollout.backend = "hf"
    cfg2.rollout.batch_prompts = 2
    cfg2.rollout.max_model_len = 128
    cfg2.train.steps = 2
    cfg2.train.eval_every = 0
    cfg2.train.output_dir = str(tmp_path / "run")
    cfg2.train.resume_from = str(tmp_path / "run" / "step_1")
    resumed = OPDTrainer(cfg2)
    assert resumed.start_step == 1
    assert resumed.routes["math"].teacher.model is resumed.student


def test_mopd_full_student_shares_one_teacher_base_and_single_offload_trip(tmp_path, monkeypatch):
    """Full-weight student + 3 teachers on a shared teacher base:
    - loads ONE shared teacher base model (separate from student)
    - with offload=True, Pipeline.run() moves the shared base to device ONCE per batch for all active teachers
    """
    _, model_dir, a_math, a_code, p_math, p_code, p_base = _setup_tiny_opd_env(tmp_path, monkeypatch)

    cfg = OPDConfig()
    cfg.model.student = str(model_dir)
    cfg.model.use_liger_kernel = False
    cfg.set("teachers.math.model", str(model_dir))
    cfg.set("teachers.math.adapter", str(a_math))
    cfg.set("teachers.math.offload", True)
    cfg.set("teachers.code.model", str(model_dir))
    cfg.set("teachers.code.adapter", str(a_code))
    cfg.set("teachers.code.offload", True)
    cfg.set("teachers.base.model", str(model_dir))
    cfg.set("teachers.base.offload", True)
    cfg.set("sources.math.path", str(p_math))
    cfg.set("sources.math.teacher", "math")
    cfg.set("sources.math.max_new_tokens", 6)
    cfg.set("sources.math.dev_size", 1)
    cfg.set("sources.code.path", str(p_code))
    cfg.set("sources.code.teacher", "code")
    cfg.set("sources.code.max_new_tokens", 6)
    cfg.set("sources.code.dev_size", 1)
    cfg.set("sources.base.path", str(p_base))
    cfg.set("sources.base.teacher", "base")
    cfg.set("sources.base.max_new_tokens", 6)
    cfg.set("sources.base.dev_size", 1)
    cfg.rollout.backend = "hf"
    cfg.rollout.batch_prompts = 3
    cfg.rollout.max_model_len = 128
    cfg.train.steps = 1
    cfg.train.eval_every = 0
    cfg.train.output_dir = str(tmp_path / "run_full")

    trainer = OPDTrainer(cfg)
    t_math = trainer.routes["math"].teacher
    t_code = trainer.routes["code"].teacher
    t_base = trainer.routes["base"].teacher
    assert t_math.model is t_code.model is t_base.model
    assert t_math.model is not trainer.student

    # Count .to() calls on the shared teacher base during one Pipeline.run covering all 3 teachers
    moves: list[str] = []
    orig_to = t_math.model.to

    def _tracked_to(*args, **kwargs):
        if args:
            moves.append(str(args[0]))
        return orig_to(*args, **kwargs)

    t_math.model.to = _tracked_to
    reqs = [
        trainer.pipeline.request([{"role": "user", "content": "hi 1"}], 4, {}, "math", "math"),
        trainer.pipeline.request([{"role": "user", "content": "hi 2"}], 4, {}, "code", "code"),
        trainer.pipeline.request([{"role": "user", "content": "hi 3"}], 4, {}, "base", "base"),
    ]
    batch = trainer.pipeline.run(reqs, temperature=1.0)
    assert len(batch.samples) == 3
    # Exactly 1 trip to device + 1 trip back to cpu across all 3 teachers (not 3 trips!)
    assert len(moves) == 2 and moves[1] == "cpu", moves


# ── 4. Shared multi-LoRA VLLMServer + VLLMTeacher routing ─────────────────────


def test_vllm_rank_bucketing():
    assert vllm_lora_rank(1) == 1
    assert vllm_lora_rank(4) == 8
    assert vllm_lora_rank(12) == 16
    assert vllm_lora_rank(16) == 16
    assert vllm_lora_rank(24) == 32
    assert vllm_lora_rank(64) == 64
    with pytest.raises(ValueError, match="exceeds"):
        vllm_lora_rank(1024)


def test_shared_vllm_multi_lora_server_launch_and_model_routing(tmp_path, monkeypatch):
    """3 backend: vllm teachers on the same base (2 adapters + base) launch ONE VLLMServer with right-sized
    --enable-lora / --max-lora-rank / --max-loras / --lora-modules, and each teacher routes its own model name."""
    base_model, model_dir, _, _, _, _, _ = _setup_tiny_opd_env(tmp_path, monkeypatch)
    a1 = _write_adapter(base_model, tmp_path / "v_a1", rank=12, alpha=24.0, targets=["q_proj"], seed=1)
    a2 = _write_adapter(base_model, tmp_path / "v_a2", rank=24, alpha=48.0, targets=["v_proj"], seed=2)
    a_dora = _write_adapter(base_model, tmp_path / "v_dora", rank=4, alpha=8.0, dora=True, targets=["q_proj"], seed=3)

    launched: list[tuple[str, str, str, list[str]]] = []
    sent_models: list[str] = []

    class _FakeVLLMServer:
        def __init__(self, model, url="", args=(), log_path="", **_):
            self.model = model
            self.url = url or "http://127.0.0.1:9999"
            self.args = list(args)
            launched.append((model, url, log_path, list(args)))

        def complete(self, prompts, parallel=4, model=None, **params):
            sent_models.append(model or self.model)
            return [
                {"prompt_logprobs": [{str(tok_id): {"logprob": -0.5, "rank": 1}} for tok_id in seq]} for seq in prompts
            ]

        def close(self):
            pass

    cfg = OPDConfig()
    cfg.model.student = str(model_dir)
    cfg.set("teachers.math.model", str(model_dir))
    cfg.set("teachers.math.adapter", str(a1))
    cfg.set("teachers.math.backend", "vllm")
    cfg.set("teachers.math.gpu_memory_utilization", 0.35)
    cfg.set("teachers.code.model", str(model_dir))
    cfg.set("teachers.code.adapter", str(a2))
    cfg.set("teachers.code.backend", "vllm")
    cfg.set("teachers.code.gpu_memory_utilization", 0.25)
    cfg.set("teachers.base.model", str(model_dir))
    cfg.set("teachers.base.backend", "vllm")
    cfg.set("sources.s.path", "/tmp/p.jsonl")

    trainer = object.__new__(OPDTrainer)
    trainer.config = cfg
    trainer.servers = []
    trainer._server = lambda model, url, role, args: _FakeVLLMServer(model, url=url, args=args, log_path=role)

    teachers = trainer._build_vllm_teachers()
    # Exactly ONE server launched for all 3 teachers!
    assert len(launched) == 1
    _, _, _, args = launched[0]
    assert "--enable-lora" in args
    # max(12, 24) = 24 -> bucket 32!
    assert args[args.index("--max-lora-rank") + 1] == "32"
    assert args[args.index("--max-loras") + 1] == "2"
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.35"
    assert "--lora-modules" in args
    lm_idx = args.index("--lora-modules")
    lora_specs = set(args[lm_idx + 1 : lm_idx + 3])
    assert lora_specs == {f"teacher_math={a1.resolve()}", f"teacher_code={a2.resolve()}"}

    # All 3 VLLMTeacher instances share the exact same server object, targeting distinct model names
    assert teachers["math"].server is teachers["code"].server is teachers["base"].server
    assert teachers["math"].model == "teacher_math"
    assert teachers["code"].model == "teacher_code"
    assert teachers["base"].model == str(model_dir)

    for tname in ("math", "code", "base"):
        teachers[tname].score_targets([[3, 4, 5, 6]], [[2, 3]], top_k=1)
    assert sent_models == ["teacher_math", "teacher_code", str(model_dir)]

    # DoRA refused cleanly on vLLM backend
    cfg_dora = OPDConfig()
    cfg_dora.model.student = str(model_dir)
    cfg_dora.set("teachers.d.model", str(model_dir))
    cfg_dora.set("teachers.d.adapter", str(a_dora))
    cfg_dora.set("teachers.d.backend", "vllm")
    cfg_dora.set("sources.s.path", "/tmp/p.jsonl")
    trainer.config = cfg_dora
    with pytest.raises(OPDConfigError, match="DoRA"):
        trainer._build_vllm_teachers()


def test_external_vllm_server_dynamic_load_and_named_adapter(tmp_path, monkeypatch):
    """External vLLM server at `url`: pre-registered name is validated via /v1/models; local path calls
    /v1/load_lora_adapter dynamically."""
    base_model, model_dir, _, _, _, _, _ = _setup_tiny_opd_env(tmp_path, monkeypatch)
    a_local = _write_adapter(base_model, tmp_path / "a_local", rank=4, alpha=8.0, targets=["q_proj"], seed=5)

    loaded_calls: list[tuple[str, str]] = []

    class _RemoteServer:
        def __init__(self, model, url="", args=(), log_path=""):
            self.model = model
            self.url = url
            self._models = {model, "preloaded-sql"}

        def loaded_models(self):
            return set(self._models)

        def load_lora_adapter(self, name, path, *, inplace=False):
            loaded_calls.append((name, path))
            self._models.add(name)

    cfg = OPDConfig()
    cfg.model.student = str(model_dir)
    cfg.set("teachers.sql.model", str(model_dir))
    cfg.set("teachers.sql.adapter", "preloaded-sql")
    cfg.set("teachers.sql.backend", "vllm")
    cfg.set("teachers.sql.url", "http://gpu-box:8000")
    cfg.set("teachers.math.model", str(model_dir))
    cfg.set("teachers.math.adapter", str(a_local))
    cfg.set("teachers.math.backend", "vllm")
    cfg.set("teachers.math.url", "http://gpu-box:8000")
    cfg.set("sources.s.path", "/tmp/p.jsonl")

    trainer = object.__new__(OPDTrainer)
    trainer.config = cfg
    trainer.servers = []
    created = []
    trainer._server = lambda model, url, role, args: created.append(url) or _RemoteServer(model, url=url)

    teachers = trainer._build_vllm_teachers()
    assert len(created) == 1  # single client for shared URL
    assert teachers["sql"].model == "preloaded-sql"
    assert teachers["math"].model == "teacher_math"
    assert loaded_calls == [("teacher_math", str(a_local.resolve()))]


def test_lora_init_adapter_and_native_rollout_sync(tmp_path, monkeypatch):
    """lora.init_adapter initializes the student's trainable adapter from a specialist PEFT dir, and
    _sync_native_adapter writes the PEFT adapter, loads it on the engine, and prunes stale versions."""
    base_model, model_dir, a_math, _, p_math, _, _ = _setup_tiny_opd_env(tmp_path, monkeypatch)

    cfg = OPDConfig()
    cfg.model.student = str(model_dir)
    cfg.model.use_liger_kernel = False
    cfg.lora.rank = 4
    cfg.lora.alpha = 8.0
    cfg.lora.targets = ["q_proj", "v_proj"]
    cfg.lora.init_adapter = str(a_math)
    cfg.set("teachers.math.model", "self")
    cfg.set("teachers.math.adapter", str(a_math))
    cfg.set("sources.math.path", str(p_math))
    cfg.set("sources.math.teacher", "math")
    cfg.set("sources.math.max_new_tokens", 6)
    cfg.set("sources.math.dev_size", 1)
    cfg.rollout.backend = "hf"
    cfg.rollout.batch_prompts = 2
    cfg.rollout.max_model_len = 128
    cfg.train.steps = 1
    cfg.train.eval_every = 0
    cfg.train.output_dir = str(tmp_path / "run_init")

    trainer = OPDTrainer(cfg)
    # Student's initial output must equal teacher math's output because init_adapter loaded a_math!
    ids = torch.randint(0, VOCAB, (1, 10), device=trainer.device)
    trainer.student.eval()
    with torch.no_grad():
        student_logits = trainer.student(input_ids=ids).logits
        with use_adapter("__teacher_math"):
            teacher_logits = trainer.student(input_ids=ids).logits
    torch.testing.assert_close(student_logits, teacher_logits, rtol=1e-2, atol=1e-2)

    # Exercise native adapter push & stale-dir pruning
    calls: list[tuple[str, str, int]] = []

    class _FakeNativeEngine:
        version = 0
        default_adapter = ""

        def load_adapter(self, name, path, version):
            assert (Path(path) / "adapter_model.safetensors").is_file()
            assert (Path(path) / "adapter_config.json").is_file()
            calls.append((name, path, version))

    eng = _FakeNativeEngine()
    trainer._sync_native_adapter(eng, 1)
    trainer._sync_native_adapter(eng, 2)
    trainer._sync_native_adapter(eng, 3)
    assert eng.version == 3 and eng.default_adapter == "student"
    assert [c[2] for c in calls] == [1, 2, 3]
    # v1 pruned when v3 was pushed; v2 and v3 retained
    root = tmp_path / "run_init" / "_rollout_adapter"
    assert not (root / "v1").exists() and (root / "v2").exists() and (root / "v3").exists()
