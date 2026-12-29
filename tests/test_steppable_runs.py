"""Tests for Step 4: steppable runs (`Run`, `Step`, `recipe.start()`), `lr_scale`, `forward_backward`/`optim_step`."""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch


def _build_tiny_sft_fixture(tmp_path: Path, monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM

    import palingenesis as pgs
    import palingenesis.train as train_mod

    monkeypatch.setattr(
        train_mod,
        "_train_iter",
        lambda config, run: train_mod._train_on_iter(config, run, run.get("plugins"), 0, 1, torch.device("cpu")),
    )

    model_dir = tmp_path / "tiny_model"
    model_cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(model_cfg).save_pretrained(model_dir)

    class TinyTok:
        pad_token_id = 0
        eos_token_id = 1
        bos_token_id = 2
        pad_token = "<pad>"
        eos_token = "<eos>"
        padding_side = "right"
        chat_template = None

        def __len__(self):
            return 64

        def save_pretrained(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "tokenizer_config.json").write_text("{}")

        def __call__(
            self, text, add_special_tokens=False, truncation=False, max_length=None, return_tensors=None, **_kw
        ):
            ids = [3 + (ord(c) % 60) for c in str(text)]
            if max_length is not None:
                ids = ids[:max_length]
            mask = [1] * len(ids)
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                    "attention_mask": torch.tensor([mask], dtype=torch.long),
                }
            return {"input_ids": ids, "attention_mask": mask}

        def encode(self, text, add_special_tokens=False, **_kw):
            return self(text)["input_ids"]

        def decode(self, ids, skip_special_tokens=True):
            return "".join(chr(65 + (int(i) % 26)) for i in ids)

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_kw):
            text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            if add_generation_prompt:
                text += "\nassistant: "
            return self(text)["input_ids"] if tokenize else text

    rows = [
        {
            "messages": [
                {"role": "user", "content": f"question {i}"},
                {"role": "assistant", "content": f"answer {i}"},
            ]
        }
        for i in range(12)
    ]

    def make_cfg(out_dir: Path, max_steps: int = 4):
        return pgs.Config.from_dict(
            {
                "model": {
                    "name_or_path": str(model_dir),
                    "torch_dtype": "float32",
                    "attn_implementation": "eager",
                    "compile": False,
                    "use_liger_kernel": False,
                },
                "data": {"max_seq_length": 64, "packing": False, "num_workers": 0},
                "train": {
                    "output_dir": str(out_dir),
                    "per_device_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "max_steps": max_steps,
                    "learning_rate": 1e-3,
                    "lr_scheduler": "constant",
                    "warmup_ratio": 0.0,
                    "bf16": False,
                    "gradient_checkpointing": "none",
                    "save_steps": 0,
                    "logging_steps": 1,
                    "save_final": True,
                    "seed": 42,
                },
                "memory": {"chunked_loss": False},
            }
        )

    return TinyTok, rows, make_cfg


def test_steppable_sft_matches_fit_and_supports_controls(tmp_path, monkeypatch):
    import palingenesis as pgs

    TinyTok, rows, make_cfg = _build_tiny_sft_fixture(tmp_path, monkeypatch)

    # 1. Exact parity between fit() and start() when not altering lr_scale/stopping
    r_fit = pgs.SFT(make_cfg(tmp_path / "fit", max_steps=3), data=rows, tokenizer=TinyTok()).fit()
    step_losses = []
    with pgs.SFT(make_cfg(tmp_path / "step", max_steps=3), data=rows, tokenizer=TinyTok()).start() as run:
        for step in run:
            assert gc.isenabled() is True  # GC re-enabled while paused in user code!
            step_losses.append(step.metrics.get("train/loss"))
            assert "Step(" in repr(step)
            assert f"Step {step.n}" in step._repr_html_()
    assert len(step_losses) == 3
    assert run.result is not None
    assert run.result.global_step == r_fit.global_step == 3
    assert run.result.metrics["train/loss"] == pytest.approx(r_fit.metrics["train/loss"], rel=1e-5)

    # 2. Interactive controls: lr_scale, evaluate, save, sample, stop
    out_ctrl = tmp_path / "ctrl"
    seen_lrs: list[float] = []
    eval_metrics = None
    saved_path = None
    sampled = None
    with pgs.SFT(make_cfg(out_ctrl, max_steps=6), data=rows, eval_data=rows[:2], tokenizer=TinyTok()).start() as run:
        for step in run:
            seen_lrs.append(step.lr)
            if step.n == 1:
                run.lr_scale = 0.25
                eval_metrics = run.evaluate()
                saved_path = run.save("probe_1")
                sampled = run.sample(["hello"], max_new_tokens=4)
            if step.n == 2:
                run.stop()

    assert len(seen_lrs) == 2
    assert seen_lrs[1] == pytest.approx(seen_lrs[0] * 0.25, rel=1e-5)
    assert eval_metrics and "eval/loss" in eval_metrics
    assert saved_path is not None and saved_path.is_dir()
    assert isinstance(sampled, list) and len(sampled) == 1 and isinstance(sampled[0], str)
    assert run.result is not None and run.result.global_step == 2
    assert gc.isenabled() is True


def test_steppable_sft_early_break_and_low_level_forward_backward(tmp_path, monkeypatch):
    import palingenesis as pgs

    TinyTok, rows, make_cfg = _build_tiny_sft_fixture(tmp_path, monkeypatch)

    # 1. Early bare break closes cleanly, restores GC, and clears model refs (N2)
    with pgs.SFT(make_cfg(tmp_path / "break", max_steps=5), data=rows, tokenizer=TinyTok()).start() as run:
        for step in run:
            if step.n == 1:
                break
    assert gc.isenabled() is True
    assert run._ctrl.evaluate_fn is None  # refs cleared!

    # 2. Low-level researcher forward_backward + optim_step at a step boundary
    with pgs.SFT(make_cfg(tmp_path / "lowlevel", max_steps=5), data=rows, tokenizer=TinyTok()).start() as run:
        for step in run:
            if step.n == 1:
                ids = torch.randint(3, 60, (2, 16))
                labels = ids.clone()
                labels[:, :4] = -100
                window = [{"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}]
                fb_out = run.forward_backward(window)
                assert fb_out["tokens"] == 24.0 and fb_out["loss"] > 0
                extra_step = run.optim_step()
                assert extra_step.n == 2 and extra_step.grad_norm is not None and extra_step.grad_norm > 0
                run.stop()


def test_steppable_rl_and_opd_two_phase_hooks_present():
    """Verify RLTrainer and OPDTrainer expose two-phase `train_steps` yielding BEFORE `weights.publish()`."""
    import inspect

    from palingenesis.opd.trainer import OPDTrainer
    from palingenesis.rl.trainer import RLTrainer

    rl_src = inspect.getsource(RLTrainer.train_steps)
    assert "yield _step_cls(" in rl_src
    assert rl_src.index("yield _step_cls(") < rl_src.index("self.weights.publish()")
    # Must set the real stop flag checked by _should_stop() (self.stop_requested), never a typo like self._stop
    assert "self.stop_requested = True" in rl_src
    assert "except GeneratorExit:" in rl_src

    opd_src = inspect.getsource(OPDTrainer.train_steps)
    assert "yield _step_cls(" in opd_src
    assert opd_src.index("yield _step_cls(") < opd_src.rindex("self.weights.publish()")
    assert "except GeneratorExit:" in opd_src


def test_lr_scale_zero_then_restore_and_chunked_fb_parity(tmp_path, monkeypatch):
    """lr_scale=0.0 -> 0.5 restores the exact scheduled LR, and chunked forward_backward matches unchunked."""
    import palingenesis as pgs
    from palingenesis.sdk.run import forward_backward_window

    TinyTok, rows, make_cfg = _build_tiny_sft_fixture(tmp_path, monkeypatch)

    # 1. lr_scale = 0.0 then 0.5 preserves exact scheduled LR (not resetting to raw config LR)
    lrs: list[float] = []
    cfg = make_cfg(tmp_path / "lr_zero", max_steps=4)
    cfg.train.lr_scheduler = "cosine"
    cfg.train.warmup_ratio = 0.0
    with pgs.SFT(cfg, data=rows, tokenizer=TinyTok()).start() as run:
        for step in run:
            lrs.append(step.lr)
            if step.n == 1:
                run.lr_scale = 0.0
            elif step.n == 2:
                run.lr_scale = 0.5
    assert lrs[1] == 0.0
    assert 0.0 < lrs[2] < cfg.train.learning_rate * 0.5  # cosine decayed below peak * 0.5!

    # 2. forward_backward_window: exact shifted token count (position 0 ignored), chunked == unchunked, use_cache restored
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(7)
    model_a = LlamaForCausalLM(
        LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2)
    )
    model_b = LlamaForCausalLM(model_a.config)
    model_b.load_state_dict(model_a.state_dict())
    model_a.config.use_cache = True
    model_b.config.use_cache = True

    ids = torch.randint(3, 60, (2, 12))
    labels = ids.clone()  # position 0 IS valid in raw labels, must NOT be counted in shifted denominator!
    window = [{"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}]

    out_full = forward_backward_window(
        model_a, window, device=torch.device("cpu"), compute_dtype=torch.float32, bf16=False, ce_chunk_tokens=0
    )
    out_chunk = forward_backward_window(
        model_b, window, device=torch.device("cpu"), compute_dtype=torch.float32, bf16=False, ce_chunk_tokens=5
    )
    assert out_full["tokens"] == 22.0  # 2 * (12 - 1), NOT 24!
    assert out_chunk["tokens"] == 22.0
    assert out_chunk["loss"] == pytest.approx(out_full["loss"], rel=1e-5, abs=1e-6)
    assert model_a.config.use_cache is True and model_b.config.use_cache is True
    for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert torch.allclose(pa.grad, pb.grad, atol=1e-5, rtol=1e-5), f"grad mismatch on {na}"
