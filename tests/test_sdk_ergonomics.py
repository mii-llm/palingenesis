"""Tests for ergonomic SDK constructors, step-0 manual mode, EvalResult/compare, Job.follow, sparkline, and pgs.envs."""

from __future__ import annotations

import gc
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch


def _tiny_model_and_tok(tmp_path: Path):
    from transformers import LlamaConfig, LlamaForCausalLM

    model_dir = tmp_path / "tiny_m"
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
    ).save_pretrained(model_dir)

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
            return " ".join(str(int(x)) for x in ids)

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_kw):
            text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            if add_generation_prompt:
                text += "\nassistant: "
            return self(text)["input_ids"] if tokenize else text

    return model_dir, TinyTok()


def test_ergonomic_recipe_constructors_and_overrides():
    import palingenesis as pgs

    sft = pgs.SFT(
        model="Qwen/Qwen3-4B",
        output_dir="runs/ergo_sft",
        lr=3e-5,
        steps=120,
        batch_size=4,
        grad_accum=2,
        seq_len=2048,
        packing=True,
        lora_rank=16,
        overrides={"memory.chunked_loss": True},
    )
    assert sft.config.model.name_or_path == "Qwen/Qwen3-4B"
    assert sft.config.train.learning_rate == 3e-5
    assert sft.config.train.max_steps == 120
    assert sft.config.train.per_device_batch_size == 4
    assert sft.config.train.gradient_accumulation_steps == 2
    assert sft.config.data.max_seq_length == 2048
    assert sft.config.data.packing is True
    assert sft.config.plugins.custom == [{"class": "palingenesis.lora:LoRA", "args": {"rank": 16, "alpha": 32}}]
    assert sft.config.memory.chunked_loss is True

    dpo = pgs.DPO(model="Qwen/Qwen3-4B", lr=1e-6, steps=50)
    assert dpo.config.dpo.enabled is True and dpo.config.train.learning_rate == 1e-6

    rl = pgs.RL(model="Qwen/Qwen3-4B", env="wordle", loss="decoupled", backend="hf", steps=40, lr=5e-6)
    assert rl.config.model.policy == "Qwen/Qwen3-4B"
    assert rl.config.env.type == "wordle" and rl.env is None
    assert rl.config.loss.type == "decoupled" and rl.config.rollout.backend == "hf"

    opd = pgs.OPD(student="Qwen/Qwen3-4B", steps=30, lr=1e-5)
    assert opd.config.model.student == "Qwen/Qwen3-4B" and opd.config.train.steps == 30

    ev = pgs.Eval(model="runs/sft/final", tasks=["gsm8k"], k=4, modes=["plain"], limit=10, backend="hf")
    assert ev.config.model.path == "runs/sft/final"
    assert [t.name for t in ev.config.tasks] == ["gsm8k"]
    assert ev.config.run.k == 4 and ev.config.run.modes == ["plain"] and ev.config.run.limit == 10


def test_step_zero_manual_researcher_loop_without_dataset(tmp_path, monkeypatch):
    """recipe.start(manual=True) starts at step 0 with NO dataset and drives forward_backward/optim_step cleanly."""
    import palingenesis as pgs
    import palingenesis.train as train_mod

    monkeypatch.setattr(
        train_mod,
        "_train_iter",
        lambda config, run: train_mod._train_on_iter(config, run, run.get("plugins"), 0, 1, torch.device("cpu")),
    )
    model_dir, tok = _tiny_model_and_tok(tmp_path)
    out_dir = tmp_path / "manual_run"

    recipe = pgs.SFT(
        model=model_dir,
        output_dir=out_dir,
        lr=1e-3,
        steps=10,
        tokenizer=tok,
        overrides={
            "model.torch_dtype": "float32",
            "model.attn_implementation": "eager",
            "model.compile": False,
            "model.use_liger_kernel": False,
            "train.bf16": False,
            "train.gradient_checkpointing": "none",
            "train.save_final": True,
            "memory.chunked_loss": False,
        },
    )

    with recipe.start(manual=True) as run:
        assert run.step is not None and run.step.n == 0
        losses = []
        for _ in range(2):
            ids = torch.randint(3, 60, (2, 16))
            labels = ids.clone()
            labels[:, :4] = -100
            fb = run.forward_backward([{"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}])
            assert fb["tokens"] == 24.0 and fb["loss"] > 0
            losses.append(fb["loss"])
            st = run.optim_step()
            assert st.grad_norm is not None and st.grad_norm > 0
        saved = run.save("probe_manual")
        assert saved is not None and saved.is_dir()
        samples = run.sample(["hello"], max_new_tokens=3)
        assert len(samples) == 1 and isinstance(samples[0], str)

    assert gc.isenabled() is True
    assert run._ctrl.forward_backward_fn is None  # refs cleared on exit
    assert run.result is not None
    assert run.result.global_step == 2
    assert run.result.tokens_total == 48
    assert (out_dir / "final").is_dir()


def test_eval_result_compare_chaining_and_sparkline(tmp_path):
    import palingenesis as pgs

    # 1. Per-item JSONL compare + EvalResult.compare chaining
    base_dir = tmp_path / "eval_base"
    cand_dir = tmp_path / "eval_cand"
    base_dir.mkdir()
    cand_dir.mkdir()
    base_file = base_dir / "gsm8k.plain.jsonl"
    cand_file = cand_dir / "gsm8k.plain.jsonl"
    with base_file.open("w") as fa, cand_file.open("w") as fb:
        for i in range(40):
            fa.write(json.dumps({"id": f"q{i}", "scores": [1.0 if i < 12 else 0.0]}) + "\n")
            fb.write(json.dumps({"id": f"q{i}", "scores": [1.0 if i < 32 else 0.0]}) + "\n")

    cmp = pgs.compare(base_file, cand_file, require="better", resamples=500, seed=0)
    assert cmp.ok is True and bool(cmp) is True
    assert cmp.paired_items == 40 and cmp.diff == pytest.approx(0.5)
    assert "PASS" in repr(cmp) and "PASS" in cmp._repr_html_()

    cmp_rev = pgs.compare(cand_file, base_file, require="not_worse", margin=0.05, resamples=500, seed=0)
    assert cmp_rev.ok is False

    ev_base = pgs.EvalResult.from_report(
        {
            "model": "base",
            "output_dir": str(base_dir),
            "results": [{"task": "gsm8k", "mode": "plain", "score": 0.30, "results": str(base_file)}],
            "overall": {"mean_score": 0.30},
        }
    )
    ev_cand = pgs.EvalResult.from_report(
        {
            "model": "cand",
            "output_dir": str(cand_dir),
            "results": [{"task": "gsm8k", "mode": "plain", "score": 0.80, "results": str(cand_file)}],
            "overall": {"mean_score": 0.80},
        }
    )
    assert ev_cand["model"] == "cand"  # backward-compatible dict indexing
    assert ev_cand.scores == {("gsm8k", "plain"): 0.80}
    assert "EvalResult" in ev_cand._repr_html_()
    by_pair = ev_cand.compare(ev_base, require="better", resamples=500, seed=0)
    assert by_pair[("gsm8k", "plain")].ok is True

    # 2. Result inline SVG sparkline (zero external deps) & Result.eval missing checkpoint error
    run_dir = tmp_path / "run_spark"
    run_dir.mkdir()
    with (run_dir / "metrics.jsonl").open("w") as fh:
        for s, loss in [(1, 2.5), (2, 1.8), (3, 1.2), (4, 0.9)]:
            fh.write(json.dumps({"step": s, "train/loss": loss}) + "\n")
    res = pgs.open(run_dir)
    svg = res.sparkline()
    assert "<svg" in svg and "<polyline" in svg and "train/loss" in svg
    assert "<svg" in res._repr_html_()
    with pytest.raises(pgs.PalingenesisError, match="No saved final model"):
        res.eval(tasks=["gsm8k"])


def test_launch_serializes_importable_rewards_env_and_job_follow(tmp_path):
    import palingenesis as pgs
    from palingenesis.rl.rewards import exact_reward

    # 1. Importable reward function serializes cleanly into launch_config.yaml
    out_rl = tmp_path / "rl_launch"
    rl_recipe = pgs.RL(
        model="dummy-policy",
        rewards={"exact": (exact_reward, 2.0)},
        output_dir=out_rl,
    )
    job = pgs.launch(
        rl_recipe,
        output_dir=out_rl,
        command=[
            sys.executable,
            "-c",
            "import time; print('line 1', flush=True); time.sleep(0.1); print('end: finished', flush=True)",
        ],
    )
    buf = io.StringIO()
    job.follow(poll_s=0.02, tail=10, stream=buf)
    assert job.wait(timeout=5.0) == 0
    streamed = buf.getvalue()
    assert "line 1" in streamed and "end: finished" in streamed
    written_yaml = (out_rl / "launch_config.yaml").read_text()
    assert "palingenesis.rl.rewards:exact_reward" in written_yaml

    # 2. Local reward closure is still refused loudly
    def local_reward(completion):
        return 1.0

    with pytest.raises(pgs.PalingenesisError, match="local_reward"):
        pgs.launch(pgs.RL(model="dummy", rewards=[local_reward]), output_dir=tmp_path / "bad_rl")


def test_pgs_envs_and_full_sdk_stay_torch_free():
    code = (
        "import sys, time, palingenesis as pgs\n"
        "t0 = time.perf_counter()\n"
        "_ = (\n"
        "    pgs.SFT, pgs.DPO, pgs.KD, pgs.RL, pgs.OPD, pgs.Eval,\n"
        "    pgs.Run, pgs.Step, pgs.Job, pgs.launch, pgs.attach, pgs.open,\n"
        "    pgs.EvalResult, pgs.CompareResult, pgs.compare, pgs.envs,\n"
        "    pgs.EngineCapabilities, pgs.list_components, pgs.testing,\n"
        ")\n"
        "names = pgs.envs.names()\n"
        "assert 'wordle' in names\n"
        "assert 'torch' not in sys.modules, 'torch imported eagerly!'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
