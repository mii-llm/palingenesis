"""Tests for Step 2: public Python SDK surface, ConfigBase, RunScope, Result/Report, in-memory data."""

from __future__ import annotations

import gc
import json
import logging
import os
import random
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

# --------------------------------------------------------------------------- 5.1 Lazy exports & py.typed


def test_top_level_imports_are_lazy_and_avoid_module_collisions():
    """Importing palingenesis and accessing SDK/config symbols must never eagerly import torch."""
    code = (
        "import sys\n"
        "import palingenesis as pgs\n"
        "assert 'torch' not in sys.modules\n"
        "for name in ('SFT', 'DPO', 'KD', 'RL', 'OPD', 'Eval', 'Config', 'RLConfig', 'OPDConfig', 'EvalConfig',\n"
        "             'Report', 'Result', 'RunScope', 'open', 'TrainerPlugin', 'Ramp', 'PalingenesisError'):\n"
        "    assert getattr(pgs, name) is not None, name\n"
        "assert 'torch' not in sys.modules, 'torch imported eagerly by public SDK exports!'\n"
        "# Submodule names must never be shadowed by top-level functions (Section 5.1)\n"
        "for forbidden in ('train', 'distill', 'eval', 'merge'):\n"
        "    assert forbidden not in pgs.__all__\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_py_typed_marker_exists():
    import palingenesis

    pkg_dir = Path(palingenesis.__file__).parent
    assert (pkg_dir / "py.typed").is_file()


# --------------------------------------------------------------------------- 5.2 ConfigBase & PalingenesisError


def test_config_base_uniform_api_across_all_four_configs():
    import palingenesis as pgs

    # Compact repr: default Config is 8 chars instead of 5,333 chars!
    c0 = pgs.Config()
    assert repr(c0) == "Config()"
    assert "all defaults" in c0._repr_html_()

    c1 = c0.replace({"train.max_steps": 12}, model={"name_or_path": "org/tiny"})
    assert c0.train.max_steps == -1  # original untouched
    assert c1.train.max_steps == 12
    assert c1.model.name_or_path == "org/tiny"
    assert repr(c1) == "Config(model.name_or_path='org/tiny', train.max_steps=12)"
    assert c1.diff() == {
        "model.name_or_path": ("meta-llama/Llama-3.1-8B-Instruct", "org/tiny"),
        "train.max_steps": (-1, 12),
    }
    assert "train.max_steps" in c1._repr_html_()

    # from_dict + to_yaml(changed_only=True) round-trip
    c2 = pgs.Config.from_dict({"model": {"name_or_path": "org/tiny"}, "train": {"max_steps": 12}})
    assert c2.diff(c1) == {}
    minimal_yaml = c1.to_yaml(changed_only=True)
    assert "max_steps: 12" in minimal_yaml
    assert "adam_beta1" not in minimal_yaml

    # RLConfig from_dict shorthand & callable serialization safety
    rl = pgs.RLConfig.from_dict({"model": {"policy": "org/m"}, "rewards": {"acc": "math"}})
    assert rl.rewards["acc"].fn == "math"
    assert repr(rl).startswith("RLConfig(")

    def my_fn():
        return 1.0

    rl_with_obj = rl.replace()
    rl_with_obj.env.args["custom"] = my_fn
    d = rl_with_obj.to_dict()
    json.dumps(d)  # must not raise TypeError!
    assert d["env"]["args"]["custom"]["python"].endswith("my_fn")

    # OPDConfig & EvalConfig
    opd = pgs.OPDConfig.from_dict({"model": {"student": "org/s"}, "train": {"steps": 5}})
    assert opd.train.steps == 5
    assert "train.steps=5" in repr(opd)

    ev = pgs.EvalConfig.from_dict({"model": {"path": "runs/final"}, "engine": {"backend": "hf"}})
    assert ev.model.path == "runs/final" and ev.engine["backend"] == "hf"

    # JSON Schema generation for all 4 config classes
    for cls in (pgs.Config, pgs.RLConfig, pgs.OPDConfig, pgs.EvalConfig):
        schema = cls.json_schema()
        assert schema["$schema"].startswith("https://json-schema.org/")
        assert schema["type"] == "object"
        assert "properties" in schema and len(schema["properties"]) >= 3


def test_palingenesis_error_hierarchy():
    import palingenesis as pgs

    for err_cls in (pgs.ConfigError, pgs.RLConfigError, pgs.OPDConfigError, pgs.EvalConfigError, pgs.PluginError):
        assert issubclass(err_cls, pgs.PalingenesisError)
    assert issubclass(pgs.EvalConfigError, ValueError)
    err = pgs.PalingenesisError("bad option", hint="try 1e-5", option="train.learning_rate")
    assert err.message == "bad option"
    assert err.hint == "try 1e-5"
    assert err.option == "train.learning_rate"
    assert "Hint: try 1e-5" in str(err)


# --------------------------------------------------------------------------- 5.6 RunScope


def test_run_scope_restores_gc_loggers_env_and_warns_irreversible():
    from palingenesis.sdk.scope import RunScope, check_irreversible_conflict, record_irreversible

    gc.enable()
    root = logging.getLogger()
    orig_root_level = root.level
    orig_tf_level = logging.getLogger("transformers").level
    orig_rank = os.environ.get("RANK")
    rng_before = random.getstate()

    with pytest.raises(RuntimeError, match="simulated crash"):
        with RunScope(restore_random=True, clear_cuda_on_exit=False, notebook_logging=True):
            gc.disable()
            root.setLevel(logging.CRITICAL)
            logging.getLogger("transformers").setLevel(logging.DEBUG)
            os.environ["RANK"] = "7"
            os.environ["VLLM_TEST_TEMP_VAR"] = "1"
            random.seed(999)
            raise RuntimeError("simulated crash")

    assert gc.isenabled() is True
    assert root.level == orig_root_level
    assert logging.getLogger("transformers").level == orig_tf_level
    assert os.environ.get("RANK") == orig_rank
    assert "VLLM_TEST_TEMP_VAR" not in os.environ
    assert random.getstate() == rng_before

    # Irreversible conflict warning
    record_irreversible("_test_patch_flag", True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert check_irreversible_conflict("_test_patch_flag", False) is True
        assert any("irreversible" in str(w.message) for w in caught)


# --------------------------------------------------------------------------- 5.1 Recipes, check(), open()


def test_recipes_copy_config_enforce_modes_and_check_without_gpu(tmp_path):
    import palingenesis as pgs

    # SFT refuses dpo / distill enabled; DPO and KD set their own switch on a copy
    cfg = pgs.Config().replace(model={"name_or_path": "org/tiny"}, train={"output_dir": str(tmp_path / "out")})
    dpo = pgs.DPO(cfg, data=[{"prompt": "hi", "chosen": "ok", "rejected": "no"}])
    assert cfg.dpo.enabled is False  # caller's config untouched!
    assert dpo.config.dpo.enabled is True
    assert dpo.check().ok is True

    with pytest.raises(pgs.ConfigError, match="pgs.DPO"):
        pgs.SFT(dpo.config)

    kd = pgs.KD(cfg)
    assert cfg.distill.enabled is False
    assert kd.config.distill.enabled is True

    # In-memory generator refused cleanly by check()
    gen = ({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]} for _ in range(2))
    sft_bad = pgs.SFT(cfg, data=gen)
    rep = sft_bad.check()
    assert not rep.ok
    assert any("generator" in e for e in rep.errors)
    assert "FAIL" in repr(rep)
    assert "FAIL" in rep._repr_html_()

    # In-memory + preprocess.enabled refused
    cfg_prep = cfg.replace(preprocess={"enabled": True})
    rep2 = pgs.SFT(cfg_prep, data=[{"messages": []}]).check()
    assert not rep2.ok
    assert any("preprocess.enabled" in e for e in rep2.errors)

    # RL check(data=True) catches missing reward columns before loading weights (E7)
    def needs_gold(completion, secret_col):
        return 1.0 if completion == secret_col else 0.0

    rl_cfg = pgs.RLConfig.from_dict({"model": {"policy": "org/tiny"}})
    rl_bad = pgs.RL(rl_cfg, rewards={"r": needs_gold}, data=[{"prompt": "2+2"}])
    rl_rep = rl_bad.check(data=True)
    assert not rl_rep.ok
    assert any("secret_col" in e for e in rl_rep.errors)

    rl_ok = pgs.RL(rl_cfg, rewards={"r": needs_gold}, data=[{"prompt": "2+2", "secret_col": "4"}])
    assert rl_ok.check(data=True).ok is True

    # OPD picks TraceTrainer for agent_traces (N8)
    opd_cfg = pgs.OPDConfig.from_dict(
        {
            "model": {"student": "org/s"},
            "teachers": {"t": {"model": "org/t"}},
            "sources": {"s": {"format": "agent_traces", "path": str(tmp_path / "traces.jsonl")}},
        }
    )
    opd = pgs.OPD(opd_cfg)
    assert opd.uses_trace_trainer is True
    assert opd.check().facts["trainer"] == "TraceTrainer"

    # Eval check without GPU
    ev = pgs.Eval(pgs.EvalConfig.from_dict({"model": {"path": "org/m"}, "tasks": ["gsm8k"]}))
    assert ev.check().ok is True


def test_open_run_reads_saved_folder_without_torch(tmp_path):
    import palingenesis as pgs

    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    (run_dir / "train_config.json").write_text(json.dumps({"dpo": {"enabled": True}}))
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 1, "train/loss": 2.0}) + "\n" + json.dumps({"step": 2, "train/loss": 1.25}) + "\n"
    )
    (run_dir / "step_1").mkdir()
    (run_dir / "step_2").mkdir()
    (run_dir / "final").mkdir()

    res = pgs.open(run_dir)
    assert res.recipe == "DPO"
    assert res.global_step == 2
    assert res.metrics["train/loss"] == pytest.approx(1.25)
    assert len(res.history) == 2
    assert res.final_model == run_dir / "final"
    assert [p.name for p in res.checkpoints] == ["step_1", "step_2"]
    assert "train/loss=1.25" in repr(res)
    assert "Result (DPO)" in res._repr_html_()


def test_sft_end_to_end_tiny_in_memory_and_resume_zero_steps(tmp_path, monkeypatch):
    """End-to-end CPU training through pgs.SFT with in-memory data, RunScope, and 0-step resume warning."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    import palingenesis as pgs
    import palingenesis.train as train_mod

    monkeypatch.setattr(
        train_mod,
        "_train",
        lambda config, run: train_mod._train_on(config, run, run.get("plugins"), 0, 1, torch.device("cpu")),
    )

    # Build a tiny local Llama checkpoint (vocab=64, hidden=32, 1 layer — ~100KB, runs in <1s on CPU)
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
        for i in range(8)
    ]
    out_dir = tmp_path / "sft_out"
    cfg = pgs.Config.from_dict(
        {
            "model": {
                "name_or_path": str(model_dir),
                "torch_dtype": "float32",
                "attn_implementation": "eager",
                "compile": False,
                "use_liger_kernel": False,
            },
            "data": {
                "max_seq_length": 64,
                "packing": False,
                "num_workers": 0,
            },
            "train": {
                "output_dir": str(out_dir),
                "per_device_batch_size": 2,
                "gradient_accumulation_steps": 1,
                "max_steps": 2,
                "bf16": False,
                "gradient_checkpointing": "none",
                "save_steps": 2,
                "logging_steps": 1,
                "save_final": True,
                "resume_from": "auto",
            },
            "memory": {
                "chunked_loss": False,
            },
        }
    )

    # First run: trains 2 steps on in-memory data + eval_data
    recipe = pgs.SFT(cfg, data=rows, eval_data=rows[:2], tokenizer=TinyTok())
    assert recipe.check(data=True).ok is True
    result = recipe.fit()
    assert result.global_step == 2
    assert result.steps_this_run == 2
    assert result.final_model is not None and result.final_model.is_dir()
    assert gc.isenabled() is True  # RunScope restored GC!

    # Second run on same output_dir with max_steps=2: resumes at 2, logs warning, runs 0 steps cleanly (N5)
    result2 = recipe.fit()
    assert result2.global_step == 2
    assert result2.steps_this_run == 0

    # Verify pgs.open() reads the completed run folder
    reopened = pgs.open(out_dir)
    assert reopened.global_step == 2
    assert len(reopened.history) >= 2
