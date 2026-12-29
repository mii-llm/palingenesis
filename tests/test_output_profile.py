"""What `pgs profile` prints: the verdict per case, and the measured run."""

import io

import pytest
import torch

from palingenesis import terminal
from palingenesis.agent_tooling import profile_memory
from palingenesis.agent_tooling.profile_memory import _measured_verdicts, _next_steps, print_report

RANK = {
    "dims": "pp=1 x dp=4 x cp=1 x tp=1",
    "weights_optimizer_grads_gb": 1.0,
    "fsdp_gather_gb": 0.1,
    "activations_gb": 1.8,
    "logits_gb": 0.5,
    "total_gb": 3.74,
    "gpu_memory_gb": 5.0,
    "fits": True,
}


def _est(total=7.37, gpu=12.0, **changes) -> dict:
    return {
        "per_rank": None,
        "total_params_B": 0.6,
        "trainable_ratio": 1.0,
        "weight_dtype": "bfloat16",
        "params_memory_gb": 1.1,
        "optimizer_memory_gb": 2.2,
        "optimizer_label": "adamw",
        "grad_memory_gb": 1.1,
        "reference_memory_gb": 0.0,
        "activation_memory_gb": 1.8,
        "ce_peak_gb": 0.5,
        "kv_memory_gb": 0.0,
        "total_estimated_gb": total,
        "gpu_memory_gb": gpu,
        "fits": total <= gpu,
        "ac_mode": "selective",
        "seq_len": 2048,
        "batch_size": 4,
        "rows": 4,
        "hidden_size": 1024,
        "num_layers": 28,
        "vocab_size": 151936,
    } | changes


def _report(est: dict) -> str:
    return terminal.rendered(lambda console: print_report(est, console))


def test_the_parts_and_the_overhead_add_up_to_the_total():
    text = _report(_est())
    rows = [line.split() for line in text.splitlines() if "%" in line and "trainable" not in line]
    assert [r[0] for r in rows] == ["weights", "optimizer", "gradients", "logits", "activations", "overhead", "total"]
    total = rows.pop()
    assert total == ["total", "7.4", *"of 12 GiB on the GPU: 61%".split()]
    assert sum(float(r[1]) for r in rows) == pytest.approx(7.4, abs=0.11)
    assert "OK: One GPU should fit: 7.4 GiB of 12 GiB (+4.6 GiB)." in text


def test_a_world_size_that_does_not_divide_is_the_critical_line_that_comes_first():
    text = _report(_est(per_rank={"error": "3 processes cannot split", "gpu_memory_gb": 12.0, "fits": False}))
    assert text.split("\n\n")[-1].startswith("  CRITICAL: No estimate per rank: 3 processes cannot split\n  OK: ")


def test_what_the_rank_total_leaves_out_is_named():
    assert "Not in the total per rank" not in _report(_est(per_rank=RANK))
    text = _report(_est(gpu=5.0, per_rank=RANK, reference_memory_gb=1.1, kv_memory_gb=0.7, rows=8))
    assert "INFO: One GPU likely does not fit" in text and "OK: Each rank should fit" in text
    assert "(sizes on one GPU): DPO reference model 1.1 GiB, SeCO K/V cache 0.7 GiB." in text
    assert "4 pairs = 8 x 2,048 tokens" in text


def test_released_gradients_and_vision_are_explained():
    text = _report(_est(grad_memory_gb=0.0, gradient_release=True, vision_memory_gb=0.3, vision_params_B=0.4))
    assert "memory.gradient_release" in text
    assert "pixels and activations if every token were an image; its 400M parameters" in text


def test_what_to_run_when_it_does_not_fit():
    def steps(est):
        return terminal.rendered(lambda console: _next_steps(console, est, "my run.yaml"))

    assert "pgs fit" not in steps(_est())
    over = steps(_est(gpu=6.0))
    assert "pgs fit 'my run.yaml' --gpu 6" in over and "marked exact" not in over
    assert "marked exact take 4.8 GiB" in steps(_est(gpu=4.0))
    assert "pgs fit" not in steps(_est(gpu=6.0, per_rank=RANK))  # it measures one process


def test_the_measured_peak_is_judged_for_this_gpu_and_the_size_asked_for():
    assert _measured_verdicts(6.9, 12.0, None) == ["OK: The real trainer fits: 6.9 GiB of 12 GiB (+5.1 GiB)."]
    this, asked = _measured_verdicts(30.0, 80.0, 24.0)
    assert this.startswith("OK: ") and asked.startswith("WARNING: It does not fit the --gpu size")
    assert "95% of 12 GiB" in _measured_verdicts(11.4, 12.0, None)[-1]


def _measured(monkeypatch, outcome) -> tuple[int, str]:
    def measure(config, steps=2, console=None):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(profile_memory, "measure_memory", measure)
    out = io.StringIO()
    code = profile_memory._measure(terminal.make_console(out), None, _est(), "my.yaml", None)
    return code, out.getvalue()


def test_the_measured_run_reports_peak_and_speed(monkeypatch):
    m = {"measured_peak_gb": 6.9, "tokens_per_sec": 5270.0, "gpu_total_gb": 12.0, "rows": 4, "micro_batches": 1}
    code, text = _measured(monkeypatch, m | {"evaluated": True, "seq_len": 2048})
    assert code == 0
    assert "1 micro-batches of 4 x 2,048 tokens, and one evaluation" in text
    assert "6.9 GiB (estimate: 7.4 GiB)" in text and "5,270 tok/s" in text


def test_running_out_of_memory_is_a_verdict(monkeypatch, capsys):
    code, text = _measured(monkeypatch, torch.OutOfMemoryError("CUDA out of memory.\nTried to allocate 2.00 GiB"))
    assert code == 1
    assert "CRITICAL: The real trainer ran out of memory" in text
    assert "CUDA out of memory. Tried to allocate 2.00 GiB" in text
    assert text.splitlines()[-1].strip() == "pgs fit my.yaml"
    assert "Traceback" in capsys.readouterr().err


def test_the_trainer_logs_every_measured_step_and_its_start_is_announced(monkeypatch):
    """The throughput exists at logged steps only: with the config's logging_steps, `pgs fit` had none."""
    from types import SimpleNamespace

    from palingenesis import accelerator, train
    from palingenesis.agent_tooling import _pipeline
    from palingenesis.config import Config

    seen = []

    def fake_train(cfg):
        seen.append(cfg)
        return SimpleNamespace(metrics={"train/tokens_per_sec": 10.0})

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2**30)
    monkeypatch.setattr(accelerator, "memory_budget_bytes", lambda device=0: 2**31)
    monkeypatch.setattr(_pipeline, "load_tokenizer", lambda config: None)
    monkeypatch.setattr(profile_memory, "_worst_case_rows", lambda config, tokenizer, count: [{}] * count)
    monkeypatch.setattr(train, "train", fake_train)
    config = Config()
    config.train.logging_steps = 10
    out = io.StringIO()
    result = profile_memory.measure_memory(config, console=terminal.make_console(out))
    assert seen[0].train.logging_steps == 1 and config.train.logging_steps == 10
    assert result["measured_peak_gb"] == 1.0 and result["tokens_per_sec"] == 10.0
    built, trained = out.getvalue().splitlines()
    assert "running: build" in built and "running: the real trainer, 2 optimizer steps" in trained


def test_per_rank_error_exits_1_even_when_single_gpu_fits(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "sft.yaml"
    cfg.write_text("model: {name_or_path: m}\n")
    est = _est(total=7.3, gpu=80.0, per_rank={"error": "world_size 3 is not divisible by tp_degree 2"})
    monkeypatch.setattr(profile_memory, "estimate_memory", lambda *a, **kw: est)
    with pytest.raises(SystemExit) as ended:
        profile_memory.main([str(cfg), "--gpu", "80", "--world_size", "3"])
    assert ended.value.code == 1 and "CRITICAL: No estimate per rank" in capsys.readouterr().out
