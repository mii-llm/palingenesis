"""pgs diagnose: every check printed when it finishes, the word of a check, the JSON left as it was."""

import json

import pytest

from palingenesis import terminal
from palingenesis.agent_tooling import check_gradients, diagnose, profile_memory, validate_masking
from palingenesis.config import Config

MEM = {
    "per_rank": None, "params_memory_gb": 1.0, "optimizer_memory_gb": 2.0, "optimizer_label": "adamw",
    "grad_memory_gb": 1.0, "reference_memory_gb": 0.0, "teacher_memory_gb": 0.0, "teacher_buffers_gb": 0.0,
    "vision_memory_gb": 0.0, "kv_memory_gb": 0.0, "ce_peak_gb": 0.5, "activation_memory_gb": 9.0,
    "activation_offload_host_gb": 0.0, "ac_mode": "full", "total_estimated_gb": 14.85,
}  # fmt: skip


def _masking(**changes):
    result = {
        "total_samples": 4, "skipped_samples": 0, "total_tokens": 40, "total_trained": 20, "samples_all_masked": 0,
        "samples_all_trained": 0, "pad_tokens_trained": 0, "seq_lengths": [10] * 4, "train_ratios": [0.5] * 4,
        "issues": ["OK: Masking looks healthy."],
    }  # fmt: skip
    return {**result, **changes}


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """pgs diagnose without a model or data: (exit code, stdout, stderr)."""

    def go(*argv, config="", masking=None, rank=None, this_gpu=None):
        path = tmp_path / "c.yaml"
        path.write_text("data: {dataset: rows.jsonl, max_seq_length: 1024}\n" + config)

        def estimate(config, gpu_memory_gb):
            left = gpu_memory_gb - MEM["total_estimated_gb"]
            return {**MEM, "per_rank": rank, "gpu_memory_gb": gpu_memory_gb, "fits": left >= 0, "headroom_gb": left}

        def validate(config, num_samples, on_sample, on_stage):
            if isinstance(masking, Exception):
                raise masking
            on_stage("opening the data")
            on_sample(0)
            return masking or _masking()

        monkeypatch.setattr(profile_memory, "estimate_memory", estimate)
        monkeypatch.setattr(validate_masking, "validate", validate)
        monkeypatch.setattr(diagnose, "_this_gpu", lambda: this_gpu)
        with pytest.raises(SystemExit) as e:
            diagnose.main([str(path), *argv])
        out = capsys.readouterr()
        return e.value.code, out.out, out.err

    return go


def _word(out: str, check: str) -> str:
    """What the table of the checks says of one."""
    return next(line.split()[1] for line in out.split("\n  Checks\n")[1].splitlines() if line.split()[0] == check)


def test_the_estimate_is_checked_against_this_gpu(run):
    code, out, _ = run()
    assert code == 0 and "80 GiB (assumed: no GPU here" in out
    gpu = (11.6289, "RTX 3060")
    code, out, _ = run(this_gpu=gpu)
    assert code == 1 and "11.6 GiB (RTX 3060)" in out and "assumed" not in out
    assert _word(out, "memory") == "CRITICAL" and "pgs fit" in out and "--gpu 11" not in out
    code, out, _ = run("--json", this_gpu=gpu)
    memory = json.loads(out)["checks"]["memory"]
    assert code == 1 and memory["status"] == "fail" and memory["available_gb"] == 11.63
    code, out, _ = run("--gpu", "24", this_gpu=gpu)
    assert code == 0 and "24 GiB (--gpu); this GPU has 11.6 GiB (RTX 3060)" in out
    code, out, _ = run("--gpu", "4")
    assert code == 1 and _word(out, "memory") == "CRITICAL" and "4 GiB (--gpu)" in out and "--gpu 4" in out


def test_a_sharded_run_shows_its_ranks_and_keeps_the_exit_code(run):
    rank = {"dims": "tp 4", "total_gb": 3.0, "fits": True}
    code, out, _ = run("--gpu", "8", rank=rank)
    assert code == 1 and "INFO: Each rank should fit: 3.0 GiB of 8 GiB" in out and "pgs profile" in out


def test_config_issues_have_a_level_each(run):
    config = "train: {learning_rate: 0.01}\nmoe: {balance_loss_coef: -3, z_loss_coef: -1}\n"
    code, out, _ = run(config=config)
    critical = [line for line in out.splitlines() if line.startswith("  CRITICAL: Configuration has incompatible")]
    assert code == 1 and len(critical) == 2 and "moe.z_loss_coef" in "".join(critical)
    assert "  WARNING: Learning rate 0.01 is very high" in out and "INFO: " not in out


def test_a_check_that_passes_with_warnings_says_so(run):
    warning = "WARNING: 2/4 samples have NO trained tokens."
    code, out, _ = run(masking=_masking(samples_all_masked=2, issues=[warning]))
    assert code == 0 and _word(out, "masking") == "WARNING" and warning in out
    assert "overall HEALTHY" in out and "warnings in: masking" in out and "pgs inspect" in out


def test_finished_checks_are_printed_when_a_later_one_crashes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(profile_memory, "estimate_memory",
                        lambda config, gb: {**MEM, "gpu_memory_gb": gb, "fits": True, "headroom_gb": 1.0})  # fmt: skip

    def crash(*args):
        raise RuntimeError("no such dataset")

    monkeypatch.setattr(validate_masking, "validate", crash)
    path = tmp_path / "c.yaml"
    path.write_text("data: {dataset: rows.jsonl}\n")
    with pytest.raises(RuntimeError):
        diagnose.main([str(path)])
    out = capsys.readouterr().out
    assert "\n  Memory\n" in out and "  OK: One GPU should fit" in out


def test_full_without_a_gpu_names_the_skipped_check(run, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    code, out, _ = run("--mode", "full")
    assert code == 0 and _word(out, "gradients") == "SKIPPED" and "No GPU available" in out and "not run: gradients" in out


def test_json_keeps_its_keys_and_the_printed_report_the_full_counts(run, monkeypatch):
    names = [f"model.layers.{i}.w" for i in range(14)]
    grads = {
        **check_gradients._empty_result(), "loss": 2.0, "total_grad_norm": 1.0, "num_layers": 20,
        "dead_layers": names[:10], "zero_tensors": [(n, 0.0) for n in names],
        "issues": ["WARNING: 14 layers have zero gradient (70%)."],
    }  # fmt: skip
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr(check_gradients, "check_gradients", lambda config, console=None: grads)
    code, out, err = run("--mode", "full", "--json", config="train: {learning_rate: 0.01}\n")
    report = json.loads(out)
    assert code == 0 and list(report) == ["timestamp", "mode", "checks", "overall"]
    assert report["checks"]["gradients"]["dead_layers"] == 10
    memory = report["checks"]["memory"]
    assert list(memory) == ["status", "estimated_gb", "available_gb", "headroom_gb"] and memory["available_gb"] == 80.0
    assert report["checks"]["config"]["issues"][0].startswith("Learning rate")
    assert "running: " in err
    _, out, _ = run("--mode", "full")
    assert "14 tensors" in out and _word(out, "gradients") == "WARNING"


def test_post_without_losses_or_without_a_log(run, tmp_path):
    log = tmp_path / "x.log"
    log.write_bytes(b"nothing here \xff\n")
    code, out, _ = run("--mode", "post", "--log_file", str(log))
    assert code == 1 and "CRITICAL: Could not parse loss values from log." in out and _word(out, "loss") == "CRITICAL"
    code, _, err = run("--mode", "post")
    assert code == 1 and "--log_file required for post mode" in err


def test_a_stored_report_can_be_printed(capsys):
    checks = {"memory": {"status": "pass", "estimated_gb": 7.3}, "gradients": {"status": "skip", "reason": "No GPU"}}
    diagnose.print_report({"mode": "full", "checks": checks, "overall": "HEALTHY"}, terminal.make_console())
    out = capsys.readouterr().out
    assert "Estimated GiB  7.3" in out and "not run: gradients" in out


def test_library_calls_need_no_callback(tmp_path):
    log = tmp_path / "t.log"
    log.write_text("".join(f"step={i} loss={3 - i / 50} lr=1e-5\n" for i in range(1, 60)))
    assert diagnose.diagnose_post(Config(), str(log))["overall"] == "HEALTHY"
