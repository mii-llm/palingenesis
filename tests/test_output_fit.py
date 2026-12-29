"""What pgs fit prints in the cases a GPU rarely shows: failures, a budget above the GPU, a log against a terminal."""

import io
import json
import re
import types

import pytest

from palingenesis import terminal
from palingenesis.agent_tooling import fit_memory
from palingenesis.agent_tooling.fit_memory import TimeLeft, explain

OOM = {"oom": True}


def _result(peak, speed):
    return {"measured_peak_gb": peak, "tokens_per_sec": speed}


class Tty(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def fit(tmp_path, monkeypatch, capsys):
    """Runs pgs fit on a 12 GiB GPU with fixed measurements: a function of the setting's label."""
    import torch

    props = types.SimpleNamespace(total_memory=12 * 2**30, name="Test GPU")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    path = tmp_path / "c.yaml"
    path.write_text("data:\n  max_seq_length: 4096\nmodel:\n  compile: false\n")

    def run(measure, *argv, tty=0):
        if tty:
            monkeypatch.setenv("TERM", "xterm-256color")
            monkeypatch.setenv("COLUMNS", str(tty))
            monkeypatch.delenv(terminal.PLAIN, raising=False)
            screen = Tty()
            monkeypatch.setattr("sys.stdout", screen)
        monkeypatch.setattr(fit_memory, "measure_in_subprocess", lambda _p, _a, c, _s: measure(c.label))
        code = fit_memory.main([str(path), *argv])
        return code, screen.getvalue() if tty else capsys.readouterr().out

    return run


def _mixed(label):
    if label == "no checkpointing":
        return OOM
    if label.startswith("full checkpointing"):
        return _result(5.0, 6000.0)
    return _result(20.0, 4000.0) if label.startswith("SeCO") else _result(8.0, 5000.0)


def test_a_log_ends_with_all_settings_in_one_table_fitting_ones_first(fit):
    code, out = fit(_mixed)
    work, table = out.split("Settings, fastest first\n")
    table = table.split("\n\n")[0].splitlines()[1:]
    assert code == 0 and len(table) >= out.count("running: ")  # those that were skipped too
    assert "peak GiB" not in work and "no checkpointing: GPU out of memory, after 0" in work  # one layout at a time
    table = [line for line in table if not line.endswith("skipped")]
    assert "+20%" in table[0] and table[0].endswith("fits  <- fastest")
    assert table[-1].endswith("GPU out of memory") and "9.0 GiB over limit" in table[-2]
    assert "Your config fits: 8.0 of 11.0 GiB. The fastest setting is 20% faster and takes 3.0 GiB less." in out


def test_a_terminal_does_not_repeat_the_table(fit):
    code, out = fit(_mixed, tty=80)
    assert code == 0 and "fastest first" not in out and "Your config fits" in out


def test_the_first_fit_is_not_called_the_fastest(fit):
    _, out = fit(lambda label: _result(5.0 if label.startswith("full") else 20.0, 1000.0), "--first-fit")
    assert "fastest first" not in out and "Your config does not fit: 20.0 GiB, 9.0 GiB over the limit." in out
    assert "WARNING: Your config" in out and "The first setting that fits: full" in out


def test_out_of_memory_below_the_budget_is_not_called_too_large_for_it(fit):
    code, out = fit(lambda label: OOM, "--gpu", "80")
    assert code == 1 and "WARNING: the limit is above the 12.0 GiB of this GPU" in out
    assert "No setting is known to fit" in out and "No setting fits" not in out
    code, out = fit(lambda label: OOM)
    assert code == 1 and "WARNING" not in out and "No setting fits." in out


def test_a_failure_gives_its_reason_and_the_command_that_repeats_it_once(fit):
    code, out = fit(lambda label: {"error": "exit code -9: loading [model]"}, "--train.learning_rate", "1e-5")
    assert code == 1 and out.count("killed by SIGKILL") == 1 and out.count("last output: loading [model]") == 1
    assert out.count("failed (same reason)") == out.count("running: ") - 1
    command = [line for line in out.splitlines() if "--measure-one" in line]
    assert len(command) == 1 and "--steps 3 --train.learning_rate 1e-5" in command[0]


def test_failures_beside_settings_over_the_limit_are_counted(fit):
    code, out = fit(lambda label: {"error": "ValueError: x"} if "SeCO" in label else _result(20.0, 1000.0))
    assert code == 1 and "closest to the limit first" in out
    assert re.search(r"CRITICAL: No setting fits\. Closest: .*\n  INFO: \d failed for another reason", out)


def test_a_setting_that_fits_without_a_speed_is_not_reported_as_too_large(fit):
    code, out = fit(lambda label: _result(5.0, None))
    assert code == 1 and "No setting fits" not in out and "speed of those that fit is not known" in out


def test_json_keeps_the_error_and_stdout_to_itself(fit):
    _, out = fit(lambda label: {"error": "exit code -9: loading"}, "--json")
    assert json.loads(out)["candidates"][0]["result"] == {"error": "exit code -9: loading"}


def test_dpo_rows_count_both_sides_of_a_pair(fit):
    _, out = fit(_mixed, "--dpo.enabled", "true", "--train.per_device_batch_size", "4")
    assert "8 x 4,096 tokens per micro-batch (4 DPO pairs)" in out


def test_errors_without_a_signal_are_left_as_they_are():
    assert explain("exit code 1: x") == "exit code 1: x" and explain("ValueError: x") == "ValueError: x"
    assert "killed by signal 250" in explain("exit code -250: x")


def test_the_time_left_counts_down_to_what_the_other_settings_take(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(fit_memory.time, "perf_counter", lambda: now[0])
    left = TimeLeft(60, 40)
    assert str(left) == f"{left}" == "about 1m 00s left"
    now[0] += 15
    assert f"{left}" == "about 45s left" and " ".join([left]) == "about 1m 00s left"
    now[0] += 100
    assert f"{left}" == "about 40s left"
    assert f"{TimeLeft(0, 0)}" == ""
