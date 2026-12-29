"""What `pgs train` adds to its log around the step lines (palingenesis.runlog), and how `pgs monitor` reads it."""

import contextlib
import io
import logging
import os
import re
import signal
import subprocess
import sys
import textwrap
import time

import pytest
import torch
from distill_helpers import cpu_config, run_cpu, save_model, tokenizer, write_rows

from palingenesis import runlog
from palingenesis import train as train_mod
from palingenesis.agent_tooling import monitor_run
from palingenesis.agent_tooling._logparse import parse_evals, parse_steps

STORY = re.compile(r"\| (run|startup|progress|end): ")


@pytest.fixture(scope="module")
def student(tmp_path_factory):
    path = tmp_path_factory.mktemp("student")
    save_model(path, tokenizer())
    return path


@pytest.fixture
def config(tmp_path, student):
    c = cpu_config(tmp_path, student, write_rows(tmp_path / "rows.jsonl"))
    c.data.eval_dataset, c.data.eval_every, c.data.eval_samples = c.data.dataset, 2, 8
    return c


@pytest.fixture
def on_cpu(monkeypatch):
    """train() itself, with the CPU in place of the GPU it asks for."""

    def _train(config, run):
        return train_mod._train_on(config, run, run.get("plugins"), 0, 1, torch.device("cpu"))

    monkeypatch.setattr(train_mod, "_train", _train)


def written(caplog) -> str:
    return "\n".join(f"[rank 0] 10:00:00 | {r.levelname} | {r.getMessage()}" for r in caplog.records)


def test_a_completed_run_says_what_it_is_and_how_it_ended(config, caplog):
    caplog.set_level(logging.INFO)
    config.train.save_steps = 2
    result = run_cpu(config)
    log = written(caplog)
    out = config.train.output_dir

    for start in ("run: model", "run: training", "run: data", "startup: loading the model", "progress: evaluating at"):
        assert f"| {start}" in log, start
    assert log.index("Done. 4 steps in") < log.index("Final model saved") < log.index("end: finished")
    assert re.search(r"end: steps +4 of 4\n", log)
    assert re.search(rf"end: tokens +{result.tokens_total:,} read, ", log)
    assert re.search(rf"end: best eval +{result.best_eval_loss:.4f} at step {result.best_step} ", log)
    assert re.search(rf"end: checkpoint +{out}/step-4\n", log) and f"pgs eval --model {out}/final" in log

    steps, evals = parse_steps(log), parse_evals(log)
    assert [s["step"] for s in steps] == [1, 2, 3, 4] and [e["step"] for e in evals] == [0, 2, 4]
    assert all(s["total"] == 4 for s in steps)
    assert steps[-1]["best_step"] == result.best_step and "best" not in steps[0]
    assert re.search(r"step=2 .* total=4 left=\d+s eval_se=", log) and re.search(r"step=4 .* total=4 eval_se=", log)
    assert not any(parse_steps(line) or parse_evals(line) for line in log.splitlines() if STORY.search(line))


def test_an_estimated_length_is_marked_and_the_end_says_when_the_data_ended(config, caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(train_mod, "_resolve_total_steps", lambda *a, **k: 9)
    monkeypatch.setattr(train_mod, "PROGRESS_EVERY_S", 0.0)
    config.train.max_steps, config.data.eval_dataset, config.train.save_final = -1, "", False
    run_cpu(config)
    log = written(caplog)
    assert re.search(r"total=9 left=~\d+", log)
    assert re.search(r"progress: 20\d\d-.*step 2 of 9 \(22%\), .* left, .*estimate, last checkpoint: none", log)
    assert re.search(r"end: steps +6 of ~9 \(the data ended first\)", log)
    assert re.search(r"end: final model +not saved", log) and "end: next" not in log and "best=" not in log


def test_a_failure_says_what_it_interrupted_and_what_is_left(config, caplog, on_cpu, monkeypatch):
    caplog.set_level(logging.INFO)
    config.train.save_steps = 1
    evaluate, calls = train_mod._compute_eval_loss, []

    def fail(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("out of memory\nsecond line")
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(train_mod, "_compute_eval_loss", fail)
    with pytest.raises(RuntimeError, match="out of memory"):
        train_mod.train(config)
    (end,) = [r for r in caplog.records if r.getMessage().startswith("end: ")]
    assert end.levelname == "ERROR" and "second line" not in end.getMessage()
    assert "while evaluating at step 2: RuntimeError: out of memory" in end.getMessage()
    assert f"last complete checkpoint: {config.train.output_dir}/step-1" in end.getMessage()


def test_a_failure_before_the_first_step(config, caplog, on_cpu):
    config.model.name_or_path = "/nowhere/model"
    with pytest.raises(Exception):
        train_mod.train(config)
    assert re.search(r"end: failed .*, while starting: .*no checkpoint written", written(caplog))


def test_gradients_that_are_never_finite_raise_one_alarm(config, caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(train_mod, "SKIPPED_IN_A_ROW", 2)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: torch.tensor(float("nan")))
    config.train.spike_detection = True
    run_cpu(config)
    log = written(caplog)
    assert log.count("SPIKE SKIPPED") == 4 and log.count("the model is not training") == 1
    assert "4 of 4, 4 updates skipped" in log


SCRIPT = """
import logging, os, signal, sys, threading, time
from palingenesis import runlog
logging.basicConfig(format="| %(levelname)s | %(message)s", level=logging.INFO)
runlog.on_sigterm(logging.getLogger("t"), lambda: "while training, after step 7", lambda: "out/step-5")
"""


def _terminated(body: str) -> tuple[int, str]:
    script = SCRIPT + textwrap.dedent(body)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    process = subprocess.Popen(
        [sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
    )
    lines = iter(process.stdout.readline, b"")
    first = next(line for line in lines if b"ready" in line)
    time.sleep(0.2)
    process.send_signal(signal.SIGTERM)
    rest, _ = process.communicate(timeout=30)
    return process.returncode, (first + rest).decode()


def test_sigterm_is_logged_and_ends_a_process_stuck_in_a_c_call():
    code, log = _terminated("""
        import ctypes
        libc, mutex = ctypes.CDLL(None), ctypes.create_string_buffer(64)
        libc.pthread_mutex_lock(mutex)
        print("ready", flush=True)
        libc.pthread_mutex_lock(mutex)  # waits forever, and no signal interrupts it
    """)
    assert code == -signal.SIGTERM
    assert "end: terminated" in log and "while training, after step 7: SIGTERM received" in log and "out/step-5" in log


def test_sigterm_to_a_forked_worker_is_the_worker_s_own():
    code, log = _terminated("""
        pid = os.fork()
        if pid == 0:
            time.sleep(60)
        time.sleep(0.2)
        os.kill(pid, signal.SIGTERM)
        print("worker", os.waitpid(pid, 0)[1], flush=True)
        time.sleep(0.5)
        print("still here, ready", flush=True)
        time.sleep(60)
    """)
    assert code == -signal.SIGTERM and log.count("end: terminated") == 1


def test_sigterm_still_ends_the_process_when_a_library_took_the_wakeup_descriptor():
    code, log = _terminated("""
        signal.set_wakeup_fd(-1)
        print("ready", flush=True)
        time.sleep(60)
    """)
    assert code == -signal.SIGTERM and log.count("end: terminated") == 1


def test_sigterm_leaves_an_installed_handler_alone():
    from palingenesis import runlog

    before = signal.signal(signal.SIGTERM, handler := lambda *_: None)
    try:
        runlog.on_sigterm(logging.getLogger("t"), str, str)
        assert signal.getsignal(signal.SIGTERM) is handler
    finally:
        signal.signal(signal.SIGTERM, before)


STEP = "[rank 0] 10:00:0{0} | INFO | step={0} loss=1.0 lr=1e-5 tok/s=1 grad_norm=1.0 dt=1.00s total=9 left=8s"
RUN = "[rank 0] 10:00:00 | INFO | run: model  m"
DONE = "[rank 0] 10:00:05 | INFO | Done. 4 steps in 4.0s"
COMPLETED = "[rank 0] 10:00:09 | INFO | end: finished   2026-12-30 10:00:09, 9s in all"
FAILED = "[rank 3] 10:00:09 | ERROR | end: failed  2026-12-30 10:00:09, while training: RuntimeError: x (no checkpoint)"
TERMINATED = "[rank 0] 10:00:10 | ERROR | end: terminated  2026-12-30 10:00:10, while training: SIGTERM received (none)"


@pytest.mark.parametrize(
    "lines, done, ended",
    [
        ([STEP.format(1), DONE], True, None),  # a log from before the `end:` lines
        ([RUN, STEP.format(1), DONE], False, None),  # still saving the final model
        ([RUN, STEP.format(1), DONE, COMPLETED], True, "finished"),
        ([RUN, STEP.format(1), FAILED, "Traceback"], True, "failed"),
        ([RUN, STEP.format(1), FAILED, TERMINATED], True, "failed"),  # torchrun stops the other ranks
        ([RUN, STEP.format(1), TERMINATED], True, "terminated"),
        ([RUN, STEP.format(1), FAILED, RUN, STEP.format(2)], False, None),  # resumed in the same file
        ([STEP.format(1)], False, None),
    ],
)
def test_monitor_knows_how_a_run_ended(tmp_path, capsys, lines, done, ended):
    path = tmp_path / "train.log"
    path.write_text("\n".join(lines) + "\n")
    state = monitor_run.log_state(str(path), path.read_text())
    assert state["done"] is done and (state["ended"] or [None])[0] == ended
    with pytest.raises(SystemExit) as exit_:
        monitor_run.main(["--log_file", str(path)])
    shown = capsys.readouterr().out
    failed = ended == "failed"
    assert exit_.value.code == failed and ("Run ended" in shown) is bool(ended)
    assert ("HEALTHY" in shown) is not failed and ("CRASHED" in shown) is failed
    assert shown.count("before its end") == (ended in ("failed", "terminated"))
    assert ("OK: " in shown) is not failed and ("The run is over" in shown) is (done and not failed)
    with pytest.raises(SystemExit) as exit_:
        monitor_run.main(["--log_file", str(path), "--brief"])
    brief = capsys.readouterr().out
    assert exit_.value.code == failed and brief.startswith("[CRASHED] step=" if failed else "[HEALTHY] step=")


def test_the_status_line_of_a_run_shows_on_a_terminal_only(config, on_cpu, monkeypatch, capsys):
    """The step, the time left and the loss under the log; a log gets the same lines as without it."""

    class Tty(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", "120")
    for name in ("NO_COLOR", "PGS_PLAIN", "TTY_COMPATIBLE", "TTY_INTERACTIVE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(runlog.terminal._live, "INTERVAL_S", 0.001)
    monkeypatch.setattr(runlog.terminal._live, "DELAY_S", 0.0)  # the tiny model loads faster than a line needs to show
    monkeypatch.setattr(sys, "stderr", Tty())
    train_mod.train(config)
    drawn = sys.stderr.getvalue()
    assert re.search(r"step \d+/\d+.*loss \d+\.\d{4}.*tok/s", drawn) and "loading the model" in drawn
    assert drawn.endswith("\x1b[2K")
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    train_mod.train(config)
    assert "\x1b" not in sys.stderr.getvalue() and "━" not in sys.stderr.getvalue()


def test_the_status_line_says_what_goes_on_and_for_how_long(monkeypatch):
    seen = []
    clock = [100.0]
    monkeypatch.setattr(runlog.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        runlog.terminal, "status", lambda console, parts: seen.append(parts) or contextlib.nullcontext()
    )
    state = runlog.State("in step 1", 0, 10)
    with runlog.status(lambda: state):
        words = lambda: [str(text) for text, _, _ in seen[0]() if str(text)]  # noqa: E731
        assert words()[0] == "step 0/10" and words()[-1] == "in step 1"
        clock[0] += 65
        assert words()[-1] == "1m 05s"
        with runlog.phase(logging.getLogger("x"), "evaluating"):
            assert words()[-1] == "evaluating"
        state.step, state.left, state.figures = 1, 90.0, "reward 0.4"
        assert "1m 30s left" in words() and "reward 0.4" in words()
