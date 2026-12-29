"""palingenesis.terminal and the reports of pgs fit / pgs validate: the same lines on a terminal and in a log."""

import io
import os
import re
import sys

import pytest

from palingenesis import _live, terminal
from palingenesis.agent_tooling import _args, fit_memory, validate_masking
from palingenesis.agent_tooling.fit_memory import Candidate, Report, balanced, describe, smallest
from palingenesis.config import Config
from palingenesis.data import IGNORE_INDEX


class Tty(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    for name in ("FORCE_COLOR", "NO_COLOR", "TTY_COMPATIBLE", "TTY_INTERACTIVE", "SLURM_JOB_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setattr(_live, "DELAY_S", 0.0)  # the tests do not wait for the line


def _result(peak, speed):
    return {"measured_peak_gb": peak, "tokens_per_sec": speed}


# ── log files ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("force", [None, "FORCE_COLOR", "TTY_COMPATIBLE"])
def test_a_log_has_no_redrawn_lines_even_when_colour_is_forced(monkeypatch, force):
    if force:  # exported in the shell a cluster job was submitted from
        monkeypatch.setenv(force, "1")
    out = io.StringIO()
    console = terminal.make_console(out)
    with terminal.activity(console, "1/2", "working"), terminal.progress(console, "reading", 3) as update:
        update(3)
        console.print("a line")
    lines = re.sub(r"\x1b\[[0-9;]*m", "", out.getvalue()).splitlines()  # colour at most, no cursor movement
    assert re.fullmatch(r"  \d\d:\d\d:\d\d  1/2  running: working", lines[0])
    assert re.fullmatch(r"  \d\d:\d\d:\d\d  running: reading  3", lines[1]) and lines[2:] == ["a line"]


def test_a_log_ignores_the_width_of_the_submitting_terminal():
    long = "word " * 60
    out = io.StringIO()
    console = terminal.make_console(out)
    assert console.width == terminal.LOG_WIDTH  # COLUMNS is 80
    terminal.paragraph(console, long.strip())
    terminal.command_line(console, long.strip())
    assert len(out.getvalue().splitlines()) == 2  # a message is one line: grep finds all of it


def test_every_line_reaches_a_buffered_file_at_once(tmp_path):
    path = tmp_path / "job.out"
    with path.open("w") as f:  # block-buffered, as stdout under Slurm
        rows = terminal.Rows(terminal.make_console(f), [("name", 6, "left"), ("state", None, "left")])
        rows.row("first", "fits")
        assert path.read_text() == "  first   fits\n"


def test_the_job_is_named_in_a_log(monkeypatch):
    assert "Slurm" not in terminal.job_fact()[1]
    monkeypatch.setenv("SLURM_JOB_ID", "8123")
    assert terminal.job_fact()[1].endswith("Slurm job 8123")


# ── terminals ─────────────────────────────────────────────────────────────────


def test_a_terminal_shows_the_work_in_progress_and_removes_it():
    out = Tty()
    console = terminal.make_console(out)
    with terminal.activity(console, "3/11", "full checkpointing", "about 2m left"):
        pass
    text = out.getvalue()
    assert "full checkpointing" in text and "about 2m left" in text
    assert text.endswith("\x1b[2K") and "\n" not in text and "\x1b[?25l" not in text  # gone, the cursor never hidden


def test_the_live_line_is_removed_when_the_work_raises():
    out = Tty()
    with pytest.raises(KeyboardInterrupt), terminal.activity(terminal.make_console(out), "1/2", "x"):
        raise KeyboardInterrupt
    assert out.getvalue().endswith("\x1b[2K") and "\n" not in out.getvalue()


def test_a_terminal_that_goes_away_does_not_end_the_work():
    class Gone(Tty):
        def write(self, text):
            raise OSError(5, "Input/output error")

    with terminal.activity(terminal.make_console(Gone()), "", "working"):
        done = True
    assert done


def test_an_error_in_the_status_line_does_not_end_the_work():
    out = Tty()
    with terminal.status(terminal.make_console(out), lambda: 1 / 0):
        pass
    assert "ZeroDivisionError in the status line" in out.getvalue()


def test_a_dumb_terminal_gets_a_log(monkeypatch):
    monkeypatch.setenv("TERM", "dumb")
    assert not terminal.is_live(terminal.make_console(Tty()))


def test_brackets_in_a_message_are_text():
    out = io.StringIO()
    terminal.paragraph(terminal.make_console(out), "bad [/red] value in [data] :smile:")
    assert out.getvalue() == "  bad [/red] value in [data] :smile:\n"


@pytest.mark.parametrize(
    "seconds, text", [(0.4, "0s"), (59.6, "1m 00s"), (252, "4m 12s"), (3599.7, "1h 00m"), (3780, "1h 03m")]
)
def test_duration(seconds, text):
    assert terminal.duration(seconds) == text


def test_histogram_shows_a_single_value_among_many():
    bars = terminal.histogram([1.0] * 1000 + [0.0])
    assert len(bars) == 10 and bars[0] == "▂" and bars[1] == "▁" and bars[-1] == "█"


# ── the config argument ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "argv, rest",
    [
        (["a.yaml", "--n", "2"], []),
        (["--n", "2", "a.yaml"], []),
        (["--config", "a.yaml", "--n", "2"], []),
        (["--config", "a.yaml", "--data.dataset", "b.yaml"], ["--data.dataset", "b.yaml"]),
        (["a.yaml", "--train.max_steps", "5"], ["--train.max_steps", "5"]),
    ],
)
def test_the_config_may_be_given_with_or_without_the_option(argv, rest):
    parser = _args.config_parser("fit", "", overrides=True)
    parser.add_argument("--n", type=int)
    args, unknown = _args.parse(parser, argv)
    assert args.config == "a.yaml" and unknown == rest


@pytest.mark.parametrize("argv", [[], ["--config", "a.yaml", "b.yaml"], ["a.yaml", "b.yaml"]])
def test_no_config_or_two_is_a_usage_error(argv, capsys):
    with pytest.raises(SystemExit) as e:
        _args.parse(_args.config_parser("fit", ""), argv)
    assert e.value.code == 2 and "config file" in capsys.readouterr().err


@pytest.mark.parametrize("main", [fit_memory.main, validate_masking.main])
def test_a_config_mistake_is_one_line_with_exit_code_2(main, tmp_path, capsys):
    path = tmp_path / "c.yaml"
    path.write_text("train:\n  lerning_rate: 1\n")
    for argv, message in (
        ([str(path)], "did you mean train.learning_rate"),
        (["nope.yaml"], "no such file: nope.yaml"),
    ):
        with pytest.raises(SystemExit) as e:
            main(argv)
        captured = capsys.readouterr()
        assert e.value.code == 2 and message in captured.err
        assert captured.out == "" and len(captured.err.splitlines()) == 1


# ── pgs fit ───────────────────────────────────────────────────────────────────


def test_settings_are_described_from_the_config_they_make():
    c = Config()
    assert describe(c) == "selective checkpointing"
    c.train.gradient_checkpointing, c.memory.activation_offload = "none", True
    assert describe(c) == "no checkpointing + activation offload"
    c.memory.activation_offload, c.memory.seco, c.memory.seco_chunk_size = False, True, 1024
    c.memory.seco_kv_offload = True
    assert describe(c) == "SeCO, 1024-token chunks + K/V offload"


def test_balanced_is_nearly_as_fast_and_clearly_smaller():
    best = Candidate("best", result=_result(7.2, 5270.0))
    near = Candidate("near", result=_result(4.7, 5048.0))
    slow = Candidate("slow", result=_result(3.3, 3206.0))
    broken = Candidate("broken", result={"error": "x"})
    cands = [best, near, slow, broken]
    assert balanced(cands, 10.7, best) is near and smallest(cands, 10.7, near) is slow
    assert balanced([best, slow], 10.7, best) is None  # too slow to be balanced
    assert balanced([best, Candidate("same", result=_result(7.0, 5200.0))], 10.7, best) is None  # saves nothing
    assert smallest([best, near], 10.7, near) is None


@pytest.mark.parametrize("width", [80, 100])
def test_fit_rows_fit_the_terminal(monkeypatch, width):
    monkeypatch.setenv("COLUMNS", str(width))
    monkeypatch.setenv("NO_COLOR", "1")
    out = Tty()
    label = "selective checkpointing + activation offload"
    cands = [
        Candidate("a", label=label, result=_result(4.7, 5048.0)),
        Candidate("b", label="no checkpointing", result={"oom": True}),
        Candidate("c", label="full checkpointing", result=_result(12.0, 9000.0)),
        Candidate("d", label="SeCO, 1024-token chunks", skipped="not with DPO"),
        Candidate("e", label="full checkpointing + CPU offload", skipped="not with DPO"),
    ]
    report = Report(terminal.make_console(out), cands, 10.7)
    report.rows.header()
    for i, c in enumerate(cands, 1):
        report.add(f"{i}/5", c, 3.0)
    lines = re.sub(r"\x1b\[[0-9;]*m", "", out.getvalue()).splitlines()
    assert len(lines) == 7 and max(map(len, lines)) <= width  # a reason shared by several settings is given once
    assert label in lines[1] and lines[1].endswith("fits") and lines[2].endswith("out of memory")
    assert lines[3].endswith("over limit") and lines[4].endswith("skipped") and "not with DPO" in lines[5]


@pytest.fixture
def fit(tmp_path, monkeypatch, capsys):
    """Runs pgs fit with fixed measurements: a function of the candidate's label."""
    import types

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    props = types.SimpleNamespace(total_memory=12 * 2**30, name="Test GPU")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    path = tmp_path / "c.yaml"
    path.write_text("data:\n  max_seq_length: 4096\nmodel:\n  compile: false\n")

    def run(measure, *argv):
        monkeypatch.setattr(fit_memory, "measure_in_subprocess", lambda _p, _a, c, _s: measure(c.label))
        code = fit_memory.main([str(path), "--gpu", "12", *argv])
        return code, capsys.readouterr().out, path

    return run


def test_fit_gives_a_command_that_keeps_the_overrides_and_config_lines_that_load(fit, tmp_path):
    speeds = {"no checkpointing": (10.0, 9000.0)}
    code, out, path = fit(lambda label: _result(*speeds.get(label, (5.0, 4000.0))), "--train.learning_rate", "1e-5")
    assert code == 0 and "Test GPU" in out
    command = next(line for line in out.splitlines() if "pgs train" in line).split()
    assert command[4:] == ["--train.learning_rate", "1e-5", "--train.gradient_checkpointing", "none"]
    trained = Config.from_cli(command[2:])
    assert trained.train.gradient_checkpointing == "none" and trained.train.learning_rate == 1e-5
    lines = out.split("or put it in the config:\n")[1].split("\n\n")[0]
    (tmp_path / "pasted.yaml").write_text("\n".join(line[6:] for line in lines.splitlines()))
    assert Config.from_yaml(tmp_path / "pasted.yaml").train.gradient_checkpointing == "none"


def test_fit_names_the_balanced_setting(fit):
    def measure(label):
        return _result(4.0, 4800.0) if label == "full checkpointing" else _result(8.0, 5000.0)

    code, out, _ = fit(measure)
    assert code == 0 and "keep the config as it is, and train:" in out
    assert "4.0 GiB, 4,800 tok/s: 50% less memory, 4% slower" in out
    assert "the balanced setting:\n      --train.gradient_checkpointing full\n" in out


def test_fit_says_how_far_the_closest_setting_is(fit):
    code, out, _ = fit(lambda label: _result(14.0 if "CPU" in label else 20.0, 1000.0))
    assert code == 1 and "over limit" in out
    assert "Closest: full checkpointing + CPU offload, 14.0 GiB: 3.0 GiB over the limit." in out


def test_fit_does_not_blame_memory_for_an_error(fit):
    code, out, _ = fit(lambda label: {"error": "ValueError: no such dataset"})
    assert code == 1 and out.count("ValueError: no such dataset") == 1
    assert "This is not about memory" in out and "max_seq_length" not in out


def test_an_interrupted_fit_keeps_its_rows_and_recommends_nothing(fit):
    def measure(label):
        if label.startswith("full"):
            raise KeyboardInterrupt
        return _result(5.0, 1000.0)

    code, out, _ = fit(measure)
    assert code == 130 and "interrupted" in out and "Fastest" in out and "pgs train" not in out


def test_first_fit_stops_and_does_not_call_it_the_fastest(fit):
    code, out, _ = fit(lambda label: _result(5.0, 1000.0), "--first-fit")
    assert code == 0 and "1 of " in out and "First fit" in out and "Fastest" not in out


# ── pgs validate ──────────────────────────────────────────────────────────────


def _results(**changes):
    base = {
        "total_samples": 2,
        "total_tokens": 300,
        "total_trained": 150,
        "samples_all_masked": 0,
        "samples_all_trained": 0,
        "pad_tokens_trained": 0,
        "seq_lengths": [100, 200],
        "train_ratios": [0.3, 0.6],
        "issues": ["OK: Masking looks healthy."],
    }
    return {**base, **changes}


def _report(results, **kwargs):
    out = io.StringIO()
    validate_masking.print_report(results, terminal.make_console(out), **kwargs)
    return out.getvalue()


def test_validate_report():
    text = _report(_results(), num_samples=100)
    assert "2 (all there are; 100 asked for)" in text and "150 of 300 (50.0%)" in text
    assert "150 tokens on average, 200 at most" in text and "OK: Masking looks healthy." in text
    text = _report(_results(issues=["WARNING: a: b", "BUG: c"], samples_all_masked=1))
    assert "WARNING: a: b" in text and "BUG: c" in text and re.search(r"Nothing trained +1 sample\n", text)


def test_validate_report_without_samples():
    text = _report(
        _results(
            total_samples=0,
            total_tokens=0,
            total_trained=0,
            seq_lengths=[],
            train_ratios=[],
            issues=["CRITICAL: No samples."],
        )
    )
    assert "0 of 0 (0.0%)" in text and text.endswith("\n  CRITICAL: No samples.\n")


@pytest.mark.parametrize("issue, code", [("OK: fine", 0), ("WARNING: look", 0), ("BUG: bad", 1), ("CRITICAL: no", 1)])
def test_validate_exit_code(tmp_path, monkeypatch, capsys, issue, code):
    path = tmp_path / "c.yaml"
    path.write_text("data:\n  dataset: rows.jsonl\n")
    monkeypatch.setattr(validate_masking, "validate", lambda *a: _results(issues=[issue]))
    with pytest.raises(SystemExit) as e:
        validate_masking.main([str(path)])
    assert e.value.code == code
    assert ("pgs fit" in capsys.readouterr().out) is (code == 0)


# ── plain output, and nothing left out ───────────────────────────────────────


class _Terminal(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def no_library_switches(monkeypatch):
    for name in (terminal.PLAIN, "NO_COLOR", "TQDM_MININTERVAL"):
        monkeypatch.setenv(name, "")  # restored after the test, whatever the code sets
        monkeypatch.delenv(name)


def test_the_plain_flag_works_anywhere_and_is_inherited(monkeypatch, no_library_switches):
    assert terminal.take_plain_flag(["fit", "--plain", "sft.yaml"]) == ["fit", "sft.yaml"]
    assert os.environ[terminal.PLAIN] == "1" and os.environ["NO_COLOR"] == "1"
    assert terminal.take_plain_flag(["env", "run", "--", "--plain"]) == ["env", "run", "--", "--plain"]


@pytest.mark.parametrize("value, plain", [("1", True), ("true", True), ("0", False), ("", False), ("off", False)])
def test_plain_output_on_a_terminal_is_what_a_log_gets(monkeypatch, value, plain):
    monkeypatch.setenv(terminal.PLAIN, value)
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("TERM", "xterm-256color")
    out = _Terminal()
    console = terminal.make_console(out)
    with terminal.activity(console, "1/2", "working"):
        terminal.issues(console, ["CRITICAL: no"])
    assert ("\x1b" not in out.getvalue()) is plain and terminal.is_terminal(console) is not plain


def test_levels_are_printed_as_they_are():
    out = io.StringIO()
    found = ["OK: a", "INFO: b", "WARNING: c: d", "BUG: e", "CRITICAL: f", "no level: g"]
    terminal.issues(terminal.make_console(out), found)
    assert [line.strip() for line in out.getvalue().splitlines()] == [*found[:-1], "INFO: no level: g"]


def test_text_of_a_dataset_cannot_control_the_terminal():
    assert terminal.visible("a\x1b[2Jb\nc\td") == "a\\x1b[2Jb\\nc\\td"


def test_table_rows_are_one_line_in_a_log_and_folded_on_a_terminal(monkeypatch):
    rows = [("a", "word " * 60), ("bbb", "x")]
    log, tty = io.StringIO(), _Terminal()
    monkeypatch.setenv("TERM", "dumb")
    terminal.table(terminal.make_console(log), [("k", "right"), ("text", "left")], rows)
    terminal.table(terminal.make_console(tty), [("k", "right"), ("text", "left")], rows)
    assert len(log.getvalue().splitlines()) == 3 and log.getvalue().splitlines()[2] == "  bbb  x"
    assert all(len(line) <= 80 for line in tty.getvalue().splitlines()) and len(tty.getvalue().splitlines()) > 5


def test_inspect_segments_say_in_words_what_is_trained():
    from palingenesis.agent_tooling.inspect_batch import segments

    x = IGNORE_INDEX
    assert segments([x, x, 5, 6, x]) == [(0, 2, False), (2, 4, True), (4, 5, False)] and segments([]) == []


# ── progress, curves and what the log readers show ───────────────────────────


def test_progress_in_a_log_is_a_few_timed_lines_with_the_time_left(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(terminal.time, "monotonic", lambda: clock[0])
    out = io.StringIO()
    with terminal.progress(terminal.make_console(out), "reading rows", 1000, "rows") as update:
        for done in range(0, 1001, 10):
            clock[0] = float(done)
            update(done)
    lines = out.getvalue().splitlines()
    assert lines[0].endswith("running: reading rows  1,000 rows")
    assert len(lines) == 1 + 33  # every 30 s at most, not one per count, and none at the end
    assert "reading rows  30/1,000 rows (3%)  30s elapsed  about 16m 10s left" in lines[1]


def test_progress_the_caller_logs_itself_is_drawn_on_a_terminal_only(monkeypatch):
    log, tty = io.StringIO(), Tty()
    for out in (log, tty):
        with terminal.progress(terminal.make_console(out), "scoring", 4, "tokens", logged=True) as done:
            done(2)
    assert log.getvalue() == "" and "scoring" in tty.getvalue()
    monkeypatch.setenv("RANK", "1")  # torchrun's other processes leave the terminal to the first
    assert not terminal.is_live(terminal.make_console(Tty()))


def test_the_bar_can_be_read_without_colour(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    assert terminal.bar(0.5, terminal.make_console(Tty()), 8).plain == "━━━━────"


def test_a_curve_marks_spikes_and_values_that_are_not_finite():
    assert terminal.sparkline([1.0, 2.0, float("nan"), 30.0, 3.0], spikes={3}) == "▁▅x!█"
    assert terminal.sparkline([]) == ""


def _run(tool, capsys, *argv):
    with pytest.raises(SystemExit) as e:
        tool.main([str(a) for a in argv])
    return e.value.code, capsys.readouterr().out


def test_loss_shows_where_it_broke_and_the_evaluations(tmp_path, capsys):
    from palingenesis.agent_tooling import check_loss

    log = tmp_path / "t.log"
    loss = {40: "nan", 41: "inf", 50: "30.0"}
    lines = [f"step={i} loss={loss.get(i, 3 - i / 50)} lr=2.00e-05 grad_norm=1.5" for i in range(1, 61)]
    log.write_text("\n".join([*lines[:30], "step=30 eval=2.2", *lines[30:], "step=60 eval=2.5"]))
    code, text = _run(check_loss, capsys, "--log_file", log)
    assert code == 1 and "Status       UNHEALTHY" in text
    rows = [line.split() for line in text.splitlines()]
    assert ["40", "nan", "-", "1.5", "2.00e-05"] in rows and any(row[:2] == ["50", "30.0000"] for row in rows)
    assert "2.2000 (step 30) -> 2.5000 (step 60), best 2.2000 (step 30)" in text


def test_loss_from_wandb_keeps_nan_and_the_step_numbers(monkeypatch, capsys):
    import types

    from palingenesis.agent_tooling import check_loss

    rows = [{"train/loss": "NaN" if i == 7 else 2.0 - i / 100, "_step": 10 * i} for i in range(20)]
    run = types.SimpleNamespace(scan_history=lambda keys: iter([*rows, {"_step": 5, "train/loss": None}]))
    monkeypatch.setitem(
        sys.modules, "wandb", types.SimpleNamespace(Api=lambda: types.SimpleNamespace(run=lambda p: run))
    )
    code, text = _run(check_loss, capsys, "--wandb_run", "u/p/r")
    assert code == 1 and "NaN loss at steps: [70]" in text


def test_monitor_knows_the_last_step_and_the_state_of_the_log(tmp_path, capsys):
    from palingenesis.agent_tooling import monitor_run

    log = tmp_path / "t.log"
    head = "[rank 0] 10:00:00 | INFO | LR schedule: total_steps=80 (from train.max_steps)\n"
    steps = "".join(f"[rank 0] 10:00:00 | INFO | step={i} loss={3 - i / 50} dt=2.0s tok/s=10\n" for i in range(1, 41))
    log.write_text(head + steps + "[rank 0] 10:00:00 | WARNING | disk almost full\n")
    code, text = _run(monitor_run, capsys, "--log_file", log)
    assert code == 0
    assert "40 of 80 (50%), 40 remaining" in text and "1m 20s, without evaluations" in text
    assert "1, last: disk almost full" in text
    _, brief = _run(monitor_run, capsys, "--log_file", log, "--brief")
    assert brief.endswith("eta=unknown\n")  # agents parse this line: as it was
    os.utime(log, (1, 1))
    assert "INFO: nothing was written to the log for" in _run(monitor_run, capsys, "--log_file", log)[1]
    log.write_text("Traceback\nValueError: no such model\n")
    code, text = _run(monitor_run, capsys, "--log_file", log)
    assert code == 1 and "Last line   ValueError: no such model" in text


def test_monitor_reads_rl_logs_and_configs(tmp_path, capsys):
    from palingenesis.agent_tooling import monitor_run

    log, config = tmp_path / "t.log", tmp_path / "rl.yaml"
    config.write_text("train:\n  steps: 50\nrollout:\n  group_size: 4\n")
    log.write_text(
        "".join(
            f"step {i} | loss=-0.02 reward={i / 100} rollout_tok_s=900 time/step=3 time/train=1\n" for i in range(1, 26)
        )
    )
    code, text = _run(monitor_run, capsys, "--log_file", log, "--config", config)
    assert code == 0  # a constant negative loss is not a trend
    assert "25 of 50 (50%)" in text and "900 sampled tok/s, 3.00s per step (train 1.0s)" in text
    assert "reward 0.25" in text


def test_row_counts_reach_every_source_and_count_a_row_once():
    from collections import Counter

    from torch.utils.data import IterableDataset

    from palingenesis.agent_tooling._pipeline import row_counts

    class Stage(IterableDataset):
        def __init__(self, **held):
            self.__dict__.update(held)

        def __iter__(self):
            return iter(())

    a, b = Stage(stats=Counter(kept=2)), Stage(stats=Counter(kept=3, truncated=1))
    assert row_counts(Stage(base=Stage(datasets=[a, Stage(base=b), a]))) == {"kept": 5, "truncated": 1}


# ── the blocks of a report ────────────────────────────────────────────────────


def _log(show):
    file = io.StringIO()
    show(terminal.make_console(file))
    return file.getvalue()


def _lines(text):
    return [" ".join(line.split()) for line in text.splitlines() if line.strip()]


def test_the_result_has_the_most_serious_line_first():
    levels = []
    out = _log(lambda c: levels.append(terminal.result(c, ["INFO: a", "CRITICAL: b", "no level", "WARNING: d"])))
    assert _lines(out) == ["CRITICAL: b", "WARNING: d", "INFO: a", "INFO: no level"] and levels == ["CRITICAL"]


def test_next_steps_are_commands_to_copy():
    out = _log(lambda c: terminal.next_steps(c, [("look:", "pgs a"), ("then:", ["pgs b", "pgs c"])]))
    assert _lines(out) == ["Next", "look:", "pgs a", "then:", "pgs b", "pgs c"]
    assert _log(lambda c: terminal.next_steps(c, [])) == ""


def test_the_accounting_adds_up_or_says_so():
    out = _log(lambda c: terminal.accounting(c, "rows", 100, [("empty", 10), ("cut", 0), ("twice", 0)], 90))
    assert "empty 10 10.0%" in " ".join(out.split()) and "0 cut, 0 twice" in out and "accounted" not in out
    out = _log(lambda c: terminal.accounting(c, "rows", 100, [("empty", 10)], 80))
    assert "10 rows not accounted for" in out


@pytest.mark.parametrize("share, length", [(0, 0), (1e-9, 1), (0.5, 10), (1, 20), (7, 20)])
def test_a_meter_shows_every_share_that_is_not_zero(share, length):
    assert terminal.meter(share).cell_len == length


def test_markdown_in_a_log_is_its_source():
    source = "# A\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```\n# not a heading\n```\ntext"
    assert _log(lambda c: terminal.markdown(c, source)).rstrip("\n") == source
    tty = Tty()
    terminal.markdown(terminal.make_console(tty), source)
    shown = re.sub(r"\x1b\[[\d;]*m", "", tty.getvalue())
    assert "│ # not a heading" in shown and "```" not in shown and "---" not in shown and "text" in shown


def test_a_narrow_terminal_gets_the_rows_of_a_wide_table_stacked(monkeypatch):
    monkeypatch.setenv("COLUMNS", "60")
    tty = Tty()
    columns = [(name, "left") for name in ("first", "second", "third", "fourth")]
    cells = ["a" * 30, "b" * 30, "c" * 30, "d" * 30]
    terminal.table(terminal.make_console(tty), columns, [cells])
    shown = re.sub(r"\x1b\[[\d;]*m", "", tty.getvalue())
    assert all(cell in shown for cell in cells) and max(map(len, shown.splitlines())) <= 60


def test_a_stacked_row_that_starts_with_a_number_says_of_what(monkeypatch):
    monkeypatch.setenv("COLUMNS", "60")
    tty = Tty()
    columns = [("layer", "right"), *((name, "left") for name in "abcd")]
    terminal.table(terminal.make_console(tty), columns, [["* 3", "x" * 30, "y" * 30, "z" * 30, "w" * 30]])
    assert "layer * 3" in re.sub(r"\x1b\[[\d;]*m", "", tty.getvalue())


def test_a_stream_that_knows_only_ascii_gets_a_readable_report():
    raw = io.BytesIO()
    console = terminal.make_console(io.TextIOWrapper(raw, encoding="ascii", write_through=True))
    terminal.facts(console, [("Margin", "1 ± 2 → 中")])
    terminal.table(console, [("share", "left")], [[terminal.meter(0.5)]])
    assert b"Margin" in raw.getvalue() and b"\\u4e2d" in raw.getvalue()


def test_nested_redirected_keeps_logging_handlers_wrapped(monkeypatch):
    import logging

    from palingenesis import _live

    tty_out, tty_err = Tty(), Tty()
    handler = logging.StreamHandler(tty_err)
    logging.root.addHandler(handler)
    monkeypatch.setattr(sys, "stdout", tty_out)
    monkeypatch.setattr(sys, "stderr", tty_err)
    try:
        with _live._redirected():
            assert isinstance(handler.stream, _live._Stream)
            with _live._redirected():
                assert isinstance(handler.stream, _live._Stream)
            assert isinstance(handler.stream, _live._Stream)
        assert handler.stream is tty_err
    finally:
        logging.root.removeHandler(handler)


def test_input_eoferror_does_not_leave_live_line_suppressed(monkeypatch):
    from palingenesis import _live

    screen = _live._Screen()
    screen.renders.append(lambda: "line")
    screen.file = Tty()
    sys.addaudithook(screen.on_event)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    with pytest.raises(EOFError):
        input()
    assert screen._is_free() is True and screen.asking is None
