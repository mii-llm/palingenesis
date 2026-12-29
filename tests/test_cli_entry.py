"""What a user meets around a command: mistakes in one line, the first argument without its option, `pgs help <option>`
and the shell completion."""

import json
import os
import pty
import shutil
import subprocess
import sys
import time
from dataclasses import fields, is_dataclass
from pathlib import Path

import pytest

from palingenesis import _completion, _entry, _options, cli
from palingenesis.config import Config, ConfigError, cli_arguments
from palingenesis.opd.config import OPDConfig
from palingenesis.rl.config import RLConfig


def pgs(*argv, **env):
    """The command in a process of its own; its output goes to pipes, as in a job."""
    env = {**os.environ, "PGS_TRACEBACK": "", **env}
    return subprocess.run([sys.executable, "-m", "palingenesis.cli", *argv], capture_output=True, text=True, env=env)


@pytest.fixture
def sft(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("sft.yaml").write_text("model: {name_or_path: m}\ndata: {dataset: d.jsonl}\n")


# ── overrides ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("schema", [Config, RLConfig, OPDConfig])
def test_an_override_is_read_in_both_forms_or_refused(schema, sft):
    for argv in (["--train.learning_rate", "3e-6"], ["--train.learning_rate=3e-6"]):
        assert schema.from_cli(argv).train.learning_rate == 3e-6
    for argv in (["--train.seed"], ["--train.seed", "--model.x", "1"], ["train.seed=3"], ["a.yaml", "b.yaml"]):
        with pytest.raises(ConfigError, match="command line"):
            schema.from_cli(argv)


def test_eval_reads_overrides_in_both_forms_too():
    from palingenesis.eval.cli import _parser, build_config
    from palingenesis.eval.config import EvalConfigError

    def built(*argv):
        return build_config(*_parser().parse_known_args(["--model", "m", "--tasks", "gsm8k", *argv]))[0]

    assert built("--run.limit", "7").run.limit == built("--run.limit=7").run.limit == 7
    for argv in (["--run.limit"], ["run.limit=7"], ["eval.yaml"]):
        with pytest.raises(EvalConfigError, match="command line"):
            built(*argv)


def test_the_config_may_come_first_or_with_its_option():
    assert cli_arguments(["a.yaml", "--x.y", "1"]) == cli_arguments(["--config=a.yaml", "--x.y=1"])
    assert cli_arguments(["--data.sources", "a.yaml"]) == (None, [("data.sources", "a.yaml")])  # a value


@pytest.mark.parametrize(
    "command, argv, expected",
    [
        ("monitor", ["train.log", "--json"], ["--log_file", "train.log", "--json"]),
        ("monitor", ["--log_file", "train.log"], ["--log_file", "train.log"]),
        ("scenario", ["check", "rl.yaml"], ["check", "--config", "rl.yaml"]),
        ("scenario", ["patterns", "x"], ["patterns", "x"]),
        ("merge", ["soup", "a"], ["soup", "a"]),
    ],
)
def test_the_first_argument_stands_for_its_option(command, argv, expected):
    assert cli._name_first_argument(command, argv) == expected


# ── mistakes ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "argv, said",
    [
        (["train", "sfd.yaml"], "no such file: sfd.yaml. Did you mean sft.yaml?"),
        (["train", "sft.yaml", "--train.lerning_rate", "1"], "learning_rate"),
        (["train", "broken.yaml"], "broken.yaml"),
        (["rl", "nowhere/rl.yaml"], "there is no folder nowhere"),
    ],
)
def test_a_mistake_is_one_line_and_exit_code_2(sft, argv, said):
    Path("broken.yaml").write_text("model: {name_or_path: m\n")
    run = pgs(*argv)
    assert run.returncode == 2 and run.stdout == "" and said in run.stderr
    assert run.stderr.startswith(f"pgs {argv[0]}: error: ") and run.stderr.count("\n") == 1


def test_the_traceback_is_kept_on_request_and_for_other_errors(sft, monkeypatch):
    assert "Traceback" in pgs("train", "sfd.yaml", PGS_TRACEBACK="1").stderr
    monkeypatch.delenv("PGS_TRACEBACK", raising=False)
    for error in (ValueError("a bug"), FileNotFoundError(2, "No such file", "/not/typed")):
        with pytest.raises(type(error)), _entry.ending("pgs train", ["sft.yaml"]):
            raise error


def test_ctrl_c_is_one_line_on_a_terminal_and_a_traceback_in_a_log(monkeypatch, capsys):
    monkeypatch.delenv("PGS_TRACEBACK", raising=False)
    with pytest.raises(KeyboardInterrupt), _entry.ending("pgs train", []):
        raise KeyboardInterrupt
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    with pytest.raises(SystemExit) as ended, _entry.ending("pgs train", []):
        raise KeyboardInterrupt
    assert ended.value.code == 130 and capsys.readouterr().err == "\npgs train: interrupted\n"


def test_a_dataset_that_cannot_be_loaded_is_said_in_words_on_a_terminal(monkeypatch, capsys):
    from datasets import load_dataset

    monkeypatch.delenv("PGS_TRACEBACK", raising=False)
    monkeypatch.setattr("datasets.config.HF_HUB_OFFLINE", True)
    for terminal, ends in ((True, SystemExit), (False, OSError)):
        monkeypatch.setattr(sys.stderr, "isatty", lambda terminal=terminal: terminal)
        with pytest.raises(ends), _entry.ending("pgs validate", ["sft.yaml"]):
            load_dataset("nobody/no-such-dataset")
    said = capsys.readouterr().err
    assert said.startswith("pgs validate: error: ") and "nobody/no-such-dataset" in said and said.count("\n") == 2


def test_a_reader_that_leaves_is_no_error():
    code = 'pgs() { "$0" -m palingenesis.cli "$@"; }; set -o pipefail; pgs help train. | head -1'
    run = subprocess.run(["bash", "-c", code, sys.executable], capture_output=True, text=True)
    assert run.stdout and run.stderr == ""


# ── pgs help <option> ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("command, schema", [("train", Config), ("rl", RLConfig), ("distill", OPDConfig)])
def test_every_option_is_known_with_its_default_and_a_description(command, schema):
    known, config = _options.options(command), schema()
    for section in fields(config):
        value = getattr(config, section.name)
        for f in fields(value) if is_dataclass(value) else ():
            option = known[f"{section.name}.{f.name}"]
            default = getattr(value, f.name)
            if isinstance(default, bool):
                assert option.default == str(default).lower(), option
            elif isinstance(default, int | str):
                assert option.default == (str(default) or '""'), option
    described = sum(bool(option.doc) for option in known.values())
    assert described / len(known) > 0.95


@pytest.mark.parametrize(
    "topic, said",
    [
        ("train.learning_rate", "Peak learning rate"),
        ("--train.learning_rate=1e-5", "pgs distill"),
        ("rewards.correct.weight", "rewards: {<name>: {weight: 2}}"),
        ("memory", "memory.seco"),
        ("packing", "data.packing"),
        ("repetition loop", "description has these words"),
    ],
)
def test_help_of_a_topic(topic, said, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["pgs", "help", *topic.split(" ")])
    with pytest.raises(SystemExit) as ended:
        cli.main()
    assert not ended.value.code and said in capsys.readouterr().out


@pytest.mark.parametrize("topic, near", [("train.lerning_rate", "train.learning_rate"), ("fitt", "fit")])
def test_help_of_a_mistyped_topic(topic, near, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["pgs", "help", topic])
    with pytest.raises(SystemExit) as ended:
        cli.main()
    assert ended.value.code == 2 and f"Did you mean pgs help {near}?" in capsys.readouterr().err


# ── completion ────────────────────────────────────────────────────────────────


@pytest.fixture
def complete(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    commands = {name: what for group in cli.COMMANDS.values() for name, what in group.items()}
    return lambda *words: [value for value, _ in _completion.complete(list(words), commands)]


def test_pgs_alone_is_one_screen_on_a_terminal_and_the_whole_help_in_a_pipe(monkeypatch, capsys):
    whole = pgs().stdout
    assert whole == pgs("--help").stdout and "torchrun" in whole
    monkeypatch.setattr(cli.terminal, "is_terminal", lambda console: True)
    monkeypatch.setattr(sys, "argv", ["pgs"])
    with pytest.raises(SystemExit):
        cli.main()
    out = capsys.readouterr().out
    assert out.count("\n") < 40 and all(name in out for name in cli._names() if name != "version")


def test_completion_follows_the_command_line(complete):
    assert complete("tr") == ["train"]
    assert "--memory." in complete("train", "--") and "--config" not in complete("train", "--mem")
    assert complete("train", "a.yaml", "--train.learning") == ["--train.learning_rate"]
    assert complete("train", "--data.packing", "") == ["true", "false"]
    assert complete("train", "") == complete("validate", "") == [_completion.YAML]
    assert complete("merge", "li") == ["linear"] and "fp32" in complete("merge", "linear", "--dtype", "")
    assert "--first-fit" in complete("fit", "--") and "--first-fit" not in complete("fit", "--first-fit", "--")
    assert complete("eval", "--tasks", "gsm8k,ife") == ["gsm8k,ifeval"]
    assert "text-to-sql" in complete("env", "info", "t")
    assert complete("no-such-command", "--") == []


def test_completion_asks_a_command_once_per_version(complete, tmp_path, monkeypatch):
    complete("fit", "--")
    monkeypatch.setattr(_completion, "_ask", lambda command: pytest.fail("asked again"))
    assert "--steps" in complete("fit", "--st")
    cache = tmp_path / "cache/palingenesis/completion.json"
    cache.write_text(json.dumps({**json.loads(cache.read_text()), "stamp": "another version"}))
    with pytest.raises(pytest.fail.Exception):
        complete("fit", "--")


def test_every_command_gives_its_options(complete):
    empty = [c for c in cli._names() if c not in (*cli.CONFIG_COMMANDS, "version") and not _completion._ask(c)]
    assert empty == []


@pytest.mark.parametrize("shell, check", [("bash", "-n"), ("fish", "-n"), ("zsh", "-n")])
def test_the_completion_script_parses(shell, check):
    if not shutil.which(shell):
        pytest.skip(f"no {shell}")
    run = subprocess.run([shell, check], input=_completion.SCRIPTS[shell], text=True, capture_output=True)
    assert run.returncode == 0, run.stderr


def test_the_line_yields_to_a_prompt_and_other_output():
    """In a pseudo-terminal: what is printed is whole, and nothing is drawn while input() waits."""
    code = (
        "import sys, time, logging\nfrom palingenesis import terminal\n"
        "logging.basicConfig(format='%(message)s')\nc = terminal.make_console()\n"
        "with terminal.activity(c, '', 'working'):\n"
        "    time.sleep(.6); logging.warning('a log line'); print('no line break yet', end=''); time.sleep(.3)\n"
        "    print(', now'); x = input('name? '); time.sleep(.3); print('got', x)\n"
    )
    pid, fd = pty.fork()
    if pid == 0:
        os.environ.update(TERM="xterm-256color", COLUMNS="80")
        os.execv(sys.executable, [sys.executable, "-c", code])
    out = b""
    while b"name? " not in out:
        out += os.read(fd, 4096)
    asked = len(out)
    os.set_blocking(fd, False)
    time.sleep(0.5)
    with pytest.raises(BlockingIOError):  # nothing drawn over the prompt
        os.read(fd, 4096)
    os.set_blocking(fd, True)
    os.write(fd, b"x\n")
    while True:
        try:
            out += os.read(fd, 4096)
        except OSError:
            break
    os.waitpid(pid, 0)
    text = out.decode()
    assert text.count("working") > 4 and "working" in text[asked:]
    assert "\x1b[2Ka log line\r\n" in text and "\x1b[2Kno line break yet, now\r\n" in text
    assert "got x\r\n" in text and text.endswith("\x1b[2K")


def test_non_stdout_broken_pipe_is_not_swallowed(monkeypatch):
    monkeypatch.delenv("PGS_TRACEBACK", raising=False)
    with pytest.raises(BrokenPipeError), _entry.ending("pgs rl", []):
        raise BrokenPipeError(32, "worker socket died")


def test_excepthook_does_not_stack_across_caught_exceptions(monkeypatch, capsys):
    monkeypatch.delenv("PGS_TRACEBACK", raising=False)
    for cmd in ("pgs train", "pgs rl"):
        with pytest.raises(RuntimeError), _entry.ending(cmd, []):
            raise RuntimeError("caught")
    other = ValueError("unrelated")
    sys.excepthook(type(other), other, None)
    err = capsys.readouterr().err
    assert "pgs train: error:" not in err and "pgs rl: error:" not in err


def test_pgs_help_handles_flags_and_subcommands(monkeypatch, capsys):
    for argv in (["help", "-h"], ["help", "--help"]):
        monkeypatch.setattr(sys, "argv", ["pgs", *argv])
        with pytest.raises(SystemExit) as ended:
            cli.main()
        assert not ended.value.code and "Prepare data" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["pgs", "help", "env", "test"])
    with pytest.raises(SystemExit) as ended:
        cli.main()
    assert not ended.value.code and "pgs env test" in capsys.readouterr().out


def test_plain_flag_works_on_direct_module_invocations(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("step=1 loss=1.0 lr=1e-5 dt=1.0s\n")
    env = {**os.environ, "PGS_PLAIN": ""}
    run = subprocess.run(
        [sys.executable, "-m", "palingenesis.agent_tooling.monitor_run", "--log_file", str(log), "--plain"],
        capture_output=True, text=True, env=env,
    )
    assert run.returncode == 0 and "\x1b[" not in run.stdout
    bad = subprocess.run(
        [sys.executable, "-m", "palingenesis.agent_tooling.bench", str(tmp_path / "missing.yaml"), "--plain"],
        capture_output=True, text=True, env=env,
    )
    assert bad.returncode == 2 and "Traceback" not in bad.stderr
