"""pgs --help, pgs version, the unknown command, and --help of the commands without an argparse parser."""

import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from palingenesis import __version__, _help, cli


def _run(monkeypatch, capsys, *argv):
    monkeypatch.delenv("PGS_PLAIN", raising=False)
    monkeypatch.setattr(sys, "argv", ["pgs", *argv])
    code = 0
    try:
        cli.main()
    except SystemExit as e:
        code = e.code or 0
    out, err = capsys.readouterr()
    return code, out, err


def test_help_lists_every_command_the_cli_dispatches(monkeypatch, capsys):
    code, out, _ = _run(monkeypatch, capsys, "--help")
    dispatched = re.findall(r'^        case "([a-z0-9-]+)"', Path(cli.__file__).read_text(), re.M)
    listed = [name for group in cli.COMMANDS.values() for name in group]
    assert code == 0 and sorted(listed) == sorted(dispatched)
    for group in cli.COMMANDS.values():
        for name, what in group.items():
            assert re.search(rf"^  {name} +{re.escape(what)}$", out, re.M)  # one line each in a log


def test_the_banner_is_drawn_on_a_terminal_only(monkeypatch, capsys):
    _, out, _ = _run(monkeypatch, capsys, "--help")
    assert out.startswith(f"palingenesis  {__version__}\n") and "|___/" not in out
    monkeypatch.setattr(cli.terminal, "is_terminal", lambda console: True)
    _, out, _ = _run(monkeypatch, capsys, "--help")
    assert "|___/" in out and f"v{__version__}" in out


@pytest.mark.parametrize("command", ["train", "rl", "distill"])
@pytest.mark.parametrize(
    "argv", [["--help"], ["-h"], ["--config", "x.yaml", "--help"], ["--help", "--train.seed", "1"]]
)
def test_help_of_a_config_command_starts_nothing(monkeypatch, capsys, command, argv):
    monkeypatch.setattr(cli.importlib, "import_module", lambda name: pytest.fail(f"imported {name}"))
    for module in ("palingenesis.train", "palingenesis.rl.trainer", "palingenesis.opd.trainer"):
        monkeypatch.setitem(sys.modules, module, None)  # importing it raises
    code, out, _ = _run(monkeypatch, capsys, command, *argv)
    assert code == 0 and out.startswith(f"usage: pgs {command} --config") and _help.DETAILS[f"pgs {command}"][:40] in out


def test_help_after_a_double_dash_is_an_argument():
    assert not cli._asks_help(["--config", "x.yaml", "--", "--help"])


def test_help_of_train_does_not_import_torch():
    code = (
        "import sys\nfrom palingenesis.cli import main\nsys.argv = ['pgs', 'train', '--help']\n"
        "try:\n    main()\nexcept SystemExit as e:\n    assert not e.code\nassert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, timeout=60)


def test_help_as_a_command(monkeypatch, capsys):
    assert "Prepare data" in _run(monkeypatch, capsys, "help")[1]
    assert _run(monkeypatch, capsys, "help", "rl")[1].startswith("usage: pgs rl")


@pytest.mark.parametrize("typo, meant", [("insepct", "inspect"), ("gradient", "gradients"), ("zzzz", None)])
def test_unknown_command(monkeypatch, capsys, typo, meant):
    code, out, err = _run(monkeypatch, capsys, typo)
    assert code == 2 and not out and f"unknown command '{typo}'" in err
    assert (f"Did you mean pgs {meant}?" in err) if meant else ("Did you mean" not in err)


def test_version_reports_the_environment(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_torch_version", lambda: "2.11.0")
    monkeypatch.setattr(cli, "_gpu_info", lambda: "not available")
    monkeypatch.setattr(cli, "_package", lambda name, module="": "9.9" if name == "vllm" else "not installed")
    monkeypatch.setattr("palingenesis.compat.transformers_version", lambda: "5.20.0")
    code, out, _ = _run(monkeypatch, capsys, "--version")
    assert code == 0 and out.startswith(f"palingenesis  {__version__}\n")
    assert str(Path(cli.__file__).resolve().parent) in out and re.search(r"vLLM +9\.9", out)
    assert "WARNING: memory.seco is tested with transformers" in out


def test_package_versions(monkeypatch):
    assert cli._package("no-such-package-xyz") == "not installed"
    monkeypatch.setattr(cli.metadata, "version", lambda name: "1.2")
    assert cli._package("x") == "1.2"
    assert cli._package("x", "no_such_module_xyz") == "1.2, import fails: No module named 'no_such_module_xyz'"


def test_commit_of_an_installed_package(monkeypatch, tmp_path):
    def installed(direct_url):
        monkeypatch.setattr(
            cli.metadata, "distribution", lambda name: SimpleNamespace(read_text=lambda file: direct_url)
        )
        return cli._commit(tmp_path / "site-packages" / "palingenesis")

    assert installed('{"url": "https://x/y.git", "vcs_info": {"vcs": "git", "commit_id": "abc123"}}') == "abc123"
    assert installed(None) == "unknown"  # from an index
