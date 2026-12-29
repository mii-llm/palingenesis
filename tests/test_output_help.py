"""The help pages (palingenesis._help): one form for every command."""

import argparse
import re
import sys

import pytest

from palingenesis import _help, cli, terminal


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.delenv("FORCE_COLOR", raising=False)


def _parser(prog="pgs x"):
    parser = _help.Parser(prog=prog, description="Does it.")
    parser.add_argument("name")
    parser.add_argument("--log_file", required=True, help="the log")
    parser.add_argument("--out_dir", help="where")
    parser.add_argument("--n", type=int, default=3, help="rows")
    parser.add_argument("--rate", type=float, default=0.00001, help="how fast (0 = off)")
    parser.add_argument("--k", type=int, default=4, help="samples (default: four)")
    parser.add_argument("--mode", choices=("a", "b"), default="a", help="100%% of it")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def test_placeholders_say_what_to_type_and_defaults_are_shown_once():
    page = " ".join(_parser().format_help().split())
    assert "--log_file FILE the log" in page and "--out_dir DIR where" in page and "--rate X" in page
    assert "--n N rows (default: 3)" in page and "(0 = off; default: 1e-05)" in page
    assert "samples (default: four)" in page and "100% of it (default: a)" in page
    assert "print the report as JSON" in page  # an option without a text gets the common one


def test_a_command_with_many_options_has_a_short_usage_line():
    assert _parser().format_usage() == "usage: pgs x --log_file FILE name [options]\n"
    few = _help.Parser(prog="pgs y")
    few.add_argument("--a")
    assert "[--a A]" in few.format_usage()


def test_a_sub_command_says_what_the_list_says_of_it():
    parser = _help.Parser(prog="pgs x")
    sub = parser.add_subparsers(dest="cmd")
    child = sub.add_parser("go", help="start it")
    assert isinstance(child, _help.Parser) and "Start it" in child.format_help() and "start it" in parser.format_help()


def test_help_is_coloured_on_a_terminal_only(monkeypatch, capsys):
    _parser("pgs loss").print_help()
    plain = capsys.readouterr().out
    assert "\x1b" not in plain and "examples:\n  pgs loss train.log" in plain
    coloured = _help._styled(plain)
    assert "\x1b[1musage:\x1b[0m" in coloured and re.sub(r"\x1b\[\d*m", "", coloured) == plain


def _parsers(command, monkeypatch):
    """The parser of a command and those of its sub-commands."""

    class Found(Exception):
        pass

    def stop(parser, *_, **__):
        found = Found()
        found.parser = parser
        raise found

    monkeypatch.setattr(argparse.ArgumentParser, "parse_known_args", stop)
    monkeypatch.setattr(sys, "argv", [f"pgs {command}"])
    try:
        cli._run(command)
    except Found as found:
        todo = [found.parser]
    except ImportError as error:
        pytest.skip(str(error))
    while todo:
        parser = todo.pop()
        yield parser
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                todo += dict.fromkeys(action.choices.values())


@pytest.mark.parametrize("command", [c for c in cli._names() if c not in cli.CONFIG_COMMANDS])
def test_every_option_of_every_command_has_a_text(command, monkeypatch):
    for parser in _parsers(command, monkeypatch):
        assert parser.format_help() and (parser.description or getattr(parser, "details", "")), parser.prog
        silent = [a.option_strings[-1] for a in parser._actions if a.option_strings and not a.help]
        assert not silent, f"{parser.prog}: {silent}"


def test_the_examples_and_details_are_of_commands_that_exist():
    for prog in (*_help.EXAMPLES, *_help.DETAILS):
        assert prog.split()[1] in cli._names(), prog
    assert all(len(what) <= 60 for group in cli.COMMANDS.values() for what in group.values())
    assert terminal.LOG_WIDTH >= 60
