"""The config argument of the diagnostics: `pgs fit sft.yaml` and `pgs fit --config sft.yaml` are the same, and a
mistake in it is one line on stderr with exit code 2 (1 is a finding of the tool)."""

import argparse
from collections.abc import Callable

import yaml

from palingenesis.config import Config, ConfigError


def config_parser(command: str, description: str, overrides: bool = False) -> argparse.ArgumentParser:
    """A parser for `pgs <command> CONFIG [options]`; overrides: it also takes --section.option value."""
    usage = f"pgs {command} CONFIG [options]" + (" [--section.option value ...]" if overrides else "")
    parser = argparse.ArgumentParser(prog=f"pgs {command}", usage=usage, description=description)
    parser.add_argument("--config", metavar="CONFIG", help="the training config (`--config` itself can be left out)")
    return parser


def parse(parser: argparse.ArgumentParser, argv: list[str] | None) -> tuple[argparse.Namespace, list[str]]:
    """The options, and the arguments the parser does not know (config overrides). A YAML path that is not the value
    of an option is the config."""
    args, rest = parser.parse_known_args(argv)
    paths = [
        i
        for i, arg in enumerate(rest)
        if arg.endswith((".yaml", ".yml"))
        and not arg.startswith("-")
        and not (i and rest[i - 1].startswith("--") and "=" not in rest[i - 1])
    ]
    if len(paths) + (args.config is not None) > 1:
        parser.error("more than one config file given")
    if paths:
        args.config = rest.pop(paths[0])
    if args.config is None:
        parser.error(f"a config file is required, for example: {parser.prog} sft.yaml")
    return args, rest


def load(parser: argparse.ArgumentParser, read: Callable[[], Config]) -> Config:
    """The config `read` returns, or its error in one line."""
    try:
        return read()
    except FileNotFoundError as e:
        message = f"no such file: {e.filename}"
    except (ConfigError, OSError, yaml.YAMLError) as e:
        message = str(e)
    parser.exit(2, f"{parser.prog}: error: {message}\n")
