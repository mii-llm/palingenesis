"""The config argument of the diagnostics: `pgs fit sft.yaml` and `pgs fit --config sft.yaml` are the same, and a
mistake in it is one line on stderr with exit code 2 (1 is a finding of the tool)."""

import argparse
from collections.abc import Callable

import yaml

from palingenesis._entry import no_such_file
from palingenesis._help import Parser
from palingenesis.config import Config, ConfigError


def config_parser(command: str, description: str, overrides: bool = False) -> argparse.ArgumentParser:
    """A parser for `pgs <command> CONFIG [options]`; overrides: it also takes --section.option value."""
    usage = f"pgs {command} CONFIG [options]" + (" [--section.option value ...]" if overrides else "")
    parser = Parser(prog=f"pgs {command}", usage=usage, description=description)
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
        message = no_such_file(e.filename)
    except (ConfigError, OSError, yaml.YAMLError) as e:
        message = str(e)
    parser.exit(2, f"{parser.prog}: error: {message}\n")


def config_command(parser: argparse.ArgumentParser, argv: list[str] | None) -> tuple[argparse.Namespace, Config]:
    """The options and the config of a command that takes no config overrides."""
    args, rest = parse(parser, argv)
    if rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    return args, load(parser, lambda: Config.from_yaml(args.config))


def data_name(config: Config) -> str:
    """What the config trains on, for the first lines of a report."""
    from palingenesis.agent_tooling._pipeline import dataset_id

    sources = config.data.sources
    return f"{len(sources)} sources (data.sources)" if sources and not config.dpo.enabled else dataset_id(config)


def read_text(parser: argparse.ArgumentParser, path: str) -> str:
    """The text of a log file, or why it cannot be read in one line. Bytes that are not UTF-8 are replaced: a log can
    hold the output of any program."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError as e:
        message = no_such_file(path) if isinstance(e, FileNotFoundError) else f"{e.strerror}: {path}"
        parser.exit(2, f"{parser.prog}: error: {message}\n")
