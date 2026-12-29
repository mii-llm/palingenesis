"""Shell completion of `pgs`: commands, their options and values, and the options of a config with their description
(`pgs train sft.yaml --train.learn<Tab>`).

The shell functions only pass the words typed so far to `pgs __complete`, which prints one `value<Tab>description` per
line, and `:files`, `:configs` (YAML files) or `:dirs` where a path belongs: a new command or option needs nothing here. The options of a command are asked
from its own argparse parser and kept in a cache file, because importing some commands takes a second."""

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
FILES, YAML, FOLDERS = ":files", ":configs", ":dirs"
# Options whose value is a path, by the last word of their name
PATHS = {"config": YAML, "log_file": FILES, "data": FILES, "file": FILES, "sources": YAML, "output": FILES, "out": FILES,
         "calibration": FILES, "dir": FOLDERS, "model": FOLDERS, "trace": FOLDERS}  # fmt: skip
CONFIG_READERS = {"train": "train", "rl": "rl", "distill": "distill", "fit": "train", "bench": "train", "prepare": "train",
                  "distill-cache": "train", "distill-score": "distill", "screen": "rl"}  # fmt: skip

SCRIPTS = {
    "fish": """\
function __pgs_complete
    set -l typed (commandline -opc) (commandline -ct)
    for line in ($typed[1] __complete $typed[2..] 2>/dev/null)
        switch $line
            case :files
                __fish_complete_path (commandline -ct)
            case :configs
                __fish_complete_suffix .yaml .yml
            case :dirs
                __fish_complete_directories (commandline -ct)
            case '*'
                echo $line
        end
    end
end
complete -c pgs -f -a '(__pgs_complete)'
complete -c palingenesis -f -a '(__pgs_complete)'
""",
    "bash": """\
_pgs_complete() {
    local current="${COMP_WORDS[COMP_CWORD]}" line
    COMPREPLY=()
    while IFS= read -r line; do
        case "$line" in
            :files) compopt -o filenames; mapfile -t -O "${#COMPREPLY[@]}" COMPREPLY < <(compgen -f -- "$current") ;;
            :configs)
                compopt -o filenames
                mapfile -t -O "${#COMPREPLY[@]}" COMPREPLY < <(compgen -d -- "$current"; compgen -f -X '!*.y*ml' -- "$current") ;;
            :dirs) compopt -o filenames; mapfile -t -O "${#COMPREPLY[@]}" COMPREPLY < <(compgen -d -- "$current") ;;
            *) COMPREPLY+=("${line%%$'\\t'*}") ;;
        esac
    done < <("${COMP_WORDS[0]}" __complete "${COMP_WORDS[@]:1:COMP_CWORD}" 2>/dev/null)
    [[ ${#COMPREPLY[@]} -eq 1 && "${COMPREPLY[0]}" == *. ]] && compopt -o nospace
}
complete -F _pgs_complete pgs palingenesis
""",
    "zsh": """\
#compdef pgs palingenesis
_pgs_complete() {
    local line
    local -a found
    while IFS= read -r line; do
        case "$line" in
            :files) _files ;;
            :configs) _files -g '*.(yaml|yml)' ;;
            :dirs) _files -/ ;;
            *) line="${line//:/\\\\:}"; found+=("${line/$'\\t'/:}") ;;
        esac
    done < <("${words[1]}" __complete "${(@)words[2,CURRENT]}" 2>/dev/null)
    (( ${#found} )) && _describe pgs found
}
compdef _pgs_complete pgs palingenesis
""",
}
INSTALL = {
    "fish": "pgs completion fish > ~/.config/fish/completions/pgs.fish",
    "bash": "echo 'eval \"$(pgs completion bash)\"' >> ~/.bashrc",
    "zsh": "echo 'eval \"$(pgs completion zsh)\"' >> ~/.zshrc  # after the line with compinit",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pgs completion",
        description="Completion of commands, options and config options with Tab. Without SHELL: how to install it.",
    )
    parser.add_argument("shell", nargs="?", choices=SCRIPTS, help="print the script for this shell")
    args = parser.parse_args(argv)
    if args.shell:
        print(SCRIPTS[args.shell], end="")
        return 0
    from palingenesis import terminal

    console = terminal.make_console()
    mine = Path(os.environ.get("SHELL", "")).name
    terminal.title(console, "pgs completion")
    for shell in sorted(SCRIPTS, key=lambda name: name != mine):
        terminal.paragraph(console, f"{shell}{' (your login shell)' if shell == mine else ''}:")
        terminal.command_line(console, INSTALL[shell])
    terminal.paragraph(console, "Then open a new shell and try: pgs train --train.learn<Tab>")
    return 0


def complete(words: list[str], commands: dict[str, str]) -> list[tuple[str, str]]:
    """What the last of `words` (all that is typed after `pgs`, the last one perhaps empty) can become."""
    *before, current = words or [""]
    if not before:
        found = commands.items()
    elif before[0] == "help":
        found = [*commands.items(), *_config_options("train", current, "")] if len(before) == 1 else []
    else:
        found = _arguments(before[0], before[1:], current)
    return [(value, text) for value, text in found if value.startswith(current) or value in (FILES, YAML, FOLDERS)]


def _arguments(command: str, before: list[str], current: str) -> list[tuple[str, str]]:
    known = command_options(command)
    while before and before[0] in known.get("commands", {}):  # pgs env test ...
        known, before = known["commands"][before[0]], before[1:]
    last = before[-1] if before else ""
    options = {name: option for option in known.get("options", []) for name in option["names"]}
    if last.startswith("-") and (value := _value(command, last, options)) is not None:
        listed = current.rpartition(",")[0]  # --tasks gsm8k,if
        return [(f"{listed},{name}", text) for name, text in value] if listed and last == "--tasks" else value
    if current.startswith("-"):
        found = [
            (max(o["names"], key=len), o["help"])
            for o in known.get("options", [])
            if not set(o["names"]) & {*before} or o["many"]
        ]
        reads = CONFIG_READERS.get(command)
        return found + (_config_options(reads, current, "--") if reads else [])
    if "commands" in known:
        return [(name, sub["help"]) for name, sub in known["commands"].items()]
    named = [(choice, "") for choice in known.get("choices", [])]
    return named or [(YAML if command in CONFIG_READERS or known.get("reads_config") else FILES, "")]


def _value(command: str, option: str, options: dict[str, dict]) -> list[tuple[str, str]] | None:
    """What may follow an option; None when it takes no value."""
    if option in options:
        found = options[option]
        if found["choices"]:
            return [(choice, "") for choice in found["choices"]]
        return (
            [(PATHS.get(option.lstrip("-").rpartition("_")[2], PATHS.get(option.lstrip("-"), FILES)), "")]
            if found["value"]
            else None
        )
    if option in ("--config", "-c"):
        return [(YAML, "")]
    if command in CONFIG_READERS and "." in option:
        from palingenesis._options import options as config_options

        known = config_options(CONFIG_READERS[command]).get(option[2:])
        if known is not None:
            return [("true", ""), ("false", "")] if known.type == "bool" else [(FILES, "")]
    return None


def _config_options(command: str, current: str, dashes: str) -> list[tuple[str, str]]:
    """The sections, until one is typed; then its options with what they do."""
    from palingenesis._options import options

    known = options(command)
    if "." not in current:
        return [(f"{dashes}{name}.", "config section") for name in dict.fromkeys(o.section for o in known.values())]
    return [(dashes + name, f"{o.default}  {o.summary}") for name, o in known.items() if "<" not in name]


# ── The options of a command, from its parser ─────────────────────────────────


class _Parser(Exception):
    def __init__(self, parser: argparse.ArgumentParser):
        self.parser = parser


def command_options(command: str) -> dict:
    """{"options": [...], "commands": {name: the same}, "choices": [...]}, from the cache or from the command itself."""
    path = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "palingenesis" / "completion.json"
    stamp = max(file.stat().st_mtime_ns for file in PACKAGE.rglob("*.py"))  # another version, or an edited checkout
    cache = {}
    with contextlib.suppress(OSError, ValueError):
        cache = json.loads(path.read_text())
    if cache.get("stamp") != [str(PACKAGE), stamp]:
        cache = {"stamp": [str(PACKAGE), stamp], "commands": {}}
    if command not in cache["commands"]:
        cache["commands"][command] = _ask(command)
        with contextlib.suppress(OSError):  # a home that cannot be written: ask again next time
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(f".{os.getpid()}")
            part.write_text(json.dumps(cache))
            part.replace(path)
    return cache["commands"][command]


def _ask(command: str) -> dict:
    """Run the command up to the point where it parses its arguments, and take its parser."""
    from palingenesis import cli

    if command in cli.CONFIG_COMMANDS or command not in cli._names():
        return {}
    parse, argv = argparse.ArgumentParser.parse_known_args, sys.argv

    def stop(parser, *_, **__):
        raise _Parser(parser)

    argparse.ArgumentParser.parse_known_args = stop
    sys.argv = [f"pgs {command}"]
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cli._run(command)
    except _Parser as found:
        return _add_names(command, _describe(found.parser))
    except (Exception, SystemExit):  # a command whose extra is not installed: no options, but no error at a Tab
        return {}
    finally:
        argparse.ArgumentParser.parse_known_args, sys.argv = parse, argv
    return {}


def _add_names(command: str, known: dict) -> dict:
    """The values that a parser takes as free text and the library can list."""
    if command == "env":
        from palingenesis.rl.catalog import registry

        registry.load()
        for sub in ("info", "test", "rows", "run"):
            known["commands"][sub]["choices"] = list(registry.names())
    if command == "eval":
        from palingenesis.eval.config import builtin_suites, builtin_tasks

        values = {"--tasks": builtin_tasks(), "--suite": builtin_suites()}
        for option in known["options"]:
            option["choices"] = option["choices"] or list(values.get(option["names"][0], ()))
    known["reads_config"] = any("--config" in option["names"] for option in known["options"])
    return known


def _describe(parser: argparse.ArgumentParser) -> dict:
    found: dict = {"options": [], "choices": []}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            texts = {choice.dest: choice.help or "" for choice in action._choices_actions}
            found["commands"] = {n: {**_describe(p), "help": texts.get(n, "")} for n, p in action.choices.items()}
        elif action.help == argparse.SUPPRESS:
            continue
        elif action.option_strings:
            found["options"].append(
                {
                    "names": action.option_strings,
                    "help": _text(parser, action),
                    "value": action.nargs != 0,
                    "choices": [str(choice) for choice in action.choices or ()],
                    "many": isinstance(action, argparse._AppendAction),
                }
            )
        elif action.choices:
            found["choices"] += [str(choice) for choice in action.choices]
    return found


def _text(parser: argparse.ArgumentParser, action: argparse.Action) -> str:
    text = parser._get_formatter()._expand_help(action) if action.help else ""
    return " ".join(text.split())
