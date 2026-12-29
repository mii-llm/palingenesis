"""How a `pgs` command ends when it cannot go on: a mistake in what the user typed is one line that says how to fix it,
Ctrl-C in a terminal is one line that says what it interrupted. Any other error keeps its traceback, and so does every
error with PGS_TRACEBACK=1. Whatever happened, the last line is `pgs <command>: error: <what>`."""

import difflib
import os
import select
import sys
import traceback
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
HUB = {"transformers", "datasets", "huggingface_hub"}  # what loads models and datasets by name
_original_excepthook = None


def no_such_file(path: str) -> str:
    """`no such file: sft.yml. Did you mean sft.yaml?`"""
    folder, name = Path(path).parent, Path(path).name
    if not folder.is_dir():
        return f"no such file: {path} (there is no folder {folder})"
    there = sorted(folder.iterdir())
    names, stems = {p.name: p for p in there}, {p.stem: p for p in there}
    # sfd.yaml for sft.yaml, or another ending; not dpo.yaml for nope.yaml
    near = [names[n] for n in difflib.get_close_matches(name, names, n=1, cutoff=0.86)]
    near += [stems[n] for n in difflib.get_close_matches(Path(path).stem, stems, n=1, cutoff=0.75)]
    return f"no such file: {path}" + (f". Did you mean {near[0]}?" if near else "")


def describe(error: Exception) -> str:
    """What to print of an error that a command reports itself: `no such file: a.jsonl`, not `[Errno 2] ...`."""
    if isinstance(error, OSError) and error.filename is not None:
        path = str(error.filename)
        return no_such_file(path) if isinstance(error, FileNotFoundError) else f"{error.strerror}: {path}"
    return str(error)


@contextmanager
def ending(command: str, argv: Sequence[str]) -> Iterator[None]:
    """command: `pgs train`; argv: what the user typed after `pgs`."""
    try:
        yield
        sys.stdout.flush()  # a reader that is gone shows here, not in the interpreter's shutdown
    except KeyboardInterrupt as error:
        if _wants_traceback() or not sys.stderr.isatty():
            raise
        print(f"\n{command}: interrupted{_where(error)}", file=sys.stderr)
        sys.exit(130)
    except BrokenPipeError:  # `pgs env list | head` (only when stdout itself is the closed pipe)
        if _wants_traceback() or not _stdout_is_broken():
            _name_after_the_traceback(command, sys.exc_info()[1])
            raise
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, sys.stdout.fileno())
        finally:
            os.close(devnull)
        sys.exit(141)
    except Exception as error:
        message, code = _mistake(error, argv)
        if not message or _wants_traceback():
            _name_after_the_traceback(command, error)
            raise
        if "\n" in message or not getattr(error, "in_log", False):  # the log has the first line
            print(f"{command}: error: {message}", file=sys.stderr)
        sys.exit(code)


def _stdout_is_broken() -> bool:
    """True only when stdout's own pipe reader is gone, not when a worker subprocess or socket broke."""
    try:
        fd = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError):
        return False
    if hasattr(select, "poll"):
        poller = select.poll()
        poller.register(fd, select.POLLOUT)
        return any(event & select.POLLERR for _, event in poller.poll(0))
    return True


def _name_after_the_traceback(command: str, target: BaseException | None) -> None:
    """The end of a log says what went wrong: `tail -1` and `grep error:` find it, not only who reads the frames."""
    global _original_excepthook
    if _original_excepthook is None:
        _original_excepthook = sys.excepthook
    base = _original_excepthook

    def hook(kind, error, trace) -> None:
        base(kind, error, trace)
        if error is target:
            said = " ".join(str(error).split())
            print(f"{command}: error: {kind.__name__}{': ' if said else ''}{said}", file=sys.stderr)

    sys.excepthook = hook


def _wants_traceback() -> bool:
    return os.environ.get("PGS_TRACEBACK", "") not in ("", "0")


def _mistake(error: Exception, argv: Sequence[str]) -> tuple[str, int]:
    """What to tell the user, and the exit code; an empty text when the error is not one of theirs."""
    # by name: importing the modules that define them costs more than most commands
    kinds = {kind.__name__ for kind in type(error).__mro__}
    if "ConfigError" in kinds:
        return str(error), 2
    if "YAMLError" in kinds and any(arg.endswith((".yaml", ".yml")) for arg in argv):
        return " ".join(str(error).split()), 2
    if "NoGPUError" in kinds:
        return str(error), 1
    if sys.stderr.isatty() and isinstance(error, OSError) and error.errno is None and _raised_by(error, HUB):
        # no such model or dataset, a gated one, no network
        return f"{str(error).strip()}\nPGS_TRACEBACK=1 shows the traceback.", 1
    typed = {value for arg in argv for value in (arg, arg.partition("=")[2])}
    if isinstance(error, OSError) and error.filename is not None and str(error.filename) in typed:
        return describe(error), 2
    return "", 1


def _raised_by(error: BaseException, packages: set[str]) -> bool:
    frames = traceback.extract_tb(error.__traceback__)
    return bool(frames) and not packages.isdisjoint(Path(frames[-1].filename).parts)


def _where(error: BaseException) -> str:
    """The place in palingenesis that was running."""
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        path = Path(frame.filename)
        if path.is_relative_to(PACKAGE) and path.name not in ("cli.py", "_entry.py"):
            return f" in {path.relative_to(PACKAGE.parent)}:{frame.lineno} ({frame.name})"
    return ""
