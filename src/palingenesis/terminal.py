"""What the `pgs` commands print, in one style, on a terminal and in a log file.

A report is the same lines in both: every line is printed once and flushed at once, so `tail -f` on a cluster job's
output follows it and a job that is killed keeps what it had printed. A terminal adds colour and one live line for
the work in progress (`activity`, `progress`). A log (a file, a pipe, Slurm, CI, a notebook's `!pgs ...`) gets no
escape codes, no redrawn lines and a fixed width, whatever the width of the terminal the job was submitted from.

Plain output (`pgs <command> --plain`, or PGS_PLAIN=1 for every command) is what a log gets, on a terminal too.

Colour is never the only carrier of a meaning: states are words. NO_COLOR and TERM=dumb are honoured (rich).
"""

import io
import math
import os
import re
import socket
import statistics
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import IO

from rich.cells import cell_len
from rich.console import Console
from rich.padding import Padding
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

LOG_WIDTH = 120  # columns of a report that does not go to a terminal
GOOD, WARN, BAD, QUIET, NAME = "green", "yellow", "bold red", "dim", "bold"
BARS = "▁▂▃▄▅▆▇█"
PLAIN = "PGS_PLAIN"  # the environment variable, so that the processes a command starts are plain too

# An issue of a diagnostic starts with its level ("OK: ..."); a report prints that same word, in this colour, so that a
# search for CRITICAL in a log finds what the tools return
LEVELS = {"OK": GOOD, "INFO": NAME, "WARNING": WARN, "BUG": BAD, "CRITICAL": BAD}


def plain() -> bool:
    """Whether plain output was asked for."""
    return os.environ.get(PLAIN, "").strip().lower() not in ("", "0", "false", "no", "off")


def take_plain_flag(argv: list[str]) -> list[str]:
    """The arguments without `--plain`, which every command takes: it sets PGS_PLAIN. Also tells the libraries a command
    uses (vLLM, datasets, transformers) where their output goes, through their own environment variables unless these
    are set already: no colour in plain output, and a progress bar refreshed every 30 seconds, not ten times a second,
    where each refresh is one more line. To be called before those libraries are imported."""
    end = argv.index("--") if "--" in argv else len(argv)
    if "--plain" in argv[:end]:
        os.environ[PLAIN] = "1"
    if plain():
        os.environ.setdefault("NO_COLOR", "1")
    if plain() or not sys.stderr.isatty():
        os.environ.setdefault("TQDM_MININTERVAL", "30")
    return [arg for arg in argv[:end] if arg != "--plain"] + argv[end:]


def make_console(file: IO[str] | None = None) -> Console:
    """The console of a report on `file` (default: stdout). Strings are printed as they are: a model name or an error
    message with [brackets] is text, not rich markup."""
    file = file or sys.stdout
    if plain():  # whatever FORCE_COLOR says
        return Console(
            file=file, width=LOG_WIDTH, color_system=None, force_interactive=False, highlight=False, markup=False,
            emoji=False,
        )  # fmt: skip
    width = None if file.isatty() else LOG_WIDTH
    return Console(file=file, width=width, highlight=False, markup=False, emoji=False)


def is_terminal(console: Console) -> bool:
    """Whether a person reads the lines as they come, in a window of some width; False: a log, or plain output."""
    return console.file.isatty() and not plain()


def is_live(console: Console) -> bool:
    """Whether lines can be redrawn. FORCE_COLOR and TTY_COMPATIBLE make rich treat a file as a terminal: they may
    colour a log, but a spinner in it would be thousands of escape codes."""
    return is_terminal(console) and console.is_interactive


def duration(seconds: float) -> str:
    """42s, 4m 12s, 1h 03m."""
    s = round(seconds)
    if s < 60:
        return f"{s}s"
    return f"{s // 60}m {s % 60:02d}s" if s < 3600 else f"{s // 3600}h {s % 3600 // 60:02d}m"


def histogram(shares: list[float], bins: int = 10) -> str:
    """The distribution of values in [0, 1], one block per bin; a bin with any value is higher than an empty one."""
    counts = [0] * bins
    for share in shares:
        counts[min(int(share * bins), bins - 1)] += 1
    top = max(max(counts), 1)
    return "".join(BARS[0] if not c else BARS[max(1, round(c / top * (len(BARS) - 1)))] for c in counts)


def sparkline(values: Sequence[float], width: int = 48, spikes: Collection[int] = ()) -> str:
    """The course of a series in at most `width` blocks, each the median of its part, from the lowest to the highest.
    A part with a NaN or an infinity is an `x`, one that holds a position listed in `spikes` a `!`."""
    n = min(width, len(values))
    parts = [range(i * len(values) // n, (i + 1) * len(values) // n) for i in range(n)]
    marked = set(spikes)
    blocks = [
        "x" if not all(math.isfinite(values[i]) for i in part)
        else "!" if marked.intersection(part)
        else statistics.median(values[i] for i in part)
        for part in parts
    ]  # fmt: skip
    levels = [b for b in blocks if not isinstance(b, str)]
    low = min(levels, default=0.0)
    span = max(levels, default=0.0) - low
    return "".join(
        b if isinstance(b, str) else BARS[round((b - low) / span * (len(BARS) - 1)) if span else 0] for b in blocks
    )


def visible(text: str) -> str:
    """Text of a model or a dataset on one line: line breaks and control characters (which could move the cursor or
    recolour the terminal) are shown as escapes."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)


def shorten(text: str, limit: int) -> str:
    """The start and the end of a text longer than `limit` characters."""
    if len(text) <= limit:
        return text
    half = (limit - 5) // 2
    return f"{text[:half]} ... {text[-half:]}"


# ── Printing ──────────────────────────────────────────────────────────────────


def title(console: Console, command: str, subject: str = "") -> None:
    """The first line of a report: the command and what it looks at."""
    console.print(Text.assemble((command, NAME), "  " if subject else "", subject), soft_wrap=not is_live(console))


def facts(console: Console, rows: list[tuple[str, str | Text]]) -> None:
    """Aligned `label  value` lines."""
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        _grid_line(console, [Text(label, QUIET), value], [width, None], ["left", "left"])


def heading(console: Console, text: str) -> None:
    """The first line of a section, after an empty line."""
    console.print()
    paragraph(console, text, style=NAME)


def issues(console: Console, found: Sequence[str]) -> None:
    """The verdict of a diagnostic: its issues, "LEVEL: message" each (see LEVELS)."""
    for issue in found:
        level, colon, message = issue.partition(": ")
        if not colon or level not in LEVELS:
            level, message = "INFO", issue
        paragraph(console, Text.assemble((level, LEVELS[level]), ": ", message))


def job_fact() -> tuple[str, str]:
    """When and where a report was made, for a log read later: start time, host and Slurm job."""
    where = f"{datetime.now():%Y-%m-%d %H:%M:%S} on {socket.gethostname()}"
    job = os.environ.get("SLURM_JOB_ID")
    return "Started", f"{where}, Slurm job {job}" if job else where


def log_facts(console: Console) -> list[tuple[str, str]]:
    """The facts only a log needs, to put before the others."""
    return [] if is_live(console) else [job_fact()]


def paragraph(console: Console, text: str | Text, indent: int = 2, style: str = "") -> None:
    """Indented prose: wrapped on a terminal, one line in a log (so that grep finds the whole message)."""
    if not text:
        console.print()
    elif is_terminal(console):
        console.print(Padding(Text(text, style) if isinstance(text, str) else text, (0, 0, 0, indent), expand=False))
    else:
        console.print(Text.assemble(" " * indent, (text, style) if isinstance(text, str) else text), soft_wrap=True)


def echo(console: Console, text: str) -> None:
    """Lines that are already laid out, as they are; a WARN / FAIL / ERROR at the start of one is coloured."""
    for line in text.split("\n"):
        shown = Text(line)
        if match := re.match(r"\s*(WARN|FAIL|FAILED|ERROR)\b", line):
            shown.stylize(WARN if match[1] == "WARN" else BAD, match.start(1), match.end(1))
        console.print(shown, soft_wrap=True)


def rendered(show: Callable[[Console], None]) -> str:
    """What `show` prints, as the text a log gets."""
    out = io.StringIO()
    show(Console(file=out, width=LOG_WIDTH, color_system=None, highlight=False, markup=False, emoji=False))
    return out.getvalue().rstrip("\n")


def command_line(console: Console, command: str, indent: int = 4) -> None:
    """A command to copy: never broken by a line break of ours, whatever the width."""
    console.print(Text(" " * indent + command, "cyan"), soft_wrap=True)


class Rows:
    """A table printed row by row while its rows are being computed: the column widths are fixed up front."""

    def __init__(self, console: Console, columns: list[tuple[str, int | None, str]]):
        """columns: (heading, width or None for the rest of the line, "left" or "right")."""
        self.console = console
        self.headings, self.widths, self.sides = (list(x) for x in zip(*columns))

    def header(self) -> None:
        self.row(*(Text(h, QUIET) for h in self.headings))

    def row(self, *cells: str | Text) -> None:
        _grid_line(self.console, list(cells), self.widths, self.sides)


def table(console: Console, columns: list[tuple[str, str]], rows: Sequence[Sequence[str | Text]]) -> None:
    """A table whose rows are all known: columns are (heading, "left" or "right"), as wide as what they hold."""
    cells = [[cell if isinstance(cell, Text) else Text(cell) for cell in row] for row in rows]
    widths = [max([cell_len(name), *(row[i].cell_len for row in cells)]) for i, (name, _) in enumerate(columns)]
    last = None if columns[-1][1] == "left" else widths[-1]  # text at the end of the row takes the rest of the line
    out = Rows(console, [(name, w, side) for (name, side), w in zip(columns, [*widths[:-1], last])])
    if any(name for name, _ in columns):
        out.header()
    for row in cells:
        out.row(*row)


def _grid_line(console: Console, cells: list, widths: list, sides: list) -> None:
    """One row. A cell longer than its column is folded on a terminal; in a log, and in a window too narrow for the
    columns, the row stays one line."""
    fixed = sum(w + 2 for w in widths if w is not None) + 2
    room = 0 if None not in widths else 16
    if not is_terminal(console) or fixed + room > console.width:
        line = Text("  ")
        for i, (cell, width, side) in enumerate(zip(cells, widths, sides)):
            cell = cell if isinstance(cell, Text) else Text(cell)
            space = " " * max((width or 0) - cell.cell_len, 0)
            line.append_text(Text.assemble("  " if i else "", *((space, cell) if side == "right" else (cell, space))))
        line.rstrip()
        console.print(line, soft_wrap=True)
        return
    grid = Table.grid(padding=(0, 2, 0, 0))
    for width, side in zip(widths, sides):
        grid.add_column(width=width, justify=side, overflow="fold")
    grid.add_row(*cells)
    console.print(Padding(grid, (0, 0, 0, 2), expand=False))


# ── Work in progress: one live line on a terminal, timed lines in a log ───────


def timed(console: Console, *parts: str) -> None:
    """A line of a log that says when it was written: `  12:04:31  2/6  running: ...`."""
    paragraph(console, "  ".join(p for p in (f"{datetime.now():%H:%M:%S}", *parts) if p), style=QUIET)


@contextmanager
def activity(console: Console, position: str, what: str, note: str = "") -> Iterator[None]:
    """A spinner with the time spent on `what`, removed at the end. In a log: a line with the time when it starts, so
    that the log of a job that hangs or is killed says what it was doing."""
    if not is_live(console):
        timed(console, position, f"running: {what}", note)
        yield
        return
    columns = (
        TextColumn(" "),
        _spinner(console),
        TextColumn("{task.fields[position]}", style=QUIET),
        TextColumn("{task.description}"),
        TimeElapsedColumn(),
        TextColumn("{task.fields[note]}", style=QUIET),
    )
    with Progress(*columns, console=console, transient=True) as live:
        live.add_task(what, total=None, position=position, note=note)
        yield


@contextmanager
def progress(
    console: Console, what: str, total: int, unit: str = "", every: float = 30.0
) -> Iterator[Callable[[int], None]]:
    """The progress of work whose size is known; yields the function that takes the number done, which threads may call.
    On a terminal a bar with the time spent and the time left, removed at the end; it appears with the first count
    (0 counts): until then other libraries (dataset downloads) may be drawing bars of their own. In a log: a line when
    the work starts, then at most one every `every` seconds."""
    if not is_live(console):
        timed(console, f"running: {what}", f"{total:,} {unit}".strip())
        start = last = time.monotonic()
        lock = threading.Lock()

        def log(done: int) -> None:
            nonlocal last
            with lock:
                now = time.monotonic()
                if now - last < every or not 0 < done < total:
                    return
                last = now
                spent = now - start
                left = f"about {duration(spent / done * (total - done))} left"
                count = f"{done:,}/{total:,} {unit}".strip()
                timed(console, what, f"{count} ({done / total:.0%})", f"{duration(spent)} elapsed", left)

        yield log
        return
    columns = (
        TextColumn(" "),
        _spinner(console),
        TextColumn("{task.description}"),
        BarColumn(24),
        MofNCompleteColumn(),
        TextColumn(unit, style=QUIET),
        TimeElapsedColumn(),
        TextColumn("left", style=QUIET),
        TimeRemainingColumn(compact=True),
    )
    live = Progress(*columns, console=console, transient=True)
    task = live.add_task(what, total=total)

    def update(done: int) -> None:
        live.start()
        live.update(task, completed=done)

    try:
        yield update
    finally:
        live.stop()


def _spinner(console: Console) -> SpinnerColumn:
    return SpinnerColumn("line" if console.options.ascii_only else "dots", style="cyan")
