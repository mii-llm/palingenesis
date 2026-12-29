"""What the `pgs` commands print, in one style, on a terminal and in a log file.

A report is the same lines in both: every line is printed once and flushed at once, so `tail -f` on a cluster job's
output follows it and a job that is killed keeps what it had printed. A terminal adds colour and one live line for
the work in progress (`activity`, `progress`). A log (a file, a pipe, Slurm, CI, a notebook's `!pgs ...`) gets no
escape codes, no redrawn lines and a fixed width, whatever the width of the terminal the job was submitted from.

Colour is never the only carrier of a meaning: states are words. NO_COLOR and TERM=dumb are honoured (rich).
"""

import os
import socket
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import IO

from rich.console import Console
from rich.padding import Padding
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

LOG_WIDTH = 120  # columns of a report that does not go to a terminal
GOOD, WARN, BAD, QUIET, NAME = "green", "yellow", "bold red", "dim", "bold"
BARS = "▁▂▃▄▅▆▇█"


def make_console(file: IO[str] | None = None) -> Console:
    """The console of a report on `file` (default: stdout). Strings are printed as they are: a model name or an error
    message with [brackets] is text, not rich markup."""
    file = file or sys.stdout
    width = None if file.isatty() else LOG_WIDTH
    return Console(file=file, width=width, highlight=False, markup=False, emoji=False)


def is_live(console: Console) -> bool:
    """Whether lines can be redrawn. FORCE_COLOR and TTY_COMPATIBLE make rich treat a file as a terminal: they may
    colour a log, but a spinner in it would be thousands of escape codes."""
    return console.file.isatty() and console.is_interactive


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


# ── Printing ──────────────────────────────────────────────────────────────────


def title(console: Console, command: str, subject: str = "") -> None:
    """The first line of a report: the command and what it looks at."""
    console.print(Text.assemble((command, NAME), "  " if subject else "", subject), soft_wrap=not is_live(console))


def facts(console: Console, rows: list[tuple[str, str | Text]]) -> None:
    """Aligned `label  value` lines."""
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        _grid_line(console, [Text(label, QUIET), value], [width, None], ["left", "left"])


def job_fact() -> tuple[str, str]:
    """When and where a report was made, for a log read later: start time, host and Slurm job."""
    where = f"{datetime.now():%Y-%m-%d %H:%M:%S} on {socket.gethostname()}"
    job = os.environ.get("SLURM_JOB_ID")
    return "Started", f"{where}, Slurm job {job}" if job else where


def paragraph(console: Console, text: str | Text, indent: int = 2, style: str = "") -> None:
    """Indented prose: wrapped on a terminal, one line in a log (so that grep finds the whole message)."""
    if console.file.isatty():
        console.print(Padding(Text(text, style) if isinstance(text, str) else text, (0, 0, 0, indent)))
    else:
        console.print(Text.assemble(" " * indent, (text, style) if isinstance(text, str) else text), soft_wrap=True)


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


def _grid_line(console: Console, cells: list, widths: list, sides: list) -> None:
    grid = Table.grid(padding=(0, 2, 0, 0))
    for width, side in zip(widths, sides):
        grid.add_column(width=width, justify=side, overflow="fold")
    grid.add_row(*cells)
    console.print(Padding(grid, (0, 0, 0, 2), expand=False))


# ── Work in progress: one live line on a terminal, nothing in a log ───────────


@contextmanager
def activity(console: Console, position: str, what: str, note: str = "") -> Iterator[None]:
    """A spinner with the time spent on `what`, removed at the end."""
    if not is_live(console):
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
def progress(console: Console, what: str, total: int) -> Iterator[Callable[[int], None]]:
    """A progress bar, removed at the end; yields the function that takes the number done. It appears with the first
    count: until then other libraries (dataset downloads) may be drawing bars of their own."""
    if not is_live(console):
        yield lambda done: None
        return
    columns = (
        TextColumn(" "),
        _spinner(console),
        TextColumn("{task.description}"),
        BarColumn(30),
        MofNCompleteColumn(),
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


def quiet_progress_bars() -> None:
    """In a log, turn off the bars datasets and huggingface_hub draw: each refresh would be another line.
    Their own environment variables still decide when they are set."""
    if sys.stderr.isatty():
        return
    if "HF_DATASETS_DISABLE_PROGRESS_BARS" not in os.environ:
        import datasets

        datasets.disable_progress_bars()
    if "HF_HUB_DISABLE_PROGRESS_BARS" not in os.environ:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
