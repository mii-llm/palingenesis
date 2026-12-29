"""What the `pgs` commands print, in one style, on a terminal and in a log file.

A report is the same lines in both: every line is printed once and flushed at once, so `tail -f` on a cluster job's
output follows it and a job that is killed keeps what it had printed. A terminal adds colour and one live line for
the work in progress (`activity`, `progress`, `status`). A log (a file, a pipe, Slurm, CI, a notebook's `!pgs ...`) gets no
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
from contextlib import ExitStack, contextmanager
from datetime import datetime
from typing import IO

from rich.cells import cell_len
from rich.console import Console
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from palingenesis import _live

LOG_WIDTH = 120  # columns of a report that does not go to a terminal
GOOD, WARN, BAD, QUIET, NAME = "green", "yellow", "bold red", "dim", "bold"
BARS = "▁▂▃▄▅▆▇█"
PLAIN = "PGS_PLAIN"  # the environment variable, so that the processes a command starts are plain too

# What an ASCII-only stream (LC_ALL=C on some clusters) gets for the characters a report draws with
ASCII = str.maketrans({
    **dict(zip(BARS, "_.:-=+*#")), "▏": " ", "▎": " ", "▍": " ", "▌": "#", "▋": "#", "▊": "#", "▉": "#",
    "━": "#", "╸": "#", "─": "-", "–": "-", "—": "-", "−": "-", "→": "->", "←": "<-", "×": "x", "·": ".", "…": "...",
    "±": "+/-", "≥": ">=", "≤": "<=", "≈": "~", "“": '"', "”": '"', "‘": "'", "’": "'", "✗": "x", "✓": "ok",
})  # fmt: skip

# An issue of a diagnostic starts with its level ("OK: ..."); a report prints that same word, in this colour, so that a
# search for CRITICAL in a log finds what the tools return
LEVELS = {"OK": GOOD, "INFO": NAME, "WARNING": WARN, "BUG": BAD, "CRITICAL": BAD}
# The same words where they are the answer of a report, on a terminal with colours: from the least to the most serious
BADGES = {
    "OK": "bold black on green", "INFO": "bold reverse", "WARNING": "bold black on yellow",
    "BUG": "bold white on red", "CRITICAL": "bold white on red",
}  # fmt: skip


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
    file = _live.stream(file or sys.stdout)
    if not (getattr(file, "encoding", None) or "utf-8").lower().startswith("utf") and not isinstance(file, _Encoded):
        file = _Encoded(file)
    if plain():  # whatever FORCE_COLOR says
        return Console(
            file=file, width=LOG_WIDTH, color_system=None, force_interactive=False, highlight=False, markup=False,
            emoji=False,
        )  # fmt: skip
    width = None if file.isatty() else LOG_WIDTH
    return Console(file=file, width=width, highlight=False, markup=False, emoji=False)


class _Encoded:
    """A stream that cannot hold every character: it gets the nearest ones, and an escape (\\u4e2d) for the others,
    never a UnicodeEncodeError in the middle of a report."""

    def __init__(self, file: IO[str]):
        self._file = file

    def write(self, text: str) -> int:
        return self._file.write(self.encodable(text))

    def encodable(self, text: str) -> str:
        encoding = self._file.encoding
        try:
            text.encode(encoding)
        except UnicodeEncodeError:
            text = text.translate(ASCII).encode(encoding, "backslashreplace").decode(encoding)
        return text

    def __getattr__(self, name: str):
        return getattr(self._file, name)


def is_terminal(console: Console) -> bool:
    """Whether a person reads the lines as they come, in a window of some width; False: a log, or plain output."""
    return console.file.isatty() and not plain()


def is_coloured(console: Console) -> bool:
    """For text that carries its own escape codes: a terminal with colours, and no NO_COLOR."""
    return is_terminal(console) and bool(console.color_system) and not console.no_color


def is_live(console: Console) -> bool:
    """Whether lines can be redrawn. FORCE_COLOR and TTY_COMPATIBLE make rich treat a file as a terminal: they may
    colour a log, but a spinner in it would be thousands of escape codes."""
    first = os.environ.get("RANK", "0") == "0"  # the processes of torchrun share one terminal
    return first and is_terminal(console) and console.is_interactive


def duration(seconds: float) -> str:
    """42s, 4m 12s, 1h 03m."""
    s = round(seconds)
    if s < 60:
        return f"{s}s"
    return f"{s // 60}m {s % 60:02d}s" if s < 3600 else f"{s // 3600}h {s % 3600 // 60:02d}m"


def took(seconds: float) -> str:
    """The time of something measured: 0.4s, 3.6s, then as `duration`."""
    return f"{seconds:.1f}s" if seconds < 9.95 else duration(seconds)


def count(n: int, noun: str, plural: str = "") -> str:
    """1 task, 2 tasks, 1,200 tasks."""
    return f"{n:,} {noun if n == 1 else plural or noun + 's'}"


def share(part: float, whole: float) -> str:
    """12.5%; a part that rounds to nothing but is there is <0.1%, and one that rounds to all of it is >99.9%."""
    of = part / whole if whole else 0.0
    if 0 < of < 0.0005:
        return "<0.1%"
    return ">99.9%" if 0.9995 <= of < 1 else f"{of:.1%}"


def rate(value: float) -> str:
    """A number per second: 51,230, 151, 27.3, 0.45."""
    return f"{value:,.0f}" if abs(value) >= 99.95 else f"{value:.1f}" if abs(value) >= 9.95 else f"{value:.2f}"


def pvalue(p: float, floor: float = 0.0001) -> str:
    """0.0390, 0.0002, <0.0001; floor: the smallest value the method can give."""
    if not math.isfinite(p):
        return "-"
    return f"<{floor:.4f}" if p < 0.00005 else f"{p:.4f}"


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


def result(console: Console, found: Sequence[str]) -> str:
    """The answer of a report, its last block but `next_steps`: "LEVEL: sentence" each, the most serious first, set off
    from the rest on a terminal. Returns the level of the first."""
    order = list(BADGES)
    levels = [(issue if issue.partition(": ")[0] in order else f"INFO: {issue}").split(": ", 1) for issue in found]
    levels.sort(key=lambda issue: -order.index(issue[0]))
    console.print()
    for i, (level, message) in enumerate(levels):
        if is_terminal(console) and console.color_system:
            text = Text.assemble((f" {level} ", BADGES[level]), "  ", (message, "" if i else NAME))
            grid = Table.grid(padding=0)
            grid.add_row(Text.assemble((f" {level} ", BADGES[level]), "  "), Text(message, "" if i else NAME))
            console.print(Padding(grid if text.cell_len + 2 > console.width else text, (0, 0, 0, 2), expand=False))
        else:
            issues(console, [f"{level}: {message}"])
    return levels[0][0] if levels else "OK"


def next_steps(console: Console, steps: Sequence[tuple[str, str | Sequence[str]]]) -> None:
    """The last block of a report: what to run now, (why, command or lines to copy) each."""
    if not steps:
        return
    heading(console, "Next")
    for why, commands in steps:
        paragraph(console, why, indent=4, style=QUIET)
        for command in [commands] if isinstance(commands, str) else commands:
            command_line(console, command, indent=6)


def note(console: Console, text: str, source: str = "") -> None:
    """What helps to read the lines above it, such as the legend of a table; source: the library whose words these are."""
    paragraph(console, f"note ({source}): {text}" if source else text, style=QUIET)


def accounting(
    console: Console, noun: str, read: int, dropped: Sequence[tuple[str, int]], kept: int, kept_as: str = "written"
) -> None:
    """Where the rows of a file went: how many were read, how many each step took away, how many are left."""

    def row(what: str, n: int) -> list[str]:
        return [what, f"{n:,}", share(n, read) if read else "-"]

    rows = [["read", f"{read:,}", ""], *(row(why, n) for why, n in dropped if n), row(kept_as, kept)]
    table(console, [("", "left"), (noun, "right"), ("share", "right")], rows)
    if zero := [why for why, n in dropped if not n]:
        note(console, f"0 {', 0 '.join(zero)}")
    if (rest := read - kept - sum(n for _, n in dropped)) and dropped:
        note(console, f"{abs(rest):,} {noun} {'not accounted for' if rest > 0 else 'more than were read'}")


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


def markdown(console: Console, source: str) -> None:
    """A Markdown document. In a log and in plain output its source, line by line; on a terminal headings in bold, the
    text wrapped, tables aligned, and the lines of a fenced block as they are, set apart by a dim bar."""
    lines = [visible(line.expandtabs(4)) for line in source.split("\n")]
    if not is_terminal(console):
        for line in lines:
            console.print(Text(line), soft_wrap=True)
        return
    fence, cells = "", []
    for line in [*lines, ""]:
        if not fence and line.startswith("|"):
            cells.append([cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))])
            continue
        if cells:
            _markdown_table(console, cells)
            cells = []
        if match := re.match(r"(`{3,}|~{3,})", line):
            if not fence:
                fence = match[1]
                continue
            if line.strip() == fence:
                fence = ""
                continue
        if fence:
            console.print(Padding(Text.assemble(("│ ", QUIET), line), (0, 0, 0, 2)), soft_wrap=True)
        elif match := re.match(r"#+ +(.*)", line):
            console.print(Text(match[1], NAME))
        else:
            paragraph(console, _spans(line))


def _spans(line: str) -> Text:
    """A line with its **bold** and `code` as styles."""
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", line)
    return Text.assemble(*((p[2:-2], NAME) if p[:2] == "**" and len(p) > 4 else (p[1:-1], "cyan")
                           if p[:1] == "`" and len(p) > 2 else p for p in parts))  # fmt: skip


def _markdown_table(console: Console, cells: list[list[str]]) -> None:
    rows = [row for row in cells if not all(re.fullmatch(r":?-+:?", cell) for cell in row)]
    head, *body = [[cell.replace("\\|", "|") for cell in row] for row in rows]
    if not any(head) and len(head) == 2:
        facts(console, [(row[0], _spans(row[1])) for row in body])
    else:
        table(console, [(name, "left") for name in head], [[_spans(cell) for cell in row] for row in body])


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

    @property
    def stacked(self) -> bool:
        """Whether the window is too narrow for the columns: each row is a small block then, no number is cut in two."""
        return is_terminal(self.console) and not _fits(self.console, self.widths)

    def header(self) -> None:
        if not self.stacked:
            self.row(*(Text(h, QUIET) for h in self.headings))

    def row(self, *cells: str | Text) -> None:
        if self.stacked:
            _stack(self.console, self.headings, list(cells))
        else:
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


def _fits(console: Console, widths: list) -> bool:
    return sum(13 if w is None else w + 2 for w in widths) + (2 if None in widths else 0) <= console.width


def _stack(console: Console, headings: list[str], cells: list) -> None:
    """A row as a block: its first cell, then `heading value` pairs, as many on a line as there is room for."""
    cells = [cell if isinstance(cell, Text) else Text(cell) for cell in cells]
    first, *rest = [(name, cell) for name, cell in zip(headings, cells) if cell.plain.strip()]
    name, cell = first
    if name and not re.search(r"[^\W\d]", cell.plain):  # `layer 3`: a number alone names nothing
        cell = Text.assemble((f"{name} {cell.plain}", cell.style or NAME))
    console.print(Text.assemble("  ", (cell.plain, cell.style or NAME)), soft_wrap=True)  # a name to copy
    line = Text()
    for name, cell in rest:
        pair = Text.assemble((f"{name} " if name else "", QUIET), cell)
        if line and 4 + line.cell_len + 3 + pair.cell_len > console.width:
            console.print(Padding(line, (0, 0, 0, 4), expand=False))
            line = Text()
        line = Text.assemble(line, "   " if line else "", pair)
    if line:
        console.print(Padding(line, (0, 0, 0, 4), expand=False))


def _grid_line(console: Console, cells: list, widths: list, sides: list) -> None:
    """One row. A cell longer than its column is folded on a terminal; in a log, and in a window too narrow for the
    columns, the row stays one line."""
    if not is_terminal(console) or not _fits(console, widths):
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
    start = time.monotonic()

    def parts() -> list[Part]:
        spent = duration(time.monotonic() - start)
        return [(position, QUIET, 1), (what, "", 0), (spent, "cyan", 2), (note, QUIET, 3)]

    with _bottom_line(console, parts):
        yield


@contextmanager
def stages(console: Console, position: str = "") -> Iterator[Callable[[str], None]]:
    """Yields `stage(what)`, for work that says from the inside what it does next: each call is an `activity` that ends
    the one before. `stage("")` only ends it."""
    with ExitStack() as running:

        def stage(what: str) -> None:
            running.close()
            if what:
                running.enter_context(activity(console, position, what))

        yield stage


@contextmanager
def progress(
    console: Console, what: str, total: int, unit: str = "", every: float = 30.0, logged: bool = False,
    position: str = "",
) -> Iterator[Callable[[int], None]]:
    """The progress of work whose size is known; yields the function that takes the number done, which threads may call.
    On a terminal a bar with the time spent and the time left, removed at the end. In a log: a line when the work starts,
    then at most one every `every` seconds. logged: the caller logs its progress itself, so nothing in a log."""
    if not is_live(console):
        if logged:
            yield lambda done: None
            return
        timed(console, position, f"running: {what}", f"{total:,} {unit}".strip())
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
                timed(console, position, what, f"{count} ({done / total:.0%})", f"{duration(spent)} elapsed", left)

        yield log
        return
    start, done = time.monotonic(), 0

    def parts() -> list[Part]:
        spent = time.monotonic() - start
        left = f"{duration(spent / done * (total - done))} left" if 0 < done < total else ""
        count = f"{done:,}/{total:,} {unit}".strip()
        return [(position, QUIET, 5), (what, "", 0), (bar(done / max(total, 1), console), "", 3), (count, "", 1), (duration(spent), "cyan", 4),
                (left, "cyan", 2)]  # fmt: skip

    def update(count: int) -> None:
        nonlocal done
        done = count

    with _bottom_line(console, parts):
        yield update


# A piece of the bottom line: text, style, and its rank (the highest ones go first where the window is narrow)
Part = tuple[str | Text, str, int]


@contextmanager
def status(console: Console, parts: Callable[[], list[Part]]) -> Iterator[None]:
    """The bottom line of a long run, under its log: `parts` is asked ten times a second, from another thread, what to
    show, so it only reads what the run has computed. Nothing in a log."""
    if not is_live(console):
        yield
        return
    with _bottom_line(console, parts):
        yield


def meter(share: float, width: int = 20) -> Text:
    """A bar for a cell of a table, on a terminal and in a log: a magnitude to compare with the rows around it."""
    eighths = round(min(max(share, 0.0), 1.0) * width * 8)
    if share > 0:
        eighths = max(eighths, 1)
    return Text("█" * (eighths // 8) + " ▏▎▍▌▋▊▉"[eighths % 8].strip(), "cyan")


def bar(share: float, console: Console, width: int = 20) -> Text:
    full, half, rest = ("#", "", "-") if console.options.ascii_only else ("━", "╸", "─" if console.no_color else "━")
    halves = round(min(max(share, 0.0), 1.0) * width * (2 if half else 1))
    filled = full * (halves // 2) + half * (halves % 2) if half else full * halves
    return Text.assemble((filled, "cyan"), (rest * (width - len(filled)), "bright_black"))


def _bottom_line(console: Console, parts: Callable[[], list[Part]]):
    frames = "|/-\\" if console.options.ascii_only else "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def render() -> str:
        spinner = Text(frames[int(time.monotonic() / _live.INTERVAL_S) % len(frames)], "cyan")
        shown = [
            (text if isinstance(text, Text) else Text(visible(text), style), rank) for text, style, rank in parts()
        ]
        shown = [(text, rank) for text, rank in shown if text.plain]
        room = console.width - 1  # a full last column would wrap
        while len(shown) > 1 and 4 + sum(text.cell_len + 2 for text, _ in shown) - 2 > room:
            shown.remove(max(shown, key=lambda part: part[1]))
        line = Text("  ").join([Text.assemble("  ", spinner), *(text for text, _ in shown)])
        line.truncate(room, overflow="ellipsis")
        with console.capture() as captured:
            console.print(line, end="", soft_wrap=True)
        return encodable(captured.get())

    file = console.file
    encodable = file.encodable if isinstance(file, _Encoded) else str
    return _live.line(render, file._file if isinstance(file, _Encoded) else file)


def strict_json_value(value):
    """Replace non-finite floats (NaN, +/-Inf) with None recursively so JSON output is RFC 8259 compliant."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: strict_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [strict_json_value(v) for v in value]
    if isinstance(value, tuple):
        return [strict_json_value(v) for v in value]
    return value


def strict_json_dumps(value, **kwargs) -> str:
    """Serialize `value` to strict RFC 8259 JSON (no bare NaN/Infinity literals)."""
    import json

    kwargs.setdefault("allow_nan", False)
    return json.dumps(strict_json_value(value), **kwargs)
