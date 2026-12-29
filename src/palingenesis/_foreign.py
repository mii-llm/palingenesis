"""What other libraries print while a `pgs` command makes its report, in the form of the report.

transformers, datasets and huggingface_hub write notices and progress bars to stderr, each in a format of its own, in the
middle of whatever is there. Nothing of it is dropped: a notice is an indented `note (transformers): ...`, and a progress
bar, which in a log is hundreds of redraws on one endless line, is a timed line now and then and one when it ends.

The trainers do not use this: their log has its own format (palingenesis.logging)."""

import atexit
import logging
import re
import sys
import time
import warnings
from pathlib import Path
from typing import IO

LIBRARIES = ("transformers", "datasets", "huggingface_hub")
EVERY_S = 30.0
_BAR = re.compile(r"(\d+%)\|[^|]*\|\s*")  # tqdm's drawing between the percentage and the counts
_MOVES = re.compile(r"\x1b\[\d*[A-K]")


class ReportHandler(logging.Handler):
    """Log records as lines of a report on stderr: `HH:MM:SS  message`, `WARNING: message`, `note (library): message`."""

    def emit(self, record: logging.LogRecord) -> None:
        from palingenesis import terminal

        try:
            console = terminal.make_console(sys.stderr)
            text = record.getMessage().strip()
            library = record.name.partition(".")[0]
            if library not in ("palingenesis", "__main__", "root") and record.levelno < logging.ERROR:
                terminal.note(console, " ".join(text.split()), library)
            elif record.levelno < logging.WARNING:
                terminal.timed(console, text)
            else:
                level = "WARNING" if record.levelno < logging.ERROR else "CRITICAL"
                terminal.issues(console, [f"{level}: {text}"])
            if record.exc_info:
                console.print(logging.Formatter().formatException(record.exc_info), soft_wrap=True)
        except Exception:  # noqa: BLE001 - what logging handlers do: never an error for the caller
            self.handleError(record)


class Redrawn:
    """A log's stderr on which redrawn lines become whole ones: text without a carriage return passes as it is."""

    def __init__(self, file: IO[str]):
        self._file = file
        self._line = ""  # as drawn so far
        self._shown = ""  # the last state that was drawn completely and not written yet
        self._last = 0.0  # when a state was written

    def write(self, text: str) -> int:
        if not text:  # what tqdm asks a stream with, to see whether it is open
            return 0
        if "\r" not in text:
            if self._line or self._shown:
                self._write_state()
                if text == "\n":  # the bar's own end
                    return 1
            return self._file.write(text)
        if not (self._line or self._shown):
            self._last = time.monotonic()  # a bar starts
        for part in re.split(r"([\r\n])", text):
            if part == "\n":
                self._write_state()
            elif part == "\r":
                self._keep()
                if self._shown and time.monotonic() - self._last >= EVERY_S:
                    self._write_state()
            else:
                self._line += part
        return len(text)

    def _keep(self) -> None:
        if line := _MOVES.sub("", self._line).strip():
            self._shown = line
        self._line = ""

    def _write_state(self) -> None:
        self._keep()
        state, self._shown, self._last = self._shown, "", time.monotonic()
        if state:
            self._file.write(f"  {time.strftime('%H:%M:%S')}  {_BAR.sub(lambda m: m[1] + ' ', state)}\n")
            self._file.flush()

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str):
        return getattr(self._file, name)


def adopt(level: int = logging.WARNING) -> None:
    """From now on log records, warnings and progress bars are lines of the report. To be called once, before the
    libraries are imported: each of them installs a handler of its own when it is."""
    from palingenesis import terminal

    handler = ReportHandler()
    logging.basicConfig(level=level, handlers=[handler], force=True)
    for name in LIBRARIES:
        logger = logging.getLogger(name)
        logger.handlers = [handler, *(h for h in logger.handlers if isinstance(h, logging.FileHandler))]
        logger.propagate = False
        add = logger.addHandler
        logger.addHandler = lambda h, add=add: None if type(h) is logging.StreamHandler else add(h)
    warnings.showwarning = _show_warning
    if not terminal.is_terminal(terminal.make_console(sys.stderr)) and not isinstance(sys.stderr, Redrawn):
        sys.stderr = Redrawn(sys.stderr)
        atexit.register(sys.stderr._write_state)


def show_info(level: int = logging.INFO) -> None:
    """For work that says what it does with `logger.info`: as lines of the report in a `pgs` command, as `LEVEL: message`
    where nothing handles log records. Handlers that somebody else installed stay as they are."""
    root = logging.getLogger()
    if any(isinstance(h, ReportHandler) for h in root.handlers):
        root.setLevel(level)
    elif not root.handlers:
        logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def _show_warning(message, category, filename, lineno, file=None, line=None) -> None:
    from palingenesis import terminal

    path = Path(filename)
    where = "/".join(path.parts[path.parts.index("site-packages") + 1 :]) if "site-packages" in path.parts else filename
    text = f"{category.__name__}: {' '.join(str(message).split())}"
    terminal.note(terminal.make_console(file or sys.stderr), text, f"{where}:{lineno}")
