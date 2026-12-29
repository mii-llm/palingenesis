"""Shared base exception hierarchy for palingenesis.

Every domain exception (`ConfigError`, `RLConfigError`, `OPDConfigError`, `EvalConfigError`, `PluginError`)
inherits from `PalingenesisError` while keeping its existing base class (e.g. `ValueError`), so all existing
`except` clauses continue to work while SDK callers can catch `PalingenesisError` and inspect `.message`,
`.hint`, and `.option`.
"""

from __future__ import annotations


class PalingenesisError(Exception):
    """Base error with structured `message`, optional `hint`, and optional `option` name."""

    def __init__(self, message: str, *, hint: str = "", option: str = ""):
        self.message = str(message)
        self.hint = hint
        self.option = option
        super().__init__(self._format())

    def _format(self) -> str:
        text = self.message
        if self.hint:
            text = f"{text}\nHint: {self.hint}"
        return text
