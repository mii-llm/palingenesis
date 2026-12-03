"""Registries of the audit's parts: signals, selectors, hypothesis rules and sources.

Built-in parts register themselves when their module is imported. Your own parts register the same way, from a
module the audit imports for you:

    pgs audit --dir outputs/rl --plugin my_checks            # a module on the path, or path/to/my_checks.py

or from an installed package, through the entry point group `palingenesis.audit` (each entry point names a module to
import). A part registered under a name that exists replaces it, so a plugin can also refine a built-in check.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "palingenesis.audit"

SIGNALS: dict[str, Any] = {}
SELECTORS: dict[str, Any] = {}
HYPOTHESES: dict[str, Callable] = {}
SOURCES: dict[str, Any] = {}


def _register(table: dict, kind: str, name: str, part: Any) -> Any:
    if name in table:
        logger.info("audit: %s %r replaced by %s", kind, name, getattr(part, "__module__", part))
    table[name] = part
    return part


def register_signal(signal: Any) -> Any:
    """A Signal instance (palingenesis.audit.signals.Signal): registered under its `name`."""
    return _register(SIGNALS, "signal", signal.name, signal)


def register_selector(selector: Any) -> Any:
    """A Selector instance (palingenesis.audit.selectors.Selector): registered under its `kind`."""
    return _register(SELECTORS, "selector", selector.kind, selector)


def hypothesis(name: str) -> Callable[[Callable], Callable]:
    """Decorator: a hypothesis rule `rule(result) -> list[Hypothesis]` (palingenesis.audit.hypotheses)."""

    def decorate(rule: Callable) -> Callable:
        return _register(HYPOTHESES, "hypothesis rule", name, rule)

    return decorate


def register_source(name: str, factory: Any) -> Any:
    """A source factory `factory(path) -> list[Source] | None` (palingenesis.audit.sources): the audit asks every
    registered factory whether it recognises a path."""
    return _register(SOURCES, "source", name, factory)


def set_setting(part: Any, key: str, value: str) -> None:
    """Set a signal's or selector's setting from its text: only its dataclass fields (not its class constants),
    converted to the field's type ("true" / "1" / "yes" for booleans). Raises ValueError with what is wrong."""
    import dataclasses

    fields = {f.name: f for f in dataclasses.fields(part)} if dataclasses.is_dataclass(part) else {}
    if key not in fields:
        raise ValueError(f"{getattr(part, 'name', None) or getattr(part, 'kind', part)!s} has no setting {key!r} "
                         f"(it has {', '.join(fields) or 'none'})")  # fmt: skip
    current = getattr(part, key)
    if isinstance(current, bool):
        lowered = value.strip().lower()
        if lowered not in ("1", "true", "yes", "0", "false", "no"):
            raise ValueError(f"{key} takes true or false, got {value!r}")
        setattr(part, key, lowered in ("1", "true", "yes"))
        return
    try:
        setattr(part, key, type(current)(value) if current is not None else value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{key} takes a {type(current).__name__}, got {value!r}") from e


def load_builtins() -> None:
    from palingenesis.audit import hypotheses, selectors, signals, sources  # noqa: F401  (they register themselves)


def load_plugin(spec: str) -> None:
    """Import a plugin: a module name, or a path to a .py file."""
    path = Path(spec)
    if spec.endswith(".py") or path.is_file():
        if not path.is_file():
            raise ImportError(f"audit plugin {spec}: no such file")
        folder = str(path.resolve().parent)
        if folder not in sys.path:  # its sibling modules import (last on the path: it shadows nothing)
            sys.path.append(folder)
        name = f"_pgs_audit_plugin_{path.stem}"
        module_spec = importlib.util.spec_from_file_location(name, path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"audit plugin {spec}: not a Python file")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        module_spec.loader.exec_module(module)
    else:
        importlib.import_module(spec)


def load_entry_points() -> None:
    from importlib.metadata import entry_points

    for entry in entry_points(group=ENTRY_POINT_GROUP):
        try:
            importlib.import_module(entry.value.split(":")[0])
        except Exception as e:  # noqa: BLE001 — a broken third-party plugin must not stop the audit
            logger.warning("audit: plugin %s (%s) failed to load: %s", entry.name, entry.value, e)
