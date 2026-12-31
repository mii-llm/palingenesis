"""Unified object loader for `module:attr`, `path/to/file.py:attr`, and entry points.

File-loaded modules are keyed by resolved path and content digest so:
  - loading the same file through different subsystems returns the exact same module and class;
  - identically named files in different directories never collide in `sys.modules`;
  - editing a `.py` file (e.g. from a notebook) reloads the new version instead of serving a stale cache.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
import threading
from pathlib import Path
from typing import Any

_FILE_MODULE_PREFIX = "pgs_file_"
_LOAD_LOCK = threading.RLock()


def load_object(
    spec: str,
    *,
    entry_point_group: str | None = None,
    error_cls: type[Exception] | None = None,
) -> Any:
    """Resolve `module:attr`, `path/to/file.py:attr`, or (when `entry_point_group` is set) an entry point name."""
    module_name, sep, attr = spec.rpartition(":")
    if not sep:
        if entry_point_group is not None:
            from importlib.metadata import entry_points

            found = [ep for ep in entry_points(group=entry_point_group) if ep.name == spec]
            if not found:
                exc = error_cls or ValueError
                raise exc(
                    f"{spec!r}: not 'module:Class', 'file.py:Class' or an installed entry point of group "
                    f"{entry_point_group!r}"
                )
            return found[0].load()
        exc = error_cls or ValueError
        raise exc(f"{spec!r}: expected 'module:name' or 'path/to/file.py:name'")
    if not module_name or not attr:
        exc = error_cls or ValueError
        raise exc(f"{spec!r}: expected 'module:name' or 'path/to/file.py:name'")
    if module_name.endswith(".py"):
        path = Path(module_name).resolve()
        if not path.exists():
            exc = error_cls or FileNotFoundError
            raise exc(f"{spec!r}: {path} does not exist")
        path_hash = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
        source_bytes = path.read_bytes()
        content_hash = hashlib.sha256(source_bytes).hexdigest()[:16]
        mod_name = f"{_FILE_MODULE_PREFIX}{path.stem}_{path_hash}_{content_hash}"
        with _LOAD_LOCK:
            module = sys.modules.get(mod_name)
            if module is None:
                loader_spec = importlib.util.spec_from_file_location(mod_name, path)
                if loader_spec is None or loader_spec.loader is None:
                    exc = error_cls or ImportError
                    raise exc(f"cannot load {path}")
                module = importlib.util.module_from_spec(loader_spec)
                module.__file__ = str(path)
                module._pgs_source_path = str(path)  # type: ignore[attr-defined]
                sys.modules[mod_name] = module
                try:
                    # Compile directly from the bytes we hashed so stale __pycache__ .pyc files
                    # (same-second, same-length edits in notebooks or tests) can never be served.
                    code = compile(source_bytes, str(path), "exec")
                    exec(code, module.__dict__)
                except BaseException:
                    sys.modules.pop(mod_name, None)
                    raise
            if entry_point_group == "palingenesis.plugins":
                sys.modules[f"pgs_plugin_{path.stem}"] = module
    else:
        module = importlib.import_module(module_name)
    try:
        return getattr(module, attr)
    except AttributeError:
        exc = error_cls or AttributeError
        raise exc(f"{module_name} has no {attr!r}") from None


def object_ref(obj: Any) -> str:
    """Return an importable reference (`module:qualname` or `path/to/file.py:qualname`) for a class or function."""
    mod_name = getattr(obj, "__module__", "")
    qualname = getattr(obj, "__qualname__", getattr(obj, "__name__", ""))
    mod = sys.modules.get(mod_name)
    source = getattr(mod, "_pgs_source_path", None) if mod is not None else None
    if source is None and mod is not None and mod_name.startswith((_FILE_MODULE_PREFIX, "pgs_user_", "pgs_plugin_")):
        source = getattr(mod, "__file__", None)
    if source:
        return f"{source}:{qualname}"
    return f"{mod_name}:{qualname}"
