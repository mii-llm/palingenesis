"""Shared mixin for all palingenesis configuration dataclasses (`Config`, `RLConfig`, `OPDConfig`, `EvalConfig`).

Pure stdlib + PyYAML (never imports `torch`). Provides:
  - `from_dict`, `set`, `replace`, `diff`, `to_dict`, `to_yaml`, `json_schema`
  - Compact diff-only `__repr__` (shows only fields that differ from defaults)
  - Jupyter `_repr_html_()` rich display
  - Safe JSON serialization of embedded Python callables/objects (`{"python": ..., "relaunchable": ...}`)
"""

from __future__ import annotations

import copy
import dataclasses
import html
import types
import typing
from typing import Any, Literal, Self

import yaml


def _safe_value(value: Any) -> Any:
    """Convert a config field value into plain JSON/YAML-safe data."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _safe_value(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_value(v) for v in value]
    if callable(value) or isinstance(value, type):
        from palingenesis._loader import object_ref

        ref = object_ref(value)
        mod = getattr(value, "__module__", "")
        relaunchable = bool(mod) and mod != "__main__" and "<locals>" not in getattr(value, "__qualname__", "")
        return {"python": ref, "relaunchable": relaunchable}
    return repr(value)


def _flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts representing dataclass sections into `{dotted.key: value}`."""
    out: dict[str, Any] = {}
    for k, v in data.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v and all(isinstance(sk, str) for sk in v):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out


def _dataclass_diff(base: Any, current: Any, prefix: str = "") -> dict[str, tuple[Any, Any]]:
    """Return `{dotted_key: (base_val, current_val)}` for every differing field."""
    diffs: dict[str, tuple[Any, Any]] = {}
    if dataclasses.is_dataclass(base) and dataclasses.is_dataclass(current) and type(base) is type(current):
        for f in dataclasses.fields(current):
            name = f"{prefix}.{f.name}" if prefix else f.name
            bv = getattr(base, f.name)
            cv = getattr(current, f.name)
            if dataclasses.is_dataclass(bv) and dataclasses.is_dataclass(cv):
                diffs.update(_dataclass_diff(bv, cv, name))
            elif isinstance(bv, dict) and isinstance(cv, dict):
                if bv != cv:
                    # Named tables (rewards, roles, teachers, sources) may hold dataclass values
                    all_keys = dict.fromkeys([*bv.keys(), *cv.keys()])
                    if any(dataclasses.is_dataclass(x) for x in [*bv.values(), *cv.values()]):
                        for k in all_keys:
                            sub = f"{name}.{k}"
                            if k not in bv:
                                diffs[sub] = (None, _safe_value(cv[k]))
                            elif k not in cv:
                                diffs[sub] = (_safe_value(bv[k]), None)
                            else:
                                diffs.update(_dataclass_diff(bv[k], cv[k], sub))
                    else:
                        diffs[name] = (bv, cv)
            elif bv != cv:
                diffs[name] = (bv, cv)
    elif base != current:
        diffs[prefix] = (base, current)
    return diffs


def _hint_to_schema(hint: Any) -> dict[str, Any]:
    """Convert a Python type annotation into a JSON Schema fragment."""
    origin = typing.get_origin(hint)
    if origin is Literal:
        vals = list(typing.get_args(hint))
        return {"enum": vals}
    if origin in (typing.Union, types.UnionType):
        args = typing.get_args(hint)
        parts = []
        for arg in args:
            if arg is type(None):
                parts.append({"type": "null"})
            else:
                parts.append(_hint_to_schema(arg))
        return {"anyOf": parts} if len(parts) > 1 else (parts[0] if parts else {})
    if origin in (list, tuple):
        args = typing.get_args(hint)
        schema: dict[str, Any] = {"type": "array"}
        if args and args[0] is not Any:
            schema["items"] = _hint_to_schema(args[0])
        return schema
    if origin is dict:
        return {"type": "object"}
    if hint is bool:
        return {"type": "boolean"}
    if hint is int:
        return {"type": "integer"}
    if hint is float:
        return {"type": "number"}
    if hint is str:
        return {"type": "string"}
    if hint is list:
        return {"type": "array"}
    if hint is dict:
        return {"type": "object"}
    if hint is type(None):
        return {"type": "null"}
    if dataclasses.is_dataclass(hint) and isinstance(hint, type):
        return _dataclass_schema(hint)
    return {}


def _dataclass_schema(cls: type) -> dict[str, Any]:
    try:
        hints = typing.get_type_hints(cls)
    except Exception:
        hints = {f.name: f.type for f in dataclasses.fields(cls)}
    props: dict[str, Any] = {}
    defaults = cls() if all(
        f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
        for f in dataclasses.fields(cls)
    ) else None
    for f in dataclasses.fields(cls):
        prop = _hint_to_schema(hints.get(f.name, f.type))
        if defaults is not None:
            val = getattr(defaults, f.name)
            if not dataclasses.is_dataclass(val):
                prop["default"] = _safe_value(val)
        props[f.name] = prop
    return {"type": "object", "title": cls.__name__, "properties": props, "additionalProperties": False}


class ConfigBase:
    """Mixin adding uniform dict/YAML/schema/diff/replace/repr helpers to config dataclasses."""

    __slots__ = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, where: str = "<dict>") -> Self:
        """Build a config from a nested mapping of `{section: {option: value}}` (or dotted keys)."""
        from palingenesis.config import ConfigError

        if not isinstance(data, dict):
            raise ConfigError(f"{where}: expected a mapping of sections, got {type(data).__name__}.")
        cfg = cls()
        for key, value in data.items():
            if "." in str(key):
                cfg.set(str(key), value, where=where)
            elif isinstance(value, dict):
                # Check if this is a named table (rewards, roles, teachers, sources) or a dataclass section
                section = getattr(cfg, key, None)
                if isinstance(section, dict):
                    for entry_name, entry_val in value.items():
                        if isinstance(entry_val, dict):
                            for sub_k, sub_v in entry_val.items():
                                cfg.set(f"{key}.{entry_name}.{sub_k}", sub_v, where=where)
                        else:
                            cfg.set(f"{key}.{entry_name}", entry_val, where=where)
                else:
                    for opt, opt_val in value.items():
                        cfg.set(f"{key}.{opt}", opt_val, where=where)
            else:
                cfg.set(str(key), value, where=where)
        return cfg

    def set(self, key: str, value: Any, where: str = "code") -> None:
        """Set one option by dotted key (`section.option` or nested `section.map.subkey`)."""
        from palingenesis.config import ConfigError, _section, _set_nested, _set_option

        parts = key.split(".")
        if len(parts) < 2:
            raise ConfigError(f"{where}: {key}: expected <section>.<option> (e.g. train.learning_rate).")
        section_name, field_name = parts[0], parts[1]
        section = _section(self, section_name, where=where)
        if len(parts) > 2:
            _set_nested(section, section_name, field_name, parts[2:], value)
        else:
            _set_option(section, section_name, field_name, value, where=where)

    def replace(self, updates: dict[str, Any] | None = None, **kwargs: Any) -> Self:
        """Return a deep copy with updates applied.

        Accepts dotted keys in `updates` (`cfg.replace({"train.max_steps": 10})`), section dicts
        (`cfg.replace(train={"max_steps": 10})`), or double-underscore keys (`cfg.replace(train__max_steps=10)`).
        """
        clone = copy.deepcopy(self)
        merged: dict[str, Any] = {}
        if updates:
            merged.update(updates)
        merged.update(kwargs)
        for key, value in merged.items():
            if "__" in key and "." not in key:
                clone.set(key.replace("__", "."), value, where="replace")
            elif "." in key:
                clone.set(key, value, where="replace")
            elif isinstance(value, dict):
                section = getattr(clone, key, None)
                if isinstance(section, dict):
                    for entry_name, entry_val in value.items():
                        if isinstance(entry_val, dict):
                            for sub_k, sub_v in entry_val.items():
                                clone.set(f"{key}.{entry_name}.{sub_k}", sub_v, where="replace")
                        else:
                            clone.set(f"{key}.{entry_name}", entry_val, where="replace")
                else:
                    for opt, opt_val in value.items():
                        clone.set(f"{key}.{opt}", opt_val, where="replace")
            else:
                clone.set(key, value, where="replace")
        return clone

    def diff(self, other: Any = None) -> dict[str, tuple[Any, Any]]:
        """Options that differ from `other` (default: a fresh default instance of the same config class)."""
        base = type(self)() if other is None else other
        return _dataclass_diff(base, self)

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON/YAML-serializable nested dictionary (handling embedded Python callables safely)."""
        return _safe_value(self)

    def to_yaml(self, *, changed_only: bool = False) -> str:
        """Serialize to YAML. With `changed_only=True`, include only options differing from defaults."""
        if not changed_only:
            return yaml.safe_dump(self.to_dict(), sort_keys=False)
        out: dict[str, Any] = {}
        for dotted, (_, val) in self.diff().items():
            parts = dotted.split(".")
            cur = out
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = _safe_value(val)
        return yaml.safe_dump(out, sort_keys=False)

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return a JSON Schema (Draft 2020-12) describing all sections and options of this config class."""
        schema = _dataclass_schema(cls)
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        return schema

    def __repr__(self) -> str:
        diffs = self.diff()
        if not diffs:
            return f"{type(self).__name__}()"
        parts = [f"{k}={v!r}" for k, (_, v) in diffs.items()]
        return f"{type(self).__name__}({', '.join(parts)})"

    def _repr_html_(self) -> str:
        diffs = self.diff()
        title = html.escape(type(self).__name__)
        if not diffs:
            return f"<div><strong>{title}</strong> <em>(all defaults)</em></div>"
        rows = "".join(
            f"<tr><td style='text-align:left;padding:2px 8px'><code>{html.escape(k)}</code></td>"
            f"<td style='text-align:left;padding:2px 8px;color:#666'><code>{html.escape(repr(old))}</code></td>"
            f"<td style='text-align:left;padding:2px 8px'><code>{html.escape(repr(new))}</code></td></tr>"
            for k, (old, new) in diffs.items()
        )
        return (
            f"<div><strong>{title}</strong> ({len(diffs)} changed from default)"
            "<table style='border-collapse:collapse;margin-top:4px'>"
            "<thead><tr><th style='text-align:left;padding:2px 8px'>Option</th>"
            "<th style='text-align:left;padding:2px 8px'>Default</th>"
            "<th style='text-align:left;padding:2px 8px'>Value</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )
