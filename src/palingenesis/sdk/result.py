"""SDK result and pre-flight check report objects, plus `open_run()` to inspect any saved run folder."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from palingenesis.errors import PalingenesisError


@dataclass
class Report:
    """Result of `recipe.check()` — pre-flight validation with zero GPU / weight loading."""

    ok: bool
    recipe: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    def raise_for_errors(self) -> None:
        if not self.ok:
            raise PalingenesisError(
                f"{self.recipe}.check() failed:\n" + "\n".join(f"  - {e}" for e in self.errors)
            )

    def __repr__(self) -> str:
        status = "OK" if self.ok else f"FAIL ({len(self.errors)} error(s))"
        warn = f", {len(self.warnings)} warning(s)" if self.warnings else ""
        return f"Report({self.recipe}: {status}{warn})"

    def _repr_html_(self) -> str:
        color = "#1a7f37" if self.ok else "#cf222e"
        status = "OK" if self.ok else f"FAIL ({len(self.errors)} error(s))"
        parts = [f"<div><strong style='color:{color}'>{html.escape(self.recipe)}: {status}</strong>"]
        if self.facts:
            rows = "".join(
                f"<tr><td style='padding:2px 8px;color:#555'>{html.escape(str(k))}</td>"
                f"<td style='padding:2px 8px'><code>{html.escape(str(v))}</code></td></tr>"
                for k, v in self.facts.items()
            )
            parts.append(f"<table style='border-collapse:collapse;margin-top:4px'>{rows}</table>")
        if self.errors:
            items = "".join(f"<li style='color:#cf222e'>{html.escape(e)}</li>" for e in self.errors)
            parts.append(f"<ul style='margin:4px 0'>{items}</ul>")
        if self.warnings:
            items = "".join(f"<li style='color:#9a6700'>{html.escape(w)}</li>" for w in self.warnings)
            parts.append(f"<ul style='margin:4px 0'>{items}</ul>")
        parts.append("</div>")
        return "".join(parts)


@dataclass
class Result:
    """Outcome of a training run (returned by `recipe.fit()` or loaded from disk via `pgs.open(path)`)."""

    output_dir: Path
    recipe: str = ""
    global_step: int = 0
    steps_this_run: int = 0
    total_time_s: float = 0.0
    tokens_total: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    best_eval_loss: float | None = None
    best_step: int | None = None
    config: dict[str, Any] = field(default_factory=dict)
    _history_sig: tuple[int, int] | None = field(default=None, init=False, repr=False, compare=False)
    _history_cache: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)

    @property
    def history(self) -> list[dict[str, Any]]:
        """Read `<output_dir>/metrics.jsonl` into a list of step metric dicts (cached by mtime/size)."""
        path = self.output_dir / "metrics.jsonl"
        try:
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            self._history_sig = None
            self._history_cache = []
            return []
        if self._history_sig == sig:
            return self._history_cache
        rows: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        self._history_sig = sig
        self._history_cache = rows
        return rows

    @property
    def final_model(self) -> Path | None:
        final = self.output_dir / "final"
        return final if final.is_dir() else None

    @property
    def checkpoints(self) -> list[Path]:
        if not self.output_dir.is_dir():
            return []
        found = []
        for entry in self.output_dir.iterdir():
            if not entry.is_dir():
                continue
            for prefix in ("step-", "step_"):
                if entry.name.startswith(prefix):
                    tail = entry.name.removeprefix(prefix)
                    if tail.isdigit():
                        found.append((int(tail), entry))
                    break
        return [p for _, p in sorted(found)]

    def __repr__(self) -> str:
        bits = [f"output_dir={str(self.output_dir)!r}", f"step={self.global_step}"]
        if self.steps_this_run and self.steps_this_run != self.global_step:
            bits.append(f"steps_this_run={self.steps_this_run}")
        for key in ("train/loss", "loss", "outcome/reward_all", "reward", "eval/loss"):
            if key in self.metrics and isinstance(self.metrics[key], (int, float)):
                bits.append(f"{key}={self.metrics[key]:.4g}")
        return f"Result({', '.join(bits)})"

    def _repr_html_(self) -> str:
        title = f"Result ({html.escape(self.recipe)})" if self.recipe else "Result"
        rows = [
            ("output_dir", str(self.output_dir)),
            ("global_step", f"{self.global_step:,}"),
        ]
        if self.steps_this_run:
            rows.append(("steps_this_run", f"{self.steps_this_run:,}"))
        if self.total_time_s:
            rows.append(("total_time_s", f"{self.total_time_s:.1f}s"))
        if self.final_model is not None:
            rows.append(("final_model", str(self.final_model)))
        if self.best_eval_loss is not None:
            rows.append(("best_eval_loss", f"{self.best_eval_loss:.4f} (step {self.best_step})"))
        for key in ("train/loss", "loss", "outcome/reward_all", "reward", "eval/loss"):
            if key in self.metrics and isinstance(self.metrics[key], (int, float)):
                rows.append((key, f"{self.metrics[key]:.4g}"))
        body = "".join(
            f"<tr><td style='padding:2px 8px;color:#555'>{html.escape(k)}</td>"
            f"<td style='padding:2px 8px'><code>{html.escape(v)}</code></td></tr>"
            for k, v in rows
        )
        return f"<div><strong>{title}</strong><table style='border-collapse:collapse;margin-top:4px'>{body}</table></div>"


def open_run(path: str | Path) -> Result:
    """Open an existing palingenesis output directory and read its latest metrics and config (no GPU / no torch)."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"Run directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Run path is not a directory: {root}")

    config: dict[str, Any] = {}
    recipe = ""
    for candidate, kind in (
        ("rl_config.json", "RL"),
        ("opd_config.json", "OPD"),
        ("train_config.json", "SFT"),
        ("config.json", "SFT"),
    ):
        cfg_file = root / candidate
        if cfg_file.is_file():
            try:
                config = json.loads(cfg_file.read_text(encoding="utf-8"))
                recipe = kind
                if kind == "SFT":
                    if config.get("dpo", {}).get("enabled"):
                        recipe = "DPO"
                    elif config.get("distill", {}).get("enabled"):
                        recipe = "KD"
                break
            except (OSError, json.JSONDecodeError):
                pass

    latest: dict[str, float] = {}
    global_step = 0
    metrics_file = root / "metrics.jsonl"
    if metrics_file.is_file():
        with metrics_file.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row.get("step"), (int, float)):
                    global_step = max(global_step, int(row["step"]))
                for k, v in row.items():
                    if k != "step" and isinstance(v, (int, float)) and not isinstance(v, bool):
                        latest[k] = float(v)

    return Result(
        output_dir=root,
        recipe=recipe,
        global_step=global_step,
        metrics=latest,
        config=config,
    )
