"""SDK return types (`Report`, `Result`, `EvalResult`, `CompareResult`), `open_run`, and `compare`.

Pure stdlib (zero `torch` import). All display objects implement compact `__repr__` and rich
Jupyter `_repr_html_()` (with zero-dependency inline SVG sparklines on `Result`).
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _svg_sparkline(ys: Sequence[float], *, label: str = "", width: int = 220, height: int = 42) -> str:
    """Pure-Python inline SVG polyline sparkline (zero external deps, downsampled to <= width pts)."""
    clean = [float(y) for y in ys if isinstance(y, (int, float)) and math.isfinite(y)]
    if len(clean) < 2:
        return ""
    first_v, last_v = clean[0], clean[-1]
    if len(clean) > width:
        # Uniform stride downsample keeping exact endpoints so Jupyter HTML stays ~2 KB even at 100k steps
        stride = (len(clean) - 1) / (width - 1)
        clean = [clean[round(i * stride)] for i in range(width)]
    lo, hi = min(clean), max(clean)
    span = (hi - lo) or 1.0
    pad = 4.0
    w_inner = width - 2 * pad
    h_inner = height - 2 * pad
    n = len(clean) - 1
    pts = " ".join(
        f"{pad + (i / n) * w_inner:.1f},{pad + (1.0 - (y - lo) / span) * h_inner:.1f}" for i, y in enumerate(clean)
    )
    cap = f"{html.escape(label)}: {first_v:.4g} → {last_v:.4g}" if label else f"{first_v:.4g} → {last_v:.4g}"
    return (
        f"<div style='margin-top:6px'><div style='font-size:11px;color:#555'>{cap}</div>"
        f"<svg width='{width}' height='{height}' viewBox='0 0 {width} {height}' "
        "style='display:block;border:1px solid #e5e7eb;border-radius:4px;background:#fafafa'>"
        f"<polyline fill='none' stroke='#2563eb' stroke-width='1.75' points='{pts}'/></svg></div>"
    )


@dataclass
class Report:
    """Pre-flight validation report returned by `<Recipe>.check(data=...)` without loading weights or GPU."""

    ok: bool
    recipe: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)

    def raise_for_errors(self) -> None:
        if not self.ok:
            from palingenesis.errors import PalingenesisError

            raise PalingenesisError(
                f"{self.recipe}.check() failed with {len(self.errors)} error(s):\n"
                + "\n".join(f"  - {e}" for e in self.errors)
            )

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:
        status = "OK" if self.ok else f"FAILED ({len(self.errors)} error(s))"
        warn = f", {len(self.warnings)} warning(s)" if self.warnings else ""
        return f"Report({self.recipe}: {status}{warn})"

    def _repr_html_(self) -> str:
        color = "#166534" if self.ok else "#991b1b"
        badge = "OK" if self.ok else f"FAILED ({len(self.errors)} error(s))"
        parts = [f"<div><strong>{html.escape(self.recipe)}.check()</strong> — <span style='color:{color}'>{badge}</span>"]
        if self.errors:
            items = "".join(f"<li><code>{html.escape(e)}</code></li>" for e in self.errors)
            parts.append(f"<div style='margin-top:4px;color:#991b1b'><strong>Errors</strong><ul>{items}</ul></div>")
        if self.warnings:
            items = "".join(f"<li>{html.escape(w)}</li>" for w in self.warnings)
            parts.append(f"<div style='margin-top:4px;color:#92400e'><strong>Warnings</strong><ul>{items}</ul></div>")
        if self.facts:
            rows = "".join(
                f"<tr><td style='padding:2px 8px;color:#555'>{html.escape(str(k))}</td>"
                f"<td style='padding:2px 8px'><code>{html.escape(str(v))}</code></td></tr>"
                for k, v in self.facts.items()
            )
            parts.append(f"<table style='border-collapse:collapse;margin-top:4px'>{rows}</table>")
        parts.append("</div>")
        return "".join(parts)


@dataclass
class CompareResult:
    """Paired statistical comparison of two evaluations (returned by `pgs.compare` and `EvalResult.compare`)."""

    ok: bool
    paired_items: int
    diff: float
    lo: float
    hi: float
    p_permutation: float
    p_bootstrap: float
    score_a: float
    score_b: float
    flips: dict[str, int] = field(default_factory=dict)
    require: str | None = None
    margin: float = 0.01
    label: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:
        prefix = f"{self.label}: " if self.label else ""
        verdict = "PASS" if self.ok else "FAIL"
        return (
            f"CompareResult({prefix}{verdict}, diff={self.diff:+.4f} "
            f"[{self.lo:+.4f}, {self.hi:+.4f}], p_perm={self.p_permutation:.4g}, n={self.paired_items})"
        )

    def _repr_html_(self) -> str:
        color = "#166534" if self.ok else "#991b1b"
        verdict = "PASS" if self.ok else "FAIL"
        title = f"Compare ({html.escape(self.label)})" if self.label else "Compare"
        rows = [
            ("verdict", verdict),
            ("paired_items", f"{self.paired_items:,}"),
            ("score A → B", f"{self.score_a:.4f} → {self.score_b:.4f}"),
            ("diff [CI]", f"{self.diff:+.4f} [{self.lo:+.4f}, {self.hi:+.4f}]"),
            ("p_permutation", f"{self.p_permutation:.4g}"),
        ]
        if self.flips:
            rows.append(
                ("flips", f"+{self.flips.get('higher', 0)} / −{self.flips.get('lower', 0)} / ={self.flips.get('equal', 0)}")
            )
        body = "".join(
            f"<tr><td style='padding:2px 8px;color:#555'>{html.escape(k)}</td>"
            f"<td style='padding:2px 8px'><code>{html.escape(v)}</code></td></tr>"
            for k, v in rows
        )
        return (
            f"<div><strong>{title}</strong> — <span style='color:{color}'>{verdict}</span>"
            f"<table style='border-collapse:collapse;margin-top:4px'>{body}</table></div>"
        )


@dataclass
class EvalResult:
    """Typed evaluation summary returned by `pgs.Eval(...).run()` and `Result.eval(...)`."""

    model: str
    output_dir: Path
    results: list[dict[str, Any]] = field(default_factory=list)
    overall: dict[str, Any] = field(default_factory=dict)
    wall_seconds: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)

    @classmethod
    def from_report(cls, report: dict[str, Any]) -> EvalResult:
        return cls(
            model=str(report.get("model", "")),
            output_dir=Path(report.get("output_dir", ".")),
            results=list(report.get("results") or []),
            overall=dict(report.get("overall") or {}),
            wall_seconds=float(report.get("wall_seconds") or 0.0),
            raw=dict(report),
        )

    @property
    def scores(self) -> dict[tuple[str, str], float]:
        """Map `(task, mode) -> mean_score` for every evaluated task/mode pair."""
        out: dict[tuple[str, str], float] = {}
        for r in self.results:
            task, mode = str(r.get("task", "")), str(r.get("mode", "default"))
            val = r.get("score")
            if val is None and isinstance(r.get("mean_score"), dict):
                val = r["mean_score"].get("estimate")
            if isinstance(val, (int, float)):
                out[(task, mode)] = float(val)
        return out

    @property
    def files(self) -> dict[tuple[str, str], Path]:
        """Map `(task, mode) -> Path` of each per-item JSONL file in `pgs compare` format."""
        out: dict[tuple[str, str], Path] = {}
        for r in self.results:
            task, mode = str(r.get("task", "")), str(r.get("mode", "default"))
            res_path = r.get("results")
            if res_path:
                out[(task, mode)] = Path(res_path)
            else:
                cand = self.output_dir / f"{task}.{mode}.jsonl"
                if cand.is_file():
                    out[(task, mode)] = cand
        return out

    def to_dict(self) -> dict[str, Any]:
        return dict(self.raw) if self.raw else {
            "model": self.model,
            "output_dir": str(self.output_dir),
            "overall": self.overall,
            "results": self.results,
            "wall_seconds": self.wall_seconds,
        }

    # Mapping-like compatibility for callers indexing the raw dict returned by eval.cli.run()
    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def compare(
        self,
        baseline: EvalResult | str | Path,
        *,
        require: str | None = None,
        margin: float = 0.01,
        ks: Sequence[int] = (1, 4),
        resamples: int = 2000,
        seed: int = 0,
    ) -> dict[tuple[str, str], CompareResult]:
        """Compare this candidate evaluation (`B`) against `baseline` (`A`) per `(task, mode)` pair."""
        return compare(
            baseline,
            self,
            require=require,
            margin=margin,
            ks=ks,
            resamples=resamples,
            seed=seed,
        )

    def __repr__(self) -> str:
        bits = [f"model={self.model!r}", f"tasks={len(self.results)}"]
        if self.scores:
            preview = ", ".join(f"{t}[{m}]={v:.4f}" for (t, m), v in list(self.scores.items())[:3])
            bits.append(preview)
        return f"EvalResult({', '.join(bits)})"

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr><td style='padding:2px 8px'><code>{html.escape(t)}</code></td>"
            f"<td style='padding:2px 8px'>{html.escape(m)}</td>"
            f"<td style='padding:2px 8px'><code>{v:.4f}</code></td></tr>"
            for (t, m), v in self.scores.items()
        )
        return (
            f"<div><strong>EvalResult</strong> (<code>{html.escape(self.model)}</code>)"
            "<table style='border-collapse:collapse;margin-top:4px'>"
            "<thead><tr><th style='text-align:left;padding:2px 8px'>Task</th>"
            "<th style='text-align:left;padding:2px 8px'>Mode</th>"
            "<th style='text-align:left;padding:2px 8px'>Score</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )


def _compare_pair(
    a_items: dict[str, dict],
    b_items: dict[str, dict],
    *,
    require: str | None,
    margin: float,
    ks: Sequence[int],
    threshold: float,
    resamples: int,
    confidence: float,
    seed: int,
    label: str = "",
) -> CompareResult:
    from palingenesis.agent_tooling.compare import compare as _paired_compare

    raw = _paired_compare(a_items, b_items, list(ks), threshold, resamples, confidence, seed)
    ms = raw["mean_score"]
    if require == "better":
        ok = ms["lo"] > 0.0
    elif require == "not_worse":
        ok = ms["lo"] >= -margin
    elif require is None:
        ok = True
    else:
        from palingenesis.errors import PalingenesisError

        raise PalingenesisError(f"compare(): require must be 'better', 'not_worse', or None, got {require!r}.")
    return CompareResult(
        ok=bool(ok),
        paired_items=int(raw["paired_items"]),
        diff=float(ms["diff"]),
        lo=float(ms["lo"]),
        hi=float(ms["hi"]),
        p_permutation=float(ms["p_permutation"]),
        p_bootstrap=float(ms["p_bootstrap"]),
        score_a=float(ms["a"]),
        score_b=float(ms["b"]),
        flips=dict(raw.get("flips") or {}),
        require=require,
        margin=float(margin),
        label=label,
        raw=raw,
    )


def compare(
    baseline: str | Path | EvalResult,
    candidate: str | Path | EvalResult,
    *,
    require: str | None = None,
    margin: float = 0.01,
    ks: Sequence[int] = (1, 4),
    threshold: float = 0.5,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> CompareResult | dict[tuple[str, str], CompareResult]:
    """Compare a candidate (`B`) against a baseline (`A`) using paired bootstrap + permutation tests.

    Accepts either two per-item JSONL files (returns `CompareResult`) or two `EvalResult` objects /
    eval output directories (returns `{(task, mode): CompareResult}` for all shared pairs).
    """
    from palingenesis.agent_tooling.compare import load_results

    if isinstance(baseline, EvalResult) or isinstance(candidate, EvalResult):
        def _files_of(obj: str | Path | EvalResult) -> dict[tuple[str, str], Path]:
            if isinstance(obj, EvalResult):
                return obj.files
            p = Path(obj)
            if p.is_dir():
                out: dict[tuple[str, str], Path] = {}
                for jf in sorted(p.glob("*.*.jsonl")):
                    if jf.name.endswith(".samples.jsonl"):
                        continue
                    stem = jf.name.removesuffix(".jsonl")
                    task, mode = stem.rsplit(".", 1)
                    out[(task, mode)] = jf
                return out
            raise ValueError(f"Expected EvalResult or eval directory to pair with EvalResult, got {obj!r}")

        fa, fb = _files_of(baseline), _files_of(candidate)
        shared = sorted(set(fa) & set(fb))
        if not shared:
            from palingenesis.errors import PalingenesisError

            raise PalingenesisError(
                f"No matching (task, mode) result files between baseline {sorted(fa)} and candidate {sorted(fb)}."
            )
        return {
            key: _compare_pair(
                load_results(str(fa[key])),
                load_results(str(fb[key])),
                require=require,
                margin=margin,
                ks=ks,
                threshold=threshold,
                resamples=resamples,
                confidence=confidence,
                seed=seed,
                label=f"{key[0]}[{key[1]}]",
            )
            for key in shared
        }

    return _compare_pair(
        load_results(str(baseline)),
        load_results(str(candidate)),
        require=require,
        margin=margin,
        ks=ks,
        threshold=threshold,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )


@dataclass
class Result:
    """Uniform training result returned by `fit()` and `pgs.open(output_dir)`."""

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

    def eval(
        self,
        *,
        tasks: Sequence[str] | str | None = None,
        suite: str | None = None,
        k: int = 1,
        modes: Sequence[str] | None = None,
        limit: int = 0,
        output_dir: str | Path | None = None,
        backend: str | None = None,
        checkpoint: str | Path | None = None,
        scope: bool = True,
        overrides: dict[str, Any] | None = None,
    ) -> EvalResult:
        """Evaluate this run's final model (or latest checkpoint) via `pgs.Eval`."""
        from palingenesis.errors import PalingenesisError
        from palingenesis.sdk.recipes import Eval

        model_path = (
            Path(checkpoint)
            if checkpoint is not None
            else (self.final_model or (self.checkpoints[-1] if self.checkpoints else None))
        )
        if model_path is None:
            raise PalingenesisError(
                f"No saved final model or checkpoint found in {self.output_dir}.",
                hint="Enable train.save_final=True / train.save_steps, or pass checkpoint='path/to/ckpt'.",
            )
        out = Path(output_dir) if output_dir is not None else (self.output_dir / "eval")
        return Eval(
            model=model_path,
            tasks=tasks,
            suite=suite,
            k=k,
            modes=modes,
            limit=limit,
            output_dir=out,
            backend=backend,
            overrides=overrides,
        ).run(scope=scope)

    def sparkline(self, key: str | None = None) -> str:
        """Return an inline SVG sparkline of `key` (or primary loss/reward metric) from `history`."""
        hist = self.history
        if len(hist) < 2:
            return ""
        candidates = (key,) if key else ("train/loss", "loss", "outcome/reward_all", "reward", "eval/loss")
        for metric_key in candidates:
            vals = [row[metric_key] for row in hist if metric_key in row and isinstance(row[metric_key], (int, float))]
            if len(vals) >= 2:
                return _svg_sparkline(vals, label=metric_key)
        return ""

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
        spark = self.sparkline()
        return (
            f"<div><strong>{title}</strong>"
            f"<table style='border-collapse:collapse;margin-top:4px'>{body}</table>{spark}</div>"
        )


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
                if kind == "SFT":
                    if (config.get("dpo") or {}).get("enabled"):
                        kind = "DPO"
                    elif (config.get("distill") or {}).get("enabled"):
                        kind = "KD"
                recipe = kind
                break
            except (OSError, json.JSONDecodeError):
                pass

    res = Result(output_dir=root, recipe=recipe, config=config)
    hist = res.history
    if hist:
        latest: dict[str, float] = {}
        max_step = 0
        best_eval = None
        best_step = None
        for row in hist:
            step = row.get("step")
            if isinstance(step, int) and step > max_step:
                max_step = step
            for k, v in row.items():
                if k != "step" and isinstance(v, (int, float)):
                    latest[k] = float(v)
            ev = row.get("eval/loss")
            if isinstance(ev, (int, float)) and (best_eval is None or ev < best_eval):
                best_eval = float(ev)
                best_step = int(step) if isinstance(step, int) else None
        res.global_step = max_step
        res.metrics = latest
        res.best_eval_loss = best_eval
        res.best_step = best_step
        if "train/total_time_s" in latest:
            res.total_time_s = latest["train/total_time_s"]
        if "train/tokens_total" in latest:
            res.tokens_total = int(latest["train/tokens_total"])
    return res
