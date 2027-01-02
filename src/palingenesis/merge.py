"""Weight-space merging of checkpoints that share an architecture: linear combinations (interpolation, partial
interpolation back, soups), task arithmetic, and materializing partial checkpoints.

    linear(models, weights, out)                 w = sum_i a_i W_i                 (weights sum to 1 unless unnormalized)
    interpolate(start, end, lam, out)            w = start + lam (end - start)     (lam .3-.5: pull an overshooting
                                                                                    SFT / RL endpoint back toward its start)
    soup(models, out)                            w = mean_i W_i
    task_arithmetic(base, models, weights, out)  w = base + sum_i l_i (W_i - base) (add what each model learned on top of a
                                                                                    shared base; [1, l] = A + l (B - base))
    transplant(anchor, deltas, out)              w = anchor + sum_i l_i (end_i - start_i) (multi-parent task arithmetic for
                                                                                    branched lineages; Ilharco et al. 2023,
                                                                                    arXiv 2212.04089; Ortiz-Jiménez et al.
                                                                                    2023, arXiv 2305.12827)
    delta_geometry(pairs, eps=1e-5)              streaming float64 norms, active share (|d| > eps), 1-ULP share (for
                                                 bf16/fp16 pairs), pairwise cosine and joint-active sign agreement
                                                 across (start, end) task vectors before merging
                                                 (McClendon 2026, arXiv 2607.16062; Yuan et al. 2026, arXiv 2601.13572)
    model_stock(base, models, out)               w = base + t (mean_i W_i - base), t per tensor from the mean pairwise
                                                 cosine c of the task vectors W_i - base: t = k c / (1 + (k - 1) c)
                                                 (Model Stock, Jang et al. 2024, arXiv 2403.19522; mergekit model_stock)
    ram(base, models, out)                       per element: a change made by one model only is kept whole, a change made
                                                 by several is averaged over them (|W_i - base| > eps counts as a change)
                                                 (RAM, Yuan et al. 2026, arXiv 2601.13572: RL task vectors are sparse)
    consensus(models, out)                       median-anchored denoising of >= 3 trajectory checkpoints: snap
                                                 sub-threshold (default 1-ULP) jitter to the median, keep consensus and
                                                 above-threshold signals (the dual of RAM for sequential trajectories)
    palingenesis.qat.merge.merge_ternary(...)    ternary models merged into a ternary model (code-space vote, sign
                                                 election, consensus on a shared start, or mean + re-ternarisation)
    materialize(checkpoint, template, out)       a partial checkpoint (e.g. a text-only training save) completed with the
                                                 template's other tensors and files, so it loads like the template

Tensors are matched by name across differently sharded checkpoints, never by shard. Math runs in float32, one tensor at a
time (memory: one output shard plus one tensor per source), and the result is saved in the template's dtype (or `dtype`).
The output mirrors the template: its tensor set, shard layout and non-weight files (config, tokenizer, chat template,
processor configs). Shapes must match; non-finite results are an error. A tensor that some source lacks is an error by
default; missing="template" copies the template's tensor unchanged (and reports how many). `merge_config.json` in the
output records the method, sources, coefficients and counts. Sources are local directories or Hugging Face model ids.

Precision: a tiny interpolation of bf16 checkpoints (an edit far below one bf16 ulp) is erased by round-to-nearest, since
the sources already sit on the bf16 grid. rounding="stochastic" (`--rounding stochastic --seed N`) casts the float32
result with unbiased stochastic rounding (palingenesis.precision), which keeps the edit in expectation. Every merge
measures the edit's survival against the first model (precision.edit_survival, streamed per tensor alongside the merge:
one extra float64 pass over each tensor, small next to the I/O) and records it in merge_config.json; with nearest
rounding to a 16-bit dtype a projection below 0.5 (erasure) or norm_ratio above 1.15 (half-ULP tie inflation, e.g. K=2
50/50 1-ULP merges) is logged as a warning.

    pgs merge interpolate <start> <end> --lam 0.3 -o out/
    pgs merge linear A:0.7 B:0.3 -o out/
    pgs merge soup A B C -o out/
    pgs merge task-arithmetic --base Qwen/Qwen3.5-0.8B agent:1 expert:0.3 -o out/
    pgs merge transplant --anchor runs/a runs/a:runs/b:0.8 runs/p:runs/c:0.35 -o out/
    pgs merge geometry runs/p:runs/a runs/p:runs/c runs/a:runs/b [--eps 1e-5] [--json]
    pgs merge model-stock --base runs/start runs/a runs/b runs/c -o out/
    pgs merge ram --base runs/start runs/agent runs/web -o out/
    pgs merge consensus runs/s1 runs/s2 runs/s3 -o out/
    pgs merge ternary runs/a/final runs/b/final runs/c/final --method vote -o out/
    pgs merge materialize runs/x/step-200/model --template runs/x/final -o out/
"""

from __future__ import annotations

import json
import logging
import math
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from palingenesis import terminal
from palingenesis._help import Parser
from palingenesis.precision import ROUNDINGS, SR_DTYPES, SurvivalMeter, cast_tensor, dtype_ulp, ordered_int16

logger = logging.getLogger(__name__)

OnTensor = Callable[[str, int, int], None]  # called before each tensor: what is done, tensors done, tensors in all

INDEX = "model.safetensors.index.json"
SINGLE = "model.safetensors"
# non-weight files copied from the template (training-only files are left out)
COPY_SUFFIXES = {".json", ".jinja", ".txt", ".model", ".tiktoken", ".py"}
SKIP_FILES = {INDEX, "merge_config.json", "training_meta.json", "rl_config.json", "tracker_run_id.json"}
DTYPES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}
_ST_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}


class MergeError(ValueError):
    pass


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            str(path), allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken"]
        )
    )


class Checkpoint:
    """A safetensors checkpoint: tensor name -> shard, read lazily one tensor at a time."""

    def __init__(self, path: str | Path):
        self.source = str(path)
        self.dir = _resolve(path)
        if (self.dir / INDEX).exists():
            self.weight_map: dict[str, str] = json.loads((self.dir / INDEX).read_text())["weight_map"]
        elif (self.dir / SINGLE).exists():
            with safe_open(self.dir / SINGLE, "pt") as f:
                self.weight_map = {k: SINGLE for k in f.keys()}
        else:
            shards = sorted(self.dir.glob("*.safetensors"))
            if not shards:
                raise MergeError(f"{path}: no safetensors weights found")
            self.weight_map = {}
            for s in shards:
                with safe_open(s, "pt") as f:
                    self.weight_map.update({k: s.name for k in f.keys()})
        self._open: dict[str, object] = {}

    def keys(self) -> list[str]:
        return list(self.weight_map)

    def __contains__(self, name: str) -> bool:
        return name in self.weight_map

    def _handle(self, shard: str):
        if shard not in self._open:
            self._open[shard] = safe_open(self.dir / shard, "pt")
        return self._open[shard]

    def shape(self, name: str) -> list[int]:
        return list(self._handle(self.weight_map[name]).get_slice(name).get_shape())

    def dtype(self, name: str) -> torch.dtype | None:
        return _ST_DTYPES.get(self._handle(self.weight_map[name]).get_slice(name).get_dtype())

    def tensor(self, name: str) -> torch.Tensor:
        return self._handle(self.weight_map[name]).get_tensor(name)

    def shards(self) -> dict[str, list[str]]:
        """Shard file -> tensor names, in a stable order."""
        out: dict[str, list[str]] = {}
        for k, s in self.weight_map.items():
            out.setdefault(s, []).append(k)
        return out


@dataclass
class MergeReport:
    out: str
    method: str
    sources: list[dict]
    base: str | None
    template: str
    tensors: int
    from_template: int = 0
    dtype: str | None = None
    missing: str = "error"
    extra_dropped: list[str] = field(default_factory=list)
    rounding: str = "nearest"
    seed: int = 0
    edit_survival: dict | None = None  # vs the first model (precision.edit_survival over the merged float tensors)

    def __str__(self) -> str:
        extra = f", {self.from_template} copied from the template" if self.from_template else ""
        return f"{self.method}: {self.tensors} tensors{extra} -> {self.out}"


_DTYPE_PRECISION = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2, torch.float64: 3}
_DTYPE_SHORT = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32", torch.float64: "fp64"}


def _dtype_label(dt: torch.dtype) -> str:
    return _DTYPE_SHORT.get(dt, str(dt).removeprefix("torch."))


def _coarser_dtype(a: torch.dtype, b: torch.dtype) -> torch.dtype:
    if a == b:
        return a
    ra, rb = _DTYPE_PRECISION.get(a), _DTYPE_PRECISION.get(b)
    if ra is not None and rb is not None:
        return a if ra <= rb else b
    return torch.float32


def _parse_dtype(dtype) -> torch.dtype | None:
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    if str(dtype) not in DTYPES:
        raise MergeError(f"unknown dtype {dtype!r}; one of {sorted(set(DTYPES))}")
    return DTYPES[str(dtype)]


def _parse_geometry_dtype(dtype) -> tuple[str | None, torch.dtype | None]:
    if dtype is None:
        return None, None
    if isinstance(dtype, torch.dtype):
        return _dtype_label(dtype), dtype
    if str(dtype) == "common":
        return "common", None
    if str(dtype) not in DTYPES:
        raise MergeError(f"unknown dtype {dtype!r}; one of {sorted({'common', *DTYPES})}")
    dt = DTYPES[str(dtype)]
    return _dtype_label(dt), dt


def _prepare_out(out: str | Path, overwrite: bool, inputs: Iterable[Path] = ()) -> Path:
    """The (emptied) output directory. An output that is, or contains, one of `inputs` is refused: replacing it
    would delete a source before its tensors are read."""
    out = Path(out)
    target = out.resolve()
    for src in inputs:
        src = Path(src).resolve()
        if src == target or target in src.parents:
            raise MergeError(f"{out} is (or contains) the input {src}: write the result to another directory")
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise MergeError(f"{out} exists and is not empty (overwrite=True to replace it)")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _copy_files(template: Checkpoint, out: Path) -> None:
    for f in template.dir.iterdir():
        if f.is_file() and f.suffix in COPY_SUFFIXES and f.name not in SKIP_FILES:
            shutil.copy(f, out / f.name)


def _combine(
    method: str,
    terms: list[tuple[Checkpoint, float]],
    out: str | Path,
    *,
    base: Checkpoint | None,
    template: Checkpoint,
    missing: str,
    dtype,
    overwrite: bool,
    extra: str,
    per_tensor=None,
    rounding: str = "nearest",
    seed: int = 0,
    on_tensor: OnTensor | None = None,
) -> MergeReport:
    """out = base + sum_i c_i (W_i - base) when base is given, else sum_i c_i W_i; tensor set and layout = template's.
    per_tensor(name, base or None, [W_i]) -> merged float32 tensor replaces the fixed-coefficient sum.
    rounding: how the float32 result is cast to the output dtype ("nearest" or "stochastic", per-tensor seed from
    `seed` and the name); template copies are cast the same way. on_tensor: see OnTensor; its first call says that the
    output directory has been emptied."""
    if rounding not in ROUNDINGS:
        raise MergeError(f"rounding must be one of {ROUNDINGS}, not {rounding!r}")
    if missing not in ("error", "template"):
        raise MergeError(f"missing must be 'error' or 'template', not {missing!r}")
    if extra not in ("error", "drop"):
        raise MergeError(f"extra must be 'error' or 'drop', not {extra!r}")
    out_dtype = _parse_dtype(dtype)
    names = set(template.keys())
    others = set().union(*(set(c.keys()) for c, _ in terms)) | (set(base.keys()) if base is not None else set())
    extra_names = sorted(others - names)
    if extra_names and extra == "error":
        raise MergeError(
            f"{len(extra_names)} tensors are not in the template (e.g. {extra_names[:3]}); "
            "extra='drop' to leave them out"
        )
    sources = [c.dir for c, _ in terms] + [template.dir] + ([base.dir] if base is not None else [])
    out = _prepare_out(out, overwrite, sources)
    from_template, written = 0, 0
    meter = SurvivalMeter()
    narrow_nearest = False
    total_size = 0
    index: dict[str, str] = {}
    for shard, shard_names in template.shards().items():
        tensors: dict[str, torch.Tensor] = {}
        for name in shard_names:
            if on_tensor is not None:
                on_tensor("merging", written, len(names))
            ref_shape = template.shape(name)
            holders = [c for c, _ in terms if name in c] + ([base] if base is not None and name in base else [])
            complete = all(name in c for c, _ in terms) and (base is None or name in base)
            if not complete:
                if missing == "error":
                    lacking = [c.source for c, _ in terms if name not in c] + (
                        [base.source] if base is not None and name not in base else []
                    )
                    raise MergeError(
                        f"tensor {name!r} is missing from {lacking} (missing='template' copies the template's)"
                    )
                t = template.tensor(name)
                from_template += 1
            else:
                for c in holders:
                    if c.shape(name) != ref_shape:
                        raise MergeError(
                            f"tensor {name!r}: shape {c.shape(name)} in {c.source} vs {ref_shape} in the template"
                        )
                ref = template.tensor(name)
                if not ref.is_floating_point():  # integer buffers are copied, and must agree across the sources
                    for c in holders:
                        if not torch.equal(c.tensor(name), ref):
                            raise MergeError(f"non-float tensor {name!r} differs between {c.source} and the template")
                    tensors[name] = ref.contiguous()
                    index[name] = shard
                    total_size += ref.numel() * ref.element_size()
                    written += 1
                    continue
                if per_tensor is not None:
                    start = base.tensor(name).float() if base is not None else None
                    acc = per_tensor(name, start, [c.tensor(name).float() for c, _ in terms])
                else:
                    acc = base.tensor(name).float() if base is not None else torch.zeros(ref.shape, dtype=torch.float32)
                    b = acc.clone() if base is not None else None
                    for c, coef in terms:
                        w = c.tensor(name).float()
                        acc += coef * (w - b) if b is not None else coef * w
                if not torch.isfinite(acc).all():
                    raise MergeError(f"tensor {name!r}: non-finite values after merging")
                t = cast_tensor(acc, out_dtype or ref.dtype, rounding, seed, name)
                meter.update(terms[0][0].tensor(name), acc, t)
                if rounding == "nearest" and t.dtype in SR_DTYPES:
                    narrow_nearest = True
            if out_dtype is not None and t.dtype != out_dtype and t.is_floating_point():  # template copies too
                t = cast_tensor(t, out_dtype, rounding, seed, name)
            tensors[name] = t.contiguous()
            index[name] = shard
            total_size += t.numel() * t.element_size()
            written += 1
        save_file(tensors, str(out / shard), metadata={"format": "pt"})
        del tensors
    if (template.dir / INDEX).exists() or len(template.shards()) > 1:
        (out / INDEX).write_text(json.dumps({"metadata": {"total_size": total_size}, "weight_map": index}, indent=2))
    _copy_files(template, out)
    if out_dtype is not None:
        from palingenesis.checkpoint import _set_config_dtype

        _set_config_dtype(out / "config.json", out_dtype)
    survival = meter.result() if meter.n else None
    if survival is not None and narrow_nearest and survival["projection"] < 0.5:
        logger.warning(
            "only %.0f%% of the edit vs %s survives round-to-nearest to 16 bits (projection %.3f, %.1f%% of "
            "elements changed); the edit is below the grid of the stored weights: rounding='stochastic' keeps it in "
            "expectation",
            100 * max(survival["projection"], 0.0),
            terms[0][0].source,
            survival["projection"],
            100 * survival["changed_frac"],
        )
    elif survival is not None and narrow_nearest and survival["norm_ratio"] > 1.15 and survival["changed_frac"] > 0:
        hint = (
            "half-ULP ties in K=2 16-bit 1-ULP merges amplify L2 by up to sqrt(2): "
            "prefer odd K >= 3 averaging (pgs merge consensus / soup) or rounding='stochastic'"
            if len(terms) == 2
            else "rounding='stochastic' avoids nearest-rounding norm inflation"
        )
        logger.warning(
            "round-to-nearest to 16 bits inflated the edit norm vs %s (norm_ratio %.3f, projection %.3f); %s",
            terms[0][0].source,
            survival["norm_ratio"],
            survival["projection"],
            hint,
        )
    report = MergeReport(
        str(out),
        method,
        [{"model": c.source, "coef": coef} for c, coef in terms],
        base.source if base is not None else None,
        template.source,
        written,
        from_template,
        str(out_dtype).replace("torch.", "") if out_dtype is not None else None,
        missing,
        extra_names,
        rounding,
        seed,
        {k: round(v, 6) if math.isfinite(v) else None for k, v in survival.items()} if survival else None,
    )
    try:
        from palingenesis import __version__
    except ImportError:  # pragma: no cover
        __version__ = "unknown"
    (out / "merge_config.json").write_text(json.dumps({**asdict(report), "palingenesis": __version__}, indent=2))
    return report


def _checkpoints(models: Iterable[str | Path]) -> list[Checkpoint]:
    return [m if isinstance(m, Checkpoint) else Checkpoint(m) for m in models]


def linear(
    models: list[str | Path],
    weights: list[float],
    out: str | Path,
    *,
    template: str | Path | None = None,
    missing: str = "error",
    dtype=None,
    unnormalized: bool = False,
    overwrite: bool = False,
    extra: str = "error",
    rounding: str = "nearest",
    seed: int = 0,
    on_tensor: OnTensor | None = None,
) -> MergeReport:
    """w = sum_i weights[i] * models[i]. Weights must sum to 1 (a convex or affine combination) unless unnormalized=True.
    template: whose tensor set, shard layout, dtype and files the output takes (default: the first model).
    rounding / seed: the cast of the float32 result ("stochastic" keeps sub-ulp edits in expectation; module doc)."""
    if len(models) != len(weights) or not models:
        raise MergeError("linear needs one weight per model")
    if not unnormalized and not math.isclose(sum(weights), 1.0, abs_tol=1e-6):
        raise MergeError(f"weights sum to {sum(weights):g}, not 1 (unnormalized=True to allow it)")
    cks = _checkpoints(models)
    tpl = Checkpoint(template) if template is not None else cks[0]
    return _combine(
        "linear",
        list(zip(cks, map(float, weights))),
        out,
        base=None,
        template=tpl,
        missing=missing,
        dtype=dtype,
        overwrite=overwrite,
        extra=extra,
        rounding=rounding,
        seed=seed,
        on_tensor=on_tensor,
    )


def interpolate(start: str | Path, end: str | Path, lam: float, out: str | Path, **kwargs) -> MergeReport:
    """w = start + lam * (end - start) = (1 - lam) start + lam end; lam outside [0, 1] extrapolates.
    Template: the start (pass template= to change)."""
    if kwargs.get("template") is None:
        kwargs["template"] = start
    report = linear([start, end], [1.0 - lam, lam], out, **kwargs)
    return _relabel(report, "interpolate", {"lam": lam})


def soup(models: list[str | Path], out: str | Path, **kwargs) -> MergeReport:
    """w = mean of the models (a uniform soup of same-origin checkpoints)."""
    if not models:
        raise MergeError("soup needs at least one model")
    report = linear(models, [1.0 / len(models)] * len(models), out, **kwargs)
    return _relabel(report, "soup")


def task_arithmetic(
    base: str | Path,
    models: list[str | Path],
    weights: list[float],
    out: str | Path,
    *,
    template: str | Path | None = None,
    missing: str = "error",
    dtype=None,
    overwrite: bool = False,
    extra: str = "error",
    rounding: str = "nearest",
    seed: int = 0,
    on_tensor: OnTensor | None = None,
) -> MergeReport:
    """w = base + sum_i weights[i] * (models[i] - base): each model's change from the shared base, scaled and added.
    With weights [1, lam], A keeps all of its own training and gains lam of B's (a linear merge would also pull A back
    toward the base). Template: the first model (pass template= to change)."""
    if len(models) != len(weights) or not models:
        raise MergeError("task_arithmetic needs one weight per model")
    cks = _checkpoints(models)
    b = base if isinstance(base, Checkpoint) else Checkpoint(base)
    tpl = Checkpoint(template) if template is not None else cks[0]
    return _combine(
        "task_arithmetic",
        list(zip(cks, map(float, weights))),
        out,
        base=b,
        template=tpl,
        missing=missing,
        dtype=dtype,
        overwrite=overwrite,
        extra=extra,
        rounding=rounding,
        seed=seed,
        on_tensor=on_tensor,
    )


MODULES = ("embed_head", "linear_attn", "self_attn", "mlp", "norm", "vision", "other")

_VOCAB_SUBSTRINGS = (
    "embed_tokens",
    "lm_head",
    "word_embeddings",
    "tok_embeddings",
    "embed_in",
    "embed_out",
    ".wte.",
    ".wpe.",
)
_VOCAB_EXACT = frozenset({"wte.weight", "wpe.weight", "shared.weight", "model.shared.weight", "output.weight"})


def is_vocab_param(name: str) -> bool:
    """Whether a parameter belongs to the input embedding table or output LM head (architecture-agnostic)."""
    low = name.lower()
    if any(tok in low for tok in ("visual.", "vision.", "vision_", "mm_projector", "multi_modal")):
        return False
    return any(tok in low for tok in _VOCAB_SUBSTRINGS) or low in _VOCAB_EXACT


def classify_module(name: str) -> str:
    """Map a parameter name to an architecture-agnostic functional block."""
    low = name.lower()
    if any(tok in low for tok in ("visual.", "vision.", "vision_", "mm_projector", "multi_modal")):
        return "vision"
    if is_vocab_param(name):
        return "embed_head"
    if "norm" in low or ".ln_" in low or low.startswith("ln_"):
        return "norm"
    if any(tok in low for tok in ("linear_attn", "mamba", ".ssm.", "deltanet", ".gla.", "rwkv")):
        return "linear_attn"
    if any(tok in low for tok in ("self_attn", ".attn.", "attention")):
        return "self_attn"
    if any(tok in low for tok in (".mlp.", "feed_forward", ".ffn.", ".experts.", ".moe.", "shared_expert")):
        return "mlp"
    return "other"


def _matches_filter(name: str, patterns: Iterable[str]) -> bool:
    mod = classify_module(name)
    for pat in patterns:
        if pat == mod or pat in name:
            return True
    return False


def transplant(
    anchor: str | Path,
    deltas: list[tuple[str | Path, str | Path, float]],
    out: str | Path,
    *,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    template: str | Path | None = None,
    missing: str = "error",
    dtype=None,
    overwrite: bool = False,
    extra: str = "error",
    rounding: str = "nearest",
    seed: int = 0,
    on_tensor: OnTensor | None = None,
) -> MergeReport:
    """Multi-parent task arithmetic for branched lineages:
        w = anchor + sum_i weight_i * (end_i - start_i).

    Generalizes task analogies (Ilharco et al., ICLR 2023, arXiv:2212.04089) in the low-KL tangent regime where task
    vectors remain nearly disentangled (Ortiz-Jiménez et al., NeurIPS 2023, arXiv:2305.12827): a delta from a sibling
    branch (end_i - start_i) can be grafted onto `anchor` without diluting what `anchor` learned from its own parent.
    Optional `include` / `exclude` lists restrict which tensors receive the deltas (each entry matches a module bucket
    from `classify_module` — e.g. `embed_head`, `linear_attn`, `self_attn`, `mlp`, `norm`, `vision` — or any substring
    of the tensor name); excluded tensors remain at `anchor`. Template defaults to `anchor`."""
    if not deltas:
        raise MergeError("transplant needs at least one (start, end, weight) delta")
    anc = anchor if isinstance(anchor, Checkpoint) else Checkpoint(anchor)
    tpl = Checkpoint(template) if template is not None else anc
    # Deduplicate checkpoints by resolved dir so shared parents are opened once, keeping anchor at index 0 for survival.
    pool: list[Checkpoint] = [anc]
    idx_of: dict[Path, int] = {anc.dir.resolve(): 0}

    def _intern(m: str | Path) -> int:
        ck = m if isinstance(m, Checkpoint) else Checkpoint(m)
        key = ck.dir.resolve()
        if key not in idx_of:
            idx_of[key] = len(pool)
            pool.append(ck)
        return idx_of[key]

    parsed = [(_intern(s), _intern(e), float(w)) for s, e, w in deltas]
    inc = list(include or [])
    exc = list(exclude or [])
    counts = {"transplanted": 0, "untouched": 0}

    def fn(name, w0, ws):
        if (inc and not _matches_filter(name, inc)) or (exc and _matches_filter(name, exc)):
            counts["untouched"] += 1
            return w0.clone()
        counts["transplanted"] += 1
        acc = w0.clone()
        for si, ei, lam in parsed:
            acc += lam * (ws[ei] - ws[si])
        return acc

    report = _combine(
        "transplant",
        [(c, 1.0 if i == 0 else 0.0) for i, c in enumerate(pool)],
        out,
        base=anc,
        template=tpl,
        missing=missing,
        dtype=dtype,
        overwrite=overwrite,
        extra=extra,
        per_tensor=fn,
        rounding=rounding,
        seed=seed,
        on_tensor=on_tensor,
    )
    meta = {
        "anchor": anc.source,
        "deltas": [{"start": pool[si].source, "end": pool[ei].source, "weight": lam} for si, ei, lam in parsed],
        "transplanted_tensors": counts["transplanted"],
        "untouched_tensors": counts["untouched"],
    }
    if inc:
        meta["include"] = inc
    if exc:
        meta["exclude"] = exc
    return _relabel(report, "transplant", meta)


def delta_geometry(
    pairs: list[tuple[str | Path, str | Path]],
    *,
    eps: float = 1e-5,
    labels: list[str] | None = None,
    by_module: bool = False,
    missing: str = "error",
    dtype: str | torch.dtype | None = None,
    on_tensor: OnTensor | None = None,
) -> dict:
    """Streaming float64 geometry of task vectors (end - start) across arbitrary checkpoint pairs.

    Computes per-delta L2 norm, RMS, active element share (|end - start| > eps), exact 1-ULP share of changed elements
    for shared 16-bit (bf16/fp16) pairs (`ulp1_share`), exact pairwise cosine similarity matrix, and sign-agreement
    share on jointly-active elements — the diagnostics that decide between interpolation / Model Stock (collinear),
    task arithmetic / transplant (near-orthogonal), RAM (sparse-disjoint), and consensus (1-ULP trajectory noise)
    (Ortiz-Jiménez et al. 2023, arXiv:2305.12827; McClendon 2026, arXiv:2607.16062; Yuan et al. 2026, arXiv:2601.13572).
    With `by_module=True`, breaks every metric down by architecture-agnostic functional block (`classify_module`),
    exposing e.g. embedding/LM-head drift vs. transformer-trunk drift in a single streaming pass.
    `missing`: "error" (default, require identical tensor key sets) or "intersect" (compare tensors present in every
    checkpoint, e.g. when one checkpoint materializes a tied `lm_head.weight` or drops vision weights; the number left
    out is logged).
    `dtype`: None (default, raw storage float64 difference; warns when a pair mixes dtypes such as fp32 -> bf16 where
    cast rounding dominates small RL deltas), "common" (cast each mixed pair to its coarser dtype per tensor, enabling
    clean training-delta norms and `ulp1_share`), or an explicit dtype ("bf16", "fp16", "fp32").
    """
    if not pairs:
        raise MergeError("delta_geometry needs at least one (start, end) pair")
    if labels is not None and len(labels) != len(pairs):
        raise MergeError("labels must match pairs in length")
    if missing not in ("error", "intersect"):
        raise MergeError(f"missing must be 'error' or 'intersect', not {missing!r}")
    dtype_mode, target_dtype = _parse_geometry_dtype(dtype)
    k = len(pairs)
    ck_pairs = [
        (s if isinstance(s, Checkpoint) else Checkpoint(s), e if isinstance(e, Checkpoint) else Checkpoint(e))
        for s, e in pairs
    ]
    names = labels or [f"d{i}" for i in range(k)]
    ref = ck_pairs[0][0]
    keys = ref.keys()
    common, every = set(keys), set(keys)
    for s, e in ck_pairs:
        for ck in (s, e):
            ck_keys = set(ck.keys())
            if ck_keys != set(keys):
                if missing == "error":
                    raise MergeError(
                        f"{ck.source}: tensor key set differs from {ref.source} "
                        "(missing='intersect' compares the tensors that all have)"
                    )
                common &= ck_keys
                every |= ck_keys
    if missing == "intersect":
        keys = [k_name for k_name in keys if k_name in common]
        if left_out := sorted(every - common):
            logger.warning(
                "%d of %d tensors are not in every checkpoint and are not compared (e.g. %s)",
                len(left_out),
                len(every),
                ", ".join(left_out[:3]),
            )

    dots = [[0.0] * k for _ in range(k)]
    active = [0] * k
    ulp_changed = [0] * k
    ulp1_count = [0] * k
    dtype_mismatches = [0] * k
    mixed_dtypes: list[set[str]] = [set() for _ in range(k)]
    joint_active = [[0] * k for _ in range(k)]
    joint_same = [[0] * k for _ in range(k)]
    n_float = 0
    n_changed = 0
    total_elems = 0
    mod_dots: dict[str, list[list[float]]] = {}
    mod_active: dict[str, list[int]] = {}
    mod_ulp_changed: dict[str, list[int]] = {}
    mod_ulp1_count: dict[str, list[int]] = {}
    mod_elems: dict[str, int] = {}

    for done, name in enumerate(keys):
        if on_tensor is not None:
            on_tensor("comparing", done, len(keys))
        t0 = ref.tensor(name)
        if not t0.is_floating_point():
            continue
        shape = list(t0.shape)
        mtype = classify_module(name) if by_module else ""
        if by_module and mtype not in mod_dots:
            mod_dots[mtype] = [[0.0] * k for _ in range(k)]
            mod_active[mtype] = [0] * k
            mod_ulp_changed[mtype] = [0] * k
            mod_ulp1_count[mtype] = [0] * k
            mod_elems[mtype] = 0
        deltas = []
        acts = []
        any_changed = False
        for i, (s, e) in enumerate(ck_pairs):
            if s.shape(name) != shape or e.shape(name) != shape:
                raise MergeError(f"tensor {name!r}: shape mismatch across geometry pairs")
            ts, te = s.tensor(name), e.tensor(name)
            if ts.dtype != te.dtype:
                dtype_mismatches[i] += 1
                mixed_dtypes[i].add(f"{_dtype_label(ts.dtype)}->{_dtype_label(te.dtype)}")
                if dtype_mode == "common":
                    cd = _coarser_dtype(ts.dtype, te.dtype)
                    ts, te = ts.to(cd), te.to(cd)
            if target_dtype is not None:
                if ts.dtype != target_dtype:
                    ts = ts.to(target_dtype)
                if te.dtype != target_dtype:
                    te = te.to(target_dtype)
            d = te.double() - ts.double()
            if ts.dtype == te.dtype and ts.dtype in SR_DTYPES:
                udiff = (ordered_int16(te) - ordered_int16(ts)).abs()
                nc = int((udiff != 0).sum().item())
                n1 = int((udiff == 1).sum().item())
                ulp_changed[i] += nc
                ulp1_count[i] += n1
                if by_module:
                    mod_ulp_changed[mtype][i] += nc
                    mod_ulp1_count[mtype][i] += n1
            a = d.abs() > eps
            if a.any():
                any_changed = True
            na = int(a.sum().item())
            active[i] += na
            if by_module:
                mod_active[mtype][i] += na
            deltas.append(d)
            acts.append(a)
        n_float += 1
        nel = t0.numel()
        total_elems += nel
        if by_module:
            mod_elems[mtype] += nel
        if any_changed:
            n_changed += 1
        for i in range(k):
            di, ai = deltas[i], acts[i]
            dii = float((di * di).sum().item())
            dots[i][i] += dii
            if by_module:
                mod_dots[mtype][i][i] += dii
            joint_active[i][i] += int(ai.sum().item())
            joint_same[i][i] += int(ai.sum().item())
            for j in range(i + 1, k):
                dj, aj = deltas[j], acts[j]
                v = float((di * dj).sum().item())
                dots[i][j] += v
                dots[j][i] += v
                if by_module:
                    mod_dots[mtype][i][j] += v
                    mod_dots[mtype][j][i] += v
                both = ai & aj
                nb = int(both.sum().item())
                if nb:
                    same = int((((di > 0) == (dj > 0)) & both).sum().item())
                    joint_active[i][j] += nb
                    joint_active[j][i] += nb
                    joint_same[i][j] += same
                    joint_same[j][i] += same

    norms = [math.sqrt(max(dots[i][i], 0.0)) for i in range(k)]
    denom = max(total_elems, 1)
    cosine = [[0.0] * k for _ in range(k)]
    sign_agree = [[None] * k for _ in range(k)]
    for i in range(k):
        for j in range(k):
            if norms[i] > 0 and norms[j] > 0:
                cosine[i][j] = round(dots[i][j] / (norms[i] * norms[j]), 4)
            if joint_active[i][j] > 0:
                sign_agree[i][j] = round(joint_same[i][j] / joint_active[i][j], 4)

    if dtype_mode is None:
        for i in range(k):
            if dtype_mismatches[i] > 0:
                logger.warning(
                    "%s compares mixed dtypes (%s across %d tensors); raw L2/cosine/energy include cast rounding "
                    "(pass dtype='common' or dtype='bf16' to compare on the shared precision grid)",
                    names[i],
                    ", ".join(sorted(mixed_dtypes[i])),
                    dtype_mismatches[i],
                )

    result = {
        "tensors": n_float,
        "changed_tensors": n_changed,
        "elements": total_elems,
        "eps": eps,
        **({"dtype": dtype_mode} if dtype_mode is not None else {}),
        "deltas": [
            {
                "label": names[i],
                "start": ck_pairs[i][0].source,
                "end": ck_pairs[i][1].source,
                "l2_norm": round(norms[i], 6),
                "rms": round(norms[i] / math.sqrt(denom), 8),
                "active_share": round(active[i] / denom, 6),
                "ulp1_share": round(ulp1_count[i] / ulp_changed[i], 4) if ulp_changed[i] > 0 else None,
                **(
                    {
                        "dtype_mismatches": dtype_mismatches[i],
                        "mixed_dtypes": sorted(mixed_dtypes[i]),
                    }
                    if dtype_mismatches[i] > 0
                    else {}
                ),
            }
            for i in range(k)
        ],
        "cosine": cosine,
        "sign_agreement": sign_agree,
    }
    if by_module:
        modules_out = {}
        for mtype in [m for m in MODULES if m in mod_dots]:
            md = mod_dots[mtype]
            mn = [math.sqrt(max(md[i][i], 0.0)) for i in range(k)]
            me = max(mod_elems[mtype], 1)
            mc = [[0.0] * k for _ in range(k)]
            for i in range(k):
                for j in range(k):
                    if mn[i] > 0 and mn[j] > 0:
                        mc[i][j] = round(md[i][j] / (mn[i] * mn[j]), 4)
            modules_out[mtype] = {
                "elements": mod_elems[mtype],
                "deltas": [
                    {
                        "label": names[i],
                        "l2_norm": round(mn[i], 6),
                        "energy_share": round(md[i][i] / dots[i][i], 4) if dots[i][i] > 0 else 0.0,
                        "rms": round(mn[i] / math.sqrt(me), 8),
                        "active_share": round(mod_active[mtype][i] / me, 6),
                        "ulp1_share": (
                            round(mod_ulp1_count[mtype][i] / mod_ulp_changed[mtype][i], 4)
                            if mod_ulp_changed[mtype][i] > 0
                            else None
                        ),
                    }
                    for i in range(k)
                ],
                "cosine": mc,
            }
        result["by_module"] = modules_out
    return result


def stock_ratio(base: torch.Tensor, models: list[torch.Tensor], filter_wise: bool = False) -> torch.Tensor:
    """Model Stock interpolation ratio t for one tensor: c = mean pairwise cosine of the task vectors W_i - base (whole
    tensor, or per output row with filter_wise), t = k c / (1 + (k - 1) c), clamped to [0, 1] (a negative c, i.e.
    disagreeing models, keeps the base; mergekit leaves t unclamped). Returns a scalar, or one value per row."""
    k = len(models)
    if k < 2:
        raise MergeError("model_stock needs at least two models besides the base")
    if filter_wise and base.dim() >= 2:
        d = [(w - base).reshape(base.shape[0], -1) for w in models]
    else:
        d = [(w - base).reshape(1, -1) for w in models]
    cos = []
    for i in range(k):
        for j in range(i + 1, k):
            cos.append(torch.nn.functional.cosine_similarity(d[i], d[j], dim=1, eps=1e-12))
    c = torch.stack(cos).mean(0)
    den = 1 + (k - 1) * c
    t = torch.where(den.abs() < 1e-6, torch.zeros_like(c), k * c / den)
    return t.clamp(0.0, 1.0)


def model_stock(
    base: str | Path,
    models: list[str | Path],
    out: str | Path,
    *,
    filter_wise: bool = False,
    template: str | Path | None = None,
    missing: str = "error",
    dtype=None,
    overwrite: bool = False,
    extra: str = "error",
    rounding: str = "nearest",
    seed: int = 0,
    on_tensor: OnTensor | None = None,
) -> MergeReport:
    """Model Stock (Jang et al. 2024): w = base + t (mean_i W_i - base) per tensor, t from how much the fine-tunes agree
    (mean pairwise cosine of their task vectors): agreeing models (c -> 1) give their average, disagreeing ones (c -> 0)
    stay near the base, so shared improvements are kept and run-specific noise is averaged out. Needs >= 2 fine-tunes
    of the same base. merge_config.json records the per-tensor t. Template: the first model."""
    if len(models) < 2:  # before the output directory is touched
        raise MergeError("model_stock needs at least two models besides the base")
    cks = _checkpoints(models)
    b = base if isinstance(base, Checkpoint) else Checkpoint(base)
    tpl = Checkpoint(template) if template is not None else cks[0]
    ratios: dict[str, float] = {}

    def fn(name, w0, ws):
        t = stock_ratio(w0, ws, filter_wise)
        ratios[name] = round(float(t.mean()), 5)
        avg = torch.stack(ws).mean(0)
        if t.numel() > 1:
            t = t.reshape(-1, *([1] * (w0.dim() - 1)))
        return w0 + t * (avg - w0)

    report = _combine(
        "model_stock",
        [(c, 1.0 / len(cks)) for c in cks],
        out,
        base=b,
        template=tpl,
        missing=missing,
        dtype=dtype,
        overwrite=overwrite,
        extra=extra,
        per_tensor=fn,
        rounding=rounding,
        seed=seed,
        on_tensor=on_tensor,
    )
    vals = list(ratios.values())
    summary = {
        "filter_wise": filter_wise,
        "t_mean": round(sum(vals) / max(len(vals), 1), 4),
        "t_min": min(vals, default=None),
        "t_max": max(vals, default=None),
        "t": ratios,
    }
    return _relabel(report, "model_stock", summary)


def ram(
    base: str | Path,
    models: list[str | Path],
    out: str | Path,
    *,
    eps: float = 1e-5,
    template: str | Path | None = None,
    missing: str = "error",
    dtype=None,
    overwrite: bool = False,
    extra: str = "error",
    rounding: str = "nearest",
    seed: int = 0,
    on_tensor: OnTensor | None = None,
) -> MergeReport:
    """RAM (Yuan et al. 2026, "Behavior Knowledge Merge in Reinforced Agentic Models"; mergekit `ram`): on-policy RL
    changes a sparse, model-specific subset of the weights, so averaging task vectors dilutes each model's unique
    changes by 1/k. Per element, with active_i = |W_i - base| > eps: w = base + sum_i active_i (W_i - base) / n_active
    (n_active >= 1), i.e. a change only one model made is kept whole and changes several made are averaged. Template:
    the first model. merge_config.json records the share of unique / shared / inactive elements."""
    if len(models) < 2:
        raise MergeError("ram needs at least two models besides the base")
    cks = _checkpoints(models)
    b = base if isinstance(base, Checkpoint) else Checkpoint(base)
    tpl = Checkpoint(template) if template is not None else cks[0]
    counts = {"unique": 0, "shared": 0, "inactive": 0}

    def fn(name, w0, ws):
        tv = torch.stack([w - w0 for w in ws])
        act = tv.abs() > eps
        n = act.sum(0)
        counts["unique"] += int((n == 1).sum())
        counts["shared"] += int((n > 1).sum())
        counts["inactive"] += int((n == 0).sum())
        return w0 + (tv * act).sum(0) / n.clamp(min=1)

    report = _combine(
        "ram",
        [(c, 1.0) for c in cks],
        out,
        base=b,
        template=tpl,
        missing=missing,
        dtype=dtype,
        overwrite=overwrite,
        extra=extra,
        per_tensor=fn,
        rounding=rounding,
        seed=seed,
        on_tensor=on_tensor,
    )
    total = max(sum(counts.values()), 1)
    return _relabel(report, "ram", {"eps": eps, **{f"{k}_share": round(v / total, 4) for k, v in counts.items()}})


def consensus(
    models: list[str | Path],
    out: str | Path,
    *,
    threshold: float | None = None,
    ulp_scale: float = 1.0,
    template: str | Path | None = None,
    missing: str = "error",
    dtype=None,
    overwrite: bool = False,
    extra: str = "error",
    rounding: str = "nearest",
    seed: int = 0,
    on_tensor: OnTensor | None = None,
) -> MergeReport:
    """Median-anchored trajectory denoising for K >= 3 sequential or low-drift checkpoints (the dual of `ram`, which
    merges sparse parallel branches).

    Per tensor in float32, with `anchor = median(W_1, ..., W_K)` (exact middle element for odd K, mean of the two
    middle elements for even K) and per-element threshold `tau`:
        deviated = |W_i - anchor| > tau
        w = mean_i where(deviated, W_i, anchor)

    Sub-threshold minority jitter (e.g. single-checkpoint 1-ULP noise) snaps cleanly to `anchor`, majority consensus is
    preserved without dilution, and above-threshold high-SNR moves are kept in the average.

    Threshold `tau`:
      - `threshold` set: scalar `float(threshold)` (>= 0).
      - `threshold is None`: `ulp_scale * dtype_ulp(anchor, grid_dtype)` when the resolved output dtype (or any source
        tensor) is bfloat16 / float16 (preferring the output dtype, else the coarsest 16-bit source grid); otherwise
        `1e-5 * ulp_scale` for pure float32 checkpoints.

    Template: the first model. `merge_config.json` records `unchanged_share`, `denoised_share` and `preserved_share`."""
    if len(models) < 3:
        raise MergeError("consensus needs at least three models")
    if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
        raise MergeError(f"threshold must be finite and >= 0, not {threshold!r}")
    if not math.isfinite(ulp_scale) or ulp_scale < 0:
        raise MergeError(f"ulp_scale must be finite and >= 0, not {ulp_scale!r}")
    out_dtype = _parse_dtype(dtype)
    cks = _checkpoints(models)
    tpl = Checkpoint(template) if template is not None else cks[0]
    counts = {"unchanged": 0, "denoised": 0, "preserved": 0}
    aligned_tensors = 0

    def _ulp_grid(name: str) -> torch.dtype | None:
        target = out_dtype or tpl.dtype(name)
        if target in SR_DTYPES:
            return target
        src_dts = {c.dtype(name) for c in cks}
        for dt in (torch.bfloat16, torch.float16):
            if dt in src_dts:
                return dt
        return None

    def fn(name, _base, tensors):
        nonlocal aligned_tensors
        ws = torch.stack(tensors, dim=0)
        grid = _ulp_grid(name) if threshold is None else None
        if grid is not None and len({c.dtype(name) for c in cks}) > 1:
            ws = ws.to(grid).float()
            aligned_tensors += 1
        k = ws.shape[0]
        if k % 2 == 1:
            anchor = ws.kthvalue(k // 2 + 1, dim=0).values
        else:
            lo = ws.kthvalue(k // 2, dim=0).values
            hi = ws.kthvalue(k // 2 + 1, dim=0).values
            anchor = 0.5 * (lo + hi)
        if threshold is not None:
            tau: float | torch.Tensor = float(threshold)
        else:
            tau = ulp_scale * dtype_ulp(anchor, grid) if grid is not None else 1e-5 * ulp_scale
        deviated = (ws - anchor).abs() > tau
        same = (ws == anchor).all(dim=0)
        any_dev = deviated.any(dim=0)
        counts["unchanged"] += int(same.sum().item())
        counts["denoised"] += int(((~same) & (~any_dev)).sum().item())
        counts["preserved"] += int(any_dev.sum().item())
        return torch.where(any_dev, torch.where(deviated, ws, anchor).mean(dim=0), anchor)

    report = _combine(
        "consensus",
        [(c, 1.0 / len(cks)) for c in cks],
        out,
        base=None,
        template=tpl,
        missing=missing,
        dtype=dtype,
        overwrite=overwrite,
        extra=extra,
        per_tensor=fn,
        rounding=rounding,
        seed=seed,
        on_tensor=on_tensor,
    )
    if aligned_tensors > 0:
        logger.warning(
            "consensus: aligned %d mixed-precision tensors to their shared coarse 16-bit grid before ULP voting",
            aligned_tensors,
        )
    total = max(sum(counts.values()), 1)
    meta = {
        "threshold": threshold,
        "ulp_scale": ulp_scale,
        **({"aligned_tensors": aligned_tensors} if aligned_tensors > 0 else {}),
        **{f"{k}_share": round(v / total, 4) for k, v in counts.items()},
    }
    return _relabel(report, "consensus", meta)


def _template_has_tied_embeddings(template_dir: Path) -> bool:
    cfg_path = template_dir / "config.json"
    if not cfg_path.exists():
        return False
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception:
        return False
    if "tie_word_embeddings" in cfg:
        return bool(cfg["tie_word_embeddings"])
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict) and "tie_word_embeddings" in text_cfg:
        return bool(text_cfg["tie_word_embeddings"])
    return False


def materialize(
    checkpoint: str | Path,
    template: str | Path,
    out: str | Path,
    *,
    dtype=None,
    overwrite: bool = False,
    rounding: str = "nearest",
    seed: int = 0,
    on_tensor: OnTensor | None = None,
) -> MergeReport:
    """A partial checkpoint (e.g. a text-only training save of a multimodal model) completed into a loadable model: its
    tensors, cast to the template's dtype, plus the template's other tensors and files."""
    ckpt = Checkpoint(checkpoint)
    tpl = Checkpoint(template)
    # When the model ties embeddings, `checkpoint` typically omits `lm_head.weight` (HF save_pretrained).
    # If `template` materialized `lm_head.weight`, copying it from `template` would export the old,
    # untrained head instead of the trained embedding. Write the checkpoint's embedding in its place.
    tied_head_fill: dict[str, str] = {}
    if _template_has_tied_embeddings(tpl.dir):
        ckpt_keys = set(ckpt.keys())
        embed_key = next((k for k in ckpt_keys if k.endswith("embed_tokens.weight")), None)
        if embed_key is not None:
            for head_key in tpl.keys():
                if head_key.endswith("lm_head.weight") and head_key not in ckpt_keys:
                    tied_head_fill[head_key] = embed_key

    report = linear(
        [checkpoint],
        [1.0],
        out,
        template=template,
        missing="template",
        dtype=dtype,
        overwrite=overwrite,
        rounding=rounding,
        seed=seed,
        on_tensor=on_tensor,
    )
    if tied_head_fill:
        out_path = Path(report.out)
        out_dtype = _parse_dtype(dtype)
        for shard, shard_names in tpl.shards().items():
            hits = [k for k in shard_names if k in tied_head_fill]
            if not hits:
                continue
            shard_file = out_path / shard
            tensors = {}
            with safe_open(str(shard_file), framework="pt", device="cpu") as f:
                for k in f.keys():
                    tensors[k] = f.get_tensor(k)
            for head_key in hits:
                embed_key = tied_head_fill[head_key]
                src_t = ckpt.tensor(embed_key)
                target_dtype = out_dtype or tensors[head_key].dtype
                if src_t.dtype != target_dtype and src_t.is_floating_point():
                    src_t = cast_tensor(src_t, target_dtype, rounding, seed, embed_key)
                tensors[head_key] = src_t.contiguous()
            save_file(tensors, str(shard_file), metadata={"format": "pt"})
        report.from_template -= len(tied_head_fill)
        filled = {"from_template": report.from_template, "tied_head_from_embedding": sorted(tied_head_fill)}
        return _relabel(report, "materialize", filled)
    return _relabel(report, "materialize")


def _relabel(report: MergeReport, method: str, extra: dict | None = None) -> MergeReport:
    report.method = method
    path = Path(report.out) / "merge_config.json"
    data = json.loads(path.read_text())
    data["method"] = method
    data.update(extra or {})
    path.write_text(json.dumps(data, indent=2))
    return report


# ------------------------------------------------------------------ CLI


def _model_weights(specs: list[str]) -> tuple[list[str], list[float]]:
    models, weights = [], []
    for s in specs:
        path, sep, w = s.rpartition(":")
        try:
            if not sep:
                raise ValueError
            weights.append(float(w))
            models.append(path)
        except ValueError:
            raise MergeError(f"expected MODEL:WEIGHT, got {s!r}") from None
    return models, weights


def _delta_specs(specs: list[str]) -> list[tuple[str, str, float]]:
    out = []
    for s in specs:
        rest, sep2, w = s.rpartition(":")
        start, sep1, end = rest.rpartition(":")
        try:
            if not (sep1 and sep2 and start and end):
                raise ValueError
            out.append((start, end, float(w)))
        except ValueError:
            raise MergeError(f"expected START:END:WEIGHT, got {s!r}") from None
    return out


def _pair_specs(specs: list[str]) -> tuple[list[tuple[str, str]], list[str]]:
    pairs, labels = [], []
    for i, s in enumerate(specs):
        # Optional LABEL=START:END
        if "=" in s:
            label, _, rest = s.partition("=")
        else:
            label, rest = f"d{i}", s
        start, sep, end = rest.rpartition(":")
        if not (sep and start and end):
            raise MergeError(f"expected [LABEL=]START:END, got {s!r}")
        pairs.append((start, end))
        labels.append(label)
    return pairs, labels


# what an error calls an argument of the Python API -> the option of the subcommands that have it
OPTIONS = {
    "overwrite=True": ("overwrite", "--overwrite"),
    "missing='template'": ("missing", "--missing template"),
    "missing='intersect'": ("missing", "--missing intersect"),
    "unnormalized=True": ("unnormalized", "--unnormalized"),
    "pass group_size": ("group_size", "pass --group-size"),
    "extra='drop'": ("cmd", "from Python, extra='drop'"),
}


def _fail(a, error: MergeError) -> int:
    text = str(error)
    for argument, (attribute, option) in OPTIONS.items():
        if hasattr(a, attribute):
            text = text.replace(argument, option)
    print(f"pgs merge: error: {text}", file=sys.stderr)
    return 1


@contextmanager
def _progress(console: terminal.Console) -> Iterator[OnTensor]:
    """Shows the calls of an OnTensor callback, one bar after the other."""
    with ExitStack() as bars:
        update, shown = None, None

        def on_tensor(what: str, done: int, total: int) -> None:
            nonlocal update, shown
            if what != shown:
                bars.close()
                update, shown = bars.enter_context(terminal.progress(console, what, total, "tensors")), what
            update(done)

        yield on_tensor


def _merge(a, run: Callable[[OnTensor], MergeReport]) -> int:
    """Runs a merge that writes `a.out` and prints its report."""
    console = terminal.make_console()
    terminal.title(console, f"pgs merge {a.cmd}", a.out)
    if facts := terminal.log_facts(console):
        terminal.facts(console, facts)
    console.print()
    started, writing = time.monotonic(), False
    try:
        with _progress(console) as show:

            def on_tensor(*state) -> None:
                nonlocal writing
                writing = True
                show(*state)

            report = run(on_tensor)
    except BaseException as e:
        if writing and not (Path(a.out) / "merge_config.json").exists():
            print(f"pgs merge: stopped while writing {a.out}: it is incomplete", file=sys.stderr)
        if isinstance(e, MergeError):
            return _fail(a, e)
        raise
    if not terminal.is_live(console):
        console.print()
    _print_merge(console, a, report, time.monotonic() - started)
    return 0


def _print_merge(console: terminal.Console, a, report: MergeReport, seconds: float) -> None:
    out = Path(report.out)
    config = json.loads((out / "merge_config.json").read_text())
    files = list(out.glob("*.safetensors"))
    size = sum(f.stat().st_size for f in files) / 1e9
    rounding = f"{report.rounding} rounding" + (f" (seed {report.seed})" if report.rounding == "stochastic" else "")
    written = (
        f"{terminal.count(report.tensors, 'tensor')} in {terminal.count(len(files), 'weight file')}, "
        f"{size:.2f} GB on disk, {report.dtype or 'dtype of the template'}"
    )
    rows = [*_source_facts(config), ("Template", report.template)]
    rows.append(("Written", f"{written}, {rounding}, {terminal.took(seconds)}"))
    rows += _method_facts(config)
    survival = {k: v for k, v in (report.edit_survival or {}).items() if v is not None}
    if "projection" in survival:
        edit = f"projection {survival['projection']:.3f}, norm ratio {survival['norm_ratio']:.3f}, "
        edit += f"{survival['changed_frac']:.1%} of elements changed"
        rows.append(("Edit", f"{edit}, against {report.sources[0]['model']}"))
    rows.append(("Details", str(out / "merge_config.json")))
    terminal.facts(console, rows)
    if survival.get("projection", 1) < 0.5 and getattr(a, "rounding", None) == "nearest":
        terminal.paragraph(console, "Less than half of the edit is in the saved weights. If the cast to 16 bits lost it, "
                           "--rounding stochastic keeps it in expectation.")  # fmt: skip
    elif (
        survival.get("norm_ratio", 1) > 1.15
        and survival.get("changed_frac", 0) > 0
        and getattr(a, "rounding", None) == "nearest"
    ):
        terminal.paragraph(
            console,
            f"Round-to-nearest to 16 bits inflated the edit norm (norm ratio {survival['norm_ratio']:.3f}): "
            "half-ULP ties in 1-ULP merges can amplify L2 by up to sqrt(2). "
            "Consider odd K >= 3 averaging (pgs merge consensus / soup) or --rounding stochastic.",
        )
    terminal.result(console, [f"OK: {report}"])
    if a.cmd == "materialize":  # the same weights as its source, which may not load without the template's
        return
    evaluate = "pgs eval --model {} --tasks gsm8k --k 4 --modes plain --out {}"
    commands = [
        evaluate.format(shlex.quote(report.sources[0]["model"]), "eval/source"),
        evaluate.format(shlex.quote(report.out), "eval/merged"),
        "pgs compare eval/source/gsm8k.plain.jsonl eval/merged/gsm8k.plain.jsonl",
    ]
    terminal.next_steps(console, [("compare it with its first source (use your own tasks):", commands)])


def _source_facts(config: dict) -> list[tuple[str, str]]:
    """The models that went into a merge, with the weights the user chose."""
    if "deltas" in config:  # transplant: the coefficients of its sources are not weights
        rows = [f"{d['weight']:g} x ({d['end']} - {d['start']})" for d in config["deltas"]]
        return [("Anchor", config["anchor"]), *zip(["Deltas"] + [""] * len(rows), rows)]
    weighted = config["method"] not in ("ram", "model_stock", "consensus", "materialize")
    rows = [f"{s['coef']:.4g}  {s['model']}" if weighted else s["model"] for s in config["sources"]]
    base = [("Base", config["base"])] if config["base"] else []
    return [*base, *zip(["Sources"] + [""] * len(rows), rows)]


def _method_facts(config: dict) -> list[tuple[str, str]]:
    """What a method records about itself in merge_config.json."""
    rows = []
    if config.get("tied_head_from_embedding"):
        names = ", ".join(config["tied_head_from_embedding"])
        rows.append(("Tied head", f"{names}: the checkpoint's embedding, not the template's tensor"))
    if config.get("t_min") is not None:
        t = f"mean {config['t_mean']:.4f}, min {config['t_min']:.4f}, max {config['t_max']:.4f} over the tensors"
        rows.append(("Step t", f"{t} (0 = the base, 1 = the mean of the models)"))
    if "unique_share" in config:
        changed = f"by one model {config['unique_share']:.2%}, by several {config['shared_share']:.2%}"
        rows.append(
            ("Changed", f"{changed}, by none {config['inactive_share']:.2%} of elements (eps {config['eps']:g})")
        )
    if "denoised_share" in config:
        thresh = (
            f"threshold {config['threshold']:g}"
            if config.get("threshold") is not None
            else f"ulp_scale {config['ulp_scale']:g}"
        )
        aligned = (
            f", {config['aligned_tensors']} mixed-dtype tensors aligned to coarse grid"
            if config.get("aligned_tensors")
            else ""
        )
        rows.append(
            (
                "Consensus",
                f"unchanged {config['unchanged_share']:.2%}, denoised {config['denoised_share']:.2%}, "
                f"preserved {config['preserved_share']:.2%} of elements ({thresh}{aligned})",
            )
        )
    if "transplanted_tensors" in config:
        text = f"{config['transplanted_tensors']} tensors with the deltas, {config['untouched_tensors']} left at the anchor"
        text += "".join(f", {k} {' '.join(config[k])}" for k in ("include", "exclude") if k in config)
        rows.append(("Tensors", text))
    if "ternary_tensors" in config:
        shares = (("conflict", "opposite signs"), ("support_split", "zero in some sources only"),
                  ("changed", "changed from the base"), ("zeros", "zero"))  # fmt: skip
        text = "".join(f", {label} {config[f'{k}_share']:.2%}" for k, label in shares if f"{k}_share" in config)
        state = "verified" if config.get("ternary_verified") else "not verified"
        rows.append(("Ternary", f"{config['ternary_tensors']} tensors, {state}{text}"))
    return rows


def _geometry_main(a) -> int:
    console = terminal.make_console(sys.stderr if a.json else None)
    try:
        pairs, labels = _pair_specs(a.pairs)
        terminal.title(console, "pgs merge geometry", terminal.count(len(pairs), "delta"))
        if started := terminal.log_facts(console):
            terminal.facts(console, started)
        console.print()
        with _progress(console) as on_tensor:
            res = delta_geometry(
                pairs,
                eps=a.eps,
                labels=labels,
                by_module=a.by_module,
                missing=a.missing,
                dtype=a.dtype,
                on_tensor=on_tensor,
            )
    except MergeError as e:
        return _fail(a, e)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        _print_geometry(res)
    return 0


def _print_geometry(res: dict) -> None:
    console = terminal.make_console()
    if not terminal.is_live(console):
        console.print()
    dtype_note = f", dtype {res['dtype']}" if res.get("dtype") else ""
    changed = f"{res['changed_tensors']} of {res['tensors']} tensors changed (eps {res['eps']:g}{dtype_note})"
    terminal.paragraph(console, changed, style=terminal.NAME)
    has_ulp1 = any(d.get("ulp1_share") is not None for d in res["deltas"])
    columns = [("delta", "left"), ("l2", "right"), ("rms", "right"), ("active", "right")]
    if has_ulp1:
        columns.append(("ulp1", "right"))
    columns.append(("from -> to", "left"))
    rows = [
        (
            d["label"],
            f"{d['l2_norm']:.4f}",
            f"{d['rms']:.6f}",
            f"{d['active_share']:.2%}",
            *((f"{d['ulp1_share']:.1%}" if d.get("ulp1_share") is not None else "-",) if has_ulp1 else ()),
            f"{d['start']} -> {d['end']}",
        )
        for d in res["deltas"]
    ]
    terminal.table(console, columns, rows)
    if not res.get("dtype"):
        mixed = [d for d in res["deltas"] if d.get("dtype_mismatches")]
        if mixed:
            parts = [f"{d['label']} ({', '.join(d['mixed_dtypes'])}, {d['dtype_mismatches']} tensors)" for d in mixed]
            terminal.paragraph(
                console,
                "Warning: mixed storage dtypes in "
                + "; ".join(parts)
                + ". Raw L2, cosine, and module energy include cast rounding noise; "
                "re-run with --dtype common (or --dtype bf16) for the shared-grid training delta.",
            )
    labels = [d["label"] for d in res["deltas"]]
    square = [("", "left"), *((label, "right") for label in labels)]
    terminal.heading(console, "Cosine")
    terminal.table(console, square, [[label, *row] for label, row in zip(labels, _cosines(res["cosine"]))])
    if len(labels) > 1 and "sign_agreement" in res:
        terminal.heading(console, "Sign agreement, on elements active in both")
        rows = [["-" if x is None else f"{x:.4f}" for x in row] for row in res["sign_agreement"]]
        terminal.table(console, square, [[label, *row] for label, row in zip(labels, rows)])
    if "by_module" in res:
        terminal.heading(console, "By module")
        mod_ulp1 = any(d.get("ulp1_share") is not None for info in res["by_module"].values() for d in info["deltas"])
        rows = [
            (
                kind,
                f"{info['elements']:,}",
                d["label"],
                f"{d['l2_norm']:.4f}",
                f"{d['energy_share']:.1%}",
                f"{d['rms']:.6f}",
                f"{d['active_share']:.2%}",
                *((f"{d['ulp1_share']:.1%}" if d.get("ulp1_share") is not None else "-",) if mod_ulp1 else ()),
            )
            for kind, info in res["by_module"].items()
            for d in info["deltas"]
        ]
        names = [("module", "left"), ("parameters", "right"), ("delta", "left")]
        names += [(name, "right") for name in ("l2", "energy", "rms", "active", *(("ulp1",) if mod_ulp1 else ()))]
        terminal.table(console, names, rows)
        rows = [
            [kind, label, *row]
            for kind, info in res["by_module"].items()
            for label, row in zip(labels, _cosines(info.get("cosine", [])))
        ]
        if len(labels) > 1 and rows:
            terminal.heading(console, "Cosine by module")
            terminal.table(console, [("module", "left"), ("delta", "left"), *square[1:]], rows)


def _cosines(matrix: list[list[float]]) -> list[list[str]]:
    """A delta of norm 0 has no direction: its row and column hold 0, on the diagonal too, and are shown as "-"."""
    return [
        [f"{x:.4f}" if matrix[i][i] and matrix[j][j] else "-" for j, x in enumerate(row)]
        for i, row in enumerate(matrix)
    ]


def _search_main(a) -> int:
    console = terminal.make_console(sys.stderr if a.json else None)
    terminal.title(console, "pgs merge search", f"{len(a.models)} models, highest {a.metric}")
    if facts := terminal.log_facts(console):
        terminal.facts(console, facts)
    columns = [("#", 5, "left"), (a.metric, max(len(a.metric), 8), "right"), ("time", 7, "right")]
    table, log = terminal.Rows(console, [*columns, ("candidate", None, "left")]), not terminal.is_live(console)
    console.print()
    if not log:
        table.header()
    last = time.monotonic()

    def on_result(position: str, candidate: dict[str, Any]) -> None:
        nonlocal last
        now = time.monotonic()
        others = "".join(f"  {k}={v:g}" for k, v in candidate["metrics"].items() if k != a.metric)
        score = f"{candidate['primary_score']:.4f}"
        if log:  # the table with all of them comes at the end
            said = f"{candidate['name']}: {a.metric} {score}{others}, after {terminal.took(now - last)}"
            terminal.timed(console, position, said)
        else:
            table.row(position, score, terminal.took(now - last), candidate["name"] + others)
        last = now

    try:
        res = merge_search(
            a.models,
            _eval_cmd_runner(a.eval_cmd),
            anchor=a.anchor,
            lambdas=[float(x) for x in a.lambdas.split(",") if x.strip()],
            exclude_blocks=[()] + [(b.strip(),) for b in a.exclude_blocks.split(",") if b.strip()],
            primary_metric=a.metric,
            pareto_metrics=[x.strip() for x in a.pareto.split(",") if x.strip()],
            best_out=a.out,
            dtype=a.dtype,
            rounding=a.rounding,
            seed=a.seed,
            overwrite=a.overwrite,
            step=lambda position, what: terminal.activity(console, position, what),
            on_result=on_result,
        )
    except MergeError as e:
        return _fail(a, e)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        _print_search(res, a.out)
    return 0


def _print_search(res: dict[str, Any], out: str | None) -> None:
    console, metric = terminal.make_console(), res["primary_metric"]
    terminal.heading(console, "Candidates, best first")
    candidates = res["candidates"]
    others = list(dict.fromkeys(k for c in candidates for k in c["metrics"] if k != metric))
    paired = any(c["paired_vs_base"] for c in candidates)
    front = len(res["pareto_metrics"]) > 1  # on one metric it is the best score again
    columns = [("candidate", "left"), (metric, "right")]
    columns += [("vs base [95% CI]", "right"), ("p", "right"), ("items", "right")] if paired else []
    columns += [(k, "right") for k in others]
    columns += [("", "left")] if front else []
    rows = []
    for c in candidates:
        row = [c["name"], f"{c['primary_score']:.4f}"]
        if paired:
            p = c["paired_vs_base"]
            interval = f"{p['diff']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}]" if p else "-"
            row += [interval, f"{p['p']:.4f}", f"{p['n']:g}"] if p else ["-", "-", "-"]
        row += [f"{c['metrics'][k]:g}" if k in c["metrics"] else "-" for k in others]
        rows.append(row + ["on the Pareto front" if c["pareto"] else ""] * front)
    terminal.table(console, columns, rows)
    if front:
        terminal.note(console, f"Pareto front over {', '.join(res['pareto_metrics'])} (higher is better)")
    best = f"winner: {res['winner']}, {metric} {res['winner_score']:.4f}"
    if candidates[0]["spec"]["op"] in ("baseline", "endpoint"):
        best += ". It is one of the input models: no merge scored higher"
    if res["best_out"]:
        found = [f"OK: {best}. Written to {res['best_out']}"]
    elif out:
        found = [f"WARNING: {best}. Nothing was written to {out}: no candidate has a valid score."]
    else:
        found = [f"OK: {best}. Not written: -o OUT writes the winner."]
    terminal.result(console, found)


def _ternary_main(a) -> int:
    from palingenesis.qat.merge import check_ternary, merge_ternary

    try:
        if a.check:
            with _progress(terminal.make_console(sys.stderr)) as on_tensor:
                result = check_ternary(a.check, on_tensor=on_tensor)
            print(json.dumps(result, indent=2))
            return 0 if result["ok"] else 1
        if not a.out or len(a.models) < 2:
            raise MergeError("ternary: at least two models and -o OUT (or --check MODEL)")
        if all(":" in m and m.rpartition(":")[2].replace(".", "", 1).isdigit() for m in a.models):
            models, weights = _model_weights(a.models)
        else:
            models, weights = a.models, None
    except MergeError as e:
        return _fail(a, e)
    return _merge(
        a,
        lambda on_tensor: merge_ternary(
            models,
            a.out,
            method=a.method,
            weights=weights,
            base=a.base,
            group_size=a.group_size,
            scale=a.scale,
            tie=a.tie,
            min_share=a.min_share,
            density=a.density,
            lam=a.lam,
            min_agree=a.min_agree,
            refit=not a.no_refit,
            dtype=a.dtype,
            overwrite=a.overwrite,
            on_tensor=on_tensor,
        ),
    )


def _pareto_indices(rows: list[dict[str, Any]], metric_keys: list[str]) -> set[int]:
    """Return indices of rows not strictly dominated on `metric_keys` (higher is better)."""
    if not rows or not metric_keys:
        return set(range(len(rows)))

    def _val(row: dict[str, Any], key: str) -> float:
        v = row["metrics"].get(key, float("-inf"))
        return float(v) if isinstance(v, (int, float)) and not math.isnan(float(v)) else float("-inf")

    pareto: set[int] = set()
    for i, a in enumerate(rows):
        dominated = False
        for j, b in enumerate(rows):
            if i == j:
                continue
            if all(_val(b, k) >= _val(a, k) for k in metric_keys) and any(_val(b, k) > _val(a, k) for k in metric_keys):
                dominated = True
                break
        if not dominated:
            pareto.add(i)
    return pareto


def merge_search(
    models: Sequence[str | Path],
    evaluator: Callable[[Path], float | dict[str, Any]],
    *,
    anchor: str | Path | None = None,
    lambdas: Sequence[float] = (0.25, 0.5, 0.75),
    exclude_blocks: Sequence[Sequence[str]] = ((), ("embed_head",)),
    primary_metric: str = "score",
    pareto_metrics: Sequence[str] = (),
    best_out: str | Path | None = None,
    work_dir: str | Path | None = None,
    keep_all: bool = False,
    dtype: str | None = None,
    rounding: str = "nearest",
    seed: int = 0,
    overwrite: bool = False,
    step: Callable[[str, str], AbstractContextManager] | None = None,
    on_result: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Sweep soups, scalar interpolations, and block-excluded transplants over `models`, scoring each via `evaluator`.

    Memory/disk-efficient: builds one candidate checkpoint at a time via streaming safetensors merge and deletes
    temporary candidates immediately after evaluation (unless `keep_all=True`), copying only the winning merge to
    `best_out`. When `evaluator` returns a dict containing per-item `"scores": list[float]`, computes paired
    bootstrap 95% CIs (`evalstats.paired_bootstrap`) against the anchor/first model.
    `step(position, what)` is entered around each merge and each evaluation (position: "2/6"); `on_result(position,
    candidate)` gets each candidate once it is scored.
    """
    from palingenesis.evalstats import paired_bootstrap

    step = step or (lambda position, what: nullcontext())

    if len(models) < 2:
        raise MergeError("merge_search needs at least two checkpoints")
    model_paths = [Path(m) for m in models]
    anchor_path = Path(anchor) if anchor is not None else model_paths[0]
    if best_out is not None:
        dest_check = Path(best_out)
        dest_resolved = dest_check.resolve()
        for src in [*model_paths, anchor_path]:
            src_resolved = src.resolve()
            if src_resolved == dest_resolved or dest_resolved in src_resolved.parents:
                raise MergeError(
                    f"best_out {dest_check} is (or contains) input checkpoint {src}: write the result to another directory"
                )
        if dest_check.exists() and not overwrite:
            raise MergeError(f"{dest_check} already exists (pass --overwrite)")
    tmp_ctx = tempfile.TemporaryDirectory(prefix="pgs_merge_search_") if work_dir is None else None
    root = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)

    specs: list[tuple[str, dict[str, Any], Callable[[Path], Any]]] = []
    specs.append((f"base:{anchor_path.name}", {"op": "baseline", "path": str(anchor_path)}, lambda _p: None))
    for idx, mp in enumerate(model_paths):
        if mp != anchor_path:
            specs.append((f"model_{idx}:{mp.name}", {"op": "endpoint", "path": str(mp)}, lambda _p, _m=mp: None))

    specs.append(
        (
            "soup_equal",
            {"op": "soup", "models": [str(m) for m in model_paths]},
            lambda out: soup(model_paths, out, dtype=dtype, rounding=rounding, seed=seed, overwrite=True),
        )
    )
    if len(model_paths) == 2:
        a, b = model_paths
        for lam in lambdas:
            if abs(lam - 0.5) < 1e-9:
                continue
            specs.append(
                (
                    f"interp_{lam:g}",
                    {"op": "interpolate", "start": str(a), "end": str(b), "lam": float(lam)},
                    lambda out, _lam=lam: interpolate(
                        a, b, float(_lam), out, dtype=dtype, rounding=rounding, seed=seed, overwrite=True
                    ),
                )
            )
    for mp in model_paths:
        if mp == anchor_path:
            continue
        for ex in exclude_blocks:
            ex_tuple = tuple(ex)
            if not ex_tuple:
                continue
            tag = "+".join(ex_tuple)
            specs.append(
                (
                    f"transplant_{mp.name}_no_{tag}",
                    {"op": "transplant", "anchor": str(anchor_path), "end": str(mp), "exclude": list(ex_tuple)},
                    lambda out, _mp=mp, _ex=ex_tuple: transplant(
                        anchor_path,
                        [(anchor_path, _mp, 1.0)],
                        out,
                        exclude=_ex,
                        dtype=dtype,
                        rounding=rounding,
                        seed=seed,
                        overwrite=True,
                    ),
                )
            )

    results: list[dict[str, Any]] = []
    baseline_scores: list[float] | None = None
    best_idx = -1
    best_val = float("-inf")
    best_builder: Callable[[Path], Any] | None = None
    best_existing_path: Path | None = None

    try:
        for idx, (name, meta, build_fn) in enumerate(specs):
            position = f"{idx + 1}/{len(specs)}"
            is_existing = meta["op"] in ("baseline", "endpoint")
            cand_dir = Path(meta["path"]) if is_existing else root / f"cand_{idx:02d}"
            if not is_existing:
                if cand_dir.exists():
                    shutil.rmtree(cand_dir)
                with step(position, f"merging {name}"):
                    build_fn(cand_dir)
            with step(position, f"evaluating {name}"):
                raw = evaluator(cand_dir)
            item_scores: list[float] | None = None
            if isinstance(raw, (int, float)):
                metrics = {primary_metric: float(raw)}
            elif isinstance(raw, dict):
                raw_scores = raw.get("scores")
                if isinstance(raw_scores, list) and raw_scores:
                    item_scores = [float(x) for x in raw_scores]
                metrics = {k: float(v) for k, v in raw.items() if k != "scores" and isinstance(v, (int, float))}
                if primary_metric not in metrics and item_scores:
                    metrics[primary_metric] = sum(item_scores) / len(item_scores)
            else:
                raise MergeError(f"evaluator returned {type(raw).__name__}; expected float or dict")

            if idx == 0 and item_scores is not None:
                baseline_scores = item_scores
            paired = None
            if (
                baseline_scores is not None
                and item_scores is not None
                and len(item_scores) == len(baseline_scores)
                and idx > 0
            ):
                paired = paired_bootstrap(baseline_scores, item_scores, seed=seed)

            if primary_metric not in metrics:
                raise MergeError(
                    f"evaluator output for {name!r} is missing primary_metric {primary_metric!r} "
                    f"(got keys: {sorted(metrics)})"
                )
            score_val = float(metrics[primary_metric])
            rank_score = float("-inf") if math.isnan(score_val) else score_val
            results.append(
                {
                    "name": name,
                    "spec": meta,
                    "metrics": metrics,
                    "primary_score": score_val,
                    "paired_vs_base": paired,
                }
            )
            if on_result is not None:
                on_result(position, results[-1])
            if rank_score > best_val:
                best_val = rank_score
                best_idx = idx
                best_builder = None if is_existing else build_fn
                best_existing_path = cand_dir if is_existing else None

            if not is_existing and not keep_all and cand_dir.exists():
                shutil.rmtree(cand_dir)

        winner_out = None
        if best_out is not None and best_idx >= 0:
            dest = Path(best_out)
            dest.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=".merge_search_stage_", dir=str(dest.parent)))
            try:
                with step("", f"writing {specs[best_idx][0]} to {dest}"):
                    if best_builder is not None:
                        best_builder(staging)
                    elif best_existing_path is not None:
                        shutil.rmtree(staging)
                        shutil.copytree(best_existing_path, staging)
                if dest.exists():
                    if not overwrite:
                        raise MergeError(f"{dest} already exists (pass --overwrite)")
                    shutil.rmtree(dest)
                staging.rename(dest)
            except Exception:
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
                raise
            winner_out = str(dest)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    p_keys = list(pareto_metrics) if pareto_metrics else [primary_metric]
    pareto_set = _pareto_indices(results, p_keys)
    for i, r in enumerate(results):
        r["pareto"] = i in pareto_set
    ranked = sorted(
        results,
        key=lambda r: float("-inf") if math.isnan(r["primary_score"]) else r["primary_score"],
        reverse=True,
    )
    return {
        "primary_metric": primary_metric,
        "pareto_metrics": p_keys,
        "winner": ranked[0]["name"] if ranked else None,
        "winner_score": ranked[0]["primary_score"] if ranked else None,
        "best_out": winner_out,
        "candidates": ranked,
    }


def _eval_cmd_runner(cmd_template: str) -> Callable[[Path], float | dict[str, Any]]:
    def _run(model_path: Path) -> float | dict[str, Any]:
        cmd = cmd_template.replace("{model}", str(model_path))
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise MergeError(f"eval-cmd failed (exit {proc.returncode}): {proc.stderr.strip()[:400]}")
        out = proc.stdout.strip()
        for line in reversed(out.splitlines()):
            s = line.strip()
            if not s:
                continue
            try:
                parsed = json.loads(s)
                if isinstance(parsed, (int, float)):
                    return float(parsed)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                try:
                    return float(s)
                except ValueError:
                    continue
        raise MergeError(f"eval-cmd produced no parseable JSON or float on stdout: {out[-200:]!r}")

    return _run


def main(argv: list[str] | None = None) -> int:
    ap = Parser(prog="pgs merge", description="weight-space merging of checkpoints (palingenesis.merge)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, template=True):
        p.add_argument("-o", "--out", required=True, help="output directory")
        if template:
            p.add_argument(
                "--template", default=None, help="model whose tensor set, layout, dtype and files the output takes"
            )
            p.add_argument(
                "--missing",
                choices=("error", "template"),
                default="error",
                help="a tensor some source lacks: error, or copy the template's",
            )
        p.add_argument(
            "--dtype", choices=("bf16", "fp16", "fp32"), default=None, help="output dtype (default: the template's)"
        )
        p.add_argument(
            "--rounding",
            choices=ROUNDINGS,
            default="nearest",
            help="cast of the float32 result: stochastic keeps edits below one ulp of bf16 sources in expectation",
        )
        p.add_argument("--seed", type=int, default=0, help="seed of stochastic rounding (per tensor: seed + name)")
        p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("interpolate", help="start + lam (end - start)")
    p.add_argument("start")
    p.add_argument("end")
    p.add_argument("--lam", type=float, required=True, help="how far from start to end: 0 is start, 1 is end")
    common(p)
    p = sub.add_parser("linear", help="sum_i a_i W_i (MODEL:WEIGHT ..., weights sum to 1)")
    p.add_argument("models", nargs="+", metavar="MODEL:WEIGHT")
    p.add_argument("--unnormalized", action="store_true", help="allow weights that do not sum to 1")
    common(p)
    p = sub.add_parser("soup", help="mean of the models")
    p.add_argument("models", nargs="+")
    common(p)
    p = sub.add_parser("task-arithmetic", help="base + sum_i l_i (W_i - base) (MODEL:WEIGHT ...)")
    p.add_argument("--base", required=True, help="the model the others were trained from")
    p.add_argument("models", nargs="+", metavar="MODEL:WEIGHT")
    common(p)
    p = sub.add_parser("transplant", help="anchor + sum_i l_i (end_i - start_i) (START:END:WEIGHT ...)")
    p.add_argument("--anchor", required=True, help="the model the differences are added to")
    p.add_argument("deltas", nargs="+", metavar="START:END:WEIGHT")
    p.add_argument(
        "--include",
        action="append",
        default=None,
        help="restrict transplant to module bucket or substring (repeatable)",
    )
    p.add_argument(
        "--exclude", action="append", default=None, help="leave module bucket or substring at anchor (repeatable)"
    )
    common(p)
    p = sub.add_parser("geometry", help="streaming float64 norms, active share and cosine matrix of [LABEL=]START:END")
    p.add_argument("pairs", nargs="+", metavar="[LABEL=]START:END")
    p.add_argument("--eps", type=float, default=1e-5, help="|end - start| above this counts as active")
    p.add_argument(
        "--by-module", action="store_true", help="break down norms, energy share and cosines by functional block"
    )
    p.add_argument(
        "--missing",
        choices=("error", "intersect"),
        default="error",
        help="differing tensor sets: error, or intersect common tensors",
    )
    p.add_argument(
        "--dtype",
        choices=("common", "bf16", "fp16", "fp32"),
        default=None,
        help="align tensors before diffing: common (coarser dtype per pair) or an explicit dtype",
    )
    p.add_argument("--json", action="store_true", help="emit JSON")
    p = sub.add_parser("model-stock", help="base + t (mean_i W_i - base), t per tensor from task-vector agreement")
    p.add_argument("--base", required=True, help="the model the others were trained from")
    p.add_argument("models", nargs="+")
    p.add_argument("--filter-wise", action="store_true", help="one t per output row instead of per tensor")
    common(p)
    p = sub.add_parser("ram", help="per element: one model's change kept whole, several models' changes averaged")
    p.add_argument("--base", required=True, help="the model the others were trained from")
    p.add_argument("models", nargs="+")
    p.add_argument("--eps", type=float, default=1e-5, help="|W_i - base| above this counts as a change")
    common(p)
    p = sub.add_parser(
        "consensus",
        help="median-anchored denoising of >= 3 checkpoints (snap sub-ULP jitter, keep consensus and large moves)",
    )
    p.add_argument("models", nargs="+", help="three or more checkpoints to combine")
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="absolute deviation kept instead of snapped to the median (default: auto ULP)",
    )
    p.add_argument(
        "--ulp-scale",
        type=float,
        default=1.0,
        help="multiplier on the auto ULP threshold when --threshold is unset",
    )
    common(p)
    p = sub.add_parser("ternary", help="merge ternary models into a ternary model (palingenesis.qat.merge)")
    p.add_argument("models", nargs="*", metavar="MODEL[:WEIGHT]")
    p.add_argument(
        "--method",
        choices=("requantize", "vote", "ties", "consensus"),
        default="vote",
        help="how the ternary codes are combined",
    )
    p.add_argument("--base", default=None, help="the shared start: required by consensus, optional for ties")
    p.add_argument("--group-size", type=int, default=None, help="default: the models' ternary_config.json")
    p.add_argument("--scale", default=None, help="scale scheme of re-ternarisation (default: the models')")
    p.add_argument("--tie", choices=("zero", "sign"), default="zero", help="vote: a sign that ties with zero")
    p.add_argument("--min-share", type=float, default=0.0, help="vote: weight share a sign needs to be kept")
    p.add_argument("--density", type=float, default=1.0, help="ties: share of each tensor kept before the election")
    p.add_argument("--lam", type=float, default=1.0, help="ties with --base: base + lam * merged change")
    p.add_argument("--min-agree", type=float, default=0.0, help="consensus: weight share that must back a change")
    p.add_argument("--no-refit", action="store_true", help="mean of the sources' scales instead of a least-squares fit")
    p.add_argument(
        "--check", metavar="MODEL", default=None, help="only verify that MODEL's ternary tensors are ternary"
    )
    p.add_argument("-o", "--out", default=None)
    p.add_argument(
        "--dtype", choices=("bf16", "fp16", "fp32"), default=None, help="of the output (default: the template's)"
    )
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("materialize", help="complete a partial checkpoint from a full export")
    p.add_argument("checkpoint")
    p.add_argument("--template", required=True, help="a full export that gives the missing tensors and the other files")
    common(p, template=False)
    p = sub.add_parser(
        "search", help="sweep soups, interpolations, and block-excluded transplants against an eval command"
    )
    p.add_argument("models", nargs="+", help="two or more checkpoint directories")
    p.add_argument(
        "--eval-cmd", required=True, help="shell command with {model} placeholder printing JSON dict or float"
    )
    p.add_argument(
        "--anchor", default=None, help="anchor checkpoint for block-excluded transplants (default: first model)"
    )
    p.add_argument(
        "--lambdas", default="0.25,0.5,0.75", help="comma-separated interpolation weights for 2-model sweeps"
    )
    p.add_argument(
        "--exclude-blocks", default="embed_head", help="comma-separated module blocks to test excluding (empty = off)"
    )
    p.add_argument("--metric", default="score", help="primary metric key to maximize")
    p.add_argument("--pareto", default="", help="comma-separated metric keys for Pareto frontier tagging")
    p.add_argument("-o", "--out", default=None, help="optional output directory to write the winning merge")
    p.add_argument(
        "--dtype", choices=("bf16", "fp16", "fp32"), default=None, help="of the output (default: the template's)"
    )
    p.add_argument(
        "--rounding",
        choices=ROUNDINGS,
        default="nearest",
        help="how the merged weights are rounded to the output's dtype",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv if argv is not None else sys.argv[1:])
    if a.cmd == "ternary":
        return _ternary_main(a)
    if a.cmd == "search":
        return _search_main(a)
    if a.cmd == "geometry":
        return _geometry_main(a)
    kw = {"dtype": a.dtype, "overwrite": a.overwrite, "rounding": a.rounding, "seed": a.seed}
    if a.cmd != "materialize":
        kw.update(template=a.template, missing=a.missing)
    return _merge(a, lambda on_tensor: _run(a, {**kw, "on_tensor": on_tensor}))


def _run(a, kw: dict) -> MergeReport:
    if a.cmd == "interpolate":
        return interpolate(a.start, a.end, a.lam, a.out, **kw)
    if a.cmd == "linear":
        models, weights = _model_weights(a.models)
        return linear(models, weights, a.out, unnormalized=a.unnormalized, **kw)
    if a.cmd == "soup":
        return soup(a.models, a.out, **kw)
    if a.cmd == "task-arithmetic":
        models, weights = _model_weights(a.models)
        return task_arithmetic(a.base, models, weights, a.out, **kw)
    if a.cmd == "transplant":
        return transplant(a.anchor, _delta_specs(a.deltas), a.out, include=a.include, exclude=a.exclude, **kw)
    if a.cmd == "ram":
        return ram(a.base, a.models, a.out, eps=a.eps, **kw)
    if a.cmd == "consensus":
        return consensus(a.models, a.out, threshold=a.threshold, ulp_scale=a.ulp_scale, **kw)
    if a.cmd == "model-stock":
        return model_stock(a.base, a.models, a.out, filter_wise=a.filter_wise, **kw)
    return materialize(a.checkpoint, a.template, a.out, **kw)


if __name__ == "__main__":
    raise SystemExit(main())
