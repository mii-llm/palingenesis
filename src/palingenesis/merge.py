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
    delta_geometry(pairs, eps=1e-5)              streaming float64 norms, active share (|d| > eps), pairwise cosine and
                                                 joint-active sign agreement across (start, end) task vectors before merging
                                                 (McClendon 2026, arXiv 2607.16062; Yuan et al. 2026, arXiv 2601.13572)
    model_stock(base, models, out)               w = base + t (mean_i W_i - base), t per tensor from the mean pairwise
                                                 cosine c of the task vectors W_i - base: t = k c / (1 + (k - 1) c)
                                                 (Model Stock, Jang et al. 2024, arXiv 2403.19522; mergekit model_stock)
    ram(base, models, out)                       per element: a change made by one model only is kept whole, a change made
                                                 by several is averaged over them (|W_i - base| > eps counts as a change)
                                                 (RAM, Yuan et al. 2026, arXiv 2601.13572: RL task vectors are sparse)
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
rounding to a 16-bit dtype a projection below 0.5 is logged as a warning.

    pgs merge interpolate <start> <end> --lam 0.3 -o out/
    pgs merge linear A:0.7 B:0.3 -o out/
    pgs merge soup A B C -o out/
    pgs merge task-arithmetic --base Qwen/Qwen3.5-0.8B agent:1 expert:0.3 -o out/
    pgs merge transplant --anchor runs/a runs/a:runs/b:0.8 runs/p:runs/c:0.35 -o out/
    pgs merge geometry runs/p:runs/a runs/p:runs/c runs/a:runs/b [--eps 1e-5] [--json]
    pgs merge model-stock --base runs/start runs/a runs/b runs/c -o out/
    pgs merge ram --base runs/start runs/agent runs/web -o out/
    pgs merge ternary runs/a/final runs/b/final runs/c/final --method vote -o out/
    pgs merge materialize runs/x/step-200/model --template runs/x/final -o out/
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from palingenesis.precision import ROUNDINGS, SR_DTYPES, SurvivalMeter, cast_tensor

logger = logging.getLogger(__name__)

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


def _parse_dtype(dtype) -> torch.dtype | None:
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    if str(dtype) not in DTYPES:
        raise MergeError(f"unknown dtype {dtype!r}; one of {sorted(set(DTYPES))}")
    return DTYPES[str(dtype)]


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
) -> MergeReport:
    """out = base + sum_i c_i (W_i - base) when base is given, else sum_i c_i W_i; tensor set and layout = template's.
    per_tensor(name, base or None, [W_i]) -> merged float32 tensor replaces the fixed-coefficient sum.
    rounding: how the float32 result is cast to the output dtype ("nearest" or "stochastic", per-tensor seed from
    `seed` and the name); template copies are cast the same way."""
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
    narrow_nearest = rounding == "nearest"
    total_size = 0
    index: dict[str, str] = {}
    for shard, shard_names in template.shards().items():
        tensors: dict[str, torch.Tensor] = {}
        for name in shard_names:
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
                narrow_nearest = narrow_nearest and t.dtype in SR_DTYPES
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
    if any(tok in low for tok in ("linear_attn", "mamba", ".ssm.", "deltanet", ".gla.", "rwkv")):
        return "linear_attn"
    if any(tok in low for tok in ("self_attn", ".attn.", "attention")):
        return "self_attn"
    if any(tok in low for tok in (".mlp.", "feed_forward", ".ffn.", ".experts.", ".moe.", "shared_expert")):
        return "mlp"
    if "norm" in low or ".ln_" in low or low.startswith("ln_"):
        return "norm"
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
) -> dict:
    """Streaming float64 geometry of task vectors (end - start) across arbitrary checkpoint pairs.

    Computes per-delta L2 norm, RMS, active element share (|end - start| > eps), exact pairwise cosine similarity
    matrix, and sign-agreement share on jointly-active elements — the diagnostics that decide between interpolation /
    Model Stock (collinear), task arithmetic / transplant (near-orthogonal), and RAM (sparse-disjoint)
    (Ortiz-Jiménez et al. 2023, arXiv:2305.12827; McClendon 2026, arXiv:2607.16062; Yuan et al. 2026, arXiv:2601.13572).
    With `by_module=True`, breaks every metric down by architecture-agnostic functional block (`classify_module`),
    exposing e.g. embedding/LM-head drift vs. transformer-trunk drift in a single streaming pass.
    `missing`: "error" (default, require identical tensor key sets) or "intersect" (compare tensors present in every
    checkpoint, e.g. when one checkpoint materializes a tied `lm_head.weight` or drops vision weights).
    """
    if not pairs:
        raise MergeError("delta_geometry needs at least one (start, end) pair")
    if labels is not None and len(labels) != len(pairs):
        raise MergeError("labels must match pairs in length")
    if missing not in ("error", "intersect"):
        raise MergeError(f"missing must be 'error' or 'intersect', not {missing!r}")
    k = len(pairs)
    ck_pairs = [
        (s if isinstance(s, Checkpoint) else Checkpoint(s), e if isinstance(e, Checkpoint) else Checkpoint(e))
        for s, e in pairs
    ]
    names = labels or [f"d{i}" for i in range(k)]
    ref = ck_pairs[0][0]
    keys = ref.keys()
    common = set(keys)
    for s, e in ck_pairs:
        for ck in (s, e):
            ck_keys = set(ck.keys())
            if ck_keys != set(keys):
                if missing == "error":
                    raise MergeError(f"{ck.source}: tensor key set differs from {ref.source}")
                common &= ck_keys
    if missing == "intersect":
        keys = [k_name for k_name in keys if k_name in common]

    dots = [[0.0] * k for _ in range(k)]
    active = [0] * k
    joint_active = [[0] * k for _ in range(k)]
    joint_same = [[0] * k for _ in range(k)]
    n_float = 0
    n_changed = 0
    total_elems = 0
    mod_dots: dict[str, list[list[float]]] = {}
    mod_active: dict[str, list[int]] = {}
    mod_elems: dict[str, int] = {}

    for name in keys:
        t0 = ref.tensor(name)
        if not t0.is_floating_point():
            continue
        shape = list(t0.shape)
        mtype = classify_module(name) if by_module else ""
        if by_module and mtype not in mod_dots:
            mod_dots[mtype] = [[0.0] * k for _ in range(k)]
            mod_active[mtype] = [0] * k
            mod_elems[mtype] = 0
        deltas = []
        acts = []
        any_changed = False
        for i, (s, e) in enumerate(ck_pairs):
            if s.shape(name) != shape or e.shape(name) != shape:
                raise MergeError(f"tensor {name!r}: shape mismatch across geometry pairs")
            d = e.tensor(name).double() - s.tensor(name).double()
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

    result = {
        "tensors": n_float,
        "changed_tensors": n_changed,
        "elements": total_elems,
        "eps": eps,
        "deltas": [
            {
                "label": names[i],
                "start": ck_pairs[i][0].source,
                "end": ck_pairs[i][1].source,
                "l2_norm": round(norms[i], 6),
                "rms": round(norms[i] / math.sqrt(denom), 8),
                "active_share": round(active[i] / denom, 6),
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
    )
    total = max(sum(counts.values()), 1)
    return _relabel(report, "ram", {"eps": eps, **{f"{k}_share": round(v / total, 4) for k, v in counts.items()}})


def materialize(
    checkpoint: str | Path,
    template: str | Path,
    out: str | Path,
    *,
    dtype=None,
    overwrite: bool = False,
    rounding: str = "nearest",
    seed: int = 0,
) -> MergeReport:
    """A partial checkpoint (e.g. a text-only training save of a multimodal model) completed into a loadable model: its
    tensors, cast to the template's dtype, plus the template's other tensors and files."""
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
    )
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


def _format_geometry(res: dict) -> str:
    lines = [f"geometry: {res['changed_tensors']}/{res['tensors']} changed tensors (eps={res['eps']:g})"]
    for d in res["deltas"]:
        lines.append(
            f"  {d['label']:<12} l2={d['l2_norm']:.4f}  rms={d['rms']:.6f}  active={100 * d['active_share']:5.2f}%"
            f"  ({d['start']} -> {d['end']})"
        )
    labels = [d["label"] for d in res["deltas"]]
    lines.append("cosine:")
    lines.append("  " + " " * 12 + "".join(f"{lb:>10}" for lb in labels))
    for i, lb in enumerate(labels):
        lines.append("  " + f"{lb:<12}" + "".join(f"{res['cosine'][i][j]:>10.4f}" for j in range(len(labels))))
    if "by_module" in res:
        lines.append("by_module:")
        for mtype, info in res["by_module"].items():
            lines.append(f"  [{mtype}] ({info['elements']:,} params)")
            for d in info["deltas"]:
                lines.append(
                    f"    {d['label']:<12} l2={d['l2_norm']:.4f} ({100 * d['energy_share']:5.1f}%)"
                    f"  rms={d['rms']:.6f}  active={100 * d['active_share']:5.2f}%"
                )
    return "\n".join(lines)


def _ternary_main(a) -> int:
    import sys

    from palingenesis.qat.merge import check_ternary, merge_ternary

    try:
        if a.check:
            result = check_ternary(a.check)
            print(json.dumps(result, indent=2))
            return 0 if result["ok"] else 1
        if not a.out or len(a.models) < 2:
            raise MergeError("ternary: at least two models and -o OUT (or --check MODEL)")
        if all(":" in m and m.rpartition(":")[2].replace(".", "", 1).isdigit() for m in a.models):
            models, weights = _model_weights(a.models)
        else:
            models, weights = a.models, None
        report = merge_ternary(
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
        )
    except MergeError as e:
        print(f"pgs merge: {e}", file=sys.stderr)
        return 1
    print(report)
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(
        prog="pgs merge", description="weight-space merging of checkpoints (palingenesis.merge)"
    )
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
    p.add_argument("--lam", type=float, required=True)
    common(p)
    p = sub.add_parser("linear", help="sum_i a_i W_i (MODEL:WEIGHT ..., weights sum to 1)")
    p.add_argument("models", nargs="+", metavar="MODEL:WEIGHT")
    p.add_argument("--unnormalized", action="store_true", help="allow weights that do not sum to 1")
    common(p)
    p = sub.add_parser("soup", help="mean of the models")
    p.add_argument("models", nargs="+")
    common(p)
    p = sub.add_parser("task-arithmetic", help="base + sum_i l_i (W_i - base) (MODEL:WEIGHT ...)")
    p.add_argument("--base", required=True)
    p.add_argument("models", nargs="+", metavar="MODEL:WEIGHT")
    common(p)
    p = sub.add_parser("transplant", help="anchor + sum_i l_i (end_i - start_i) (START:END:WEIGHT ...)")
    p.add_argument("--anchor", required=True)
    p.add_argument("deltas", nargs="+", metavar="START:END:WEIGHT")
    p.add_argument("--include", action="append", default=None, help="restrict transplant to module bucket or substring (repeatable)")
    p.add_argument("--exclude", action="append", default=None, help="leave module bucket or substring at anchor (repeatable)")
    common(p)
    p = sub.add_parser("geometry", help="streaming float64 norms, active share and cosine matrix of [LABEL=]START:END")
    p.add_argument("pairs", nargs="+", metavar="[LABEL=]START:END")
    p.add_argument("--eps", type=float, default=1e-5, help="|end - start| above this counts as active")
    p.add_argument("--by-module", action="store_true", help="break down norms, energy share and cosines by functional block")
    p.add_argument("--missing", choices=("error", "intersect"), default="error", help="differing tensor sets: error, or intersect common tensors")
    p.add_argument("--json", action="store_true", help="emit JSON")
    p = sub.add_parser("model-stock", help="base + t (mean_i W_i - base), t per tensor from task-vector agreement")
    p.add_argument("--base", required=True)
    p.add_argument("models", nargs="+")
    p.add_argument("--filter-wise", action="store_true", help="one t per output row instead of per tensor")
    common(p)
    p = sub.add_parser("ram", help="per element: one model's change kept whole, several models' changes averaged")
    p.add_argument("--base", required=True)
    p.add_argument("models", nargs="+")
    p.add_argument("--eps", type=float, default=1e-5, help="|W_i - base| above this counts as a change")
    common(p)
    p = sub.add_parser("ternary", help="merge ternary models into a ternary model (palingenesis.qat.merge)")
    p.add_argument("models", nargs="*", metavar="MODEL[:WEIGHT]")
    p.add_argument("--method", choices=("requantize", "vote", "ties", "consensus"), default="vote")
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
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default=None)
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("materialize", help="complete a partial checkpoint from a full export")
    p.add_argument("checkpoint")
    p.add_argument("--template", required=True)
    common(p, template=False)
    a = ap.parse_args(argv if argv is not None else sys.argv[1:])
    if a.cmd == "ternary":
        return _ternary_main(a)
    if a.cmd == "geometry":
        try:
            pairs, labels = _pair_specs(a.pairs)
            res = delta_geometry(pairs, eps=a.eps, labels=labels, by_module=a.by_module, missing=a.missing)
        except MergeError as e:
            print(f"pgs merge: {e}", file=sys.stderr)
            return 1
        print(json.dumps(res, indent=2) if a.json else _format_geometry(res))
        return 0
    kw = {"dtype": a.dtype, "overwrite": a.overwrite, "rounding": a.rounding, "seed": a.seed}
    if a.cmd != "materialize":
        kw.update(template=a.template, missing=a.missing)
    try:
        if a.cmd == "interpolate":
            if a.template is None:
                kw.pop("template")
            report = interpolate(a.start, a.end, a.lam, a.out, **kw)
        elif a.cmd == "linear":
            models, weights = _model_weights(a.models)
            report = linear(models, weights, a.out, unnormalized=a.unnormalized, **kw)
        elif a.cmd == "soup":
            report = soup(a.models, a.out, **kw)
        elif a.cmd == "task-arithmetic":
            models, weights = _model_weights(a.models)
            report = task_arithmetic(a.base, models, weights, a.out, **kw)
        elif a.cmd == "transplant":
            report = transplant(a.anchor, _delta_specs(a.deltas), a.out, include=a.include, exclude=a.exclude, **kw)
        elif a.cmd == "ram":
            report = ram(a.base, a.models, a.out, eps=a.eps, **kw)
        elif a.cmd == "model-stock":
            report = model_stock(a.base, a.models, a.out, filter_wise=a.filter_wise, **kw)
        else:
            report = materialize(a.checkpoint, a.template, a.out, **kw)
    except MergeError as e:
        print(f"pgs merge: {e}", file=sys.stderr)
        return 1
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
