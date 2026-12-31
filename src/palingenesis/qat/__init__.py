"""Quantisation-aware training plugins.

    palingenesis.qat:FloatQAT     FP4 / FP8 (NVFP4, MXFP4, FP8 per row / 128 x 128 blocks), exported for vLLM
                                  (palingenesis.qat.fp, .formats, .compressed)
    palingenesis.qat:TernaryQAT   ternary weights (this module), a reference for writing your own

Ternary quantisation-aware training, as a trainer plugin:

    plugins:
      custom:
        - class: palingenesis.qat:TernaryQAT
          args:
            group_size: 128                 # one scale per 128 input weights (0: per tensor, -1: per row)
            scale: absmean                  # absmean | absmax | twn | mse    (palingenesis.qat.ternary)
            scale_mode: dynamic             # dynamic (from the latents, every forward) | frozen | learned (LSQ)
            quantizer: round                # round | stochastic (training forwards sample the codes)
            ste: identity                   # identity | clipped | tanh (ste_args: {clip: 1.0} / {sharpness: 4.0})
            exclude: ["lm_head", "embed"]   # nn.Linear names kept in full precision (regular expressions)
            quantize_embedding: false       # also the input embedding (and a tied head through it)
            quantize_head: false            # also the output head
            strength: {start: 0.0, end: 0.2}            # quantisation ramp: 0 = full precision, 1 = ternary
            grid_weight: {start: 0.0, end: 1.0, start_value: 0.0, end_value: 1.0e-4}
            latent_lr: 1.0e-4               # optimizer group of the latent weights (0: train.learning_rate)
            latent_lr_relative: false       # true: latent_lr is in units of each tensor's mean |W| (code units)
            latent_eps: 1.0e-12             # Adam eps of that group (0: the optimizer's)
            clamp: 1.5                      # after each step, |w| <= clamp * scale (0: off)
            hidden_layers: [-1]             # match these decoder layers' outputs to the teacher's (MSE)
            hidden_weight: 1.0
            export: folded                  # final model: ternary values in the original layout (or latent)
            save_latent: false              # with export: folded, also write <export>-latent/ (the latent weights)
            cache_quantized: true           # quantise each weight once per optimizer step, not once per forward

    distill:
      enabled: true
      teachers: {fp: {model: <the full-precision model>}}

Every substituted module keeps its full-precision **latent** weight (the same Parameter, under the same
name, so checkpoints, resume and tied embeddings work unchanged). The forward uses

    W_q = s * clip(round(W / s), -1, 1),     s = mean |W| per group            (absmean, BitNet b1.58,
    W_eff = W + strength * (W_q - W).detach()                                   arXiv:2402.17764)

a straight-through estimator: the gradient reaches W as if W_eff were W. `strength` ramps the
quantisation in (gradual quantisation); `grid_weight` adds the gradient of
grid_weight * sum (W - W_q)^2 to the latent weights before every optimizer step, pulling them towards
their grid points so that the final rounding changes little. Optional int8 per-token activations
(absmax, `activation_bits: 8`). Export "folded" writes W_q in place of W (any HF loader reads it; the
values are exactly ternary times a scale), "latent" writes the latent weights and scales as trained.
In pgs distill with a rollout engine (vLLM, SGLang), the engine is given W_eff at every weight push
(rollout_weights), so it samples from the policy the trainer scores.

The quantiser is assembled from three registries of palingenesis.qat.ternary (`scale`, `quantizer`, `ste`): a new
scheme is one function added to a registry. `scale_mode: frozen` computes the scales once from the loaded weights;
`learned` also trains a log-factor per scale in its own optimizer group (`scale_lr`). Frozen and learned scales live
in buffers / parameters next to each weight (`scale_alpha`, `scale_delta`, `log_scale`): single process only (not
FSDP), dropped from the folded export. Every export gets a `ternary_config.json` (which tensors are ternary, their
group size and quantiser), which `pgs merge ternary` and `palingenesis.qat.merge.check_ternary` read.

Defaults are BitNet b1.58's (absmean, round, identity). They are a starting point, not a recipe tuned for a model.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from palingenesis.hooks import FeatureSpec, PluginContext, Ramp, TrainerPlugin
from palingenesis.qat.ternary import TernarySpec, group_view, lsq_grad_scale

TERNARY_CONFIG = "ternary_config.json"
SCALE_MODES = ("dynamic", "frozen", "learned")
_AUX_KEYS = ("scale_alpha", "scale_delta", "log_scale")

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────── quantiser


def _groups(w: Tensor, group_size: int) -> Tensor:
    """w [rows, cols] as [rows, n_groups, g] (group_size > 0), [rows, 1, cols] (-1: per row),
    or [1, 1, rows*cols] (0: per tensor)."""
    rows, cols = w.shape
    if group_size == 0:
        return w.reshape(1, 1, -1)
    if group_size < 0:
        return w.reshape(rows, 1, cols)
    return w.reshape(rows, cols // group_size, group_size)


def absmean_scale(w: Tensor, group_size: int, eps: float | None = None) -> Tensor:
    """Per-group mean |w| (detached), shaped to broadcast against _groups(w)."""
    from palingenesis.qat.ternary import _eps

    floor = _eps(w.dtype) if eps is None else eps
    return _groups(w.detach(), group_size).abs().mean(-1, keepdim=True).clamp(min=floor)


def ternary(w: Tensor, group_size: int) -> tuple[Tensor, Tensor]:
    """(codes in {-1, 0, 1}, scale): w ~= codes * scale, both in _groups layout."""
    scale = absmean_scale(w, group_size)
    return (_groups(w, group_size) / scale).round().clamp(-1, 1), scale


def quantize_weight(w: Tensor, group_size: int) -> Tensor:
    """The ternary weight s * clip(round(w / s), -1, 1), in w's shape (no gradient path)."""
    codes, scale = ternary(w.detach(), group_size)
    return (codes * scale).reshape(w.shape).to(w.dtype)


def quantize_activations(x: Tensor, bits: int = 8) -> Tensor:
    """Per-token symmetric absmax quantisation with a straight-through estimator."""
    from palingenesis.qat.formats import straight_through
    from palingenesis.qat.triton_quant import compiled_int8_act_fake_quant

    x_q = compiled_int8_act_fake_quant(x, bits)
    return straight_through(x, x_q, 1.0)


class _TernaryMixin:
    def _init_quant(self, group_size: int, activation_bits: int, spec: TernarySpec | None = None, scale_mode="dynamic"):
        self.group_size = group_size
        self.activation_bits = activation_bits
        self.spec = spec if spec is not None else TernarySpec(group_size)
        self.scale_mode = scale_mode
        # the BitNet default keeps its original code path (and its FSDP support)
        self._default = scale_mode == "dynamic" and self.spec.describe() == TernarySpec(group_size).describe()
        # buffers (not Python floats): changing them never makes torch.compile recompile
        self.register_buffer("strength", torch.ones(()), persistent=False)
        # W_q cached between optimizer steps (a plain attribute: not in the state dict, refreshed by the plugin)
        self._wq: Tensor | None = None
        self._wq_version = -1
        # Exact endpoint strength (0.0 or 1.0) set by TernaryQAT._set_strength for zero-copy STE.
        self._fast_strength: float | None = None
        sharpness = float(self.spec.ste_args.get("sharpness", 4.0))
        self.register_buffer("sharpness", torch.full((), sharpness), persistent=False)
        if scale_mode != "dynamic":
            alpha, delta = self.spec.scales(group_view(self.weight.detach(), group_size))
            self.register_buffer("scale_alpha", alpha.clone())
            self.register_buffer("scale_delta", delta.clone())
        if scale_mode == "learned":
            self.log_scale = nn.Parameter(torch.zeros_like(self.scale_alpha))
            n = self.weight.numel() // self.scale_alpha.numel()
            self.log_scale.register_hook(lambda grad, k=lsq_grad_scale(n): grad * k)

    def fixed_scales(self) -> tuple[Tensor, Tensor] | None:
        """(alpha, delta) of frozen / learned scales, the learned factor applied; None when dynamic."""
        if self.scale_mode == "dynamic":
            return None
        alpha, delta = self.scale_alpha, self.scale_delta
        if self.scale_mode == "learned":
            factor = self.log_scale.detach().exp().to(alpha.dtype)
            alpha, delta = alpha * factor, delta * factor
        return alpha, delta

    @torch.no_grad()
    def quantize(self, w: Tensor) -> Tensor:
        """The ternary weight alpha * code of `w` (this module's weight, on any device), deterministic."""
        if self._default:
            return quantize_weight(w, self.group_size)
        fixed = self.fixed_scales()
        if fixed is not None:
            fixed = tuple(t.to(device=w.device, dtype=w.dtype) for t in fixed)
        return self.spec.quantize(w, fixed)

    @torch.no_grad()
    def quantize_into(self, w: Tensor, out: Tensor | None = None) -> Tensor:
        """The ternary weight alpha * code of `w`, written directly into `out` when possible."""
        if self._default:
            from palingenesis.qat.triton_quant import ternary_absmean_into

            return ternary_absmean_into(w, self.group_size, out=out)
        res = self.quantize(w)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def cacheable(self) -> bool:
        """Whether W_q is a function of the latent weight alone (and of frozen scales): then it changes only when
        the optimizer steps, and one copy serves every forward in between (micro-batches of an accumulation window,
        the recomputation of activation checkpointing, the two uses of a tied embedding / head)."""
        return self.spec.quantizer == "round" and self.spec.ste == "identity" and self.scale_mode != "learned"

    @torch.no_grad()
    def refresh_quantized(self, shared: Tensor | None = None, force: bool = False) -> Tensor:
        """Recompute the cached W_q if the latent weight changed since the last call (in place: a compiled forward
        keeps reading the same buffer). `shared`: the buffer of another module with the same weight and quantiser."""
        w = self.weight
        if shared is not None:
            self._wq, self._wq_version = shared, w._version
        elif self._wq is None or self._wq.shape != w.shape or self._wq.device != w.device or self._wq.dtype != w.dtype:
            self._wq, self._wq_version = self.quantize_into(w.detach()), w._version
        elif force or self._wq_version != w._version:
            self.quantize_into(w.detach(), out=self._wq)
            self._wq_version = w._version
        return self._wq

    def drop_quantized(self) -> None:
        self._wq, self._wq_version = None, -1

    def _strength_arg(self) -> Tensor | float:
        return self.strength if self._fast_strength is None else self._fast_strength

    def effective_weight(self) -> Tensor:
        from palingenesis.qat.formats import straight_through

        w = self.weight
        s = self._strength_arg()
        if self._wq is not None and self.training:
            return straight_through(w, self._wq, s)
        if self._default:
            w_q = self.quantize_into(w.detach())
            return straight_through(w, w_q, s)
        fixed = None
        if self.scale_mode != "dynamic":
            fixed = (self.scale_alpha.to(w.dtype), self.scale_delta.to(w.dtype))
        return self.spec.effective(
            w,
            s,
            fixed=fixed,
            log_scale=self.log_scale if self.scale_mode == "learned" else None,
            sample=self.training and self.spec.quantizer == "stochastic",
            sharpness=self.sharpness.to(w.dtype) if self.spec.ste == "tanh" else None,
        )


class TernaryLinear(_TernaryMixin, nn.Module):
    """nn.Linear with ternary weights in the forward and a full-precision latent weight."""

    def __init__(
        self,
        linear: nn.Linear,
        group_size: int = 128,
        activation_bits: int = 0,
        spec: TernarySpec | None = None,
        scale_mode: str = "dynamic",
    ):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight = linear.weight  # the same Parameter: names, ties and optimizer state carry over
        self.bias = linear.bias
        self._init_quant(group_size, activation_bits, spec, scale_mode)

    def forward(self, x: Tensor) -> Tensor:
        if self.activation_bits:
            x = quantize_activations(x, self.activation_bits)
        return F.linear(x, self.effective_weight(), self.bias)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, group_size={self.group_size}, a{self.activation_bits or 16}"


class TernaryEmbedding(_TernaryMixin, nn.Module):
    """nn.Embedding whose rows are ternary (scales per group of the embedding dimension)."""

    def __init__(
        self,
        embedding: nn.Embedding,
        group_size: int = 128,
        spec: TernarySpec | None = None,
        scale_mode: str = "dynamic",
    ):
        super().__init__()
        self.num_embeddings, self.embedding_dim = embedding.num_embeddings, embedding.embedding_dim
        self.padding_idx = embedding.padding_idx
        self.weight = embedding.weight
        self._init_quant(group_size, 0, spec, scale_mode)

    def forward(self, ids: Tensor) -> Tensor:
        if self._wq is not None and self.training:  # only the looked-up rows are mixed, not the whole table
            from palingenesis.qat.formats import straight_through

            rows = F.embedding(ids, self.weight, self.padding_idx)
            rows_q = F.embedding(ids, self._wq, self.padding_idx)
            return straight_through(rows, rows_q, self._strength_arg())
        return F.embedding(ids, self.effective_weight(), self.padding_idx)


QUANT_MODULES = (TernaryLinear, TernaryEmbedding)


# ─────────────────────────────────────────────────────────────── sharded parameters


def _local(t: Tensor) -> Tensor:
    """The local shard of an FSDP2 (DTensor) parameter or gradient, else the tensor. FSDP2 shards
    dimension 0, so every local row is a whole row: per-row and per-group scales are local."""
    return t.to_local() if hasattr(t, "to_local") else t


def _scale_local(p: Tensor, group_size: int) -> Tensor:
    """absmean scale for the local rows of p; per-tensor scale reduced over the shards."""
    from palingenesis.qat.ternary import _eps

    w = _local(p.detach())
    if group_size != 0 or not hasattr(p, "to_local"):
        return absmean_scale(w, group_size)
    group = p.device_mesh.get_group()
    comm_dev = (
        torch.device("cuda", torch.cuda.current_device())
        if w.device.type == "cpu" and torch.cuda.is_available() and dist.get_backend(group) == "nccl"
        else w.device
    )
    total = torch.stack([w.abs().sum().float(), torch.tensor(float(w.numel()), device=w.device)]).to(comm_dev)
    dist.all_reduce(total, group=group)
    return (
        (total[0] / total[1].clamp(min=1)).clamp(min=_eps(w.dtype)).reshape(1, 1, 1).to(device=w.device, dtype=w.dtype)
    )


def _local_codes(p: Tensor, group_size: int) -> tuple[Tensor, Tensor, Tensor]:
    """(local weight in _groups layout, scale, codes)."""
    w = _local(p.detach())
    collective = group_size == 0 and hasattr(p, "to_local")
    scale = _scale_local(p, group_size) if collective else None  # every rank joins the all-reduce
    if w.numel() == 0:  # an uneven FSDP split can leave a rank without rows
        empty = w.reshape(0, 1, 1)
        return empty, empty, empty
    if scale is None:
        scale = _scale_local(p, group_size)
    g = _groups(w, group_size)
    return g, scale, (g / scale).round().clamp(-1, 1)


def saved_names(keys, saved) -> dict[str, str]:
    """{training-time key: name in the written model files}. An export may be written under other names than the
    trained model's (a text tower trained as `model.layers...` and stored as `model.language_model.layers...`):
    a key maps to itself when present, else to the one saved name sharing the longest run of trailing name
    components (at least two); among names that tie on it, the one sharing the longest run of leading components
    (`model.layers.0.mlp...` -> `model.language_model.layers.0.mlp...`, not the MTP block's `mtp.layers.0.mlp...`).
    Keys without a unique counterpart (the second name of a tied tensor) are left out."""
    saved = list(saved)
    present = set(saved)

    def run(a, b) -> int:
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    names = [(name, name.split(".")) for name in saved]
    out = {}
    for key in keys:
        if key in present:
            out[key] = key
            continue
        parts = key.split(".")
        best, best_score, unique = None, (1, -1), False
        for name, comps in names:
            tail = run(parts[::-1], comps[::-1])
            if tail < 2:
                continue
            score = (tail, run(parts, comps))
            if score > best_score:
                best, best_score, unique = name, score, True
            elif score == best_score:
                unique = False
        if best is not None and unique:
            out[key] = best
    return out


# ─────────────────────────────────────────────────────────────── the plugin


class TernaryQAT(TrainerPlugin):
    """Substitute ternary modules, ramp them in, pull latents to the grid, match hidden states."""

    name = "ternary_qat"

    def __init__(
        self,
        group_size: int = 128,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
        quantize_embedding: bool = False,
        quantize_head: bool = False,
        activation_bits: int = 0,
        scale: str = "absmean",
        scale_mode: str = "dynamic",
        scale_args: dict | None = None,
        scale_lr: float = 0.0,
        quantizer: str = "round",
        ste: str = "identity",
        ste_args: dict | None = None,
        ste_sharpness=None,
        strength=1.0,
        grid_weight=0.0,
        latent_lr: float = 0.0,
        latent_lr_relative: bool = False,
        latent_eps: float = 0.0,
        latent_weight_decay: float = 0.0,
        clamp: float = 1.5,
        hidden_layers: list | None = None,
        hidden_weight=1.0,
        hidden_loss: str = "mse",
        export: str = "folded",
        save_latent: bool = False,
        cache_quantized: bool = True,
        metrics_every: int = 50,
    ):
        if activation_bits not in (0, 4, 8):
            raise ValueError(f"activation_bits must be 0, 4 or 8 (got {activation_bits})")
        if export not in ("folded", "latent"):
            raise ValueError(f"export must be folded or latent (got {export!r})")
        if scale_mode not in SCALE_MODES:
            raise ValueError(f"scale_mode must be one of {SCALE_MODES} (got {scale_mode!r})")
        TernarySpec(group_size, scale, quantizer, ste, scale_args, ste_args)  # validates the names
        self.scale, self.scale_mode, self.scale_args, self.scale_lr = scale, scale_mode, scale_args, scale_lr
        self.quantizer, self.ste, self.ste_args = quantizer, ste, ste_args
        # tanh estimator: its sharpness over training (a number or a ramp; default: ste_args' value, constant)
        self.ste_sharpness = Ramp.parse(ste_sharpness) if ste_sharpness is not None else None
        self.group_size = group_size
        self.include = [re.compile(p) for p in (include or [r".*"])]
        self.exclude = [re.compile(p) for p in (exclude if exclude is not None else [r"lm_head", r"embed"])]
        self.quantize_embedding = quantize_embedding
        self.quantize_head = quantize_head
        self.activation_bits = activation_bits
        self.strength = Ramp.parse(strength)
        self.grid_weight = Ramp.parse(grid_weight)
        self.latent_lr, self.latent_eps, self.latent_weight_decay = latent_lr, latent_eps, latent_weight_decay
        if latent_lr_relative and not latent_lr:
            raise ValueError("latent_lr_relative needs latent_lr (the step in units of mean |W|)")
        self.latent_lr_relative = latent_lr_relative
        self.clamp = clamp
        self.hidden_layers = list(hidden_layers or [])
        self.hidden_weight = Ramp.parse(hidden_weight)
        self.hidden_loss = hidden_loss
        self.export = export
        self.save_latent = save_latent
        self.cache_quantized = cache_quantized
        self._caching = False
        self._latent_state: dict[str, Tensor] = {}
        self.metrics_every = max(1, metrics_every)
        self.modules: dict[str, nn.Module] = {}
        self._initial_codes: dict[str, Tensor] = {}
        self._restored_scales: dict[str, dict[str, Tensor]] = {}
        self._grid_value = 0.0
        self._tied_keys: tuple[str, str] | None = None

    # -- model

    def _spec(self, group_size: int) -> TernarySpec:
        return TernarySpec(group_size, self.scale, self.quantizer, self.ste, self.scale_args, self.ste_args)

    def _group_size_for(self, name: str, cols: int) -> int:
        g = self.group_size
        if g > 0 and cols % g:
            logger.warning(f"ternary_qat: {name} has {cols} input columns, not a multiple of {g}: one scale per row")
            return -1
        return g

    def transform_model(self, model: nn.Module, ctx: PluginContext):
        head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        replacements = []
        for name, module in model.named_modules():
            if module is head:
                if self.quantize_head and isinstance(module, nn.Linear):
                    g = self._group_size_for(name, module.in_features)
                    replacements.append((name, TernaryLinear(module, g, 0, self._spec(g), self.scale_mode)))
                continue
            if module is embed:
                if self.quantize_embedding and isinstance(module, nn.Embedding):
                    g = self._group_size_for(name, module.embedding_dim)
                    replacements.append((name, TernaryEmbedding(module, g, self._spec(g), self.scale_mode)))
                continue
            if type(module) is nn.Linear and any(p.search(name) for p in self.include):
                if any(p.search(name) for p in self.exclude):
                    continue
                g = self._group_size_for(name, module.in_features)
                replacements.append(
                    (name, TernaryLinear(module, g, self.activation_bits, self._spec(g), self.scale_mode))
                )
        if not replacements:
            raise ValueError("ternary_qat: no module matched (check include / exclude)")
        for name, new in replacements:
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, new)
            self.modules[name] = new
        tied = head is not None and embed is not None and head.weight is embed.weight
        if tied:
            module_names = {id(m): n for n, m in model.named_modules()}
            head_name = next(
                (n for n, m in self.modules.items() if isinstance(m, TernaryLinear) and m.weight is head.weight), None
            )
            embed_name = next((n for n, m in self.modules.items() if isinstance(m, TernaryEmbedding)), None)
            head_name = head_name or module_names.get(id(head))
            embed_name = embed_name or module_names.get(id(embed))
            if head_name and embed_name:
                self._tied_keys = (f"{embed_name}.weight", f"{head_name}.weight")
        if tied and (self.quantize_head != self.quantize_embedding):
            logger.warning(
                "ternary_qat: the head is tied to the embedding but only one of them is quantised; the shared "
                "latent weight then serves a ternary and a full-precision module"
            )
        n = sum(m.weight.numel() for m in self.modules.values())
        logger.info(f"ternary_qat: {len(self.modules)} modules ternary ({n / 1e6:.1f}M latent weights)")
        return model

    def feature_requests(self, ctx: PluginContext) -> list[FeatureSpec]:
        specs = []
        for item in self.hidden_layers:
            s, t = (item, item) if isinstance(item, int) else tuple(item)
            specs.append(FeatureSpec(student=s, teacher=t, weight=self.hidden_weight, loss=self.hidden_loss))
        return specs

    def param_groups(self, model: nn.Module, ctx: PluginContext) -> list[dict]:
        """The latent weights in a group of their own (weight decay latent_weight_decay, 0 by default:
        decay would pull latents to 0, i.e. towards the zero code)."""
        latents = [m.weight for m in self._unique_modules() if m.weight.requires_grad]
        if not latents:
            return []
        common = {"weight_decay": self.latent_weight_decay}
        if self.latent_eps:
            common["eps"] = self.latent_eps
        if self.latent_lr_relative:
            # Adam moves a weight by about lr per step whatever its gradient: a step that is a fixed fraction of the
            # tensor's own scale crosses rounding thresholds at the same rate in every tensor (and in every model)
            groups = [{"params": [p], "lr": self.latent_lr * float(_scale_local(p, 0)), **common} for p in latents]
        else:
            groups = [{"params": latents, **({"lr": self.latent_lr} if self.latent_lr else {}), **common}]
        if self.scale_mode == "learned":
            scales = {"params": [m.log_scale for m in self.modules.values()], "weight_decay": 0.0}
            if self.scale_lr:
                scales["lr"] = self.scale_lr
            groups.append(scales)
        return groups

    def _unique_modules(self) -> list[nn.Module]:
        seen, out = set(), []
        for m in self.modules.values():
            if id(m.weight) not in seen:
                seen.add(id(m.weight))
                out.append(m)
        return out

    # -- training

    @staticmethod
    def _codes(m) -> tuple[Tensor, Tensor, Tensor]:
        """(weight in group layout, alpha, codes) of a module's local rows, deterministic."""
        if m._default:
            return _local_codes(m.weight, m.group_size)
        g = group_view(_local(m.weight.detach()), m.group_size)
        alpha, delta = m.fixed_scales() or m.spec.scales(g)
        return g, alpha, m.spec.codes(g, alpha, delta)

    @staticmethod
    def _scales_only(m) -> tuple[Tensor, Tensor]:
        """(weight in group layout, alpha) of a module's local rows without computing codes."""
        w = _local(m.weight.detach())
        if m._default:
            scale = _scale_local(m.weight, m.group_size)
            if w.numel() == 0:
                empty = w.reshape(0, 1, 1)
                return empty, empty
            return _groups(w, m.group_size), scale
        g = group_view(w, m.group_size)
        alpha, _ = m.fixed_scales() or m.spec.scales(g)
        return g, alpha

    def on_train_start(self, model: nn.Module, ctx: PluginContext) -> None:
        unsupported = (
            not m._default and (m.scale_mode != "dynamic" or m.group_size == 0) for m in self.modules.values()
        )
        if ctx.is_fsdp and any(unsupported):
            raise ValueError(
                "ternary_qat: under FSDP, frozen / learned scales and per-tensor scales of a scheme other than "
                "absmean are not supported (use group_size > 0 or -1 with scale_mode: dynamic)"
            )
        if self._restored_scales:
            with torch.no_grad():
                for name, saved in self._restored_scales.items():
                    m = self.modules.get(name)
                    if m is None:
                        continue
                    for key in _AUX_KEYS:
                        t = saved.get(key)
                        cur = getattr(m, key, None)
                        if t is not None and isinstance(cur, Tensor) and cur.shape == t.shape:
                            cur.copy_(t.to(device=cur.device, dtype=cur.dtype))
            self._restored_scales.clear()
        self._set_strength(ctx)
        # sharded weights (FSDP) keep the per-forward path: a full-size buffer would not follow the shards
        self._caching = self.cache_quantized and not ctx.is_fsdp and ctx.world_size == 1
        self._refresh_cache()
        for name, m in self.modules.items():
            _, _, codes = self._codes(m)
            # A resumed run has loaded the codes it started from (load_state_dict runs before
            # this hook): keep them, so codes_changed continues instead of restarting at 0.
            # Several ranks each hold their own shard and only the main rank's codes are
            # saved, so they start again from the resumed weights.
            restored = self._initial_codes.get(name)
            if ctx.world_size > 1 or restored is None or restored.shape != codes.shape:
                self._initial_codes[name] = codes.to(torch.int8).cpu()

    def _set_strength(self, ctx: PluginContext) -> None:
        value = float(self.strength(ctx.progress))
        fast = value if value in (0.0, 1.0) else None
        sharp = float(self.ste_sharpness(ctx.progress)) if self.ste_sharpness is not None else None
        if getattr(self, "_last_strength_pair", None) == (value, sharp):
            return
        self._last_strength_pair = (value, sharp)
        for m in self.modules.values():
            m.strength.fill_(value)
            m._fast_strength = fast
            if sharp is not None:
                m.sharpness.fill_(sharp)

    def _refresh_cache(self, force: bool = False) -> None:
        """Bring every cached W_q up to date with its latent weight (a no-op for weights that did not change;
        `force`: recompute whatever the version counters say, e.g. after an optimizer that writes through kernels)."""
        if not self._caching:
            return
        owners: dict[tuple, Tensor] = {}
        for m in self.modules.values():
            if not m.cacheable():
                continue
            key = (id(m.weight), m.group_size)
            owners[key] = m.refresh_quantized(owners.get(key), force and key not in owners)

    def on_forward_start(self, model: nn.Module, batch: dict, ctx: PluginContext) -> None:
        self._set_strength(ctx)
        self._refresh_cache()

    @torch.no_grad()
    def on_before_optimizer_step(self, model: nn.Module, optimizer, ctx: PluginContext) -> None:
        lam = float(self.grid_weight(ctx.progress))
        if lam <= 0:
            self._grid_value = 0.0
            return
        total_sq: Tensor | None = None
        for m in self._unique_modules():
            p = m.weight
            if p.grad is None:
                continue
            grad = _local(p.grad)
            if m._wq is not None and m._wq_version == p._version and m._wq.shape == grad.shape:
                residual = _local(p.detach()) - m._wq
            else:
                g, scale, codes = self._codes(m)
                residual = (g - codes * scale).reshape(grad.shape)
            grad.add_(residual.to(grad.dtype), alpha=2.0 * lam)
            sq = residual.float().pow(2).sum()
            total_sq = sq if total_sq is None else total_sq + sq
        self._grid_value = (lam * total_sq) if total_sq is not None else 0.0

    @torch.no_grad()
    def on_after_optimizer_step(self, model: nn.Module, optimizer, ctx: PluginContext) -> None:
        if self.clamp > 0:
            for m in self._unique_modules():
                g, scale = self._scales_only(m)
                if g.numel():
                    bound = self.clamp * scale
                    # group_view / _groups returns a view of _local(m.weight.data); clamp in place directly.
                    g.clamp_(min=-bound, max=bound)
        # the weights are final for this step: whatever runs next (an evaluation, the next forward) reads fresh W_q
        self._refresh_cache(force=True)

    def on_train_end(self, model: nn.Module, ctx: PluginContext) -> None:
        for m in self.modules.values():
            m.drop_quantized()
        self._caching = False

    @torch.no_grad()
    def metrics(self, model: nn.Module, ctx: PluginContext) -> dict[str, float]:
        gv = self._grid_value
        grid_reg = float(gv.item()) if torch.is_tensor(gv) else float(gv)
        out = {"strength": float(self.strength(ctx.progress)), "grid_reg": grid_reg}
        if ctx.step % self.metrics_every and ctx.step != ctx.total_steps:
            return out
        # Accumulate per-layer stats on-device so we pay one sync at the end instead of 4 per layer.
        changed_t = zeros_t = bound_t = scale_t = None
        total = 0
        seen_weights: set[int] = set()
        for name, m in self.modules.items():
            if id(m.weight) in seen_weights:
                continue
            seen_weights.add(id(m.weight))
            g, alpha, codes = self._codes(m)
            n = codes.numel()
            total += n
            z = (codes == 0).sum().to(torch.float64)
            zeros_t = z if zeros_t is None else zeros_t + z
            start = self._initial_codes.get(name)
            if start is not None and start.shape == codes.shape:
                c = (codes.to(torch.int8) != start.to(codes.device, non_blocking=True)).sum().to(torch.float64)
                changed_t = c if changed_t is None else changed_t + c
            if g.numel():
                # latents sitting at the clamp bound, and the mean scale: together they show whether clamping to a
                # multiple of a scale that is recomputed from the clamped weights is compressing the tensors
                if self.clamp > 0:
                    b = (g.abs() >= self.clamp * alpha * (1 - 1e-6)).sum().to(torch.float64)
                    bound_t = b if bound_t is None else bound_t + b
                s = alpha.float().mean().to(torch.float64) * n
                scale_t = s if scale_t is None else scale_t + s
        dev = zeros_t.device if zeros_t is not None else torch.device("cpu")
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        counts = torch.stack(
            [
                changed_t if changed_t is not None else zero,
                zeros_t if zeros_t is not None else zero,
                torch.tensor(float(total), dtype=torch.float64, device=dev),
                bound_t if bound_t is not None else zero,
                scale_t if scale_t is not None else zero,
            ]
        )
        if dist.is_available() and dist.is_initialized() and ctx.is_fsdp:
            counts = counts.to(ctx.device)
            dist.all_reduce(counts)
        changed, zeros, total, bound, scale_sum = counts.cpu().tolist()
        out["codes_changed"] = changed / max(total, 1)
        out["zero_share"] = zeros / max(total, 1)
        out["at_bound"] = bound / max(total, 1)
        out["scale_mean"] = scale_sum / max(total, 1)
        return out

    # -- rollout engines (pgs distill, pgs rl)

    def rollout_weights(self, named, ctx: PluginContext):
        """The engine samples from the policy the trainer computes with: each ternary module's weight replaced by
        strength * W_q + (1 - strength) * W (exact W_q at strength 1, exact W at strength 0), from the whole tensor
        (per-tensor scales included). Auxiliary scale keys (scale_alpha, scale_delta, log_scale) are omitted."""
        from palingenesis.qat.fp import _clean_name

        keys = {f"{name}.weight": m for name, m in self.modules.items()}
        aux = {f"{name}.{k}" for name in self.modules for k in _AUX_KEYS}
        for name, tensor in named:
            clean = _clean_name(name)
            if clean in aux:
                continue
            module = keys.get(clean)
            if module is None:
                yield name, tensor
                continue
            with torch.no_grad():
                w = tensor.detach()
                if module._fast_strength == 1.0:
                    yield name, module.quantize(w)
                elif module._fast_strength == 0.0:
                    yield name, w
                else:
                    s = module.strength.to(device=w.device, dtype=w.dtype)
                    yield name, s * module.quantize(w) + (1 - s) * w

    # -- export and resume

    def export_state_dict(self, state: dict, model: nn.Module, ctx: PluginContext) -> dict:
        if self.export == "latent":
            return state
        aux = {f"{name}.{key}" for name in self.modules for key in _AUX_KEYS}
        out = {k: v for k, v in state.items() if k not in aux}
        names = {f"{name}.weight": m for name, m in self.modules.items()}
        if self.save_latent:
            self._latent_state = {k: v for k, v in state.items() if k in names or k in aux}
        for key, m in names.items():
            if key in state:
                out[key] = m.quantize(state[key].float()).to(state[key].dtype)
        # tied embedding / head: both keys get the quantised matrix (the trained model used one tensor)
        if self._tied_keys:
            a, b = self._tied_keys
            source = a if a in names else b if b in names else None
            if source is not None and source in out:
                for key in (a, b):
                    if key in out:
                        out[key] = out[source]
        return out

    def describe(self) -> dict:
        """What `ternary_config.json` records: the ternary tensors (state-dict key -> group size) and the quantiser."""
        tensors = {f"{name}.weight": m.group_size for name, m in self.modules.items()}
        if self._tied_keys:
            sizes = [tensors[k] for k in self._tied_keys if k in tensors]
            if sizes:
                tensors.update({k: sizes[0] for k in self._tied_keys})
        return {
            "tensors": tensors,
            "export": self.export,
            "scale_mode": self.scale_mode,
            "quantizer": self._spec(self.group_size).describe(),
        }

    def on_export_saved(self, path, ctx: PluginContext) -> None:
        from safetensors import safe_open

        path = Path(path)
        shards = sorted(path.glob("*.safetensors"))
        on_disk = [k for shard in shards for k in safe_open(str(shard), "pt").keys()]
        layout = self.describe()
        if on_disk:  # the layout names tensors as the files do
            names = saved_names(layout["tensors"], on_disk)
            layout["tensors"] = {names[k]: g for k, g in layout["tensors"].items() if k in names}
        (path / TERNARY_CONFIG).write_text(json.dumps(layout, indent=2))
        if not self._latent_state:
            return
        # the same model directory with the latent weights (and frozen / learned scales) in place of the ternary ones:
        # what a later QAT stage or a latent-space merge starts from
        import shutil

        from safetensors.torch import load_file, save_file

        target = path.parent / f"{path.name}-latent"
        target.mkdir(parents=True, exist_ok=True)
        try:
            for f in path.iterdir():
                if f.is_file() and f not in shards:
                    shutil.copy(f, target / f.name)
            renamed = saved_names(self._latent_state, on_disk)
            extra = {renamed.get(k, k): v for k, v in self._latent_state.items()}
            appended_aux: list[str] = []
            for i, shard in enumerate(shards):
                tensors = load_file(str(shard))
                for key in tensors:
                    if key in extra:
                        tensors[key] = extra.pop(key).to(tensors[key].dtype).contiguous()
                if i == len(shards) - 1:  # scale buffers / parameters have no slot in the folded files (a weight
                    # left over is the second name of a tied tensor, which the model file stores once)
                    aux_items = {k: v.contiguous() for k, v in extra.items() if k.endswith(_AUX_KEYS)}
                    appended_aux = list(aux_items)
                    tensors.update(aux_items)
                save_file(tensors, str(target / shard.name), metadata={"format": "pt"})
            index_file = target / "model.safetensors.index.json"
            if appended_aux and index_file.exists() and shards:
                idx = json.loads(index_file.read_text())
                wmap = idx.get("weight_map")
                if isinstance(wmap, dict):
                    last_shard = shards[-1].name
                    for k in appended_aux:
                        wmap[k] = last_shard
                    index_file.write_text(json.dumps(idx, indent=2))
            (target / TERNARY_CONFIG).write_text(json.dumps({**layout, "export": "latent"}, indent=2))
        finally:
            self._latent_state = {}
        logger.info(f"ternary_qat: latent weights -> {target}")

    def on_export_discarded(self, ctx: PluginContext) -> None:
        self._latent_state = {}

    def state_dict(self) -> dict:
        scales: dict[str, dict[str, Tensor]] = {}
        for name, m in self.modules.items():
            entry = {
                key: getattr(m, key).detach().cpu() for key in _AUX_KEYS if isinstance(getattr(m, key, None), Tensor)
            }
            if entry:
                scales[name] = entry
        out: dict = {"initial_codes": self._initial_codes}
        if scales:
            out["scales"] = scales
        return out

    def load_state_dict(self, state: dict) -> None:
        self._initial_codes = dict(state.get("initial_codes", {}))
        self._restored_scales = dict(state.get("scales", {}))


# FP4 / FP8 QAT (palingenesis.qat.fp), importable from here: palingenesis.qat:FloatQAT
_FLOAT_NAMES = ("FloatQAT", "FloatQuantLinear", "FloatQuantEmbedding")


def __getattr__(name: str):
    if name in _FLOAT_NAMES:
        from palingenesis.qat import fp

        return getattr(fp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
