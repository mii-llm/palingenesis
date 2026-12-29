"""Trainer plugins: user code that runs inside `pgs train` (SFT, off-policy distillation).

A plugin is a class with any of the hook methods of `TrainerPlugin`; every hook is optional
and a no-op by default. Plugins are listed in the config (`plugins.custom`) or passed to
`train(config, plugins=[...])`, and run in the order given.

    plugins:
      custom:
        - my_package.qat:TernaryQAT                    # module:Class
        - {class: ./my_plugin.py:MyPlugin, args: {lam: 0.1}}
        - my-registered-plugin                         # entry point (group "palingenesis.plugins")

Where each hook runs in a training step, in order:

    setup(ctx)                         once, after the config is validated, before any model loads
    transform_model(model, ctx)        once, after the student loads, before float8 / activation
                                       checkpointing / FSDP / compile (substitute layers, add modules)
    feature_requests(ctx)              once: student/teacher module outputs to capture and match
    param_groups(model, ctx)           once: optimizer overrides for some parameters (lr, eps, weight decay)
    on_train_start(model, ctx)         once, before the first step (after resume)
    on_forward_start(model, batch, ctx)   every micro-batch, before the forward
    transform_targets(targets, batch, ctx)  every micro-batch with a teacher: change its targets
    loss(inputs, ctx)                  every micro-batch: extra loss terms
    on_before_optimizer_step(model, optimizer, ctx)  after the last backward of a step, before clipping
    on_after_optimizer_step(model, optimizer, ctx)   after optimizer.step()
    metrics(model, ctx)                at logging steps: scalars to log (as plugins/<name>/<key>)
    export_state_dict(state, model, ctx)   when a model is exported (final, best): fold / rename weights
    on_export_saved(path, ctx)         after that export is written: files next to it (a quantised copy)
    rollout_weights(named, ctx)        pgs rl / pgs distill: the weights a rollout engine loads (quantised ones)
    state_dict() / load_state_dict()   plugin state saved with every checkpoint, restored on resume
    on_train_end(model, ctx)           once, before the final save

Scaling of loss terms: `loss()` returns a scalar (or a dict of named scalars) for this micro-batch,
computed on this rank, e.g. a mean over the rank's tokens. The trainer adds it to the micro-batch
loss multiplied by 1 / (gradient accumulation steps x data-parallel ranks): gradients are summed over
the accumulation window and over ranks, so a per-rank mean becomes a mean over the step.
"""

from __future__ import annotations

import difflib
import inspect
import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from palingenesis.errors import PalingenesisError

if TYPE_CHECKING:
    import torch
    from torch import nn

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "palingenesis.plugins"


# ─────────────────────────────────────────────────────────────── context objects


@dataclass
class PluginContext:
    """What a plugin can see about the run. `step` is the number of optimizer steps done so far."""

    config: Any
    total_steps: int = 0
    step: int = 0
    rank: int = 0
    world_size: int = 1
    dp_world_size: int = 1
    device: torch.device | None = None
    is_fsdp: bool = False
    output_dir: str = ""
    # set by the trainer once the teachers exist (off-policy distillation), else None
    distiller: Any = None
    # during export_state_dict / on_export_saved: the directory the exported model is written to, else ""
    export_dir: str = ""
    # the trainer running the plugin: "train" (pgs train), "distill" (pgs distill) or "rl" (pgs rl)
    trainer: str = "train"
    _logged: dict[str, float] = field(default_factory=dict)
    _legacy_owners: dict[str, str] = field(default_factory=dict)
    _active_plugin: str = ""

    @property
    def progress(self) -> float:
        """Fraction of training done, in [0, 1]."""
        return min(1.0, self.step / self.total_steps) if self.total_steps > 0 else 0.0

    def log(self, key: str, value: float) -> None:
        """Record a scalar for the next logging step.

        Keys logged inside a plugin hook are automatically namespaced as `plugins/<name>/<key>`
        so plugins never overwrite each other (the legacy unprefixed key is also emitted when
        unclaimed by another plugin for one minor-version transition).
        """
        val = float(value)
        if self._active_plugin and not key.startswith("plugins/"):
            self._logged[f"plugins/{self._active_plugin}/{key}"] = val
            owner = self._legacy_owners.get(key)
            if owner is None or owner == self._active_plugin:
                self._legacy_owners[key] = self._active_plugin
                self._logged[key] = val
        else:
            self._logged[key] = val

    def pop_logged(self) -> dict[str, float]:
        out, self._logged = self._logged, {}
        self._legacy_owners.clear()
        return out


@dataclass
class FeatureSpec:
    """Match a student module's output to a teacher module's output at the trained positions.

    `student` / `teacher`: a decoder-layer index (int, negative counts from the end) or a module
    path (`model.layers.3.mlp`; matched as a suffix of the module names, so wrappers added by
    activation checkpointing or FSDP do not matter). The module's output (its first element when it
    returns a tuple) must be [batch, seq, dim].

    loss: "mse" (mean squared error over the feature dimension), "nmse" (MSE of the L2-normalised
    vectors), "cosine" (1 - cosine similarity), "lens_kl" (forward KL between the two outputs read through
    each model's own final norm and output head, frozen for this term). `projection`: a learnable linear map from the student
    dimension to the teacher's, created when the dimensions differ ("auto"), always ("linear") or never
    ("none"; the dimensions must match). `weight` may be a callable of training progress (a ramp).
    `via`: the online teacher whose module is read (default: the first online teacher).
    """

    student: int | str
    teacher: int | str
    weight: float | Callable[[float], float] = 1.0
    loss: str = "mse"
    projection: str = "auto"
    name: str = ""
    via: str = ""

    def weight_at(self, progress: float) -> float:
        return float(self.weight(progress)) if callable(self.weight) else float(self.weight)


@dataclass
class LossInputs:
    """What `TrainerPlugin.loss` receives for one micro-batch.

    hidden:      the student's final hidden states [B, T, H] (with gradient), None on paths that do
                 not expose them
    labels:      shifted labels [B, T] (position t predicts token t+1; -100 = no loss)
    rows:        flat indices into hidden.reshape(-1, H) of the trained positions
    features:    {name: (student [N, Ds], teacher [N, Dt])} at `rows`, for the FeatureSpecs requested
                 (student side with gradient; teacher side frozen)
    teacher:     the micro-batch's teacher targets (palingenesis.distill.TeacherTargets) or None
    loss_denom:  the global trained-token count x gradient accumulation steps: a term summed over this
                 rank's tokens and divided by it matches the trainer's own normalisation (then divide the
                 returned value by ctx's scaling back: see `token_sum_scale`)
    """

    model: nn.Module
    batch: dict
    hidden: torch.Tensor | None
    labels: torch.Tensor
    rows: torch.Tensor
    loss_denom: float
    grad_accum: int
    features: dict = field(default_factory=dict)
    teacher: Any = None
    head: nn.Module | None = None

    @property
    def token_sum_scale(self) -> float:
        """Multiply a sum over this rank's trained tokens by this to get a value that, after the
        trainer's 1 / (grad accumulation x ranks) scaling, is normalised exactly like the main loss."""
        return self.grad_accum / self.loss_denom


# ─────────────────────────────────────────────────────────────── the plugin base


class TrainerPlugin:
    """Base class of trainer plugins: override the hooks you need (see the module docstring)."""

    #: name used in logs and metric keys (default: the class name)
    name: str = ""

    def setup(self, ctx: PluginContext) -> None:
        """Validate or adjust the config (ctx.config) before anything loads."""

    def transform_model(self, model: nn.Module, ctx: PluginContext) -> nn.Module | None:
        """Change the freshly loaded student: substitute layers, wrap the embedding or the head,
        freeze or unfreeze parameters, add modules. Return a replacement model or None (in place).
        Runs before FSDP wrapping, so new parameters are sharded and checkpointed like the rest."""

    def feature_requests(self, ctx: PluginContext) -> list[FeatureSpec]:
        """Student / teacher module outputs to capture (needs a teacher: distill.enabled)."""
        return []

    def param_groups(self, model: nn.Module, ctx: PluginContext) -> list[dict]:
        """Optimizer overrides: [{"params": [tensors] or "names": regex, "lr": ..., "eps": ...,
        "weight_decay": ..., "betas": ...}]. Matching parameters move to a group of their own with
        these settings (the learning-rate schedule still applies, relative to the group's lr)."""
        return []

    def on_train_start(self, model: nn.Module, ctx: PluginContext) -> None:
        """Before the first step (after a resume restored the weights): calibration, statistics."""

    def on_forward_start(self, model: nn.Module, batch: dict, ctx: PluginContext) -> None:
        """Before each micro-batch's forward."""

    def transform_targets(self, targets: Any, batch: dict, ctx: PluginContext) -> Any:
        """Change the teacher targets of a micro-batch (palingenesis.distill.TeacherTargets): reweight
        tokens, sharpen, add targets. Return the new targets or None (changed in place)."""

    def loss(self, inputs: LossInputs, ctx: PluginContext) -> torch.Tensor | dict[str, torch.Tensor] | None:
        """Extra loss terms for this micro-batch (scaling: see the module docstring)."""

    def on_before_optimizer_step(self, model: nn.Module, optimizer, ctx: PluginContext) -> None:
        """Gradients of the step are complete (not clipped yet): mask, add regulariser gradients."""

    def on_after_optimizer_step(self, model: nn.Module, optimizer, ctx: PluginContext) -> None:
        """After optimizer.step(): clamp latent weights, update statistics."""

    def metrics(self, model: nn.Module, ctx: PluginContext) -> dict[str, float]:
        """Scalars to log at a logging step."""
        return {}

    def export_state_dict(self, state: dict, model: nn.Module, ctx: PluginContext) -> dict | None:
        """Change the state dict of an exported model (final / best; not the resume checkpoints):
        fold quantised weights, drop training-only tensors. `state` is a full (gathered) state dict
        under the architecture's names. Return the new dict or None (changed in place). Under FSDP it
        runs on rank 0 only; files written next to the model go under `ctx.export_dir`."""

    def on_export_saved(self, path: Path, ctx: PluginContext) -> None:
        """After an exported model is written to `path` (final / best; rank 0 only): write files next to it,
        e.g. a packed quantised copy built from what export_state_dict computed."""

    def on_export_discarded(self, ctx: PluginContext) -> None:
        """After an in-memory export (e.g. async-eval weight push) that will not be written to disk:
        release any sidecar export buffers staged during `export_state_dict`."""

    def rollout_weights(self, named: Iterable[tuple[str, torch.Tensor]], ctx: PluginContext) -> Iterable | None:
        """pgs rl / pgs distill: change the (name, tensor) pairs a rollout engine loads at a weight push (the
        trainer's parameter names, full tensors; every rank iterates under FSDP). Return a new iterable (lazy is
        fine: keep the stream one tensor at a time) or None for no change. A plugin whose forward differs from
        the plain architecture's (fake quantisation) returns what that forward computes with, so the engine
        samples from the policy being trained."""

    def state_dict(self) -> dict:
        """Plugin state to save with each checkpoint (picklable)."""
        return {}

    def load_state_dict(self, state: dict) -> None:
        """Restore what `state_dict` returned."""

    def on_train_end(self, model: nn.Module, ctx: PluginContext) -> None:
        """After the last step, before the final save."""

    # -- helpers

    @property
    def plugin_name(self) -> str:
        return self.name or type(self).__name__

    @classmethod
    def overrides(cls, hook: str) -> bool:
        """Whether this plugin class implements `hook` (the trainer refuses hooks a path cannot run)."""
        return getattr(cls, hook) is not getattr(TrainerPlugin, hook)


# ─────────────────────────────────────────────────────────────── schedules


@dataclass
class Ramp:
    """A value that moves from `start_value` to `end_value` between two fractions of training.

    shape: "linear", "cosine" (smooth start and end) or "step" (jumps at `end`). Before `start` the
    value is `start_value`, after `end` it is `end_value`.

        strength = Ramp(start=0.0, end=0.3)            # 0 -> 1 over the first 30% of training
        lam = Ramp(0.1, 0.5, 0.0, 1e-3, "cosine")
        lam(ctx.progress)
    """

    start: float = 0.0
    end: float = 1.0
    start_value: float = 0.0
    end_value: float = 1.0
    shape: str = "linear"

    def __post_init__(self):
        if self.shape not in ("linear", "cosine", "step"):
            raise ValueError(f"Ramp shape must be linear, cosine or step, got {self.shape!r}")
        if not 0.0 <= self.start <= self.end <= 1.0:
            raise ValueError(f"Ramp needs 0 <= start <= end <= 1, got start={self.start} end={self.end}")

    def __call__(self, progress: float) -> float:
        # start == end is a jump at that point whatever the shape (nothing to interpolate over)
        if progress <= self.start and progress < self.end:
            return self.start_value
        if progress >= self.end:
            return self.end_value
        if self.shape == "step":
            return self.start_value
        x = (progress - self.start) / (self.end - self.start)
        if self.shape == "cosine":
            x = 0.5 - 0.5 * math.cos(math.pi * x)
        return self.start_value + (self.end_value - self.start_value) * x

    @classmethod
    def parse(cls, spec) -> Ramp:
        """A Ramp from a number (constant), a dict of its fields, or a Ramp."""
        if isinstance(spec, Ramp):
            return spec
        if isinstance(spec, (int, float)):
            return cls(0.0, 0.0, float(spec), float(spec))
        if isinstance(spec, dict):
            return cls(**spec)
        raise TypeError(f"expected a number, a dict or a Ramp, got {spec!r}")


# ─────────────────────────────────────────────────────────────── loading


class PluginError(PalingenesisError):
    """A plugin cannot be loaded or used with this configuration."""


def load_object(spec: str) -> Any:
    """`module:attr` (importable), `path/to/file.py:attr`, or an entry point name in the
    `palingenesis.plugins` group."""
    from palingenesis._loader import load_object as _load_object

    return _load_object(spec, entry_point_group=ENTRY_POINT_GROUP, error_cls=PluginError)


_HOOK_ARITY: dict[str, int] = {
    "setup": 1,
    "transform_model": 2,
    "feature_requests": 1,
    "param_groups": 2,
    "on_train_start": 2,
    "on_forward_start": 3,
    "transform_targets": 3,
    "loss": 2,
    "on_before_optimizer_step": 3,
    "on_after_optimizer_step": 3,
    "metrics": 2,
    "export_state_dict": 3,
    "on_export_saved": 2,
    "on_export_discarded": 1,
    "rollout_weights": 2,
    "state_dict": 0,
    "load_state_dict": 1,
    "on_train_end": 2,
}

_HOOKS = tuple(_HOOK_ARITY)

_REQUIRED_DUCK_HOOKS = (
    "setup",
    "transform_model",
    "feature_requests",
    "param_groups",
    "on_train_start",
    "on_forward_start",
    "transform_targets",
    "loss",
    "on_before_optimizer_step",
    "on_after_optimizer_step",
    "metrics",
    "export_state_dict",
    "state_dict",
    "load_state_dict",
    "on_train_end",
)


def _validate_plugin(plugin: Any, label: str = "") -> None:
    """Catch misspelt hook names and wrong hook signatures at load time instead of silently skipping them."""
    cls = type(plugin)
    who = label or cls.__name__
    seen: set[str] = set()
    for base in cls.__mro__:
        if base in (TrainerPlugin, object):
            break
        for attr, val in base.__dict__.items():
            if attr.startswith("_") or attr in seen or attr in _HOOK_ARITY or attr in ("name", "overrides", "plugin_name"):
                continue
            seen.add(attr)
            if attr.startswith("on_"):
                hint = difflib.get_close_matches(attr, _HOOKS, n=1, cutoff=0.5)
                extra = f" (did you mean `{hint[0]}`?)" if hint else f" (valid hooks: {', '.join(_HOOKS)})"
                raise PluginError(f"{who}: unknown plugin hook `{attr}`{extra}")
            if callable(val):
                hint = difflib.get_close_matches(attr, _HOOKS, n=1, cutoff=0.8)
                if hint:
                    raise PluginError(f"{who}: method `{attr}` looks like a misspelt hook (did you mean `{hint[0]}`?)")
    for hook, arity in _HOOK_ARITY.items():
        fn = getattr(cls, hook, None)
        if fn is None or fn is getattr(TrainerPlugin, hook, None):
            continue
        bound = getattr(plugin, hook, None)
        if not callable(bound):
            raise PluginError(f"{who}: hook `{hook}` must be callable")
        try:
            sig = inspect.signature(bound)
            sig.bind(*(object(),) * arity)
        except TypeError as exc:
            raise PluginError(
                f"{who}: hook `{hook}` has incompatible signature {sig} "
                f"(expected {arity} positional argument(s)): {exc}"
            ) from None


def build_plugin(spec) -> TrainerPlugin:
    """A plugin from a config entry: "module:Class", {"class": "module:Class", "args": {...}},
    or an already built object."""
    if isinstance(spec, TrainerPlugin):
        _validate_plugin(spec)
        return spec
    args: dict = {}
    if isinstance(spec, dict):
        unknown = set(spec) - {"class", "args"}
        if "class" not in spec or unknown:
            raise PluginError(f"plugin entry {spec!r}: expected {{class: module:Class, args: {{...}}}}")
        args = dict(spec.get("args") or {})
        spec = spec["class"]
    if not isinstance(spec, str):
        raise PluginError(f"plugin entry {spec!r}: expected a string or a mapping")
    obj = load_object(spec)
    plugin = obj(**args) if isinstance(obj, type) or callable(obj) else obj
    if not isinstance(plugin, TrainerPlugin):
        # duck typing is fine, but every core hook must exist
        missing = [h for h in _REQUIRED_DUCK_HOOKS if not hasattr(plugin, h)]
        if missing:
            raise PluginError(
                f"{spec}: {type(plugin).__name__} is not a palingenesis.hooks.TrainerPlugin and lacks {missing}"
            )
    _validate_plugin(plugin, label=str(spec))
    return plugin


class PluginManager:
    """The run's plugins, called in order (with hooks pre-resolved per hook name)."""

    def __init__(self, plugins: list[TrainerPlugin], ctx: PluginContext):
        self.plugins = list(plugins)
        self.ctx = ctx
        for p in self.plugins:
            _validate_plugin(p)
        names = [self._name(p) for p in self.plugins]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise PluginError(f"two plugins share the name(s) {sorted(dupes)}: set `name` on one of them")
        self._hooks: dict[str, tuple] = {h: tuple(self.implementing(h)) for h in _HOOKS}
        self._named_hooks: dict[str, tuple[tuple[str, Any], ...]] = {
            h: tuple((self._name(p), p) for p in ps) for h, ps in self._hooks.items()
        }

    @staticmethod
    def _name(plugin) -> str:
        return getattr(plugin, "name", "") or type(plugin).__name__

    def __bool__(self) -> bool:
        return bool(self.plugins)

    def __iter__(self):
        return iter(self.plugins)

    def implementing(self, hook: str) -> list:
        """The plugins whose class overrides `hook`."""
        out = []
        base_fn = getattr(TrainerPlugin, hook, None)
        for p in self.plugins:
            fn = getattr(type(p), hook, None)
            if fn is not None and fn is not base_fn:
                out.append(p)
        return out

    # -- dispatch

    def setup(self) -> None:
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in self._named_hooks["setup"]:
                ctx._active_plugin = name
                p.setup(ctx)
        finally:
            ctx._active_plugin = prev

    def transform_model(self, model: nn.Module) -> nn.Module:
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in self._named_hooks["transform_model"]:
                ctx._active_plugin = name
                out = p.transform_model(model, ctx)
                if out is not None:
                    model = out
        finally:
            ctx._active_plugin = prev
        return model

    def feature_requests(self) -> list[FeatureSpec]:
        specs = []
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in self._named_hooks["feature_requests"]:
                ctx._active_plugin = name
                for i, s in enumerate(p.feature_requests(ctx) or []):
                    if not s.name:
                        s.name = f"{name}/{i}"
                    specs.append(s)
        finally:
            ctx._active_plugin = prev
        return specs

    def param_groups(self, model: nn.Module) -> list[dict]:
        out = []
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in self._named_hooks["param_groups"]:
                ctx._active_plugin = name
                out.extend(p.param_groups(model, ctx) or [])
        finally:
            ctx._active_plugin = prev
        return out

    def on_train_start(self, model) -> None:
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in self._named_hooks["on_train_start"]:
                ctx._active_plugin = name
                p.on_train_start(model, ctx)
        finally:
            ctx._active_plugin = prev

    def on_forward_start(self, model, batch) -> None:
        hooks = self._named_hooks["on_forward_start"]
        if not hooks:
            return
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in hooks:
                ctx._active_plugin = name
                p.on_forward_start(model, batch, ctx)
        finally:
            ctx._active_plugin = prev

    def transform_targets(self, targets, batch):
        hooks = self._named_hooks["transform_targets"]
        if not hooks:
            return targets
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in hooks:
                ctx._active_plugin = name
                out = p.transform_targets(targets, batch, ctx)
                if out is not None:
                    targets = out
        finally:
            ctx._active_plugin = prev
        return targets

    def loss(self, inputs: LossInputs) -> tuple[torch.Tensor | None, dict[str, float]]:
        """The sum of the plugins' loss terms (unscaled) and their values for logging."""
        hooks = self._named_hooks["loss"]
        if not hooks:
            return None, {}
        import torch

        total, logged = None, {}
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in hooks:
                ctx._active_plugin = name
                out = p.loss(inputs, ctx)
                if out is None:
                    continue
                terms = out if isinstance(out, dict) else {"loss": out}
                for key, value in terms.items():
                    if not torch.is_tensor(value) or value.numel() != 1:
                        raise PluginError(f"plugin {name}: loss term {key!r} must be a scalar tensor")
                    total = value.reshape(()) if total is None else total + value.reshape(())
                    logged[f"plugins/{name}/{key}"] = float(value.detach())
        finally:
            ctx._active_plugin = prev
        return total, logged

    def on_before_optimizer_step(self, model, optimizer) -> None:
        hooks = self._named_hooks["on_before_optimizer_step"]
        if not hooks:
            return
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in hooks:
                ctx._active_plugin = name
                p.on_before_optimizer_step(model, optimizer, ctx)
        finally:
            ctx._active_plugin = prev

    def on_after_optimizer_step(self, model, optimizer) -> None:
        hooks = self._named_hooks["on_after_optimizer_step"]
        if not hooks:
            return
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in hooks:
                ctx._active_plugin = name
                p.on_after_optimizer_step(model, optimizer, ctx)
        finally:
            ctx._active_plugin = prev

    def metrics(self, model) -> dict[str, float]:
        out = {}
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in self._named_hooks["metrics"]:
                ctx._active_plugin = name
                for k, v in (p.metrics(model, ctx) or {}).items():
                    out[f"plugins/{name}/{k}"] = float(v)
        finally:
            ctx._active_plugin = prev
        out.update(ctx.pop_logged())
        return out

    def export_state_dict(self, state: dict, model) -> dict:
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in self._named_hooks["export_state_dict"]:
                ctx._active_plugin = name
                out = p.export_state_dict(state, model, ctx)
                if out is not None:
                    state = out
        finally:
            ctx._active_plugin = prev
        return state

    def on_export_saved(self, path) -> None:
        hooks = self._named_hooks["on_export_saved"]
        if not hooks:
            return
        ctx = self.ctx
        ctx.export_dir = str(path)
        prev = ctx._active_plugin
        try:
            for name, p in hooks:
                ctx._active_plugin = name
                p.on_export_saved(Path(path), ctx)
        finally:
            ctx._active_plugin = prev
            ctx.export_dir = ""

    def on_export_discarded(self) -> None:
        hooks = self._named_hooks["on_export_discarded"]
        if not hooks:
            return
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in hooks:
                ctx._active_plugin = name
                p.on_export_discarded(ctx)
        finally:
            ctx._active_plugin = prev

    def rollout_weights(self, named: Iterable) -> Iterable:
        hooks = self._named_hooks["rollout_weights"]
        if not hooks:
            return named
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in hooks:
                ctx._active_plugin = name
                out = p.rollout_weights(named, ctx)
                if out is not None:
                    named = out
        finally:
            ctx._active_plugin = prev
        return named

    def transforms_rollout_weights(self) -> bool:
        return bool(self._hooks["rollout_weights"])

    def state_dict(self) -> dict:
        return {name: p.state_dict() for name, p in self._named_hooks["state_dict"]}

    def load_state_dict(self, state: dict) -> None:
        for name, p in self._named_hooks["load_state_dict"]:
            if name in state:
                p.load_state_dict(state[name])

    def on_train_end(self, model) -> None:
        hooks = self._named_hooks["on_train_end"]
        if not hooks:
            return
        ctx = self.ctx
        prev = ctx._active_plugin
        try:
            for name, p in hooks:
                ctx._active_plugin = name
                p.on_train_end(model, ctx)
        finally:
            ctx._active_plugin = prev


def load_plugins(config_specs: list, extra: list | None = None) -> list[TrainerPlugin]:
    """Plugins from the config's `plugins.custom` entries, then the ones passed in Python."""
    plugins = [build_plugin(s) for s in (config_specs or [])]
    plugins.extend(build_plugin(p) for p in (extra or []))
    return plugins


# ─────────────────────────────────────────────────────────────── optimizer groups


def apply_param_groups(optimizer: torch.optim.Optimizer, model: nn.Module, overrides: list[dict]) -> int:
    """Move the parameters each override selects into a new group with its settings.

    Call before the first optimizer step (the state must be empty). A moved parameter keeps every
    setting of the group it came from except those the override sets. Returns the number of
    parameters moved. Raises when an override selects nothing (a typo would silently do nothing).
    """
    import re

    if not overrides:
        return 0
    if any(optimizer.state.values()):
        raise PluginError("parameter groups can only change before the first optimizer step")
    names = {id(p): n for n, p in model.named_parameters()}
    owner = {}
    for gi, group in enumerate(optimizer.param_groups):
        for p in group["params"]:
            owner[id(p)] = gi
    moved_total = 0
    for override in overrides:
        settings = {k: v for k, v in override.items() if k not in ("params", "names")}
        if "params" in override:
            chosen = [p for p in override["params"] if id(p) in owner]
        elif "names" in override:
            pattern = re.compile(override["names"])
            chosen = [
                p
                for pid, p in ((id(p), p) for g in optimizer.param_groups for p in g["params"])
                if pattern.search(names.get(pid, ""))
            ]
        else:
            raise PluginError(f"param group override {override!r} needs 'params' or 'names'")
        if not chosen:
            raise PluginError(f"param group override {settings} selects no trainable parameter")
        by_group: dict[int, list] = {}
        for p in chosen:
            by_group.setdefault(owner[id(p)], []).append(p)
        for gi, params in by_group.items():
            source = optimizer.param_groups[gi]
            ids = {id(p) for p in params}
            source["params"] = [p for p in source["params"] if id(p) not in ids]
            new = {k: v for k, v in source.items() if k != "params"}
            new.update(settings)
            if "lr" in settings:
                new["initial_lr"] = settings["lr"]
            new["params"] = params
            optimizer.add_param_group(new)
            for p in params:
                owner[id(p)] = len(optimizer.param_groups) - 1
            moved_total += len(params)
    optimizer.param_groups[:] = [g for g in optimizer.param_groups if g["params"]]
    return moved_total


# ─────────────────────────────────────────────────────────────── policy trainers (pgs distill, pgs rl)


@dataclass(slots=True)
class PolicyPluginsConfig:
    """`plugins:` of pgs distill and pgs rl: trainer plugins, as `plugins.custom` in pgs train."""

    custom: list = field(default_factory=list)


PLUGIN_STATE_FILE = "plugins.pt"


class PolicyPlugins:
    """Trainer plugins inside the on-policy trainers (pgs distill, pgs rl).

    These trainers compute their own losses on sampled completions, so the hooks that act on pgs train's loss
    (loss, transform_targets, feature_requests) are refused at startup; so are the optimizer hooks and parameter
    groups where the trainer steps something other than the module's parameters (pgs rl's fp32 masters).
    Everything else runs: setup, transform_model (before sharding), on_train_start, on_forward_start (once per
    optimizer step, with an empty batch), metrics, export_state_dict / on_export_saved (final export),
    rollout_weights (every weight push to the rollout engine), state_dict / load_state_dict (checkpoints),
    on_train_end. Resume checkpoints keep the architecture's tensors only: what a plugin adds (parameters,
    buffers) goes through its state_dict.
    """

    def __init__(
        self,
        specs: list,
        config: Any,
        trainer: str,
        *,
        rank: int = 0,
        world_size: int = 1,
        device: torch.device | None = None,
        output_dir: str = "",
        total_steps: int = 0,
        is_fsdp: bool = False,
        optimizer_hooks: bool = True,
    ):
        ctx = PluginContext(
            config=config,
            total_steps=total_steps,
            rank=rank,
            world_size=world_size,
            dp_world_size=world_size,
            device=device,
            is_fsdp=is_fsdp,
            output_dir=output_dir,
            trainer=trainer,
        )
        self.trainer = trainer
        self.optimizer_hooks = optimizer_hooks
        self.mgr = PluginManager(load_plugins(specs), ctx)
        self.ctx = ctx
        self._base_keys: set[str] | None = None
        command = f"pgs {trainer}"
        for hook in ("loss", "transform_targets"):
            names = [PluginManager._name(p) for p in self.mgr.implementing(hook)]
            if names:
                raise PluginError(f"{command} runs no {hook} hook (plugins {names}): it is a pgs train hook")
        if not optimizer_hooks:
            names = [
                PluginManager._name(p)
                for hook in ("on_before_optimizer_step", "on_after_optimizer_step")
                for p in self.mgr.implementing(hook)
            ]
            if names:
                raise PluginError(
                    f"{command}: plugins {sorted(set(names))} use optimizer-step hooks, which this trainer cannot "
                    "run (with fp32 master weights or FSDP shards its optimizer does not step the module's parameters)"
                )
        if self.mgr:
            logger.info(f"{command} plugins: {', '.join(PluginManager._name(p) for p in self.mgr)}")
            self.mgr.setup()
        for p in self.mgr:
            if p.feature_requests(ctx):
                raise PluginError(
                    f"{command}: plugin {PluginManager._name(p)} asks for hidden-state targets "
                    "(feature_requests), which only pgs train's distillation computes"
                )

    def __bool__(self) -> bool:
        return bool(self.mgr)

    def transform_model(self, model: nn.Module) -> nn.Module:
        from palingenesis.checkpoint import hf_state_dict

        if not self.mgr:
            return model
        self._base_keys = set(hf_state_dict(model.state_dict()))
        return self.mgr.transform_model(model)

    def param_groups(self, model: nn.Module, optimizer) -> None:
        overrides = self.mgr.param_groups(model) if self.mgr else []
        if not overrides:
            return
        if not self.optimizer_hooks:
            raise PluginError(
                f"pgs {self.trainer}: plugin parameter groups are not supported (the optimizer steps fp32 master "
                "copies); e.g. float_qat scales: learned -> use scales: mse"
            )
        moved = apply_param_groups(optimizer, model, overrides)
        logger.info(f"plugin parameter groups: {moved} parameters moved")

    def on_train_start(self, model: nn.Module, step: int) -> None:
        self.ctx.step = step
        self.mgr.on_train_start(model)

    def on_step_start(self, model: nn.Module, step: int) -> None:
        """Before an optimizer step's forwards (`step` steps done)."""
        self.ctx.step = step
        self.mgr.on_forward_start(model, {})

    def on_before_optimizer_step(self, model: nn.Module, optimizer) -> None:
        self.mgr.on_before_optimizer_step(model, optimizer)

    def on_after_optimizer_step(self, model: nn.Module, optimizer, step: int) -> None:
        self.mgr.on_after_optimizer_step(model, optimizer)
        self.ctx.step = step

    def metrics(self, model: nn.Module, step: int) -> dict[str, float]:
        self.ctx.step = step
        return self.mgr.metrics(model) if self.mgr else {}

    def rollout_weights(self, named: Iterable) -> Iterable:
        return self.mgr.rollout_weights(named) if self.mgr else named

    def transforms_rollout_weights(self) -> bool:
        return bool(self.mgr) and self.mgr.transforms_rollout_weights()

    def checkpoint_state(self, state: dict) -> dict:
        """A resume checkpoint's tensors: the architecture's only (what plugins added is in their state)."""
        if self._base_keys is None:
            return state
        return {k: v for k, v in state.items() if k in self._base_keys}

    def export(self, model: nn.Module, path) -> Callable[[dict], dict]:
        """The export function of a final model saved at `path` (checkpoint._save_gathered_or_local's `export`):
        the plugins' export_state_dict, then their on_export_saved once the model is written."""

        def run(state: dict) -> dict:
            self.ctx.export_dir = str(path)
            try:
                return self.mgr.export_state_dict(state, model)
            finally:
                self.ctx.export_dir = ""

        run.after_save = self.mgr.on_export_saved  # type: ignore[attr-defined]
        return run

    def save_state(self, path, main: bool) -> None:
        """The plugins' state into <path>/plugins.pt (every rank calls: a state may gather; the main rank writes)."""
        state = self.mgr.state_dict() if self.mgr else {}
        if main and any(state.values()):
            import torch

            Path(path).mkdir(parents=True, exist_ok=True)
            torch.save(state, Path(path) / PLUGIN_STATE_FILE)

    def load_state(self, path) -> None:
        file = Path(path) / PLUGIN_STATE_FILE
        if file.exists():
            import torch

            self.mgr.load_state_dict(torch.load(file, map_location="cpu", weights_only=False))
            logger.info(f"Plugin state restored from {file}")
        elif self.mgr.implementing("state_dict"):
            logger.warning(f"No plugin state in {path}: plugins resume from their initial state")

    def on_train_end(self, model: nn.Module) -> None:
        if self.mgr:
            self.mgr.on_train_end(model)
