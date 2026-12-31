"""Liger Kernel + selective activation checkpointing for memory efficiency.

Two orthogonal optimizations that compose well:
1. Liger Kernel: Fused Triton ops (CE, RMSNorm, SwiGLU, RoPE) — 20% throughput, 60% memory
2. Selective AC: Save expensive ops (attention, matmuls), recompute cheap ones (norms, activations)
"""

import contextlib
import logging

import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper as ptd_checkpoint_wrapper,
)
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

logger = logging.getLogger(__name__)


# ─── Liger Kernel ─────────────────────────────────────────────────────────────


def apply_liger_kernel(model_type: str | None) -> bool:
    """Patch the HF implementation of `model_type` (the model config's `model_type`,
    e.g. "qwen3", "qwen3_5", "llama") with Liger's fused kernels: RMSNorm, SwiGLU, RoPE
    and the model-specific extras Liger provides. Call BEFORE the model is created.

    Liger's loss patches stay off: the trainer computes the loss itself from hidden
    states (chunked CE, DEFT, DPO, SeCO), never through the model's forward.
    Returns whether a patch was applied.
    """
    try:
        from liger_kernel.transformers.monkey_patch import MODEL_TYPE_TO_APPLY_LIGER_FN, _apply_liger_kernel
    except ImportError:
        logger.warning("liger-kernel not installed: training without its fused kernels.")
        return False

    if model_type not in MODEL_TYPE_TO_APPLY_LIGER_FN:
        logger.info(f"Liger Kernel has no patch for model_type={model_type!r}: training without it.")
        return False
    _apply_liger_kernel(model_type, cross_entropy=False, fused_linear_cross_entropy=False)
    logger.info(f"Liger Kernel applied for model_type={model_type}")
    return True


# ─── Gated RMSNorm with one rounding ─────────────────────────────────────────

# model_type -> (transformers module, its pure-torch gated RMSNorm: rms_norm(x) * weight * silu(gate), norm first)
_GATED_NORMS = {
    "qwen3_5": ("qwen3_5", "Qwen3_5RMSNormGated"),
    "qwen3_5_text": ("qwen3_5", "Qwen3_5RMSNormGated"),
    "qwen3_5_moe": ("qwen3_5_moe", "Qwen3_5MoeRMSNormGated"),
    "qwen3_5_moe_text": ("qwen3_5_moe", "Qwen3_5MoeRMSNormGated"),
    "qwen3_next": ("qwen3_next", "Qwen3NextRMSNormGated"),
    "olmo_hybrid": ("olmo_hybrid", "OlmoHybridRMSNormGated"),
}


def gated_rms_norm_one_rounding(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
    """rms_norm(x) * weight * silu(gate) in fp32, rounded once to the input dtype: the operations, in order, of
    vLLM's RMSNormGated (forward_static, norm before gate) and the math of flash-linear-attention's
    FusedRMSNormGated kernel. transformers' fallback rounds to the input dtype after the norm and again after the
    weight (for bf16 weights) before the gate and the final rounding."""
    input_dtype = hidden_states.dtype
    x = hidden_states.float()
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    out = x * torch.rsqrt(variance + self.variance_epsilon) * self.weight.float()
    if gate is not None:
        out = out * nn.functional.silu(gate.float())
    return out.to(input_dtype)


def match_vllm_gated_norm(model_type: str | None) -> bool:
    """Patch the pure-torch gated RMSNorm of `model_type`'s linear-attention layers (the class, so call it before
    the model is created; the policy, a reference model and hf rollouts all use it) to round once, as vLLM does.
    With flash-linear-attention installed transformers uses its fused kernel instead, which already rounds once.
    Returns whether a class was patched."""
    import importlib

    if model_type not in _GATED_NORMS:
        return False
    module_name, class_name = _GATED_NORMS[model_type]
    try:
        module = importlib.import_module(f"transformers.models.{module_name}.modeling_{module_name}")
    except ImportError:
        return False
    cls = getattr(module, class_name, None)
    if cls is None:
        return False
    cls.forward = gated_rms_norm_one_rounding
    if getattr(module, "FusedRMSNormGated", None) is not None:
        logger.info(f"{class_name} patched to round once; flash-linear-attention's fused kernel (one rounding) is used")
    else:
        logger.info(f"{class_name} patched to round once, as vLLM's RMSNormGated")
    return True


def model_type_of(name_or_path: str, trust_remote_code: bool = False) -> str | None:
    """`model_type` of a model's config (its text config for multimodal checkpoints
    loaded as causal LMs, when Liger knows only that one)."""
    from transformers import AutoConfig

    try:
        config = AutoConfig.from_pretrained(name_or_path, trust_remote_code=trust_remote_code)
    except Exception as exc:
        logger.warning(f"Could not read the config of {name_or_path!r} ({exc}); kernel patches not applied.")
        return None
    return getattr(config, "model_type", None)


# ─── Activation Checkpointing ────────────────────────────────────────────────


# Ops whose outputs are always expensive to recompute: saved unconditionally by the
# selective policy (attention kernels and FSDP/TP reduce-scatter). Matmul ops are handled
# separately in `_selective_policy` with shape-aware filtering so LoRA low-rank projections,
# DeltaNet per-head gates, MoE routers, huge MLP expansions, and dead down_proj outputs do
# not bloat activation memory or scramble parity.
def _always_save_ops() -> set:
    names = (
        ("aten", "_scaled_dot_product_flash_attention"),
        ("aten", "_scaled_dot_product_efficient_attention"),
        ("aten", "_scaled_dot_product_cudnn_attention"),
        ("aten", "_scaled_dot_product_fused_attention_overrideable"),
        ("aten", "_flash_attention_forward"),
        ("aten", "_efficient_attention_forward"),
        ("_c10d_functional", "reduce_scatter_tensor"),
    )
    ops = set()
    for namespace, op in names:
        packet = getattr(getattr(torch.ops, namespace), op, None)
        if packet is not None and hasattr(packet, "default"):
            ops.add(packet.default)
    return ops


_ALWAYS_SAVE_OPS = _always_save_ops()
_MM_OPS = {
    torch.ops.aten.mm.default,
    torch.ops.aten.addmm.default,
    torch.ops.aten.bmm.default,
}
_SAVE_OPS = _ALWAYS_SAVE_OPS | _MM_OPS
_SAC_MIN_DIM = 256


def _lora_linear_fwd_op():
    ns = getattr(torch.ops, "palingenesis", None)
    packet = getattr(ns, "lora_linear_fwd", None) if ns is not None else None
    return getattr(packet, "default", None) if packet is not None else None


def _sac_thresholds(model: nn.Module) -> tuple[int, int | None]:
    """Derive `(min_dim, mlp_dim)` for `_selective_policy` from `model.config` when available.

    Real LLMs (`hidden_size >= 1024`) get `min_dim = 256` and `mlp_dim = intermediate_size`;
    tiny test models scale `min_dim` proportionally (`hidden_size // 4`) so low-rank LoRA /
    router / gate projections are still skipped while full-width attention projections remain
    eligible for selective saving.
    """
    cfg = getattr(model, "config", None)
    if cfg is not None:
        cfg = getattr(cfg, "text_config", cfg)
    hidden = getattr(cfg, "hidden_size", None) if cfg is not None else None
    inter = getattr(cfg, "intermediate_size", None) if cfg is not None else None
    min_dim = min(_SAC_MIN_DIM, max(1, hidden // 4)) if isinstance(hidden, int) and hidden > 0 else _SAC_MIN_DIM
    mlp_dim = inter if isinstance(inter, int) and isinstance(hidden, int) and inter > hidden else None
    return min_dim, mlp_dim


def sac_routes_saved_tensors_hooks() -> bool:
    """Whether this torch's checkpoint can route what selective checkpointing keeps through the saved-tensor hooks
    around it (torch.utils.checkpoint's respect_saved_tensors_hooks), so activation offload can move those too."""
    import inspect

    from torch.utils.checkpoint import checkpoint

    try:
        return "respect_saved_tensors_hooks" in inspect.signature(checkpoint).parameters
    except (TypeError, ValueError):
        return False


def layer_has_custom_graph_break(layer: nn.Module) -> bool:
    """Whether `layer` contains recurrent/SSM or MoE custom-op submodules known to graph-break inside
    outer-compiled checkpoint wrappers (Gated DeltaNet, Mamba, MoE routed experts). Graph-clean dense
    attention+MLP layers return False and should compile the outer checkpoint wrapper so SAC sees GEMMs."""
    for name, mod in layer.named_modules():
        if name == "":
            continue
        cls_name = type(mod).__name__.lower()
        leaf = name.rsplit(".", 1)[-1].lower()
        if leaf in ("linear_attn", "mamba", "ssm", "block_sparse_moe", "experts") or any(
            tok in cls_name for tok in ("deltanet", "mamba", "sparsemoe", "moe")
        ):
            return True
    return False


def apply_activation_checkpointing(
    model: nn.Module,
    mode: str = "selective",
    respect_saved_tensors_hooks: bool | None = None,
    keep_layers: int = 0,
    offload_manager=None,
):
    """Apply activation checkpointing to transformer layers.

    Modes:
        - "full": Recompute entire layer during backward (maximum memory savings)
        - "selective": Save expensive ops (SDPA, every other matmul), recompute the rest
                       (inspired by torchtitan's SelectiveAC — best memory/compute tradeoff)
        - "none": No checkpointing

    keep_layers: Leave the last `keep_layers` layers uncheckpointed (partial checkpointing for
        continuous memory/speed tradeoffs between full GC and no GC).
    respect_saved_tensors_hooks (selective): whether the tensors selective checkpointing keeps go through the
    saved-tensor hooks active around the layer (activation offload: True moves them, False keeps them on the GPU).
    None: torch's default. Ignored on torch versions without the option (they never route them).
    offload_manager (full): optional `BoundaryOffloadManager` — wraps each layer with
        `OffloadedCheckpointWrapper` instead of `ptd_checkpoint_wrapper` so boundary `hidden_states`
        offload asynchronously to `HostArena` with zero saved-tensor hooks and zero compile graph breaks.
    """
    layers = _find_layers(model)
    if not layers:
        logger.warning("No transformer layers found for activation checkpointing")
        return

    if mode == "none":
        return

    n_total = len(layers)
    n_keep = max(0, min(int(keep_layers or 0), n_total))
    target_layers = layers[: n_total - n_keep] if n_keep else layers
    if not target_layers:
        logger.info(f"Activation checkpointing skipped (keep_layers={n_keep} >= {n_total} layers)")
        return

    sac_hooks = {}
    if respect_saved_tensors_hooks is not None and sac_routes_saved_tensors_hooks():
        sac_hooks["respect_saved_tensors_hooks"] = respect_saved_tensors_hooks
    from palingenesis.activation_offload import OffloadedCheckpointWrapper, module_has_active_dropout
    from palingenesis.moe import checkpoint_contexts, find_moe_layers

    # MoE layers: the recomputation must route as the forward did (palingenesis.moe.checkpoint_contexts)
    moe = bool(find_moe_layers(model))
    sac_min_dim, sac_mlp_dim = _sac_thresholds(model) if mode == "selective" else (_SAC_MIN_DIM, None)
    use_boundary_offload = mode == "full" and offload_manager is not None

    for layer_id, layer_module in target_layers:
        if not any(True for _ in layer_module.parameters()):  # a layer of another pipeline stage: nothing to save
            continue
        preserve_rng = module_has_active_dropout(layer_module)
        if mode == "full":
            if use_boundary_offload:
                wrapped = OffloadedCheckpointWrapper(
                    layer_module,
                    offload_manager,
                    int(layer_id),
                    preserve_rng_state=preserve_rng,
                    context_fn=checkpoint_contexts if moe else None,
                )
            else:
                wrapped = ptd_checkpoint_wrapper(
                    layer_module,
                    preserve_rng_state=preserve_rng,
                    **({"context_fn": checkpoint_contexts} if moe else {}),
                )
        elif mode == "selective":
            wrapped = ptd_checkpoint_wrapper(
                layer_module,
                context_fn=lambda: _combined_contexts(
                    create_selective_checkpoint_contexts(_selective_policy(min_dim=sac_min_dim, mlp_dim=sac_mlp_dim)),
                    checkpoint_contexts() if moe else None,
                ),
                preserve_rng_state=preserve_rng,
                **sac_hooks,
            )
        else:
            continue

        # Replace in parent
        _replace_layer(model, layer_id, wrapped)

    kept_note = f" (kept last {n_keep} layers uncheckpointed)" if n_keep else ""
    offload_note = " with boundary host offload" if use_boundary_offload else ""
    logger.info(
        f"Applied {mode} activation checkpointing{offload_note} to {len(target_layers)}/{n_total} layers{kept_note}"
    )


def _combined_contexts(first: tuple, second: tuple | None) -> tuple:
    """Two (forward, recomputation) context pairs of torch.utils.checkpoint's context_fn entered together."""
    if second is None:
        return first

    @contextlib.contextmanager
    def both(a, b):
        with a, b:
            yield

    return both(first[0], second[0]), both(first[1], second[1])


def _mm_kn(func, args, lora_op) -> tuple[object, object] | None:
    """Return `(K, N)` projection dimensions for a matmul op, or `None` if unrecognized."""
    if func is lora_op:
        if len(args) >= 2 and isinstance(args[1], torch.Tensor) and args[1].ndim == 2:
            return args[1].shape[1], args[1].shape[0]
        return None
    if func is torch.ops.aten.addmm.default:
        if len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
            if args[1].ndim >= 2 and args[2].ndim >= 2:
                return args[1].shape[-1], args[2].shape[-1]
        return None
    if len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
        if args[0].ndim >= 2 and args[1].ndim >= 2:
            return args[0].shape[-1], args[1].shape[-1]
    return None


def _selective_policy(min_dim: int = _SAC_MIN_DIM, mlp_dim: int | None = None):
    """Shape- and LoRA-aware Selective AC policy.

    - Always `MUST_SAVE` attention kernels (SDPA/flash/efficient/cudnn) and reduce-scatter.
    - For `aten.mm` / `aten.addmm` / `aten.bmm` and `palingenesis::lora_linear_fwd`:
      1. Skip tiny / low-rank projections (`K <= min_dim` or `N <= min_dim`): LoRA rank
         projections & `addmm` epilogues, Qwen3.5 DeltaNet `in_proj_a`/`in_proj_b`, MoE
         routers, and small head-dim attention bmms are trivially cheap to recompute and
         must never consume cache slots or scramble parity.
      2. Skip huge MLP expansions (`gate_proj`/`up_proj`, `N >= mlp_dim` and `N > K`, or
         `N >= 2 * K` when `mlp_dim` is unknown) and dead MLP contractions (`down_proj`,
         `K >= mlp_dim` and `K > N`) whose outputs are added straight into the residual.
      3. Among remaining full-width projections, save every odd op using separate forward /
         recompute counters so LoRA saves the exact same projections and bytes as full FT.
    """
    counts = {"forward": 0, "recompute": 0}
    lora_op = _lora_linear_fwd_op()

    def policy(ctx, func, *args, **kwargs) -> CheckpointPolicy:
        if func in _ALWAYS_SAVE_OPS:
            return CheckpointPolicy.MUST_SAVE
        if func in _MM_OPS or (lora_op is not None and func is lora_op):
            dims = _mm_kn(func, args, lora_op)
            if dims is not None:
                k, n = dims
                if (isinstance(k, int) and k <= min_dim) or (isinstance(n, int) and n <= min_dim):
                    return CheckpointPolicy.PREFER_RECOMPUTE
                if isinstance(k, int) and isinstance(n, int):
                    if mlp_dim is not None:
                        if (n >= mlp_dim and n > k) or (k >= mlp_dim and k > n):
                            return CheckpointPolicy.PREFER_RECOMPUTE
                    elif n >= 2 * k:
                        return CheckpointPolicy.PREFER_RECOMPUTE
            key = "recompute" if ctx.is_recompute else "forward"
            counts[key] += 1
            return CheckpointPolicy.MUST_SAVE if counts[key] % 2 == 1 else CheckpointPolicy.PREFER_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return policy


def _find_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Find transformer layers for checkpointing."""
    for attr_path in ("model.language_model.layers", "model.layers", "transformer.h", "transformer.layers"):
        obj = model
        try:
            for part in attr_path.split("."):
                obj = getattr(obj, part)
            if hasattr(obj, "__iter__"):
                return [(str(i), m) for i, m in enumerate(obj)]
        except (AttributeError, TypeError):
            continue
    return []


def _replace_layer(model: nn.Module, layer_id: str, new_module: nn.Module):
    """Replace a layer in the model's layer list."""
    for attr_path in ("model.language_model.layers", "model.layers", "transformer.h", "transformer.layers"):
        obj = model
        try:
            for part in attr_path.split("."):
                obj = getattr(obj, part)
            if hasattr(obj, "__setitem__"):
                obj[int(layer_id)] = new_module
                return
        except (AttributeError, TypeError, ValueError):
            continue


# ─── Per-layer torch.compile (shared by SFT / DPO / RL / OPD) ───────────────


def compile_layers(
    model: nn.Module,
    backend: str = "inductor",
    mode: str = "default",
    *,
    dynamic: bool | None = None,
) -> int:
    """Compile each transformer layer individually in place (like torchtitan).

    In-place `nn.Module.compile()` preserves the module tree and parameter names (no `_orig_mod.`
    prefix added to state_dict / vLLM weight-push names). Graph-clean checkpointed layers compile
    the outer wrapper so selective AC sees every `aten.mm` / `aten.addmm`; layers with custom-op
    graph breaks (DeltaNet, Mamba, MoE) or `OffloadedCheckpointWrapper` (`_compile_inner=True`)
    compile the inner layer so compilation stays unbroken inside.

    Returns the number of layers compiled.
    """
    for flag in ("capture_scalar_outputs", "skip_fwd_side_effects_in_bwd_under_checkpoint"):
        if hasattr(torch._dynamo.config, flag):
            setattr(torch._dynamo.config, flag, True)
        else:
            logger.debug(f"torch._dynamo.config.{flag} not available in torch {torch.__version__}; skipping")

    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 24)

    compile_kwargs: dict = {"backend": backend, "fullgraph": False}
    if mode != "default":
        compile_kwargs["mode"] = mode
    if dynamic is not None:
        compile_kwargs["dynamic"] = dynamic

    root = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
    for attr_path in ("model.language_model.layers", "model.layers", "transformer.h", "transformer.layers"):
        obj = root
        try:
            for part in attr_path.split("."):
                obj = getattr(obj, part)
            if not hasattr(obj, "__iter__"):
                continue
            count = 0
            for layer in obj:
                inner = getattr(layer, "_checkpoint_wrapped_module", layer)
                if inner is not layer and (
                    getattr(layer, "_compile_inner", False) or layer_has_custom_graph_break(inner)
                ):
                    inner.compile(**compile_kwargs)
                else:
                    layer.compile(**compile_kwargs)
                count += 1
            return count
        except (AttributeError, TypeError):
            continue
    return 0


# ─── Activation-lean SwiGLU (eager no-GC without Liger) ─────────────────────


class _SwiGLUMulFunction(torch.autograd.Function):
    """`silu(gate) * up` saving only `(gate, up)` and recomputing `silu(gate)` in backward.

    In eager mode (`model.compile=False`, `use_liger_kernel=False`, `gradient_checkpointing="none"`),
    PyTorch's unfused `F.silu(gate) * up` saves three `[B, S, intermediate]` tensors (`gate`,
    `silu(gate)`, `up`); recomputing `silu(gate)` eliminates one full intermediate tensor per layer
    (~25% MLP activation reduction). Under `torch.compile`, AOTAutograd's Min-Cut partitioner
    already recomputes `silu(gate)` automatically, and this function compiles cleanly with
    `fullgraph=True` (zero graph breaks).
    """

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(gate, up)
        return nn.functional.silu(gate) * up

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        sig = torch.sigmoid(gate)
        silu_g = gate * sig
        d_up = grad_out * silu_g
        d_gate = grad_out * up * (sig * (1.0 + gate * (1.0 - sig)))
        return d_gate, d_up


def _is_silu_act(act_fn) -> bool:
    if act_fn is nn.functional.silu:
        return True
    if isinstance(act_fn, nn.SiLU):
        return True
    return type(act_fn).__name__ in ("SiLU", "SiLUActivation")


_KNOWN_STANDARD_SWIGLU = frozenset(
    {
        "LlamaMLP",
        "Qwen2MLP",
        "Qwen3MLP",
        "Qwen3_5MLP",
        "Qwen3MoeMLP",
        "Qwen3_5MoeMLP",
        "MistralMLP",
        "MixtralBlockSparseTop2MLP",
        "DeepseekV3MLP",
        "Olmo2MLP",
        "SmolLM3MLP",
        "GemmaMLP",
    }
)


def _swiglu_matches_original(mod: nn.Module, orig_forward) -> bool:
    """Verify `orig_forward(x)` equals `down_proj(silu(gate_proj(x)) * up_proj(x))` and has no active dropout."""
    for child in mod.modules():
        if isinstance(child, nn.Dropout) and getattr(child, "p", 0.0) > 0:
            return False
    w = getattr(mod.gate_proj, "weight", None)
    if w is None or not isinstance(w, torch.Tensor) or w.device.type == "meta":
        return type(mod).__name__ in _KNOWN_STANDARD_SWIGLU
    was_training = mod.training
    try:
        mod.eval()
        with torch.no_grad():
            x = torch.randn(1, 2, mod.gate_proj.in_features, device=w.device, dtype=w.dtype)
            ref = orig_forward(x)
            if not isinstance(ref, torch.Tensor):
                return False
            cand = mod.down_proj(nn.functional.silu(mod.gate_proj(x)) * mod.up_proj(x))
            return ref.shape == cand.shape and torch.allclose(ref.float(), cand.float(), rtol=1e-3, atol=1e-4)
    except Exception:
        return False
    finally:
        mod.train(was_training)


def apply_lean_swiglu(model: nn.Module) -> int:
    """Replace standard SwiGLU `down_proj(silu(gate_proj(x)) * up_proj(x))` forwards with
    `_SwiGLUMulFunction` when running eager without Liger or gradient checkpointing.

    Skips Liger-patched MLPs, tiled MLPs, non-SiLU MLPs, dropout MLPs, and custom-scaled MLPs
    (e.g. Falcon-H1 multipliers) by verifying output equivalence before patching. Returns number of MLPs wrapped.
    """
    import functools

    wrapped = 0
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in ("mlp", "feed_forward", "shared_expert"):
            continue
        if getattr(mod, "_pgs_tiled_mlp", False) or getattr(mod, "_pgs_lean_swiglu", False):
            continue
        if type(mod).__name__.startswith("Liger"):
            continue
        if not (
            hasattr(mod, "gate_proj")
            and hasattr(mod, "up_proj")
            and hasattr(mod, "down_proj")
            and hasattr(mod, "act_fn")
            and _is_silu_act(mod.act_fn)
        ):
            continue
        orig_forward = mod.forward
        if not _swiglu_matches_original(mod, orig_forward):
            continue

        @functools.wraps(orig_forward)
        def lean_forward(x: torch.Tensor, _mod=mod) -> torch.Tensor:
            return _mod.down_proj(_SwiGLUMulFunction.apply(_mod.gate_proj(x), _mod.up_proj(x)))

        mod.forward = lean_forward
        mod._pgs_lean_swiglu = True
        wrapped += 1
    if wrapped:
        logger.info(f"Activation-lean SwiGLU enabled on {wrapped} MLP module(s)")
    return wrapped
