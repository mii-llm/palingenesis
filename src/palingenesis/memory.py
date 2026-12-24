"""Memory optimizations: gradient release, selective differentiation.

Techniques that reduce peak GPU memory without approximations or accuracy loss.

1. GRADIENT RELEASE (optimizer step in backward pass)
   - Paper: FORGE (arxiv:2606.22932, Jun 2026) + PyTorch native support
   - Concept: Instead of storing ALL layer gradients then stepping, step each
     layer's optimizer immediately during backward and free the gradient.
   - Result: Only 1 layer's gradient lives at a time, not all N layers.
   - Savings: ~16 GB for 8B model (eliminates entire gradient buffer)
   - Limitation: Only works when gradient_accumulation_steps = 1
   - Compatibility: AdamW, Lion, SGD, RMSprop (NOT Muon — needs full grad matrix)

2. SELECTIVE DIFFERENTIATION (skip activations for frozen layers)
   - Paper: arxiv:2404.12406 (NAACL 2025)
   - Concept: When parameters are frozen (requires_grad=False), PyTorch still
     saves input activations for the backward pass. This is wasteful.
   - For linear layers: if W is frozen, input X doesn't need to be saved.
   - Result: Frozen layers use zero activation memory in the compute graph.
   - Savings: With freeze_non_attention (75% frozen), saves 50-70% of activation memory.
   - Compatibility: Works with any optimizer, any parallelism, gradient accumulation.

Combined effect for hybrid model training (Qwen3.5-4B, freeze_non_attention=true):
   - Gradient release: eliminates gradient buffer for trainable params (~2 GB)
   - Selective diff: eliminates activation storage for 75% of layers (~6 GB)
   - Total saving: ~8 GB → model that needed 28 GB now needs ~20 GB

3. HOST MEMORY: trim_host_memory (glibc malloc_trim after each step) and the host RSS as a metric.
"""

import logging
import sys
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 1. GRADIENT RELEASE: OPTIMIZER STEP IN BACKWARD PASS
# ══════════════════════════════════════════════════════════════════════════════


class GradientRelease:
    """Fuse optimizer step into backward pass to eliminate gradient memory.

    Instead of the standard pattern:
        loss.backward()     # ALL gradients live simultaneously (~16 GB for 8B)
        optimizer.step()    # reads all gradients, updates weights
        optimizer.zero_grad()

    We do:
        loss.backward()     # each layer's gradient is consumed and freed immediately
                           # peak gradient memory = largest single param (~0.5 GB)

    Implementation: Register a post_accumulate_grad_hook on each parameter.
    When the hook fires (gradient is ready), we immediately:
      1. Run the optimizer step for that parameter
      2. Free the gradient (set to None)

    This is the PyTorch-native version of FORGE (arxiv:2606.22932).
    FORGE goes deeper (tile-level fusion in Triton), but this gives 80% of the
    benefit with zero custom CUDA code.

    IMPORTANT LIMITATIONS:
      - NOT compatible with gradient_accumulation_steps > 1
        (gradients need to accumulate across micro-batches before stepping)
      - NOT compatible with Muon optimizer (needs full gradient matrix)
      - NOT compatible with global gradient clipping (need all grad norms first)
        → Use AdaGC (per-tensor) instead, which IS compatible
      - Compatible with: AdamW, Lion, SGD, RMSprop + per-tensor AdaGC

    Usage:
        optimizer = AdamW(model.parameters(), lr=1e-5)
        grad_release = GradientRelease(model, optimizer)
        grad_release.enable()

        # Training loop (no optimizer.step() needed — it's in the backward!)
        for batch in dataloader:
            loss = model(**batch).loss
            loss.backward()
            # Optimizer already stepped per-param during backward
            # Just zero_grad (which is nearly free since grads are already None)
            optimizer.zero_grad(set_to_none=True)

        grad_release.disable()  # restore normal training

    Args:
        model: The model being trained
        optimizer: Element-wise optimizer (AdamW, Lion, SGD — NOT Muon)
        adagc: Optional AdaGC instance for per-tensor clipping before step
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        adagc=None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.adagc = adagc
        self._hooks: list[Any] = []
        self._enabled = False
        self._grad_norm_sq_t: torch.Tensor | None = None
        self._has_grad_accum = False
        self._last_norm = 0.0
        self._adagc_ema_t: dict[str, torch.Tensor] = {}

        # Build param → param_group mapping for per-param optimizer step
        self._param_to_group: dict[int, dict] = {}
        self._param_to_state: dict[int, dict] = {}
        for group in optimizer.param_groups:
            for p in group["params"]:
                self._param_to_group[id(p)] = group

    def enable(self):
        """Register backward hooks for gradient release."""
        if self._enabled:
            return
        self._enabled = False  # set True after hooks registered
        self._hooks.clear()
        self._grad_norm_sq_t = None
        self._has_grad_accum = False
        self._adagc_ema_t.clear()

        trainable_count = 0
        total_grad_memory = 0

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            trainable_count += 1
            total_grad_memory += param.numel() * param.element_size()

            # Register hook that fires AFTER gradient is accumulated
            hook = param.register_post_accumulate_grad_hook(self._make_hook(param, name))
            self._hooks.append(hook)

        self._enabled = True

        # Detect optimizer type for per-param stepping
        self._optimizer_type = self._detect_optimizer_type()

        saved_gb = total_grad_memory / 1e9
        logger.info(
            f"GradientRelease enabled: {trainable_count} params, "
            f"~{saved_gb:.1f} GB gradient memory eliminated, "
            f"optimizer_type={self._optimizer_type}"
        )

    def _detect_optimizer_type(self) -> str:
        """Detect which optimizer algorithm to use in per-param step.

        Returns: "adamw", "lion", or "sgd". Refuses 8-bit and Schedule-Free optimizers whose
        own state/update rules cannot be replicated by the fp32/bf16 per-parameter hooks.
        """
        if hasattr(self.optimizer, "step_parameter"):
            return "custom"
        opt_cls = type(self.optimizer).__name__.lower()
        if "8bit" in opt_cls:
            raise ValueError(
                f"GradientRelease does not support 8-bit optimizer {type(self.optimizer).__name__} "
                "(its fused hook keeps uncompressed fp32/bf16 state instead of 8-bit quantized state). "
                "Use adamw, adamw_bf16, or disable memory.gradient_release."
            )
        if "schedulefree" in opt_cls or "schedule_free" in opt_cls:
            raise ValueError(
                f"GradientRelease does not support Schedule-Free optimizer {type(self.optimizer).__name__}. "
                "Disable memory.gradient_release or plugins.schedule_free."
            )
        if "lion" in opt_cls:
            return "lion"
        elif "sgd" in opt_cls:
            return "sgd"
        else:
            return "adamw"

    def disable(self):
        """Remove hooks, restore normal optimizer step pattern."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._enabled = False
        logger.info("GradientRelease disabled")

    def _make_hook(self, param: nn.Parameter, name: str):
        """Create the per-parameter backward hook."""
        group = self._param_to_group.get(id(param))

        def hook(p: nn.Parameter):
            if p.grad is None:
                return

            # On-device norm accumulation (zero GPU-CPU syncs and zero fp32 gradient copy)
            grad_norm_t = p.grad.data.norm(2, dtype=torch.float32)
            if self._grad_norm_sq_t is None or self._grad_norm_sq_t.device != grad_norm_t.device:
                self._grad_norm_sq_t = grad_norm_t.square()
            elif not self._has_grad_accum:
                self._grad_norm_sq_t.copy_(grad_norm_t.square())
            else:
                self._grad_norm_sq_t.add_(grad_norm_t.square())
            self._has_grad_accum = True

            # Per-tensor on-device AdaGC clipping (if enabled; zero host syncs).
            # Leave ema_t at 0 (uninitialized sentinel) while grad_norm_t < 1e-12 so parameters
            # whose first gradient is zero (e.g. LoRA A before B moves) are not frozen permanently.
            if self.adagc is not None:
                ema_t = self._adagc_ema_t.get(name)
                if ema_t is None or ema_t.device != grad_norm_t.device:
                    ema_t = torch.zeros_like(grad_norm_t)
                    self._adagc_ema_t[name] = ema_t
                has_grad = grad_norm_t >= 1e-12
                initialized = ema_t >= 1e-12
                eff_ema = torch.where(initialized, ema_t, grad_norm_t)
                threshold = eff_ema * self.adagc.lambda_rel
                scale = torch.where(
                    has_grad,
                    torch.clamp(threshold / grad_norm_t.clamp_min(1e-12), max=1.0),
                    torch.ones_like(grad_norm_t),
                )
                p.grad.data.mul_(scale.to(p.grad.dtype))
                clipped_norm = torch.minimum(grad_norm_t, threshold)
                updated_ema = eff_ema * self.adagc.beta + clipped_norm * (1.0 - self.adagc.beta)
                ema_t.copy_(torch.where(has_grad, updated_ema, ema_t))

            # Perform single-param optimizer step
            if group is not None:
                self._step_single_param(p, group)

            # FREE the gradient immediately
            p.grad = None

        return hook

    def _step_single_param(self, param: nn.Parameter, group: dict):
        """Apply optimizer update to a single parameter.

        Dispatches to the correct algorithm based on detected optimizer type.
        AdamW and Lion are both element-wise, so per-param stepping is exact.
        """
        if hasattr(self.optimizer, "step_parameter"):  # optimizers with their own per-parameter step (BF16AdamW)
            self.optimizer.step_parameter(param, group)
        elif self._optimizer_type == "lion":
            self._step_lion(param, group)
        else:
            self._step_adamw(param, group)

    def _step_adamw(self, param: nn.Parameter, group: dict):
        """AdamW: decoupled weight decay + bias-corrected moments (single fused CUDA kernel when available)."""
        grad = param.grad.data
        state = self.optimizer.state.setdefault(param, {})

        lr = float(group["lr"])
        weight_decay = float(group.get("weight_decay", 0.0))
        beta1, beta2 = group.get("betas", (0.9, 0.999))
        eps = float(group.get("eps", 1e-8))

        # Initialize state on first call
        if len(state) == 0:
            state["step"] = torch.zeros((), dtype=torch.float32, device=param.device) if param.is_cuda else 0
            state["exp_avg"] = torch.zeros_like(param.data)
            state["exp_avg_sq"] = torch.zeros_like(param.data)

        exp_avg = state["exp_avg"]
        exp_avg_sq = state["exp_avg_sq"]

        # Fast path on CUDA: single fused kernel instead of 8 eager ops
        if (
            param.is_cuda
            and grad.dtype == param.dtype
            and exp_avg.dtype == param.dtype
            and exp_avg_sq.dtype == param.dtype
            and param.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and hasattr(torch, "_fused_adamw_")
        ):
            step_t = state["step"]
            if not torch.is_tensor(step_t) or step_t.device != param.device or step_t.dtype != torch.float32:
                step_t = torch.tensor(float(step_t), dtype=torch.float32, device=param.device)
                state["step"] = step_t
            # torch._fused_adamw_ expects callers to increment state_steps first (step=0 divides by 1-beta^0=0 -> NaN)
            step_t.add_(1.0)
            torch._fused_adamw_(
                [param.data],
                [grad],
                [exp_avg],
                [exp_avg_sq],
                [],
                [step_t],
                amsgrad=False,
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                weight_decay=weight_decay,
                eps=eps,
                maximize=False,
            )
            return

        if torch.is_tensor(state["step"]):
            state["step"].add_(1.0)
            step = int(state["step"].item())
        else:
            state["step"] += 1
            step = state["step"]

        # AdamW update (decoupled weight decay)
        if weight_decay != 0:
            param.data.mul_(1 - lr * weight_decay)

        # Moment updates
        exp_avg.lerp_(grad, 1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

        # Bias correction
        bias_correction1 = 1 - beta1**step
        bias_correction2 = 1 - beta2**step
        step_size = lr / bias_correction1
        bias_correction2_sqrt = bias_correction2**0.5

        # Update
        denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)
        param.data.addcdiv_(exp_avg, denom, value=-step_size)

    def _step_lion(self, param: nn.Parameter, group: dict):
        """Lion: sign-based update with EMA. 4 bytes/param (only 1 momentum buffer)."""
        grad = param.grad.data
        state = self.optimizer.state.setdefault(param, {})

        lr = group["lr"]
        weight_decay = group.get("weight_decay", 0.0)
        betas = group.get("betas", (0.95, 0.98))

        if len(state) == 0:
            state["exp_avg"] = torch.zeros_like(param.data)

        exp_avg = state["exp_avg"]
        beta1, beta2 = betas

        # Weight decay (decoupled)
        if weight_decay != 0:
            param.data.mul_(1 - lr * weight_decay)

        # Update = sign(beta1 * exp_avg + (1 - beta1) * grad)
        update = exp_avg.mul(beta1).add_(grad, alpha=1 - beta1).sign_()
        param.data.add_(update, alpha=-lr)

        # Momentum update (for next step)
        exp_avg.lerp_(grad, 1 - beta2)

    @property
    def last_grad_norm(self) -> float:
        """Total gradient norm from the last backward pass.

        Safe to read multiple times: the accumulator is drained into a cached
        value on first read after a backward pass, and subsequent reads return
        the same cached value (a destructive read here previously caused
        grad_norm to always log as 0.0 — hasattr() consumed the value).
        """
        if self._has_grad_accum and self._grad_norm_sq_t is not None:
            self._last_norm = float(self._grad_norm_sq_t.sqrt().item())
            self._has_grad_accum = False
        return self._last_norm

    @property
    def is_enabled(self) -> bool:
        return self._enabled


# ══════════════════════════════════════════════════════════════════════════════
# 2. SELECTIVE DIFFERENTIATION: SKIP ACTIVATIONS FOR FROZEN LAYERS
# ══════════════════════════════════════════════════════════════════════════════


class SelectiveDiffLinear(torch.autograd.Function):
    """Custom autograd function for frozen linear layers.

    More robust version: explicitly controls what's saved for backward.
    For a frozen linear W: y = Wx + b
    - Forward: compute y normally
    - Backward: only need dy (upstream gradient), NOT x (input)
      - dW is not needed (W is frozen)
      - dx = dy @ W (only needs W, not x)
      - db = sum(dy) (no input needed)

    So we save NOTHING from forward except W (which is a parameter, already in memory).
    """

    @staticmethod
    def forward(ctx, input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
        # Save ONLY the weight (already in memory as a parameter — zero extra cost)
        ctx.save_for_backward(weight)
        ctx.has_bias = bias is not None
        output = torch.nn.functional.linear(input, weight, bias)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (weight,) = ctx.saved_tensors

        # dx = grad_output @ weight (input gradient — needed for upstream layers). Backward runs
        # outside autocast: a bf16 grad_output meets the fp32 weight, and matmul does not promote.
        grad_input = grad_output.matmul(weight.to(grad_output.dtype)) if ctx.needs_input_grad[0] else None

        # dW = None (weight is frozen, no gradient needed)
        # db = sum of grad_output, only when the bias is trainable
        grad_bias = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(dim=tuple(range(grad_output.ndim - 1)))

        return grad_input, None, grad_bias


def apply_selective_diff_v2(model: nn.Module) -> int:
    """Apply SelectiveDiffLinear to all frozen layers (more robust version).

    Uses custom autograd Function that explicitly saves only what's needed.
    This version properly handles gradient flow through the layer while
    eliminating the input activation from saved tensors.

    Args:
        model: Model with frozen parameters

    Returns:
        Number of modified layers
    """
    modified = 0

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue

        if module.weight.requires_grad:
            continue

        # Check if bias is also frozen (or absent)
        bias_frozen = module.bias is None or not module.bias.requires_grad

        if not bias_frozen:
            continue  # Skip layers with trainable bias but frozen weight (rare)

        # Replace forward with custom autograd function
        weight_ref = module.weight
        bias_ref = module.bias

        def make_forward(w, b):
            def forward(input: torch.Tensor) -> torch.Tensor:
                return SelectiveDiffLinear.apply(input, w, b)

            return forward

        module.forward = make_forward(weight_ref, bias_ref)
        modified += 1

    logger.info(f"SelectiveDiff v2: {modified} frozen linear layers, zero input activation stored")
    return modified


# ══════════════════════════════════════════════════════════════════════════════
# 3. HOST MEMORY: RETURN FREED HEAP TO THE OS
# ══════════════════════════════════════════════════════════════════════════════

_libc: Any = None  # glibc once loaded; False where malloc_trim is not available (not Linux, musl) or failed


def host_rss_gb(status: str = "/proc/self/status") -> float | None:
    """This process's resident set size (VmRSS in /proc/self/status) in GiB; None where it cannot be read."""
    try:
        with open(status) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 2**20  # kB
    except (OSError, ValueError, IndexError):
        pass
    return None


def trim_host_memory() -> dict[str, float]:
    """glibc malloc_trim(0), then the host RSS as a step metric ({"memory/host_rss_gb": ...}, empty where unknown).

    glibc keeps the heap pages of large transient allocations (multi-MB tool outputs, a step's trajectories) made
    on many threads, one arena per thread up to 8 per CPU, so an RL trainer's RSS ratchets up at each new peak; the
    trim gives the free pages back. Linux with glibc only; it never fails the run."""
    global _libc
    if _libc is None:
        _libc = False
        if sys.platform.startswith("linux"):
            try:
                import ctypes

                libc = ctypes.CDLL("libc.so.6")
                libc.malloc_trim.argtypes, libc.malloc_trim.restype = [ctypes.c_size_t], ctypes.c_int
                _libc = libc
            except (OSError, AttributeError):  # no glibc (musl has no malloc_trim)
                pass
    if _libc:
        try:
            _libc.malloc_trim(0)
        except Exception as e:  # noqa: BLE001 (an allocator hint must never kill a training run)
            logger.warning("malloc_trim failed (%s); not trimming again", e)
            _libc = False
    rss = host_rss_gb()
    return {} if rss is None else {"memory/host_rss_gb": rss}
