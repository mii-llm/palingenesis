"""ActGRA: AdamW on activation-fitted low-rank projections of the gradient, for full-parameter RL of large models.

Each nn.Linear inside the decoder layers is trained through a rank-r basis Q (r x in, orthonormal rows) fitted to
that layer's input activations. A Linear's weight gradient is a sum of outer products dY^T X, so it lies in the span
of its inputs; the activations concentrate in few directions, so a basis that captures them keeps most of the
gradient. The trainer never forms the dense gradient: a forward hook keeps X Q^T (tokens x r) and a hook on the
layer's output adds dY^T (X Q^T) to an (out x r) accumulator, so the weights need no gradient buffer and no fp32
master. The optimizer state lives in the projected space:

    momentum   (out x r) fp32, carried across refits by the change of basis Q_old Q_new^T
    variance   one value per output row (RowAdam): invariant to the rotation inside the subspace, so it survives a
               refit without transport
    weight     bf16, updated with Kahan compensation (a bf16 buffer keeps what nearest rounding dropped): an RL update
               is ~1/100 of a bf16 ulp, where stochastic rounding's noise outgrows it

The update of a row is lr * sqrt(in / r) * m_hat / (sqrt(v_hat) + eps) lifted back by Q: the sqrt(in / r) factor gives
the lifted update the per-weight size of AdamW's (a unit-RMS update in r coordinates spreads over in coordinates).
Every other trainable parameter (embeddings, an untied head, norms, biases, convolutions, small matrices) is stepped
by BF16AdamW with Kahan compensation.

Memory per projected weight: 2 B (bf16) + 2 B (Kahan buffer), against 12 B for bf16 weights + fp32 masters + 8-bit
moments + fp32 gradients and 18 B for fp32 AdamW; the projected state adds about 5 r / in bytes per weight. Compute:
the weight-gradient GEMMs of the projected layers are skipped (about a third of the backward) and replaced by two
rank-r products per layer.

The basis is fitted from a randomized range sketch (Gaussian Omega (r x tokens) @ X, then QR) of the activations of
`sketch_tokens` tokens of the current batch, every `refresh` optimizer steps (`calibrate`). A basis fitted on one
short trajectory (the original method's default of 32 tokens) kept 0.50 of the squared gradient norm of a 0.8B
Qwen3.5 model at rank 128 in RL; the top-128 directions of a whole batch's activations kept 0.77, and the gradient's
own best rank-128 subspace 0.96, so the basis quality, not the rank, limits what is kept.

What is kept is not what dense AdamW would do: the rest of each gradient is discarded. Use it where the memory matters
(a policy whose fp32 masters and moments do not fit next to the rollout engine), and check it against dense AdamW at
a scale where both fit.

After: PocketRL (Chung & Du, arXiv:2611.37942, Apache-2.0): activation-fitted gradient projection with row-wise Adam
and momentum transport; re-implemented here (Kahan-compensated bf16 weights instead of the original stochastically
rounded 4-bit remainder, a sketch over many tokens, the trainer's gradient clipping and checkpointing); no code shared.
GaLore (Zhao et al. 2024, arXiv:2403.03507) projects with the gradient's own SVD; Flora (Hao et al. 2024,
arXiv:2402.03293) carries momentum across random projections.
"""

from __future__ import annotations

import contextlib
import logging
import math
from collections.abc import Iterator

import torch
from torch import nn

from palingenesis.bf16_adamw import BF16AdamW

logger = logging.getLogger(__name__)

ROW_CHUNK_ELEMENTS = 1 << 24  # fp32 temporaries of the dense update: 64 MB per chunk


def projected_linears(model: nn.Module, rank: int) -> dict[str, nn.Linear]:
    """The Linear layers ActGRA projects: those inside the decoder layers (as activation checkpointing finds them),
    both of whose dimensions exceed the rank. Names are the model's parameter-name prefixes."""
    from palingenesis.kernels import _find_layers

    inside = {id(m) for _, layer in _find_layers(model) for m in layer.modules()}
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and id(module) in inside
        and module.weight.requires_grad
        and min(module.weight.shape) > rank
    }


def _clean(name: str) -> str:
    for wrapper in ("_checkpoint_wrapped_module.", "_orig_mod.", "_fsdp_wrapped_module."):
        name = name.replace(wrapper, "")
    return name


def _in_backward() -> bool:
    """True while autograd executes a backward pass: a forward then is activation checkpointing's recomputation,
    whose outputs are never differentiated (the hooks of the original forward already captured the layer)."""
    return torch._C._current_graph_task_id() != -1


class _Layer:
    """One projected Linear: its basis, accumulated projected gradient and optimizer state."""

    def __init__(self, name: str, module: nn.Linear, rank: int):
        self.name = name
        self.module = module
        rows, width = module.weight.shape
        self.rank = rank
        self.width = width
        device = module.weight.device
        self.basis: torch.Tensor | None = None  # (rank x width) fp32, orthonormal rows
        self.gradient: torch.Tensor | None = None  # (rows x rank) fp32, the step's projected gradient
        self.momentum = torch.zeros(rows, rank, dtype=torch.float32, device=device)
        self.variance = torch.zeros(rows, 1, dtype=torch.float32, device=device)
        # bf16 weights: what nearest rounding dropped (Kahan); fp32 weights hold the exact sum themselves
        self.compensation = torch.zeros_like(module.weight) if module.weight.dtype == torch.bfloat16 else None
        self.step = 0
        self.sketch: torch.Tensor | None = None
        self.sketch_tokens = 0


class ActGRA(torch.optim.Optimizer):
    """ActGRA over a model's decoder Linear layers, BF16AdamW (Kahan) over its other trainable parameters.

    The projected weights are stepped in place: bf16 (with a Kahan buffer) or fp32. Construction turns off the
    gradient of the projected weights and installs the hooks; `calibrate` fits the bases (call it when
    `needs_refit`, around forwards of the current batch, before its training forwards); `clip_grad_norm_` clips the
    projected gradients and the dense ones together; `step` / `zero_grad` as usual. The trainer sets the learning
    rate through param_groups[0]["lr"]."""

    def __init__(
        self,
        model: nn.Module,
        lr: float,
        rank: int = 128,
        refresh: int = 8,
        sketch_tokens: int = 4096,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-15,
        weight_decay: float = 0.0,
        seed: int = 0,
    ):
        if rank < 1 or refresh < 1 or sketch_tokens < 1:
            raise ValueError("ActGRA rank, refresh and sketch_tokens must be positive")
        linears = projected_linears(model, rank)
        if not linears:
            raise ValueError(f"ActGRA found no Linear layer larger than rank {rank} inside the decoder layers")
        for name, module in linears.items():
            if module.weight.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"ActGRA steps bf16 or fp32 weights in place; {name} is {module.weight.dtype}")
        self.rank, self.refresh, self.sketch_tokens = rank, refresh, sketch_tokens
        self.layers = {_clean(name): _Layer(_clean(name), module, rank) for name, module in linears.items()}
        projected = {id(layer.module.weight) for layer in self.layers.values()}
        dense = [(_clean(n), p) for n, p in model.named_parameters() if p.requires_grad and id(p) not in projected]
        weights = [layer.module.weight for layer in self.layers.values()]
        super().__init__(
            weights + [p for _, p in dense],
            dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay),
        )
        for layer in self.layers.values():
            layer.module.weight.requires_grad_(False)
        self.dense = (
            BF16AdamW(
                [p for _, p in dense],
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                named=dense,
                seed=seed,
                rounding="kahan",
            )
            if dense
            else None
        )
        self.seed = seed
        self.updates = 0  # optimizer steps taken
        self.refitted_at = -1
        self._calibrating = False
        self._rng: torch.Generator | None = None
        self._warned = False
        self._clip = 1.0
        self._hooks = [layer.module.register_forward_hook(self._capture(layer)) for layer in self.layers.values()]
        self._hooks += [layer.module.register_forward_pre_hook(self._sketch(layer)) for layer in self.layers.values()]
        numel = sum(w.numel() for w in weights)
        logger.info(
            "ActGRA: %d Linear layers projected at rank %d (%.2fB weights), %d other tensors on BF16AdamW (%.2fM)",
            len(self.layers),
            rank,
            numel / 1e9,
            len(dense),
            sum(p.numel() for _, p in dense) / 1e6,
        )

    # ------------------------------------------------------------------ hooks

    def _capture(self, layer: _Layer):
        def hook(_module, inputs, output):
            if self._calibrating or layer.basis is None or not torch.is_grad_enabled():
                return
            if not isinstance(output, torch.Tensor) or not output.requires_grad:
                return
            with torch.no_grad():
                x = inputs[0].detach()
                projected = x.reshape(-1, x.shape[-1]) @ layer.basis.to(x.dtype).T
            if _in_backward():
                # activation checkpointing's recomputation: its outputs are never differentiated, so nothing is
                # registered; the product above still runs, because selective checkpointing replays the saved
                # results of the original forward's operations in order
                return

            def accumulate(grad: torch.Tensor) -> None:
                with torch.no_grad():
                    g = grad.reshape(-1, grad.shape[-1])
                    part = (g.T @ projected.to(g.dtype)).float()
                    if layer.gradient is None:
                        layer.gradient = part
                    else:
                        layer.gradient.add_(part)

            output.register_hook(accumulate)

        return hook

    def _sketch(self, layer: _Layer):
        def hook(_module, inputs):
            if not self._calibrating or layer.sketch_tokens >= self.sketch_tokens:
                return
            with torch.no_grad():
                x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
                x = x[x.abs().amax(dim=-1) > 0][: self.sketch_tokens - layer.sketch_tokens]
                if not len(x):
                    return
                omega = torch.randn(self.rank, x.shape[0], device=x.device, dtype=torch.float32, generator=self._rng)
                part = omega @ x
                layer.sketch = part if layer.sketch is None else layer.sketch.add_(part)
                layer.sketch_tokens += x.shape[0]

        return hook

    # ------------------------------------------------------------------ bases

    @property
    def needs_refit(self) -> bool:
        return self.refitted_at < 0 or (self.updates - self.refitted_at) >= self.refresh

    def sketch_done(self) -> bool:
        """Every layer has seen sketch_tokens tokens in the running calibration."""
        return all(layer.sketch_tokens >= self.sketch_tokens for layer in self.layers.values())

    @contextlib.contextmanager
    def calibrate(self) -> Iterator[None]:
        """Run forwards of the current batch's sequences inside this context (no gradient needed; stop when
        sketch_done()); on exit every layer's basis is refitted from their activations and its momentum carried
        into the new basis."""
        # the sketches' draws come from their own generator, seeded by (seed, step): a resumed run fits the same bases,
        # and the global random state (sampling, dropout) is untouched
        device = next(iter(self.layers.values())).module.weight.device
        self._rng = torch.Generator(device=device).manual_seed((self.seed * 1_000_003 + self.updates) & (2**63 - 1))
        self._calibrating = True
        try:
            with torch.no_grad():
                yield
        finally:
            self._calibrating = False
        missing = [layer.name for layer in self.layers.values() if layer.sketch is None]
        if missing:
            raise RuntimeError(f"ActGRA calibration saw no activations for {len(missing)} layers ({missing[0]}, ...)")
        for layer in self.layers.values():
            self._refit(layer, layer.sketch)
            layer.sketch, layer.sketch_tokens = None, 0
        self.refitted_at = self.updates

    @torch.no_grad()
    def _refit(self, layer: _Layer, sketch: torch.Tensor) -> None:
        # a tiny isotropic perturbation keeps the QR well conditioned when the tokens span fewer than r directions
        scale = 1e-3 * float(sketch.norm(dim=1).mean().clamp_min(1e-30)) / math.sqrt(sketch.shape[1])
        sketch = sketch + scale * torch.randn(sketch.shape, device=sketch.device, generator=self._rng)
        q, r = torch.linalg.qr(sketch.T, mode="reduced")  # (width x rank)
        signs = torch.sign(torch.diagonal(r))
        signs[signs == 0] = 1
        basis = (q * signs).T.contiguous()
        if layer.basis is not None:
            layer.momentum.copy_(layer.momentum @ (layer.basis @ basis.T))
        layer.basis = basis

    # ------------------------------------------------------------------ step

    def _projected_gradients(self) -> list[torch.Tensor]:
        return [layer.gradient for layer in self.layers.values() if layer.gradient is not None]

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        """The total norm of the projected gradients and the dense parameters' gradients; scales them all so it is
        at most max_norm (applied in `step`). Returns the norm before clipping."""
        squares = [g.square().sum() for g in self._projected_gradients()]
        squares += [p.grad.float().square().sum() for p in self._dense_params() if p.grad is not None]
        device = next(iter(self.layers.values())).module.weight.device
        total = torch.stack(squares).sum().sqrt() if squares else torch.zeros((), device=device)
        self._clip = float((max_norm / (total + 1e-6)).clamp(max=1.0)) if max_norm and max_norm > 0 else 1.0
        if self._clip < 1.0:
            for p in self._dense_params():
                if p.grad is not None:
                    p.grad.mul_(self._clip)
        return total

    def _dense_params(self) -> list[torch.Tensor]:
        return [p for group in self.dense.param_groups for p in group["params"]] if self.dense is not None else []

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("ActGRA does not take a closure")
        group = self.param_groups[0]
        lr, (beta1, beta2), eps, decay = group["lr"], group["betas"], group["eps"], group["weight_decay"]
        if self.dense is not None:
            for dense_group in self.dense.param_groups:
                dense_group["lr"] = lr
            self.dense.step()
        clip = self._clip
        silent = [layer.name for layer in self.layers.values() if layer.gradient is None and layer.basis is not None]
        if silent and len(silent) < len(self.layers) and not self._warned:
            # a forward that uses the weight without calling the module (a fused kernel) bypasses the hooks
            logger.warning(
                "ActGRA: %d of %d projected layers received no gradient this step (%s, ...); a forward that reads "
                "their weight without calling the module bypasses the hooks, so they do not train",
                len(silent),
                len(self.layers),
                silent[0],
            )
            self._warned = True
        for layer in self.layers.values():
            if layer.gradient is None:
                continue
            g = layer.gradient.mul_(clip)
            layer.step += 1
            layer.variance.mul_(beta2).add_(g.square().mean(dim=1, keepdim=True), alpha=1.0 - beta2)
            layer.momentum.mul_(beta1).add_(g, alpha=1.0 - beta1)
            bias1 = 1.0 - beta1**layer.step
            bias2 = 1.0 - beta2**layer.step
            denominator = (layer.variance / bias2).sqrt_().add_(eps)
            size = lr * math.sqrt(layer.width / layer.rank) / bias1
            self._apply(layer, layer.momentum / denominator, size, 1.0 - lr * decay)
            layer.gradient = None
        self._clip = 1.0
        self.updates += 1

    @staticmethod
    def _apply(layer: _Layer, normalized: torch.Tensor, size: float, decay: float) -> None:
        """weight + compensation <- (weight + compensation) * decay - size * normalized @ basis, in row chunks, the
        result rounded to nearest bf16 and the rounding error kept in the compensation buffer."""
        weight, compensation, basis = layer.module.weight, layer.compensation, layer.basis
        rows = max(1, ROW_CHUNK_ELEMENTS // weight.shape[1])
        for start in range(0, weight.shape[0], rows):
            stop = min(start + rows, weight.shape[0])
            exact = weight[start:stop].float()
            if compensation is not None:
                exact.add_(compensation[start:stop].float())
            if decay != 1.0:
                exact.mul_(decay)
            exact.addmm_(normalized[start:stop], basis, alpha=-size)
            if compensation is None:
                weight[start:stop].copy_(exact)
                continue
            stored = exact.to(torch.bfloat16)
            compensation[start:stop].copy_(exact.sub_(stored.float()).to(torch.bfloat16))
            weight[start:stop].copy_(stored)

    def zero_grad(self, set_to_none: bool = True):
        for layer in self.layers.values():
            layer.gradient = None
        if self.dense is not None:
            self.dense.zero_grad(set_to_none=set_to_none)

    # ------------------------------------------------------------------ state

    def state_dict(self) -> dict:
        return {
            "updates": self.updates,
            "refitted_at": self.refitted_at,
            "settings": {"rank": self.rank, "refresh": self.refresh, "sketch_tokens": self.sketch_tokens},
            "param_groups": [{k: v for k, v in g.items() if k != "params"} for g in self.param_groups],
            "layers": {
                name: {
                    "basis": layer.basis,
                    "momentum": layer.momentum,
                    "variance": layer.variance,
                    "compensation": layer.compensation,
                    "step": layer.step,
                }
                for name, layer in self.layers.items()
            },
            "dense": self.dense.state_dict() if self.dense is not None else None,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        settings = state_dict["settings"]
        if settings["rank"] != self.rank:
            raise ValueError(f"ActGRA state has rank {settings['rank']}, this optimizer {self.rank}")
        missing = set(self.layers) ^ set(state_dict["layers"])
        if missing:
            raise ValueError(f"ActGRA state and model disagree on {len(missing)} layers ({sorted(missing)[0]}, ...)")
        for name, saved in state_dict["layers"].items():
            layer = self.layers[name]
            device = layer.module.weight.device
            layer.basis = None if saved["basis"] is None else saved["basis"].to(device, torch.float32)
            layer.momentum.copy_(saved["momentum"])
            layer.variance.copy_(saved["variance"])
            if layer.compensation is not None and saved["compensation"] is not None:
                layer.compensation.copy_(saved["compensation"])
            layer.step = int(saved["step"])
        for group, saved in zip(self.param_groups, state_dict["param_groups"]):
            group.update(saved)
        self.updates, self.refitted_at = int(state_dict["updates"]), int(state_dict["refitted_at"])
        if self.dense is not None and state_dict["dense"] is not None:
            self.dense.load_state_dict(state_dict["dense"])

    def remove_hooks(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks = []


def state_bytes(optimizer: ActGRA) -> int:
    """Bytes of optimizer state (bases, projected moments, Kahan buffers; the dense part's state too)."""
    total = 0
    for layer in optimizer.layers.values():
        for t in (layer.basis, layer.momentum, layer.variance, layer.compensation):
            if t is not None:
                total += t.numel() * t.element_size()
    if optimizer.dense is not None:
        for state in optimizer.dense.state.values():
            total += sum(v.numel() * v.element_size() for v in state.values() if isinstance(v, torch.Tensor))
    return total
