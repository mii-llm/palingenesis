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
               is ~1/100 of a bf16 ulp, where plain stochastic rounding's noise outgrows it. rounding "remainder8"
               (experimental) keeps that dropped part instead as an 8-bit fraction of the weight's half-ulp, written
               with stochastic rounding (1 byte per weight instead of 2)

The update of a row is lr * sqrt(in / r) * m_hat / (sqrt(v_hat) + eps) lifted back by Q: the sqrt(in / r) factor gives
the lifted update the per-weight size of AdamW's (a unit-RMS update in r coordinates spreads over in coordinates).
Use AdamW's learning rate, not a larger one. Every other trainable parameter (embeddings, an untied head, norms, biases,
convolutions, small matrices) is stepped by BF16AdamW with Kahan compensation; train_embeddings=False freezes the
input embedding and the output head (at RL learning rates they barely move, and with a large vocabulary they are most
of the dense part's memory).

Memory, during the step (weights, gradients, optimizer state; bytes per parameter):

    projected weight        2 (bf16) + 2 (Kahan buffer; 1 with remainder8) + about 5 r / in of projected state; no
                            gradient
    dense parameters        BF16AdamW: 2 + 2 (bf16 gradient) + 4 (moments) + 2 (Kahan) = 10
    adamw_bf16 (Kahan)      10 for every parameter; adamw8bit on fp32 masters: 2 + 4 + 4 (fp32 gradient) + 2 = 12

The whole model's share depends on the dense part, mostly the embedding. Measured on Qwen3.5 (one A100, 16k tokens
per step; persistent bytes per parameter, the step's peak):

                            0.8B              2B
    adamw8bit               8.1   36.3 GiB    8.0   56.5 GiB
    actgra                  5.9   30.4 GiB    5.4   42.4 GiB
    actgra, frozen embed.   3.8   28.5 GiB    3.75  38.6 GiB

(adamw_bf16 peaked at 52.9 GiB at 2B.) Compute: the weight-gradient GEMMs of the projected layers are skipped (about
a third of the backward) and replaced by two rank-r products per layer; the 2B step was 10% faster.

The basis is a randomized PCA of the activations of `sketch_tokens` tokens of the current batch (whole sequences),
refitted every `refresh` optimizer steps: a Gaussian sketch of 2r directions and its QR, then the activations'
covariance inside that range and its top r eigenvectors (two no-gradient passes over the same sequences, `refit`).
On a 0.8B Qwen3.5 model in RL at rank 128, a basis fitted on one short trajectory (32 tokens and a sketch of r
directions) kept 0.50 of the squared gradient norm, the top-128 directions of a whole batch's activations 0.77, and
the gradient's own best rank-128 subspace 0.96: the basis, not the rank, limits what is kept.

What is kept is not what dense AdamW would do: the rest of each gradient is discarded. Measured against adamw8bit in
RL on Qwen3.5-0.8B (lr 1e-6, eps 1e-8; json extraction, two seeds, 20 steps; text-to-SQL with a tool, 60 steps):
held-out accuracy matched or exceeded it (json: equal without thinking, where both saturate, +0.15 with thinking,
learning faster; SQL: +0.01 without thinking; with thinking +0.04 on one seed, 0.00 on the other), and after the
json runs IFEval and GSM8K were within 0.015 in both thinking modes. At three times AdamW's learning rate it
overshot and lost held-out accuracy. Frozen embeddings changed nothing measurable (json, IFEval and GSM8K within
0.01). In a replay of 78 recorded RL steps, the Kahan buffer kept the bf16 weights about as close to ActGRA on fp32
weights as two fp32 runs are to each other (1.2 times their KL); remainder8 moved them 0.11 of the update away from
the Kahan run, with no measurable change of the policy's KL, so it is not validated in training; a 4-bit remainder
moved them 0.63 of the update away (22 times the Kahan run's KL) and is not offered. Use ActGRA where the memory
matters (a policy whose fp32 masters and moments do not fit next to the rollout engine), and check it against dense
AdamW at a scale where both fit.

After: LoGRA (Zhang et al., arXiv:2610.06647): the gradient projected through hooks on each layer's inputs, never
formed densely, and RowAdam (one second moment per output row), with random projections. PocketRL (Chung & Du,
arXiv:2611.37942, Apache-2.0): projections fitted to the activations, momentum carried across refits, the
stochastically rounded low-bit remainder and the frozen embeddings. Re-implemented here (Kahan compensation by
default, a symmetric remainder without carries, an oversampled two-pass sketch over many tokens, the trainer's
gradient clipping and checkpointing); no code shared. Randomized range finding and PCA: Halko, Martinsson & Tropp
2011 (arXiv:0909.4061). GaLore (Zhao et al. 2024, arXiv:2403.03507) projects with the gradient's own SVD; Flora (Hao
et al. 2024, arXiv:2402.03293) carries momentum across random projections.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

import torch
from torch import nn

from palingenesis.bf16_adamw import BF16AdamW

logger = logging.getLogger(__name__)

ROW_CHUNK_ELEMENTS = 1 << 24  # fp32 temporaries of the dense update: 64 MB per chunk
ROUNDINGS = {"kahan": None, "remainder8": 127}  # remainder levels per half-ulp (symmetric: -L..L)


def _half_ulp(x: torch.Tensor) -> torch.Tensor:
    """Half the spacing of bf16 values above |x| (fp32 in, fp32 out): bf16 keeps 8 significant bits, so for
    x = m 2^e with m in [0.5, 1) a unit in the last place is 2^(e - 8); below the smallest normal (2^-126, e = -125)
    and at zero the spacing is the subnormals' fixed 2^-133."""
    _, exponent = torch.frexp(x)
    exponent = torch.where(x == 0, -125, exponent.clamp(min=-125))  # frexp(0) has exponent 0
    return torch.ldexp(torch.ones_like(x), exponent - 9)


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

    def __init__(self, name: str, module: nn.Linear, rank: int, rounding: str = "kahan"):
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
        # bf16 weights keep what nearest rounding dropped: a bf16 buffer (Kahan) or an int8 remainder (codes of the
        # weight's half-ulp); fp32 weights hold the exact sum themselves
        bf16 = module.weight.dtype == torch.bfloat16
        self.compensation = torch.zeros_like(module.weight) if bf16 and rounding == "kahan" else None
        remainder = bf16 and rounding == "remainder8"
        self.remainder = torch.zeros_like(module.weight, dtype=torch.int8) if remainder else None
        self.levels = ROUNDINGS[rounding]
        self.step = 0
        self.sketch: torch.Tensor | None = None
        self.sketch_tokens = 0
        self.range: torch.Tensor | None = None  # (2r x width) during a refit


class ActGRA(torch.optim.Optimizer):
    """ActGRA over a model's decoder Linear layers, BF16AdamW (Kahan) over its other trainable parameters.

    The projected weights are stepped in place: bf16 (with a Kahan buffer) or fp32. Construction turns off the
    gradient of the projected weights and installs the hooks; `refit` fits the bases (call it when `needs_refit`,
    with forwards of the current batch, before its training forwards); `clip_grad_norm_` clips the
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
        embed_eps: float | None = None,
        weight_decay: float = 0.0,
        seed: int = 0,
        rounding: str = "kahan",
        train_embeddings: bool = True,
    ):
        if rank < 1 or refresh < 1 or sketch_tokens < 1:
            raise ValueError("ActGRA rank, refresh and sketch_tokens must be positive")
        if rounding not in ROUNDINGS:
            raise ValueError(f"ActGRA rounding must be one of {', '.join(ROUNDINGS)}, got {rounding!r}")
        self._hooks = []
        if not train_embeddings:
            embeddings = [m for m in (model.get_input_embeddings(), model.get_output_embeddings()) if m is not None]
            for module in embeddings:
                module.weight.requires_grad_(False)
            if model.get_input_embeddings() is not None:
                # nothing upstream of the decoder then needs a gradient: mark the embedding's output so the backward
                # still reaches the first layers (and their hooks) whatever else is frozen
                self._hooks.append(model.get_input_embeddings().register_forward_hook(self._anchor))
        linears = projected_linears(model, rank)
        if not linears:
            raise ValueError(f"ActGRA found no Linear layer larger than rank {rank} inside the decoder layers")
        for name, module in linears.items():
            if module.weight.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"ActGRA steps bf16 or fp32 weights in place; {name} is {module.weight.dtype}")
        self.rank, self.refresh, self.sketch_tokens = rank, refresh, sketch_tokens
        self.rounding, self.train_embeddings = rounding, train_embeddings
        self.layers = {_clean(name): _Layer(_clean(name), module, rank, rounding) for name, module in linears.items()}
        projected = {id(layer.module.weight) for layer in self.layers.values()}
        dense = [(_clean(n), p) for n, p in model.named_parameters() if p.requires_grad and id(p) not in projected]
        weights = [layer.module.weight for layer in self.layers.values()]
        super().__init__(
            weights + [p for _, p in dense],
            dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay),
        )
        for layer in self.layers.values():
            layer.module.weight.requires_grad_(False)
        if dense:
            if embed_eps:
                from palingenesis.merge import is_vocab_param

                dense_other = [p for n, p in dense if not is_vocab_param(n)]
                dense_vocab = [p for n, p in dense if is_vocab_param(n)]
                dense_groups: list = []
                if dense_other:
                    dense_groups.append({"params": dense_other, "eps": eps})
                if dense_vocab:
                    dense_groups.append({"params": dense_vocab, "eps": embed_eps})
            else:
                dense_groups = [p for _, p in dense]
            self.dense = BF16AdamW(
                dense_groups,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                named=dense,
                seed=seed,
                rounding="kahan",
            )
        else:
            self.dense = None
        self.seed = seed
        self.updates = 0  # optimizer steps taken
        self.refitted_at = -1
        self._calibrating: str | None = None  # the calibration pass running: "range", "pca"
        self._rng: torch.Generator | None = None
        self._warned = False
        self.last_norms: tuple[torch.Tensor, torch.Tensor] | None = None
        self._clip = 1.0
        device = weights[0].device
        # the remainder's stochastic rounding draws from its own generator (saved with the state: a resumed run
        # rounds the same way)
        self._round_rng = torch.Generator(device=device).manual_seed((seed * 7_919 + 17) & (2**63 - 1))
        self._hooks += [layer.module.register_forward_hook(self._capture(layer)) for layer in self.layers.values()]
        self._hooks += [layer.module.register_forward_pre_hook(self._sketch(layer)) for layer in self.layers.values()]
        numel = sum(w.numel() for w in weights)
        logger.info(
            "ActGRA: %d Linear layers projected at rank %d (%.2fB weights, rounding %s), %d other tensors on "
            "BF16AdamW (%.2fM)%s",
            len(self.layers),
            rank,
            numel / 1e9,
            rounding,
            len(dense),
            sum(p.numel() for _, p in dense) / 1e6,
            "" if train_embeddings else "; embeddings and output head frozen",
        )

    @staticmethod
    def _anchor(_module, _inputs, output):
        if torch.is_grad_enabled() and isinstance(output, torch.Tensor) and not output.requires_grad:
            output.requires_grad_(True)

    # ------------------------------------------------------------------ hooks

    def _capture(self, layer: _Layer):
        def hook(_module, inputs, output):
            if self._calibrating is not None or layer.basis is None or not torch.is_grad_enabled():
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
        """Calibration forwards: pass "range" adds Omega X (a Gaussian sketch of 2r rows) of every token, pass "pca"
        the covariance of X in the range found by the first pass. Whole sequences are taken until sketch_tokens."""

        def hook(_module, inputs):
            if self._calibrating is None or layer.sketch_tokens >= self.sketch_tokens:
                return
            with torch.no_grad():
                x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
                x = x[x.abs().amax(dim=-1) > 0]
                if not len(x):
                    return
                if self._calibrating == "range":
                    width = layer.range.shape[0] if layer.range is not None else min(2 * self.rank, x.shape[1])
                    omega = torch.randn(width, x.shape[0], device=x.device, generator=self._rng)
                    part = omega @ x
                else:
                    y = x @ layer.range.T
                    part = y.T @ y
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

    @torch.no_grad()
    def refit(self, forward: Callable[[], None]) -> None:
        """Refit every layer's basis to the activations of the current batch: `forward` runs no-gradient forwards of
        the batch's sequences, the same ones in the same order each time it is called, stopping once sketch_done().
        It is called twice: a randomized range of 2r directions (a Gaussian sketch of the activations, QR), then the
        activations' covariance inside that range, whose top r eigenvectors are the basis (randomized PCA with
        oversampling: close to the top-r directions of all the tokens seen). Each layer's momentum is carried into
        its new basis."""
        # the sketches' draws come from their own generator, seeded by (seed, step): a resumed run fits the same bases,
        # and the global random state (sampling, dropout) is untouched
        device = next(iter(self.layers.values())).module.weight.device
        self._rng = torch.Generator(device=device).manual_seed((self.seed * 1_000_003 + self.updates) & (2**63 - 1))
        for phase in ("range", "pca"):
            for layer in self.layers.values():
                layer.sketch, layer.sketch_tokens = None, 0
            self._calibrating = phase
            try:
                forward()
            finally:
                self._calibrating = None
            missing = [layer.name for layer in self.layers.values() if layer.sketch is None]
            if missing:
                raise RuntimeError(
                    f"ActGRA calibration saw no activations for {len(missing)} layers ({missing[0]}, ...)"
                )
            for layer in self.layers.values():
                if phase == "range":
                    layer.range = self._orthonormal_rows(layer.sketch)
                else:
                    self._refit(layer, layer.sketch)
                layer.sketch, layer.sketch_tokens = None, 0
        for layer in self.layers.values():
            layer.range = None
        self.refitted_at = self.updates

    def _orthonormal_rows(self, sketch: torch.Tensor) -> torch.Tensor:
        # a tiny isotropic perturbation keeps the QR well conditioned when the tokens span fewer directions
        scale = 1e-3 * float(sketch.norm(dim=1).mean().clamp_min(1e-30)) / math.sqrt(sketch.shape[1])
        sketch = sketch + scale * torch.randn(sketch.shape, device=sketch.device, generator=self._rng)
        q, r = torch.linalg.qr(sketch.T, mode="reduced")  # (width x 2r)
        signs = torch.sign(torch.diagonal(r))
        signs[signs == 0] = 1
        return (q * signs).T.contiguous()

    def _refit(self, layer: _Layer, covariance: torch.Tensor) -> None:
        _, vectors = torch.linalg.eigh(covariance.double())  # ascending
        top = vectors[:, -self.rank :].flip(1).float()  # (2r x r), the leading directions first
        basis = (top.T @ layer.range).contiguous()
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
        device = next(iter(self.layers.values())).module.weight.device
        zero = torch.zeros((), device=device)
        projected = [g.square().sum() for g in self._projected_gradients()]
        dense = [p.grad.float().square().sum() for p in self._dense_params() if p.grad is not None]
        projected_sq = torch.stack(projected).sum() if projected else zero
        dense_sq = torch.stack(dense).sum() if dense else zero
        self.last_norms = (projected_sq.sqrt(), dense_sq.sqrt())
        total = (projected_sq + dense_sq).sqrt()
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
        if silent and len(silent) == len(self.layers):
            raise RuntimeError(
                "ActGRA: no projected layer received a gradient this step: the forward bypassed every hook "
                "(reentrant checkpointing, a compiled or fused forward?), so only the dense parameters would train"
            )
        if silent and not self._warned:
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
            self._apply(layer, layer.momentum / denominator, size, 1.0 - lr * decay, self._round_rng)
            layer.gradient = None
        self._clip = 1.0
        self.updates += 1

    @staticmethod
    def _rows_per_chunk(layer: _Layer) -> int:
        return max(1, ROW_CHUNK_ELEMENTS // layer.width)

    @staticmethod
    def _exact(layer: _Layer, start: int, stop: int) -> torch.Tensor:
        """Rows start:stop of the weight with what rounding dropped added back, in fp32."""
        exact = layer.module.weight[start:stop].float()
        if layer.compensation is not None:
            exact.add_(layer.compensation[start:stop].float())
        elif layer.remainder is not None:
            exact.add_(layer.remainder[start:stop].float().mul_(_half_ulp(exact) / layer.levels))
        return exact

    def effective_weight(self, name: str) -> torch.Tensor:
        """A projected layer's weight as the optimizer holds it (fp32): the stored weight plus what rounding dropped."""
        layer = self.layers[name]
        rows = self._rows_per_chunk(layer)
        return torch.cat([self._exact(layer, s, min(s + rows, layer.module.weight.shape[0]))
                          for s in range(0, layer.module.weight.shape[0], rows)])  # fmt: skip

    @classmethod
    def _apply(cls, layer: _Layer, normalized: torch.Tensor, size: float, decay: float, rng=None) -> None:
        """weight (+ what rounding dropped) <- that * decay - size * normalized @ basis, in row chunks; the result is
        rounded to nearest bf16 and the rounding error kept in the compensation buffer (Kahan) or, as a stochastically
        rounded fraction of the new weight's half-ulp, in the remainder."""
        weight, compensation, remainder, basis = layer.module.weight, layer.compensation, layer.remainder, layer.basis
        rows = cls._rows_per_chunk(layer)
        for start in range(0, weight.shape[0], rows):
            stop = min(start + rows, weight.shape[0])
            exact = cls._exact(layer, start, stop)
            if decay != 1.0:
                exact.mul_(decay)
            exact.addmm_(normalized[start:stop], basis, alpha=-size)
            if compensation is None and remainder is None:
                weight[start:stop].copy_(exact)
                continue
            stored = exact.to(torch.bfloat16)
            if compensation is not None:
                compensation[start:stop].copy_(exact.sub_(stored.float()).to(torch.bfloat16))
            else:
                high = stored.float()
                # |exact - stored| <= half an ulp of stored, so the scaled error lies in [-levels, levels]: stochastic
                # rounding to an integer keeps it there (no carry) and is unbiased
                scaled = exact.sub_(high).div_(_half_ulp(high)).mul_(layer.levels)
                noise = torch.rand(scaled.shape, device=scaled.device, generator=rng)
                codes = scaled.add_(noise).floor_().clamp_(-layer.levels, layer.levels)
                remainder[start:stop].copy_(codes.to(torch.int8))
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
            "settings": {
                "rank": self.rank,
                "refresh": self.refresh,
                "sketch_tokens": self.sketch_tokens,
                "rounding": self.rounding,
            },
            "round_rng": self._round_rng.get_state(),
            "param_groups": [{k: v for k, v in g.items() if k != "params"} for g in self.param_groups],
            "layers": {
                name: {
                    "basis": layer.basis,
                    "momentum": layer.momentum,
                    "variance": layer.variance,
                    "compensation": layer.compensation,
                    "remainder": layer.remainder,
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
        saved_rounding = settings.get("rounding", "kahan")
        if saved_rounding != self.rounding:
            raise ValueError(f"ActGRA state has rounding {saved_rounding}, this optimizer {self.rounding}")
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
            if layer.remainder is not None and saved.get("remainder") is not None:
                layer.remainder.copy_(saved["remainder"])
            layer.step = int(saved["step"])
        for group, saved in zip(self.param_groups, state_dict["param_groups"]):
            group.update(saved)
        self.updates, self.refitted_at = int(state_dict["updates"]), int(state_dict["refitted_at"])
        if state_dict.get("round_rng") is not None:
            self._round_rng.set_state(state_dict["round_rng"].cpu())
        if self.dense is not None and state_dict["dense"] is not None:
            self.dense.load_state_dict(state_dict["dense"])

    def remove_hooks(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks = []


def state_bytes(optimizer: ActGRA) -> int:
    """Bytes of optimizer state (bases, projected moments, Kahan buffers or remainders; the dense part's state too)."""
    total = 0
    for layer in optimizer.layers.values():
        for t in (layer.basis, layer.momentum, layer.variance, layer.compensation, layer.remainder):
            if t is not None:
                total += t.numel() * t.element_size()
    if optimizer.dense is not None:
        for state in optimizer.dense.state.values():
            total += sum(v.numel() * v.element_size() for v in state.values() if isinstance(v, torch.Tensor))
    return total
