"""The RL run's parallel layout: one process, or data-parallel ranks with FSDP2.

    torchrun --nproc_per_node 8 -m palingenesis.rl.trainer --config configs/rl_math.yaml

Every rank owns one GPU, a vLLM engine on it (colocated: it sleeps while the trainer
steps), and its shard of the prompts; the policy is sharded across ranks with FSDP2
(fp32 master weights, bf16 compute). A step is exact data parallelism:

  - rollouts, rewards and group baselines are rank-local (a group never spans ranks)
  - the loss normalizers (prompts, tokens, sequences) and the batch advantage std are
    global (all-reduced), so the gradient is the one a single process would compute
  - every rank runs the same number of micro-batches (short ranks add zero-weight ones):
    FSDP's all-gathers are collectives
  - after the optimizer step, full weights are gathered one parameter at a time and loaded
    into each rank's engine, on the trainer thread (collectives never run concurrently)

train.cpu_offload keeps parameters, gradients and optimizer state in CPU memory (FSDP2's
offload, also on a single GPU): the GPU holds one layer's weights at a time.
"""

import contextlib
import logging
import os
import socket
from collections.abc import Iterator

import torch
import torch.distributed as dist
from torch import nn

logger = logging.getLogger(__name__)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Parallel:
    def __init__(
        self, fsdp: bool, cpu_offload: bool = False, reshard_after_forward: bool = True, replicated: bool = False
    ):
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        # replicated (train.replicate_base, with LoRA adapters): no sharding; every rank holds the frozen base and
        # a copy of the adapters, and only the adapters' gradients cross ranks (sum_gradients)
        self.replicated = replicated and self.world > 1 and not fsdp and not cpu_offload
        self.fsdp = fsdp or cpu_offload or (self.world > 1 and not self.replicated)
        self.cpu_offload = cpu_offload
        self.reshard_after_forward = reshard_after_forward
        cuda = torch.cuda.is_available()
        self.device_type = "cuda" if cuda else "cpu"
        if cuda:
            torch.cuda.set_device(self.local_rank)
        if (self.fsdp or self.replicated) and not dist.is_initialized():
            if self.world == 1:  # FSDP2 on one GPU (CPU offload) still needs a process group
                os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
                os.environ.setdefault("MASTER_PORT", str(_free_port()))
                os.environ.setdefault("RANK", "0")
                os.environ.setdefault("WORLD_SIZE", "1")
            dist.init_process_group(backend="nccl" if cuda else "gloo")
        self.mesh = None
        if self.fsdp:
            from torch.distributed.device_mesh import init_device_mesh

            self.mesh = init_device_mesh(self.device_type, (self.world,), mesh_dim_names=("dp",))

    @property
    def main(self) -> bool:
        return self.rank == 0

    @property
    def device(self) -> str:
        return f"cuda:{self.local_rank}" if self.device_type == "cuda" else "cpu"

    # ------------------------------------------------------------------ model

    def shard(self, model: nn.Module) -> nn.Module:
        """FSDP2 over the transformer layers, then the root (which keeps the embeddings,
        final norm and head gathered from forward to backward, so the loss can apply the head
        outside the model's forward)."""
        from palingenesis.config import ParallelConfig
        from palingenesis.distributed import apply_fsdp

        config = ParallelConfig(cpu_offload=self.cpu_offload, reshard_after_forward=self.reshard_after_forward)
        model = apply_fsdp(model, self.mesh, config, bf16=True)
        logger.info(
            "FSDP2: policy sharded over %d rank(s)%s", self.world, " with CPU offload" if self.cpu_offload else ""
        )
        return model

    def reshard(self, model: nn.Module) -> None:
        """Return every FSDP module to its sharded parameters. The root keeps its parameters
        gathered after a forward until the backward, so a forward without one (generation,
        evaluation) leaves them gathered; saving or gathering the weights needs the shards."""
        if not self.fsdp:
            return
        from torch.distributed.fsdp import FSDPModule

        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()

    def gradient_sync(self, model: nn.Module, enabled: bool) -> None:
        """Reduce-scatter gradients only on a step's last micro-batch."""
        if self.fsdp and hasattr(model, "set_requires_gradient_sync"):
            model.set_requires_gradient_sync(enabled)

    def full_parameters(self, model: nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
        """(name, full bf16 tensor) per parameter, gathered one at a time (every rank must
        iterate, in the same order: each gather is a collective)."""
        self.reshard(model)
        for name, param in model.named_parameters():
            tensor = param.detach()
            if hasattr(tensor, "full_tensor"):
                tensor = tensor.full_tensor()
            yield name, tensor.to(device=self.device, dtype=torch.bfloat16)

    # ------------------------------------------------------------ collectives

    @torch.no_grad()
    def sum_gradients(self, params: list) -> None:
        """Replicated layout: every parameter's gradient becomes the sum over the ranks, in one collective (the
        loss normalisers are global already, so the sum is the batch's gradient). A parameter without a gradient
        on this rank counts as zero; one without a gradient on any rank keeps none, on every rank alike (an
        optimizer must not move it by momentum on some replicas only)."""
        has = torch.tensor([float(p.grad is not None) for p in params], device=self.device)
        parts = [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float() for p in params]
        flat = torch.cat([*parts, has])
        dist.all_reduce(flat)
        present = flat[len(flat) - len(params) :] > 0
        offset = 0
        for p, keep in zip(params, present.tolist()):
            n = p.numel()
            p.grad = flat[offset : offset + n].view_as(p).to(p.dtype).clone() if keep else None
            offset += n

    @torch.no_grad()
    def replica_drift(self, params: list) -> float:
        """Replicated layout: the largest difference between the ranks' parameter checksums (0: the replicas are
        the same). When they differ, every rank takes rank 0's parameters (one broadcast)."""
        local = torch.stack([p.double().sum() for p in params] + [p.double().abs().sum() for p in params])
        low, high = local.clone(), local.clone()
        dist.all_reduce(low, op=dist.ReduceOp.MIN)
        dist.all_reduce(high, op=dist.ReduceOp.MAX)
        drift = float((high - low).abs().max())
        if drift > 0:
            flat = torch.cat([p.reshape(-1).float() for p in params])
            dist.broadcast(flat, src=0)
            offset = 0
            for p in params:
                p.copy_(flat[offset : offset + p.numel()].view_as(p).to(p.dtype))
                offset += p.numel()
        return drift

    def sum(self, values: list[float]) -> list[float]:
        """Element-wise sum over ranks, in one collective."""
        if self.world == 1:
            return list(values)
        t = torch.tensor(values, dtype=torch.float64, device=self.device)
        dist.all_reduce(t)
        return t.tolist()

    def max(self, value: int) -> int:
        if self.world == 1:
            return value
        t = torch.tensor([value], dtype=torch.int64, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return int(t.item())

    def gather(self, obj) -> list:
        """Every rank's `obj` (small Python objects: per-step statistics)."""
        if self.world == 1:
            return [obj]
        out: list = [None] * self.world
        dist.all_gather_object(out, obj)
        return out

    def barrier(self) -> None:
        """Nothing on one process (see distributed.barrier)."""
        from palingenesis.distributed import barrier

        barrier()

    def close(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()


def mean_stats(per_rank: list[dict[str, float]], weights: list[float] | None = None) -> dict[str, float]:
    """Statistics averaged over ranks (weighted, e.g. by trajectories); keys any rank has."""
    weights = weights or [1.0] * len(per_rank)
    keys = sorted({k for stats in per_rank for k in stats})
    out = {}
    for k in keys:
        pairs = [(s[k], w) for s, w in zip(per_rank, weights) if k in s]
        total = sum(w for _, w in pairs)
        out[k] = sum(v * w for v, w in pairs) / total if total else 0.0
    return out


class MasterWeights:
    """bf16 compute with fp32 master weights on one GPU (what FSDP2's mixed precision does
    across ranks, without its gather bookkeeping).

    The module's parameters become bf16, so activations stay bf16 end to end (fp32 weights
    under autocast re-cast every weight and keep an fp32 residual stream: cast kernels in every
    layer, forward and backward). Each parameter's fp32 master copy is what the optimizer
    steps; a post-accumulate hook adds each micro-batch's bf16 gradient into the master's fp32
    .grad and frees it, so accumulation over micro-batches is fp32. After the step, the
    masters are copied back into the bf16 parameters. Buffers (e.g. RoPE frequencies) keep
    their dtype."""

    def __init__(self, model: nn.Module, dtype: torch.dtype = torch.bfloat16):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.master: list[nn.Parameter] = []
        for p in self.params:
            if p.dtype == torch.float32:
                # Transfer ownership of the existing fp32 storage directly to the master parameter
                # instead of cloning all fp32 weights first (peak drops from 8 B/param to 6 B/param).
                m = nn.Parameter(p.detach())
                p.data = m.data.to(dtype) if dtype != torch.float32 else m.data.clone()
            else:
                m = nn.Parameter(p.detach().float())
                if p.dtype != dtype:
                    p.data = p.data.to(dtype)
            self.master.append(m)
            p.register_post_accumulate_grad_hook(self._accumulate(m))

    @staticmethod
    def _accumulate(master: nn.Parameter):
        def hook(param: torch.Tensor) -> None:
            if master.grad is None:
                master.grad = param.grad.float()
            else:
                master.grad.add_(param.grad)
            param.grad = None

        return hook

    def parameters(self) -> list[nn.Parameter]:
        """What the optimizer steps and gradient clipping reads."""
        return self.master

    @torch.no_grad()
    def publish(self) -> None:
        """Copy the stepped masters into the bf16 parameters."""
        torch._foreach_copy_(self.params, self.master)

    @contextlib.contextmanager
    def fp32(self) -> Iterator[None]:
        """The module's parameters are the fp32 masters inside the block (saving a checkpoint
        to resume from exactly)."""
        low = [p.data for p in self.params]
        for p, m in zip(self.params, self.master):
            p.data = m.data
        try:
            yield
        finally:
            for p, data in zip(self.params, low):
                p.data = data
