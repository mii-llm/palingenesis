"""Distributed training: FSDP2, Context Parallel, process group management."""

import gc
import logging
import math
import os
import weakref

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from palingenesis.config import ParallelConfig

logger = logging.getLogger(__name__)

# NOTE: FSDP2 symbols (fully_shard, MixedPrecisionPolicy, CPUOffloadPolicy,
# FSDPModule) are imported lazily inside the functions that use them. Those
# names only exist under torch.distributed.fsdp in torch>=2.6, and are only
# needed for multi-GPU (world_size>1) runs and single-GPU CPU offload -- build_mesh() returns None for a
# single GPU otherwise, so apply_fsdp() is never called there. Keeping them out of module
# scope lets this module import on older torch (e.g. 2.5.x) for single-GPU
# training, where FSDP2 is unnecessary.


def setup_distributed() -> tuple[int, int, int]:
    """Initialize process group. Returns (rank, local_rank, world_size).

    Safe to call multiple times -- skips init if already initialized.
    """
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
    else:
        rank, local_rank, world_size = 0, 0, 1
        _warn_unlaunched_tasks()

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    # Without a usable GPU the caller raises its own, explanatory error (set_device would fail first with a
    # less helpful one).
    if torch.cuda.is_available():
        torch.cuda.set_device(local_device_index(local_rank, torch.cuda.device_count()))
    return rank, local_rank, world_size


def init_single_process_group() -> None:
    """A process group of one rank, for FSDP2 on a single GPU (parallel.cpu_offload: FSDP2's CPU offload needs a
    mesh even with nothing to shard). Gloo for CPU tensors and NCCL for CUDA ones: with offload the gradients and the
    optimizer step live on the CPU."""
    if dist.is_initialized():
        return
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    backend = "cpu:gloo,cuda:nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, rank=0, world_size=1)


def local_device_index(local_rank: int, visible: int) -> int:
    """The index of this process's GPU among the `visible` ones: its local rank.

    The launcher must leave every GPU of the node visible to each of its processes (torchrun's default), or
    give each process exactly one and LOCAL_RANK=0 (torchrun --virtual-local-rank). A scheduler that binds
    one GPU per process while LOCAL_RANK still counts them (srun --gpus-per-task=1 around the workers) makes
    cuda:{local_rank} point past the visible devices."""
    if local_rank < visible:
        return local_rank
    raise RuntimeError(
        f"LOCAL_RANK={local_rank} but this process sees {visible} GPU(s) "
        f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}). Start one process per visible "
        "GPU (torchrun --nproc_per_node), keep every GPU of the node visible to each process (no per-task GPU "
        "binding around the workers), or launch with torchrun --virtual-local-rank."
    )


def _warn_unlaunched_tasks() -> None:
    """Without torchrun's RANK / WORLD_SIZE this process trains alone. Several tasks of one Slurm step started
    that way (srun python -m palingenesis.train) would each train a full copy into the same output directory."""
    tasks = os.environ.get("SLURM_STEP_NUM_TASKS", "")
    if tasks.isdigit() and int(tasks) > 1:
        logger.warning(
            "This process is 1 of %s tasks of a Slurm step, started without torchrun: every task trains on its "
            "own (no process group). Launch one torchrun per node instead: srun --ntasks-per-node=1 torchrun "
            "--nnodes=$SLURM_NNODES --nproc_per_node=<GPUs per node> ... (see scripts/train_slurm.sh).",
            tasks,
        )


_skip_cleanup = False


def set_skip_cleanup(skip: bool):
    """Set whether cleanup_distributed() should be a no-op.

    Used by autopilot to keep process group alive across multiple train() calls.
    """
    global _skip_cleanup
    _skip_cleanup = skip


def cleanup_distributed():
    if _skip_cleanup:
        return
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier() -> None:
    """dist.barrier() over the default group; nothing without a process group or with a group of one.

    One process has nobody to wait for, and NCCL allocates on the GPU for every barrier: right after
    a checkpoint save, with a rollout engine awake on the same GPU, that allocation can fail and kill
    a run whose files are already written. Under NCCL the barrier runs on the current device, named
    explicitly (otherwise NCCL guesses it from the global rank and warns)."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    if torch.cuda.is_available() and dist.get_backend() == "nccl":
        dist.barrier(device_ids=[torch.cuda.current_device()])
    else:
        dist.barrier()


def main_value(value):
    """Rank 0's `value` on every rank (one collective); `value` itself without a process group or with one rank.

    For what every rank must agree on but each would otherwise work out by itself, from a filesystem it may see
    differently or later than rank 0 (which checkpoint to resume, whether a cache has to be built), or from
    its own floating-point result (a new best evaluation loss): ranks that decide differently run different
    collectives next, and the run hangs. `value` must be picklable and small."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return value
    box = [value if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(box, src=0)  # NCCL: through the current device (set_device in setup_distributed)
    return box[0]


def rank_values(value) -> list:
    """Every rank's `value`, in rank order (one collective); [value] without a process group or with one rank.

    For a local check the ranks must act on together (can this rank read the file rank 0 wrote?): a rank
    raising alone leaves the others waiting in their next collective. `value` must be picklable and small."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return [value]
    values: list = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def release_cuda_memory() -> None:
    """Return the caching allocator's free blocks to the device (after a save's transient copies and
    gathers, before a collective or another process needs the memory). Local to the rank: no
    collective, so every rank still reaches the next barrier."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


PARALLEL_STRATEGIES = ("auto", "fsdp", "hsdp", "ddp")
REDUCE_DTYPES = ("float32", "bfloat16")


def _default_cp_cap(local_world_size: int | None = None) -> int:
    """Upper bound on automatic `cp_degree` so CP groups stay within a single node's NVLink domain.

    Preference order: explicit `local_world_size`, `LOCAL_WORLD_SIZE` env var, `torch.cuda.device_count()`
    (when CUDA devices are visible), else 8.
    """
    if local_world_size is not None:
        return max(1, int(local_world_size))
    env = os.environ.get("LOCAL_WORLD_SIZE")
    if env is not None and env.isdigit() and int(env) > 0:
        return int(env)
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        if count > 0:
            return count
    return 8


def _resolve_cp_degree(
    world_size: int,
    config: ParallelConfig,
    *,
    local_world_size: int | None = None,
) -> int:
    """Resolve `parallel.cp_degree` for `world_size` processes (1 when CP is disabled)."""
    from palingenesis.config import ConfigError

    if not config.context_parallel:
        return 1
    tp, pp = config.tp_degree, config.pp_degree
    rest = world_size // max(tp * pp, 1) if world_size % max(tp * pp, 1) == 0 else world_size
    if config.cp_degree:
        cp_degree = config.cp_degree
    else:
        node_cap = max(1, _default_cp_cap(local_world_size) // max(tp, 1))
        cp_degree = rest if rest <= node_cap else math.gcd(rest, node_cap)
    if cp_degree < 1 or world_size % cp_degree:
        raise ConfigError(
            f"parallel.cp_degree={config.cp_degree} must divide the number of processes ({world_size})."
        )
    return cp_degree


def resolve_parallel_strategy(
    config: ParallelConfig,
    world_size: int,
    *,
    has_lora: bool = False,
    fits_single_gpu: bool = False,
    local_world_size: int | None = None,
) -> str:
    """Resolve `parallel.strategy` to one of `'none'`, `'ddp'`, `'fsdp'`, or `'hsdp'`.

    Preserves backwards compatibility with `parallel.fsdp: true/false`:
    - Single rank: `'fsdp'` only when `cpu_offload=True`, else `'none'`.
    - Explicit `'ddp'`, `'fsdp'`, `'hsdp'`: returned directly on `world_size > 1`.
    - `'auto'` on `world_size > 1`:
      - Respects `fsdp=False` (returns `'none'`, caught as an error by the trainer unless `strategy='ddp'`).
      - Picks `'ddp'` for pure-DP LoRA when the model fits comfortably on one GPU (avoids frozen-weight AllGather).
      - Picks `'hsdp'` across multiple nodes (`1 < local_world_size < world_size`) for pure DP, or for DP+CP when
        `cp_degree` divides `local_world_size` (3-D `(dp_replicate, dp_shard, cp)` HSDP+CP mesh).
      - Otherwise `'fsdp'`.
    """
    strategy = getattr(config, "strategy", "auto")
    if strategy not in PARALLEL_STRATEGIES:
        raise ValueError(f"parallel.strategy must be one of {PARALLEL_STRATEGIES}, got {strategy!r}")
    if world_size <= 1:
        return "fsdp" if config.cpu_offload else "none"
    if strategy in ("ddp", "fsdp", "hsdp"):
        return strategy
    if not config.fsdp and not config.cpu_offload:
        return "none"
    pure_dp = not (
        config.context_parallel
        or config.tp_degree > 1
        or config.pp_degree > 1
        or config.expert_parallel
        or config.cpu_offload
    )
    if pure_dp and has_lora and fits_single_gpu:
        return "ddp"
    hsdp_eligible = not (
        config.tp_degree > 1 or config.pp_degree > 1 or config.expert_parallel or config.cpu_offload
    )
    lws = local_world_size if local_world_size is not None else int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    if hsdp_eligible and 1 < lws < world_size and world_size % lws == 0:
        if not config.context_parallel:
            return "hsdp"
        cp_degree = _resolve_cp_degree(world_size, config, local_world_size=lws)
        if lws % cp_degree == 0:
            return "hsdp"
    return "fsdp"


def build_mesh(
    world_size: int,
    config: ParallelConfig,
    *,
    strategy: str | None = None,
    local_world_size: int | None = None,
) -> DeviceMesh | None:
    """The device mesh for FSDP2 / HSDP and, optionally, context, tensor and pipeline parallelism.

    Dimensions, outermost first (palingenesis.parallel_dims): "pp" (pipeline stages), "dp" (different data),
    "cp" (ranks splitting the same sequences, palingenesis.context_parallel) and "tp" (ranks splitting every
    layer, palingenesis.tensor_parallel; innermost, so a group is one node's consecutive GPUs). "dp" is always
    there (FSDP2 shards over it, also when it has one rank); the others only when enabled.

    For HSDP across multiple nodes (`nnodes > 1`):
    - Pure DP: 2-D mesh `("dp_replicate", "dp_shard")` (intra-node FSDP shard, inter-node gradient AllReduce).
    - HSDP + CP (when `cp_degree` divides `local_world_size`): 3-D mesh `("dp_replicate", "dp_shard", "cp")`
      where `dp_shard * cp == local_world_size` (intra-node NVLink) and `dp_replicate == world_size // local_world_size`
      (inter-node gradient AllReduce).
    For DDP, returns None.

    Without context, tensor or pipeline parallelism: a 1-D mesh ("dp",) over every rank. One process: no mesh,
    except with parallel.cpu_offload (FSDP2's CPU offload on a single GPU), which gets a mesh of one rank.

    FSDP2 shards the layers over "dp" x "cp" flattened (`fsdp_mesh`), or over `("dp_replicate", "dp_shard_cp")`
    for 3-D HSDP+CP. `parallel.cp_degree` sets cp (0: largest divisor of `world_size` within `LOCAL_WORLD_SIZE`
    so CP groups stay within one node's NVLink domain).
    """
    from palingenesis.config import ConfigError
    from palingenesis.parallel_dims import ParallelDims

    eff_strategy = strategy or getattr(config, "strategy", "auto")
    if eff_strategy == "ddp":
        return None

    tp, pp = config.tp_degree, config.pp_degree
    if world_size <= 1 and not config.cpu_offload:
        if tp > 1 or pp > 1:
            raise ConfigError(
                f"parallel.tp_degree={tp} / pp_degree={pp} need that many processes (torchrun --nproc_per_node); "
                "this run has one."
            )
        return None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if world_size <= 1:  # one GPU with CPU offload: FSDP2 over a mesh of one rank
        return init_device_mesh(device, (1,), mesh_dim_names=("dp",))

    cp_degree = _resolve_cp_degree(world_size, config, local_world_size=local_world_size)
    dims = ParallelDims(world_size, tp=tp, pp=pp, cp=cp_degree)
    if errors := dims.errors():
        raise ConfigError(errors[0])
    if tp == 1 and pp == 1:
        lws = (
            local_world_size
            if local_world_size is not None
            else int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
        )
        want_hsdp = eff_strategy == "hsdp" or (
            eff_strategy == "auto" and not config.expert_parallel and not config.cpu_offload
        )
        multi_node = 1 < lws < world_size and world_size % lws == 0
        if config.context_parallel:
            if want_hsdp and multi_node:
                if lws % cp_degree == 0:
                    dp_replicate = world_size // lws
                    dp_shard = lws // cp_degree
                    logger.info(
                        f"Device mesh: HSDP+CP ({dp_replicate}x{dp_shard}x{cp_degree}, "
                        f"dp_replicate x dp_shard x cp) ({world_size} processes)"
                    )
                    return init_device_mesh(
                        device,
                        (dp_replicate, dp_shard, cp_degree),
                        mesh_dim_names=("dp_replicate", "dp_shard", "cp"),
                    )
                if eff_strategy == "hsdp":
                    raise ConfigError(
                        f"parallel.strategy=hsdp with parallel.context_parallel requires cp_degree={cp_degree} "
                        f"to divide local_world_size={lws} so context-parallel groups stay inside a node."
                    )
            if eff_strategy == "hsdp" and not multi_node:
                logger.info(
                    f"parallel.strategy=hsdp on 1 node ({world_size} ranks) with cp_degree={cp_degree}: "
                    "using 2-D (dp, cp) FSDP2 mesh"
                )
            return init_device_mesh(device, (dims.dp, cp_degree), mesh_dim_names=("dp", "cp"))
        if want_hsdp and multi_node:
            dp_replicate = world_size // lws
            logger.info(f"Device mesh: HSDP ({dp_replicate}x{lws}, dp_replicate x dp_shard) ({world_size} processes)")
            return init_device_mesh(device, (dp_replicate, lws), mesh_dim_names=("dp_replicate", "dp_shard"))
        if eff_strategy == "hsdp":
            logger.info(f"parallel.strategy=hsdp on 1 node ({world_size} ranks): using 1-D FSDP2 mesh")
        return init_device_mesh(device, (world_size,), mesh_dim_names=("dp",))
    shape, names = [], []
    for name, size in (("pp", pp), ("dp", dims.dp), ("cp", cp_degree), ("tp", tp)):
        if size > 1 or name == "dp" or (name == "cp" and config.context_parallel):
            shape.append(size)
            names.append(name)
    logger.info(f"Device mesh: {dims.describe()} ({world_size} processes)")
    return init_device_mesh(device, tuple(shape), mesh_dim_names=tuple(names))


_MESH_SUB_CACHE: weakref.WeakKeyDictionary[DeviceMesh, dict[tuple[str, ...], DeviceMesh]] = (
    weakref.WeakKeyDictionary()
)


def _flat(mesh: DeviceMesh, names: tuple[str, ...]) -> DeviceMesh:
    """`mesh` restricted to the dimensions `names`, flattened to one dimension (the same one every call)."""
    if len(names) == 1:
        return mesh[names[0]] if len(mesh.mesh_dim_names or ()) > 1 else mesh
    cache = _MESH_SUB_CACHE.setdefault(mesh, {})
    if names in cache:
        return cache[names]
    flat = "_".join(names)
    try:
        sub = mesh[flat]  # flattened before (the student and a sharded teacher share it)
    except (KeyError, RuntimeError, ValueError):
        sub = mesh[names]._flatten(flat)
    cache[names] = sub
    return sub


def dp_mesh(mesh: DeviceMesh) -> DeviceMesh:
    """The 1-D data-parallel mesh: ranks holding different data rows (`dp`, or `dp_replicate x dp_shard`
    flattened for HSDP / HSDP+CP)."""
    names = mesh.mesh_dim_names or ()
    if "dp_replicate" in names and "dp_shard" in names:
        return _flat(mesh, ("dp_replicate", "dp_shard"))
    if "dp" in names:
        return mesh["dp"] if len(names) > 1 else mesh
    return mesh


def cp_mesh(mesh: DeviceMesh) -> DeviceMesh | None:
    """The 1-D context-parallel sub-mesh when present, else None."""
    names = mesh.mesh_dim_names or ()
    return mesh["cp"] if "cp" in names else None


def fsdp_mesh(mesh: DeviceMesh) -> DeviceMesh:
    """The mesh FSDP2 shards the layers over:
    - 1-D `"dp"` / `"dp_cp"` (flattened) for standard FSDP2 (with or without CP),
    - 2-D `("dp_replicate", "dp_shard")` for pure-DP HSDP,
    - 2-D `("dp_replicate", "dp_shard_cp")` for 3-D HSDP+CP (replicates across nodes, shards intra-node
      across `dp_shard x cp`).

    Under context parallelism the ranks of a "cp" group hold different tokens of the same
    sequences, so their gradients must be summed like those of data-parallel ranks; sharding over
    "dp" alone would leave each cp rank with the gradient of its own slice only. Tensor-parallel
    ranks hold different slices of the same parameters (the "tp" dimension of their DTensors) and
    pipeline ranks different layers: neither is part of it."""
    names = mesh.mesh_dim_names or ()
    if "dp_replicate" in names and "dp_shard" in names:
        if "cp" in names:
            key = ("dp_replicate", "dp_shard_cp")
            cache = _MESH_SUB_CACHE.setdefault(mesh, {})
            if key not in cache:
                _flat(mesh, ("dp_shard", "cp"))
                cache[key] = mesh["dp_replicate", "dp_shard_cp"]
            return cache[key]
        return mesh["dp_replicate", "dp_shard"] if len(names) > 2 else mesh
    return _flat(mesh, tuple(n for n in ("dp", "cp") if n in names))


def sequence_mesh(mesh: DeviceMesh) -> DeviceMesh:
    """The mesh of the parameters every rank of a pipeline stage uses whole on its own tokens: "dp", "cp" and
    "tp" flattened (or the 2-D HSDP / HSDP+CP mesh when TP is off). Under tensor parallelism the embeddings,
    final norm and output head are not split (palingenesis.tensor_parallel): each tensor-parallel rank applies
    them to its slice of the sequence, so their gradients are summed over the tensor-parallel group as well,
    and FSDP2 shards them over all of it."""
    names = mesh.mesh_dim_names or ()
    if "dp_replicate" in names and "dp_shard" in names and "tp" not in names:
        return fsdp_mesh(mesh)
    return _flat(mesh, tuple(n for n in ("dp", "cp", "tp") if n in names))


def data_coordinates(mesh: DeviceMesh | None, rank: int, world_size: int) -> tuple[int, int]:
    """(index, count) of this rank's data shard: the ranks of a context-, tensor- or pipeline-parallel group
    read the same rows; only the "dp" (or HSDP `dp_replicate x dp_shard`) dimensions hold different data."""
    names = mesh.mesh_dim_names or () if mesh is not None else ()
    if mesh is None or len(names) <= 1:
        return rank, world_size
    if "dp_replicate" in names and "dp_shard" in names:
        if not any(n in names for n in ("cp", "tp", "pp")):
            return rank, world_size
        rep_rank = mesh["dp_replicate"].get_local_rank()
        shard_rank = mesh["dp_shard"].get_local_rank()
        shard_size = mesh["dp_shard"].size()
        return rep_rank * shard_size + shard_rank, mesh["dp_replicate"].size() * shard_size
    return mesh["dp"].get_local_rank(), mesh["dp"].size()


def apply_fsdp(
    model: torch.nn.Module,
    mesh: DeviceMesh,
    config: ParallelConfig,
    bf16: bool = True,
    ignored_params: set | None = None,
    reshard_layers: bool | None = None,
) -> torch.nn.Module:
    """Apply FSDP2 (fully_shard) bottom-up to transformer layers then root.

    `reshard_layers`: overrides parallel.reshard_after_forward for the layers (a pipeline stage keeps its
    layers gathered between micro-batches, as torchtitan: one all-gather per step instead of one per
    micro-batch and direction). Layers without parameters (another stage's) are skipped.

    `ignored_params`: parameters FSDP leaves alone (expert parallelism keeps each rank's own
    experts: palingenesis.moe_experts).

    Inspired by torchtitan: shard each layer individually for communication
    overlap, then shard the root model.

    Optimizations (aligned with torchtitan latest):
      - Last transformer layer: reshard_after_forward=False (FSDP would prefetch
        immediately for backward anyway, avoiding a wasted reshard+allgather)
      - Root (embeddings, final norm, head; tied or not): gathered once per step and
        kept until backward, so the chunked losses can apply the head outside the
        model's forward (tests/test_fsdp_trainer_path.py checks the gradients)
    """
    from torch.distributed._composable.fsdp import FSDPModule
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

    # Every rank (data- and context-parallel): their gradients come from different tokens
    dp_mesh = fsdp_mesh(mesh)
    # Tensor parallelism: the root's parameters (embeddings, final norm, head) are whole on every tensor-parallel
    # rank, which applies them to its own slice of the sequence (palingenesis.tensor_parallel): FSDP shards them
    # over the tensor-parallel group too, and sums their gradients over it.
    root_mesh = sequence_mesh(mesh) if "tp" in (mesh.mesh_dim_names or ()) else dp_mesh

    # bf16=False: parameters stay in the model's dtype (no float16: without a
    # gradient scaler, fp16 training over/underflows).
    # reduce_dtype defaults to float32 for exact accumulation; "bfloat16" halves gradient comms bandwidth.
    reduce_dtype_name = getattr(config, "reduce_dtype", "float32")
    reduce_dt = torch.bfloat16 if reduce_dtype_name == "bfloat16" else torch.float32
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16 if bf16 else None,
        reduce_dtype=reduce_dt,
    )

    # Pinned (page-locked) host memory only speeds up copies to a discrete GPU; on CPU runs `pin_memory()`
    # raises, and on unified-memory GPUs (DGX Spark GB10) pinning locks RAM that CPU and GPU already share.
    from palingenesis.accelerator import should_pin_memory

    offload_policy = CPUOffloadPolicy(pin_memory=should_pin_memory()) if config.cpu_offload else None

    fsdp_kwargs = dict(
        mesh=dp_mesh,
        mp_policy=mp_policy,
        offload_policy=offload_policy,
        reshard_after_forward=config.reshard_after_forward,
    )
    if ignored_params:
        fsdp_kwargs["ignored_params"] = set(ignored_params)

    # A multimodal model's vision blocks are shards of their own (frozen or trained): otherwise the
    # whole tower would sit in the root group, gathered for the entire step.
    from palingenesis.multimodal import vision_layers

    for block in vision_layers(model):
        fully_shard(block, **fsdp_kwargs)

    # Find and shard transformer layers bottom-up
    layers = [layer for layer in _find_transformer_layers(model) if any(True for _ in layer.parameters())]
    reshard = config.reshard_after_forward if reshard_layers is None else reshard_layers
    for i, layer in enumerate(layers):
        # Last layer optimization: don't reshard after forward since FSDP
        # would immediately prefetch it for backward (saves one reshard op)
        is_last = i == len(layers) - 1
        layer_reshard = False if is_last else reshard
        fully_shard(layer, **{**fsdp_kwargs, "reshard_after_forward": layer_reshard})

    # Explicit forward/backward prefetch (torchtitan's FSDP2 overlap): overlaps layer i+1's AllGather
    # with layer i's compute on multi-GPU setups (crucial over PCIe and across nodes).
    if dp_mesh.size() > 1 and len(layers) > 1:
        for i, layer in enumerate(layers):
            if i + 1 < len(layers) and hasattr(layer, "set_modules_to_forward_prefetch"):
                layer.set_modules_to_forward_prefetch([layers[i + 1]])
            if i > 0 and hasattr(layer, "set_modules_to_backward_prefetch"):
                layer.set_modules_to_backward_prefetch([layers[i - 1]])

    # The root owns the rest: embeddings, final norm and output head (tied or not).
    # The losses reach the head outside the model's forward (chunked CE, DPO), after a
    # root forward (logits.final_hidden_states) has gathered these parameters; the root
    # keeps them gathered until its backward.
    fully_shard(model, **{**fsdp_kwargs, "mesh": root_mesh, "reshard_after_forward": False})

    # The loss is already normalised by the global valid-token count: gradients are
    # summed across ranks, not averaged (divide factor 1, plain SUM reduction).
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_gradient_divide_factor(1.0)
            if hasattr(module, "set_force_sum_reduction_for_comms"):
                module.set_force_sum_reduction_for_comms(True)

    return model


def _ddp_sum_comm_hook(reduce_dtype: torch.dtype | None, bucket: dist.GradBucket):
    """DDP comm hook: plain SUM reduction across ranks (matching global_valid_tokens normalization and
    FSDP2's `set_gradient_divide_factor(1.0)`), optionally reducing in `reduce_dtype` (e.g. bfloat16)."""
    tensor = bucket.buffer()
    if reduce_dtype is not None and tensor.dtype != reduce_dtype:
        reduced = tensor.to(reduce_dtype)
        fut = dist.all_reduce(reduced, op=dist.ReduceOp.SUM, async_op=True).get_future()

        def _restore(f):
            tensor.copy_(f.value()[0].to(tensor.dtype))
            return tensor

        return fut.then(_restore)
    fut = dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=True).get_future()
    return fut.then(lambda f: f.value()[0])


def apply_ddp(
    model: torch.nn.Module,
    device: torch.device,
    config: ParallelConfig,
    *,
    bucket_cap_mb: int = 25,
    find_unused_parameters: bool = False,
) -> torch.nn.parallel.DistributedDataParallel:
    """Wrap `model` in `DistributedDataParallel(..., gradient_as_bucket_view=True)` with SUM reduction.

    Ideal for multi-GPU LoRA and small/medium models on PCIe multi-GPU (e.g. 2x RTX 5090): zero frozen-weight
    AllGather traffic, communicating only trainable gradients (optionally in bfloat16 via `parallel.reduce_dtype`).
    """
    from torch.nn.parallel import DistributedDataParallel as DDP

    model = model.to(device)
    device_ids = [device.index] if device.type == "cuda" else None
    ddp = DDP(
        model,
        device_ids=device_ids,
        output_device=device.index if device.type == "cuda" else None,
        bucket_cap_mb=bucket_cap_mb,
        gradient_as_bucket_view=True,
        find_unused_parameters=find_unused_parameters,
    )
    reduce_dtype_name = getattr(config, "reduce_dtype", "float32")
    reduce_dt = torch.bfloat16 if reduce_dtype_name == "bfloat16" else None
    ddp.register_comm_hook(state=reduce_dt, hook=_ddp_sum_comm_hook)
    return ddp


def _find_transformer_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Find repeated transformer layers in HF models."""
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module
    # model.language_model.layers: a multimodal model's language model (its vision tower's blocks
    # are palingenesis.multimodal.vision_layers)
    for attr_path in ("model.language_model.layers", "model.layers", "transformer.h", "transformer.layers"):
        obj = model
        try:
            for part in attr_path.split("."):
                obj = getattr(obj, part)
            if hasattr(obj, "__iter__") and len(list(obj)) > 0:
                return list(obj)
        except (AttributeError, TypeError):
            continue

    # Fallback: largest ModuleList
    largest: list[torch.nn.Module] = []
    for module in model.modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > len(largest):
            largest = list(module)
    return largest


def clip_grad_norm_(parameters, max_norm: float = 0.0, plain_copies: int = 1) -> torch.Tensor:
    """The global L2 norm of the gradients (and, when max_norm > 0, the gradients scaled down to it) for
    parameters split in several ways at once: DTensors over different meshes (tensor-parallel layers next to
    the whole embeddings and head of palingenesis.tensor_parallel), and different parameters on different
    pipeline stages.

    torch.nn.utils.clip_grad_norm_ needs one mesh for every DTensor and knows nothing of pipeline stages
    (torchtitan reduces the norm over the pipeline group itself for that reason, distributed/utils.py). Here
    every rank adds the squares of the gradient values it holds, each divided by the number of ranks holding the
    same values (the replicated dimensions of its placement; `plain_copies` for plain tensors), and one
    all-reduce over every process adds them up: one collective, and no gradient is ever gathered.
    The gradients are scaled where they are stored; one with a Partial placement is refused (RuntimeError, before
    anything is scaled). Returns the norm before clipping."""
    from torch.distributed.tensor import DTensor

    groups: dict[tuple, list[torch.Tensor]] = {}
    for p in parameters:
        g = p.grad
        if g is None:
            continue
        if isinstance(g, DTensor):
            if any(pl.is_partial() for pl in g.placements):
                # never after FSDP's reduce-scatter (the gradients it leaves are sharded); a pending sum over
                # ranks has no stored value to scale: redistributing it gives a copy, and p.grad would stay unclipped
                raise RuntimeError(
                    f"clip_grad_norm_: a gradient with a Partial placement {tuple(g.placements)} (a sum over ranks "
                    "that was not reduced). Reduce it before clipping (FSDP2's reduce-scatter does; a hand-built "
                    "DTensor gradient: grad.redistribute to Shard or Replicate and assign it to the parameter)."
                )
            copies = 1
            for dim, pl in enumerate(g.placements):
                if pl.is_replicate():
                    copies *= g.device_mesh.size(dim)
            local = g.to_local()
        else:
            copies, local = plain_copies, g
        groups.setdefault((local.device, local.dtype, copies), []).append(local)
    if not groups:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
        total = torch.zeros((), device=device, dtype=torch.float32)
    else:
        total = sum(
            torch.stack(torch._foreach_norm(grads)).float().pow(2).sum() / copies
            for (_, _, copies), grads in groups.items()
        )
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    norm = total.sqrt()
    if max_norm > 0:
        coef = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        for (device, _, _), grads in groups.items():
            torch._foreach_mul_(grads, coef.to(device))
    return norm
