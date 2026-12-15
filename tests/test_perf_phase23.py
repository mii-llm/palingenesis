"""Comprehensive unit tests for Phase 2/3 performance and memory optimizations:

1. Boundary-offloading checkpoint wrapper (`OffloadedCheckpointWrapper` / `BoundaryOffloadManager`)
   and `memory.activation_offload: "auto" | bool`.
2. Low-overhead `LoRALinear` (fused `torch.addmm` fast path) and activation-lean SwiGLU (`_SwiGLUMulFunction`).
3. Optional `model.compile` & `model.tiled_mlp` in `RLTrainer` / `OPDTrainer` + weight-push/checkpoint unwrapping.
4. Multi-GPU `parallel.strategy` (`auto | fsdp | hsdp | ddp`) & `parallel.reduce_dtype` (`float32 | bfloat16`).
5. Blackwell `mxfp8` recipe support in `palingenesis.float8`.
"""

from __future__ import annotations

import copy
import datetime
import os
import socket
import sys
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from seco_archs import VOCAB, build

from palingenesis.activation_offload import (
    BoundaryOffloadManager,
    OffloadedCheckpointWrapper,
    OffloadOptions,
    SyncCopies,
    resolve_activation_offload,
)
from palingenesis.checkpoint import hf_state_dict
from palingenesis.config import Config, ConfigError, ParallelConfig
from palingenesis.distributed import (
    _ddp_sum_comm_hook,
    _find_transformer_layers,
    apply_ddp,
    apply_fsdp,
    build_mesh,
    data_coordinates,
    fsdp_mesh,
    resolve_parallel_strategy,
)
from palingenesis.float8 import apply_float8_training, resolve_float8_recipe
from palingenesis.kernels import (
    _SwiGLUMulFunction,
    apply_activation_checkpointing,
    apply_lean_swiglu,
    compile_layers,
)
from palingenesis.logits import final_hidden_states, output_head
from palingenesis.lora import BASE, LoRA, LoRALinear, set_adapter, use_adapter
from palingenesis.loss import IGNORE_INDEX, chunked_cross_entropy_loss
from palingenesis.opd.config import OPDConfig, OPDConfigError
from palingenesis.opd.rollout import checkpoint_named_parameters
from palingenesis.rl.config import RLConfig, RLConfigError
from palingenesis.tiled_mlp import apply_tiled_mlp

# ══════════════════════════════════════════════════════════════════════════════
# 1. Boundary-Offloading Checkpoint Wrapper & `activation_offload: "auto"`
# ══════════════════════════════════════════════════════════════════════════════


class _BoundaryRecorder(SyncCopies):
    def __init__(self):
        self.events = 0
        self.log: list[tuple] = []

    def to_host(self, src, dst):
        super().to_host(src, dst)
        self.events += 1
        self.log.append(("d2h", tuple(src.shape), self.events))
        return self.events

    def to_device(self, pairs):
        super().to_device(pairs)
        self.events += 1
        self.log.append(("h2d", len(pairs), self.events))
        return self.events

    def wait(self, event):
        if event is not None:
            self.log.append(("wait", event))


@pytest.mark.parametrize("arch", ["qwen3", "qwen3_5"])
def test_boundary_offload_checkpoint_gradients_exact(arch):
    torch.manual_seed(0)
    ids = torch.randint(3, VOCAB, (2, 32), generator=torch.Generator().manual_seed(0))

    ref_model = build(arch, dtype=torch.float32)
    ref_model.config.use_cache = False
    off_model = copy.deepcopy(ref_model)

    apply_activation_checkpointing(ref_model, mode="full")
    ref_model.zero_grad(set_to_none=True)
    ref_model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in ref_model.named_parameters() if p.grad is not None}

    layers = _find_transformer_layers(off_model)
    rec = _BoundaryRecorder()
    mgr = BoundaryOffloadManager(len(layers), "cpu", OffloadOptions(min_bytes=0, in_flight=1, prefetch=1), copies=rec)
    apply_activation_checkpointing(off_model, mode="full", offload_manager=mgr)
    assert all(isinstance(layer, OffloadedCheckpointWrapper) for layer in _find_transformer_layers(off_model))

    off_model.zero_grad(set_to_none=True)
    with mgr.saving():
        loss = off_model(input_ids=ids, labels=ids, use_cache=False).loss
    loss.backward()
    got_grads = {n: p.grad.clone() for n, p in off_model.named_parameters() if p.grad is not None}

    assert set(ref_grads) == set(got_grads)
    for k in ref_grads:
        assert torch.allclose(got_grads[k], ref_grads[k], rtol=1e-5, atol=1e-5), k
    assert mgr.stats()["tensors"] == len(layers) - 1  # last layer kept on device
    assert any(entry[0] == "d2h" for entry in rec.log)
    assert any(entry[0] == "h2d" for entry in rec.log)
    mgr.close()


def test_boundary_offload_lora_frozen_embeddings_and_compile():
    """Layer 0 receives hidden_states with requires_grad=False under LoRA; boundary wrapper still trains it,
    and compiling inner layers (`aot_eager`) works with clean state-dict unwrapping."""
    torch.manual_seed(1)
    ids = torch.randint(3, VOCAB, (2, 24), generator=torch.Generator().manual_seed(1))

    from palingenesis.hooks import PluginContext

    ref = build("qwen3", dtype=torch.float32)
    ref.config.use_cache = False
    ctx = PluginContext(config=Config())
    LoRA(rank=4, alpha=8.0).transform_model(ref, ctx)
    got = copy.deepcopy(ref)

    apply_activation_checkpointing(ref, mode="full")
    ref(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in ref.named_parameters() if p.requires_grad}

    layers = _find_transformer_layers(got)
    mgr = BoundaryOffloadManager(len(layers), "cpu", OffloadOptions(min_bytes=0))
    apply_activation_checkpointing(got, mode="full", offload_manager=mgr)
    assert compile_layers(got, backend="aot_eager") == len(layers)

    with mgr.saving():
        got(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    got_grads = {n: p.grad.clone() for n, p in got.named_parameters() if p.requires_grad}

    assert set(ref_grads) == set(got_grads)
    assert any("layers.0." in n and g.abs().sum() > 0 for n, g in got_grads.items())
    for k in ref_grads:
        assert torch.allclose(got_grads[k], ref_grads[k], rtol=1e-5, atol=1e-5), k

    # State dict unwrapping removes `_checkpoint_wrapped_module.` and `_orig_mod.`
    clean_keys = set(hf_state_dict(got.state_dict()).keys())
    assert not any("_checkpoint_wrapped_module." in k or "_orig_mod." in k for k in clean_keys)
    mgr.close()


def test_boundary_offload_grad_accum_and_retain_graph():
    torch.manual_seed(2)
    ids = torch.randint(3, VOCAB, (2, 20), generator=torch.Generator().manual_seed(2))
    base = build("qwen3", dtype=torch.float32)
    base.config.use_cache = False

    for passes, retain in ((2, False), (1, True)):
        ref = copy.deepcopy(base)
        off = copy.deepcopy(base)
        apply_activation_checkpointing(ref, mode="full")
        mgr = BoundaryOffloadManager(len(_find_transformer_layers(off)), "cpu", OffloadOptions(min_bytes=0))
        apply_activation_checkpointing(off, mode="full", offload_manager=mgr)

        ref.zero_grad(set_to_none=True)
        off.zero_grad(set_to_none=True)
        for _ in range(passes):
            loss_r = ref(input_ids=ids, labels=ids, use_cache=False).loss
            loss_r.backward(retain_graph=retain)
            if retain:
                loss_r.backward()

            with mgr.saving():
                loss_o = off(input_ids=ids, labels=ids, use_cache=False).loss
            loss_o.backward(retain_graph=retain)
            if retain:
                loss_o.backward()

        for (nr, pr), (_, po) in zip(ref.named_parameters(), off.named_parameters()):
            assert torch.allclose(pr.grad, po.grad, rtol=1e-5, atol=1e-5), nr
        mgr.close()


def test_activation_offload_auto_resolution_and_config(tmp_path):
    assert resolve_activation_offload(True, max_seq_length=1024, unified_memory=True, is_cuda=False) is True
    assert resolve_activation_offload(False, max_seq_length=65536, unified_memory=False, is_cuda=True) is False
    assert resolve_activation_offload("auto", max_seq_length=32768, unified_memory=False, is_cuda=True) is True
    assert resolve_activation_offload("auto", max_seq_length=16384, unified_memory=False, is_cuda=True) is False
    # Never auto-enable on unified-memory GPUs (e.g. DGX Spark GB10) or CPU
    assert resolve_activation_offload("auto", max_seq_length=65536, unified_memory=True, is_cuda=True) is False
    assert resolve_activation_offload("auto", max_seq_length=65536, unified_memory=False, is_cuda=False) is False

    cfg_yaml = tmp_path / "offload.yaml"
    cfg_yaml.write_text("memory:\n  activation_offload: auto\n")
    c = Config.from_yaml(cfg_yaml)
    assert c.memory.activation_offload == "auto"
    c.validate()

    # CLI override auto -> true -> false -> auto
    c_true = Config.from_cli(["--config", str(cfg_yaml), "--memory.activation_offload", "true"])
    assert c_true.memory.activation_offload is True
    c_false = Config.from_cli(["--config", str(cfg_yaml), "--memory.activation_offload", "false"])
    assert c_false.memory.activation_offload is False
    c_auto = Config.from_cli(["--memory.activation_offload", "auto"])
    assert c_auto.memory.activation_offload == "auto"

    c_bad = Config.from_cli(["--memory.activation_offload", "bogus"])
    with pytest.raises(ConfigError, match="memory.activation_offload"):
        c_bad.validate()


# ══════════════════════════════════════════════════════════════════════════════
# 2. Low-overhead `LoRALinear` & Activation-Lean SwiGLU
# ══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dora", [False, True])
@pytest.mark.parametrize("rslora", [False, True])
def test_lora_linear_fast_path_parity_and_multi_adapter(dtype, dora, rslora):
    torch.manual_seed(4)
    lin = nn.Linear(16, 24, bias=True).to(dtype)
    lora = LoRALinear(lin, rank=4, alpha=10.0, rslora=rslora, dropout=0.0, dora=dora)
    with torch.no_grad():
        lora.lora_B.normal_(std=0.05)

    x = torch.randn(2, 7, 16, dtype=dtype, requires_grad=True)
    y = lora(x)
    y.float().sum().backward()

    # Reference formula (fp32 ground truth so bf16 rounding-order noise doesn't mask real errors)
    x_ref = x.detach().float().clone().requires_grad_(True)
    a_ref = lora.lora_A.detach().clone().requires_grad_(True)
    b_ref = lora.lora_B.detach().clone().requires_grad_(True)
    out = F.linear(x_ref, lora.weight.float(), None if dora else lora.bias.float())
    d = F.linear(F.linear(x_ref, a_ref) * lora.scaling, b_ref)
    if dora:
        m_ref = lora.lora_magnitude.detach().clone().requires_grad_(True)
        with torch.no_grad():
            w_eff = lora.weight.float() + lora.scaling * (b_ref.float() @ a_ref.float())
            denom = torch.linalg.vector_norm(w_eff, dim=1).clamp_min(1e-12)
        y_ref = (out + d) * (m_ref / denom) + lora.bias.float()
    else:
        y_ref = out + d
    y_ref.sum().backward()

    tol = 1e-4 if dtype == torch.float32 else 3e-2
    assert torch.allclose(y.float(), y_ref.float(), rtol=tol, atol=tol)
    assert torch.allclose(x.grad.float(), x_ref.grad.float(), rtol=tol, atol=tol)
    assert torch.allclose(lora.lora_A.grad, a_ref.grad, rtol=tol, atol=tol)
    assert torch.allclose(lora.lora_B.grad, b_ref.grad, rtol=tol, atol=tol)

    # Empty input & 1D input edge cases
    assert lora(torch.empty(0, 16, dtype=dtype)).shape == (0, 24)
    assert lora(torch.randn(16, dtype=dtype)).shape == (24,)

    # Multi-adapter isolation + fullgraph compile (non-DoRA)
    if not dora:
        lora.add_adapter("role_b")
        with torch.no_grad():
            lora.roles["role_b"].lora_B.normal_(std=0.2)
        y_default = lora(x.detach())
        with use_adapter("role_b"):
            y_b = lora(x.detach())
        with use_adapter(BASE):
            y_base = lora(x.detach())
        assert not torch.allclose(y_default.float(), y_b.float())
        assert torch.allclose(y_base.float(), F.linear(x.detach(), lora.weight, lora.bias).float())
        set_adapter("role_b")
        try:
            assert torch.allclose(lora(x.detach()).float(), y_b.float())
        finally:
            set_adapter("")

        compiled = torch.compile(lora, backend="aot_eager", fullgraph=True)
        xc = x.detach().clone().requires_grad_(True)
        lora.zero_grad(set_to_none=True)
        compiled(xc).float().sum().backward()
        assert lora.lora_A.grad is not None and lora.lora_B.grad is not None


def test_lean_swiglu_saves_fewer_tensors_and_compiles_cleanly():
    class _MLP(nn.Module):
        def __init__(self, d=32, inter=96):
            super().__init__()
            self.gate_proj = nn.Linear(d, inter, bias=False)
            self.up_proj = nn.Linear(d, inter, bias=False)
            self.down_proj = nn.Linear(inter, d, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _MLP()

        def forward(self, x):
            return self.mlp(x)

    torch.manual_seed(5)
    ref = _Wrap()
    lean = copy.deepcopy(ref)
    assert apply_lean_swiglu(lean) == 1

    x_ref = torch.randn(2, 16, 32, requires_grad=True)
    x_lean = x_ref.detach().clone().requires_grad_(True)

    def _count_inter_saved(mod, x):
        saved = []

        def pack(t):
            if t.numel() == 2 * 16 * 96:
                saved.append(tuple(t.shape))
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            y = mod(x)
        return y, saved

    y_ref, saved_ref = _count_inter_saved(ref, x_ref)
    y_lean, saved_lean = _count_inter_saved(lean, x_lean)
    y_ref.sum().backward()
    y_lean.sum().backward()

    assert torch.allclose(y_lean, y_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(x_lean.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    for pr, pl in zip(ref.parameters(), lean.parameters()):
        assert torch.allclose(pl.grad, pr.grad, rtol=1e-5, atol=1e-5)
    # Eager saves 1 fewer full [B, S, inter] tensor (3 instead of 4)
    assert len(saved_lean) == len(saved_ref) - 1

    # Zero graph breaks under fullgraph compile
    g = torch.randn(2, 8, 16, requires_grad=True)
    u = torch.randn(2, 8, 16, requires_grad=True)
    compiled_fn = torch.compile(lambda a, b: _SwiGLUMulFunction.apply(a, b), backend="aot_eager", fullgraph=True)
    compiled_fn(g, u).sum().backward()
    assert g.grad is not None and u.grad is not None


# ══════════════════════════════════════════════════════════════════════════════
# 3. RL & OPD `model.compile` & `model.tiled_mlp` + Unwrapping
# ══════════════════════════════════════════════════════════════════════════════


def test_rl_and_opd_config_compile_and_tiled_mlp(tmp_path):
    rl = RLConfig()
    assert rl.model.compile is False
    assert rl.model.tiled_mlp == 0

    rl_yaml = tmp_path / "rl.yaml"
    rl_yaml.write_text(
        "model:\n  policy: dummy\n  compile: true\n  tiled_mlp: -1\n"
        "data:\n  dataset: dummy.jsonl\n"
        "rollout:\n  backend: hf\n"
        "rewards:\n  r:\n    fn: exact\n"
    )
    rl_cfg = RLConfig.from_yaml(rl_yaml)
    assert rl_cfg.model.compile is True
    assert rl_cfg.model.tiled_mlp == -1
    rl_cfg.validate()

    rl_cfg.model.tiled_mlp = -2
    with pytest.raises(RLConfigError, match="model.tiled_mlp"):
        rl_cfg.validate()

    opd = OPDConfig()
    assert opd.model.compile is False
    assert opd.model.tiled_mlp == 0

    opd_yaml = tmp_path / "opd.yaml"
    opd_yaml.write_text(
        "model:\n  student: dummy\n  compile: true\n  tiled_mlp: 2048\n"
        "teachers:\n  t:\n    model: dummy\n"
        "sources:\n  s:\n    path: dummy.jsonl\n"
    )
    opd_cfg = OPDConfig.from_yaml(opd_yaml)
    assert opd_cfg.model.compile is True
    assert opd_cfg.model.tiled_mlp == 2048
    opd_cfg.validate()

    opd_cfg.model.tiled_mlp = -5
    with pytest.raises(OPDConfigError, match="model.tiled_mlp"):
        opd_cfg.validate()


def test_rl_opd_compile_and_tiled_mlp_preserve_weight_push_names():
    """Compiling layers (dynamic=True) + tiled MLP + AC preserves exact vLLM weight-push & checkpoint names."""
    torch.manual_seed(6)
    ids_short = torch.randint(3, VOCAB, (2, 12), generator=torch.Generator().manual_seed(6))
    ids_long = torch.randint(3, VOCAB, (2, 23), generator=torch.Generator().manual_seed(7))

    ref = build("qwen3", dtype=torch.float32)
    ref.config.use_cache = False
    mod = copy.deepcopy(ref)
    ref_names = [n for n, _ in checkpoint_named_parameters(ref)]

    assert apply_tiled_mlp(mod, tile_tokens=8) > 0
    apply_activation_checkpointing(mod, mode="selective")
    assert compile_layers(mod, backend="aot_eager", dynamic=True) == len(_find_transformer_layers(mod))

    got_names = [n for n, _ in checkpoint_named_parameters(mod)]
    assert got_names == ref_names
    assert not any("_orig_mod." in n or "_checkpoint_wrapped_module." in n for n in got_names)

    for ids in (ids_short, ids_long):
        ref.zero_grad(set_to_none=True)
        mod.zero_grad(set_to_none=True)
        loss_r = ref(input_ids=ids, labels=ids, use_cache=False).loss
        loss_m = mod(input_ids=ids, labels=ids, use_cache=False).loss
        assert torch.allclose(loss_m, loss_r, rtol=1e-5, atol=1e-5)
        loss_r.backward()
        loss_m.backward()
        for (nr, pr), (_, pm) in zip(ref.named_parameters(), mod.named_parameters()):
            assert torch.allclose(pm.grad, pr.grad, rtol=1e-5, atol=1e-5), nr


# ══════════════════════════════════════════════════════════════════════════════
# 4. Multi-GPU `parallel.strategy` (`auto | fsdp | hsdp | ddp`) & `reduce_dtype`
# ══════════════════════════════════════════════════════════════════════════════


def test_parallel_strategy_and_reduce_dtype_config_and_resolution():
    cfg = Config()
    assert cfg.parallel.strategy == "auto"
    assert cfg.parallel.reduce_dtype == "float32"
    cfg.validate()

    for strat in ("auto", "fsdp", "hsdp", "ddp"):
        c = Config()
        c.parallel.strategy = strat
        c.parallel.reduce_dtype = "bfloat16"
        c.validate()

    # Invalid strategy / reduce_dtype
    c_bad = Config()
    c_bad.parallel.strategy = "zero3"
    with pytest.raises(ConfigError, match="parallel.strategy"):
        c_bad.validate()

    c_bad2 = Config()
    c_bad2.parallel.reduce_dtype = "float16"
    with pytest.raises(ConfigError, match="parallel.reduce_dtype"):
        c_bad2.validate()

    # DDP refuses FSDP-only features
    c_ddp_cp = Config()
    c_ddp_cp.parallel.strategy = "ddp"
    c_ddp_cp.parallel.context_parallel = True
    with pytest.raises(ConfigError, match="parallel.strategy=ddp does not support"):
        c_ddp_cp.validate()

    # Resolution rules
    assert resolve_parallel_strategy(ParallelConfig(), world_size=1) == "none"
    assert resolve_parallel_strategy(ParallelConfig(cpu_offload=True), world_size=1) == "fsdp"
    assert resolve_parallel_strategy(ParallelConfig(fsdp=False), world_size=2) == "none"
    assert resolve_parallel_strategy(ParallelConfig(fsdp=False, strategy="ddp"), world_size=2) == "ddp"
    assert resolve_parallel_strategy(ParallelConfig(fsdp=True, strategy="ddp"), world_size=2) == "ddp"
    assert resolve_parallel_strategy(ParallelConfig(), world_size=2, has_lora=True, fits_single_gpu=True) == "ddp"
    assert resolve_parallel_strategy(ParallelConfig(), world_size=8, has_lora=True, fits_single_gpu=False) == "fsdp"
    assert resolve_parallel_strategy(ParallelConfig(), world_size=16, local_world_size=8) == "hsdp"
    assert resolve_parallel_strategy(ParallelConfig(), world_size=8, local_world_size=8) == "fsdp"
    assert resolve_parallel_strategy(ParallelConfig(strategy="fsdp"), world_size=16, local_world_size=8) == "fsdp"


def _can_connect_loopback() -> bool:
    """True only when both bind() and connect() succeed on loopback (gloo worker transport)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as cli:
                cli.settimeout(0.2)
                cli.connect(("127.0.0.1", port))
            return True
    except OSError:
        return False


_LOOPBACK_OK = _can_connect_loopback()


def test_ddp_sum_comm_hook_and_hf_state_dict_unwrapping(monkeypatch):
    """In-process verification of DDP SUM comm hook (fp32 and bf16 reduce_dtype) and DDP state_dict unwrapping."""
    seen: list[tuple[torch.dtype, object]] = []

    class _FakeWork:
        def __init__(self, t):
            self._t = t

        def get_future(self):
            fut: torch.futures.Future = torch.futures.Future()
            fut.set_result([self._t])
            return fut

    def _fake_all_reduce(tensor, op=None, async_op=False):
        seen.append((tensor.dtype, op))
        tensor.mul_(2.0)  # simulate 2-rank SUM
        return _FakeWork(tensor)

    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce)

    class _FakeBucket:
        def __init__(self, buf):
            self._buf = buf

        def buffer(self):
            return self._buf

    # float32 reduce_dtype (None -> keep buffer dtype)
    b1 = torch.tensor([1.5, -2.0], dtype=torch.float32)
    out1 = _ddp_sum_comm_hook(None, _FakeBucket(b1)).wait()
    assert seen[-1] == (torch.float32, dist.ReduceOp.SUM)
    assert torch.allclose(out1, torch.tensor([3.0, -4.0]))

    # bfloat16 reduce_dtype casts to bf16 for all_reduce and restores fp32 buffer
    b2 = torch.tensor([1.5, -2.0], dtype=torch.float32)
    out2 = _ddp_sum_comm_hook(torch.bfloat16, _FakeBucket(b2)).wait()
    assert seen[-1] == (torch.bfloat16, dist.ReduceOp.SUM)
    assert out2.dtype == torch.float32
    assert torch.allclose(out2, torch.tensor([3.0, -4.0]))

    # DDP "module." prefix stripped cleanly by hf_state_dict
    cleaned = hf_state_dict({"module.model.layers.0._checkpoint_wrapped_module.mlp.weight": torch.zeros(1)})
    assert list(cleaned.keys()) == ["model.layers.0.mlp.weight"]

    # build_mesh returns None for DDP strategy without touching process groups
    assert build_mesh(2, ParallelConfig(strategy="ddp"), strategy="ddp") is None


def _ddp_worker(rank: int, world_size: int, store_path: str, state_path: str, reduce_dtype: str, use_lora: bool, out_path: str):
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        model = build("qwen3", dtype=torch.float32)
        model.config.use_cache = False
        if use_lora:
            from palingenesis.hooks import PluginContext

            LoRA(rank=4, alpha=8.0).transform_model(model, PluginContext(config=Config()))
        model.load_state_dict(payload["state"])

        p_cfg = ParallelConfig(strategy="ddp", reduce_dtype=reduce_dtype)
        assert build_mesh(world_size, p_cfg, strategy="ddp") is None
        ddp = apply_ddp(model, torch.device("cpu"), p_cfg)

        # 2 microbatches per rank -> verify require_backward_grad_sync (no_sync on micro 0, sync on micro 1)
        all_ids = payload["ids"]  # [4, T] -> 2 microbatches of 1 row per rank
        all_labels = payload["labels"]
        rank_rows = all_ids[rank * 2 : (rank + 1) * 2]
        rank_lbls = all_labels[rank * 2 : (rank + 1) * 2]
        lm_head = output_head(ddp)

        ddp.zero_grad(set_to_none=True)
        for micro in range(2):
            ddp.require_backward_grad_sync = micro == 1
            x_m = rank_rows[micro : micro + 1]
            y_m = rank_lbls[micro : micro + 1]
            local_valid = (y_m[:, 1:] != IGNORE_INDEX).sum()
            global_valid = local_valid.clone()
            dist.all_reduce(global_valid, op=dist.ReduceOp.SUM)
            hidden = final_hidden_states(ddp, x_m)
            loss = chunked_cross_entropy_loss(
                hidden, y_m, lm_head, num_chunks=2, global_valid_tokens=int(global_valid.item()) * 2
            )
            loss.backward()
        ddp.require_backward_grad_sync = True

        if rank == 0:
            grads = {
                n: p.grad.detach().clone()
                for n, p in ddp.module.named_parameters()
                if p.requires_grad and p.grad is not None
            }
            torch.save(grads, out_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _LOOPBACK_OK, reason="loopback sockets blocked in sandbox")
@pytest.mark.parametrize("reduce_dtype,use_lora", [("float32", False), ("bfloat16", False), ("float32", True)])
def test_ddp_matches_single_process_gradients(reduce_dtype, use_lora, tmp_path):
    torch.manual_seed(10)
    ids = torch.randint(3, VOCAB, (4, 16), generator=torch.Generator().manual_seed(10))
    labels = ids.clone()
    labels[:, :3] = IGNORE_INDEX

    ref = build("qwen3", dtype=torch.float32)
    ref.config.use_cache = False
    if use_lora:
        from palingenesis.hooks import PluginContext

        LoRA(rank=4, alpha=8.0).transform_model(ref, PluginContext(config=Config()))

    state_path = str(tmp_path / "init.pt")
    out_path = str(tmp_path / "grads.pt")
    store_path = str(tmp_path / "ddp.store")
    torch.save({"state": ref.state_dict(), "ids": ids, "labels": labels}, state_path)

    # Single-process reference over same 4 rows (2 microbatches of 2 rows each)
    ref.zero_grad(set_to_none=True)
    lm_head = output_head(ref)
    for micro in range(2):
        # Rows [micro, micro+2] match rank 0's micro and rank 1's micro
        idx = torch.tensor([micro, micro + 2])
        x_m = ids.index_select(0, idx)
        y_m = labels.index_select(0, idx)
        valid = int((y_m[:, 1:] != IGNORE_INDEX).sum().item())
        hidden = final_hidden_states(ref, x_m)
        loss = chunked_cross_entropy_loss(hidden, y_m, lm_head, num_chunks=2, global_valid_tokens=valid * 2)
        loss.backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in ref.named_parameters() if p.requires_grad and p.grad is not None}

    mp.spawn(_ddp_worker, args=(2, store_path, state_path, reduce_dtype, use_lora, out_path), nprocs=2, join=True)
    ddp_grads = torch.load(out_path, map_location="cpu", weights_only=False)

    assert set(ddp_grads) == set(ref_grads)
    tol = 1e-4 if reduce_dtype == "float32" else 2e-2
    for name in ref_grads:
        assert torch.allclose(ddp_grads[name], ref_grads[name], rtol=tol, atol=tol), name


def _hsdp_worker(rank: int, world_size: int, store_path: str, out_path: str):
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank % 2)
    os.environ["LOCAL_WORLD_SIZE"] = "2"
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        p_cfg = ParallelConfig(strategy="hsdp", reduce_dtype="bfloat16")
        mesh = build_mesh(world_size, p_cfg, strategy="hsdp", local_world_size=2)
        assert mesh is not None
        assert mesh.mesh_dim_names == ("dp_replicate", "dp_shard")
        assert tuple(mesh.shape) == (2, 2)
        assert fsdp_mesh(mesh).mesh_dim_names == ("dp_replicate", "dp_shard")
        assert data_coordinates(mesh, rank, world_size) == (rank, world_size)

        model = build("qwen3", dtype=torch.float32)
        model.config.use_cache = False
        sharded = apply_fsdp(model, mesh, p_cfg, bf16=False)
        ids = torch.randint(3, VOCAB, (1, 12), generator=torch.Generator().manual_seed(rank))
        loss = sharded(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward()

        if rank == 0:
            has_grads = all(p.grad is not None for p in sharded.parameters() if p.requires_grad)
            torch.save({"mesh_names": mesh.mesh_dim_names, "mesh_shape": tuple(mesh.shape), "has_grads": has_grads}, out_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _LOOPBACK_OK, reason="loopback sockets blocked in sandbox")
def test_hsdp_2d_mesh_and_reduce_dtype(tmp_path):
    store_path = str(tmp_path / "hsdp.store")
    out_path = str(tmp_path / "hsdp.pt")
    mp.spawn(_hsdp_worker, args=(4, store_path, out_path), nprocs=4, join=True)
    res = torch.load(out_path, map_location="cpu", weights_only=False)
    assert res["mesh_names"] == ("dp_replicate", "dp_shard")
    assert res["mesh_shape"] == (2, 2)
    assert res["has_grads"] is True


# ══════════════════════════════════════════════════════════════════════════════
# 5. Blackwell `mxfp8` Support in `palingenesis.float8`
# ══════════════════════════════════════════════════════════════════════════════


def _install_fake_torchao(monkeypatch, *, with_mxfp8: bool):
    calls: list[tuple] = []

    class _FakeFloat8Cfg:
        def __init__(self, recipe="default"):
            self.recipe = recipe

        @classmethod
        def from_recipe_name(cls, name):
            return cls(name)

    def _fake_convert(model, *, config, module_filter_fn):
        matched = [fqn for fqn, m in model.named_modules() if module_filter_fn(m, fqn)]
        calls.append(("float8", config.recipe, matched))

    torchao_mod = types.ModuleType("torchao")
    fp8_mod = types.ModuleType("torchao.float8")
    fp8_mod.Float8LinearConfig = _FakeFloat8Cfg
    fp8_mod.convert_to_float8_training = _fake_convert
    monkeypatch.setitem(sys.modules, "torchao", torchao_mod)
    monkeypatch.setitem(sys.modules, "torchao.float8", fp8_mod)

    if with_mxfp8:
        class _FakeMXCfg:
            def __init__(self, recipe):
                self.recipe = recipe

            @classmethod
            def from_recipe_name(cls, name):
                return cls(name)

        def _fake_quantize(model, *, config, filter_fn):
            matched = [fqn for fqn, m in model.named_modules() if filter_fn(m, fqn)]
            calls.append(("mxfp8", config.recipe, matched))

        proto_mod = types.ModuleType("torchao.prototype")
        mx_mod = types.ModuleType("torchao.prototype.mx_formats")
        mx_mod.MXLinearConfig = _FakeMXCfg
        q_mod = types.ModuleType("torchao.quantization")
        q_mod.quantize_ = _fake_quantize
        monkeypatch.setitem(sys.modules, "torchao.prototype", proto_mod)
        monkeypatch.setitem(sys.modules, "torchao.prototype.mx_formats", mx_mod)
        monkeypatch.setitem(sys.modules, "torchao.quantization", q_mod)
    else:
        monkeypatch.delitem(sys.modules, "torchao.prototype", raising=False)
        monkeypatch.delitem(sys.modules, "torchao.prototype.mx_formats", raising=False)
        monkeypatch.delitem(sys.modules, "torchao.prototype.mx_formats.config", raising=False)
        monkeypatch.delitem(sys.modules, "torchao.quantization", raising=False)

    return calls


class _TinyLinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_proj = nn.Linear(64, 64, bias=False)  # skipped by "embed" filter
        self.lin_32 = nn.Linear(64, 32, bias=False)      # 32-aligned (eligible for mxfp8 & fp8)
        self.lin_16 = nn.Linear(48, 16, bias=False)      # 16-aligned only (eligible for fp8, skipped by mxfp8)
        self.lin_odd = nn.Linear(15, 15, bias=False)     # skipped by both


def test_float8_blackwell_mxfp8_and_recipes(monkeypatch):
    from palingenesis import accelerator

    # Config validation
    c = Config()
    assert c.memory.float8_recipe == "auto"
    for r in ("auto", "rowwise", "tensorwise", "mxfp8"):
        c.memory.float8_recipe = r
        c.validate()
    c.memory.float8_recipe = "fp4_invalid"
    with pytest.raises(ConfigError, match="memory.float8_recipe"):
        c.validate()

    # Mock Blackwell SM100 with MXFP8 TorchAO
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 0))
    monkeypatch.setattr(accelerator, "is_rocm", lambda: False)
    monkeypatch.setattr(accelerator, "fp8_support", lambda: ("supported", "NVIDIA sm_100"))
    calls = _install_fake_torchao(monkeypatch, with_mxfp8=True)

    assert resolve_float8_recipe("auto") == "mxfp8"
    assert apply_float8_training(_TinyLinearModel(), recipe="auto") is True
    assert calls[-1] == ("mxfp8", "mxfp8_cublas", ["lin_32"])

    # Consumer Blackwell SM120 (RTX 5090) also picks mxfp8
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 0))
    assert resolve_float8_recipe("auto") == "mxfp8"

    # Explicit tensorwise on Blackwell uses Float8LinearConfig("tensorwise") with 16-alignment
    assert apply_float8_training(_TinyLinearModel(), recipe="tensorwise") is True
    assert calls[-1] == ("float8", "tensorwise", ["lin_32", "lin_16"])

    # Blackwell WITHOUT torchao.prototype.mx_formats falls back cleanly to rowwise on "auto"
    calls = _install_fake_torchao(monkeypatch, with_mxfp8=False)
    assert resolve_float8_recipe("auto") == "rowwise"
    assert apply_float8_training(_TinyLinearModel(), recipe="auto") is True
    assert calls[-1] == ("float8", "rowwise", ["lin_32", "lin_16"])
    # Explicit mxfp8 without mx_formats returns False cleanly
    assert apply_float8_training(_TinyLinearModel(), recipe="mxfp8") is False

    # Hopper SM90 selects rowwise on "auto" and refuses explicit "mxfp8"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
    calls = _install_fake_torchao(monkeypatch, with_mxfp8=True)
    assert resolve_float8_recipe("auto") == "rowwise"
    assert apply_float8_training(_TinyLinearModel(), recipe="auto") is True
    assert calls[-1] == ("float8", "rowwise", ["lin_32", "lin_16"])
    assert apply_float8_training(_TinyLinearModel(), recipe="mxfp8") is False

    # Invalid recipe raises ValueError
    with pytest.raises(ValueError, match="float8 recipe"):
        apply_float8_training(_TinyLinearModel(), recipe="invalid")
