"""Tests for Step 5: `EngineCapabilities` (fixing rl/trainer.py:1666), `pgs.launch`, `pgs.attach`, and `Job`."""

from __future__ import annotations

import contextlib
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch

# --------------------------------------------------------------------------- EngineCapabilities


def test_all_builtin_engines_declare_capabilities():
    from palingenesis.opd.rollout import (
        EngineCapabilities,
        HFRollout,
        VLLMColocateRollout,
        VLLMServerRollout,
        engine_capabilities,
    )
    from palingenesis.opd.sglang_rollout import SGLangRollout, SGLangServerRollout
    from palingenesis.rl.pool.client import RemotePool

    assert HFRollout.capabilities.fsdp_push == "noop"
    assert VLLMColocateRollout.capabilities.fsdp_push == "pause_and_gather"
    assert VLLMServerRollout.capabilities.fsdp_push == "pause_and_gather"
    assert SGLangRollout.capabilities.fsdp_push == "pause_and_gather"
    assert SGLangRollout.capabilities.needs_close is True
    assert SGLangServerRollout.capabilities.fsdp_push == "pause_and_gather"
    assert SGLangServerRollout.capabilities.needs_close is True
    assert RemotePool.capabilities.fsdp_push == "gather"
    assert RemotePool.capabilities.is_remote is True

    # Unknown third-party toy engine defaults to pause_and_gather (NEVER noop!)
    class ToyEngine:
        version = 0

        def update_weights(self, named, version):
            pass

    caps = engine_capabilities(ToyEngine())
    assert isinstance(caps, EngineCapabilities)
    assert caps.fsdp_push == "pause_and_gather"


def test_fsdp_push_weights_sends_real_weights_to_toy_engine_and_vllm_server():
    """Fixes rl/trainer.py:1666: unknown engines and VLLMServerRollout receive gathered weights under FSDP."""
    from palingenesis.opd.rollout import EngineCapabilities, HFRollout, VLLMServerRollout
    from palingenesis.rl.trainer import RLTrainer

    model = torch.nn.Linear(4, 4, bias=False)

    class ToyEngine:
        version = 0

        def __init__(self, caps=None):
            if caps is not None:
                self.capabilities = caps
            self.received: list[tuple[str, torch.Tensor]] = []

        def update_weights(self, named, version):
            self.received = list(named)
            self.version = version

    def make_stub_trainer(engine):
        trainer = RLTrainer.__new__(RLTrainer)
        trainer.engine = engine
        trainer.model = model
        trainer.adapters = None
        trainer.config = SimpleNamespace(rollout=SimpleNamespace(sync="batch"))
        trainer.plugins = SimpleNamespace(rollout_weights=lambda it: it)
        trainer.parallel = SimpleNamespace(full_parameters=lambda m: m.named_parameters())
        trainer.pipeline = SimpleNamespace(
            lock=threading.Lock(),
            client=SimpleNamespace(paused=lambda: contextlib.nullcontext()),
        )
        return trainer

    # 1. Toy engine with no explicit capabilities receives full gathered weights
    toy = ToyEngine()
    make_stub_trainer(toy)._push_weights(3)
    assert toy.version == 3 and len(toy.received) == 1 and toy.received[0][0] == "weight"

    # 2. Toy engine with explicit gather capabilities (remote-style) receives full gathered weights
    toy_remote = ToyEngine(EngineCapabilities(fsdp_push="gather", colocated=False, is_remote=True))
    make_stub_trainer(toy_remote)._push_weights(4)
    assert toy_remote.version == 4 and len(toy_remote.received) == 1

    # 3. VLLMServerRollout receives full gathered weights (was silently empty before!)
    vllm_srv = object.__new__(VLLMServerRollout)
    got_srv = []
    vllm_srv.update_weights = lambda named, v: got_srv.extend(list(named))
    make_stub_trainer(vllm_srv)._push_weights(5)
    assert len(got_srv) == 1 and got_srv[0][0] == "weight"

    # 4. HFRollout (fsdp_push="noop") gets empty tuple because it shares the trainer's module
    hf = HFRollout(model, (), 0, 1)
    make_stub_trainer(hf)._push_weights(6)
    assert hf.version == 6


# --------------------------------------------------------------------------- pgs.launch / pgs.attach / Job


def test_launch_refuses_notebook_closures_and_survives_detach_reattach(tmp_path):
    import palingenesis as pgs

    cfg = pgs.Config().replace(model={"name_or_path": "org/tiny"}, train={"output_dir": str(tmp_path / "job1")})

    # 1. Refuses local closure plugin, naming it clearly
    class LocalPlugin(pgs.TrainerPlugin):
        name = "local_p"

    with pytest.raises(pgs.PalingenesisError, match="LocalPlugin"):
        pgs.launch(pgs.SFT(cfg, plugins=[LocalPlugin()]))

    # 2. Materializes config + in-memory data and runs a real detached job that survives attach()
    rows = [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}]
    out_dir = tmp_path / "job_ok"
    script = (
        "import json, pathlib, sys, time\n"
        f"out = pathlib.Path({str(out_dir)!r})\n"
        "print('run: starting', flush=True)\n"
        "(out / 'metrics.jsonl').write_text(json.dumps({'step': 1, 'train/loss': 0.5}) + '\\n')\n"
        "print('end: finished', flush=True)\n"
    )
    job = pgs.launch(pgs.SFT(cfg, data=rows), output_dir=out_dir, command=[sys.executable, "-c", script])
    assert job.wait(timeout=10.0) == 0
    assert (out_dir / "launch_config.yaml").is_file()
    assert (out_dir / "launch_data.jsonl").is_file()
    assert (out_dir / "job.json").is_file()

    # Simulate kernel restart by re-attaching with no Popen object
    attached = pgs.attach(out_dir)
    assert attached.running is False
    assert attached.status == "finished"
    assert any("end: finished" in line for line in attached.tail(10))
    assert attached.history == [{"step": 1, "train/loss": 0.5}]
    assert attached.result.global_step == 1
    assert "Job(" in repr(attached)
    assert "finished" in attached._repr_html_()

    # 3. Stopping a long-running detached job terminates its process group cleanly
    out_stop = tmp_path / "job_stop"
    sleep_cmd = [sys.executable, "-c", "import time; print('alive', flush=True); time.sleep(60)"]
    job2 = pgs.launch(pgs.SFT(cfg), output_dir=out_stop, command=sleep_cmd)
    # Wait briefly until process starts
    deadline = time.monotonic() + 3.0
    while not job2.tail(5) and time.monotonic() < deadline:
        time.sleep(0.02)
    attached2 = pgs.attach(out_stop)
    assert attached2.running is True
    attached2.stop(timeout=5.0)
    # Reap child in parent proc so zombie is cleared
    job2.wait(timeout=5.0)
    assert attached2.running is False


def test_launch_and_attach_stay_torch_free():
    code = (
        "import sys, palingenesis as pgs\n"
        "_ = (pgs.launch, pgs.attach, pgs.Job, pgs.Run, pgs.Step, pgs.EngineCapabilities)\n"
        "assert 'torch' not in sys.modules, 'torch imported eagerly!'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_launch_refuses_unserializable_extras_and_tail_scales_on_large_logs(tmp_path):
    """Never silently drop live plugins/rewards/env/tokenizer; O(tail) reverse seek on multi-MB logs."""
    import json

    import palingenesis as pgs
    from palingenesis.hooks import TrainerPlugin

    cfg = pgs.Config()
    cfg.model.name_or_path = "dummy"

    # 1. Live importable plugin INSTANCE must be refused (never silently dropped)
    with pytest.raises(pgs.PalingenesisError, match="cannot faithfully serialize"):
        pgs.launch(pgs.SFT(cfg, plugins=[TrainerPlugin()]), output_dir=tmp_path / "p_inst")

    # 2. Importable plugin CLASS or string spec IS serialized into launch_config.yaml
    out_cls = tmp_path / "p_cls"
    job_cls = pgs.launch(
        pgs.SFT(cfg, plugins=[TrainerPlugin, "palingenesis.hooks:TrainerPlugin"]),
        output_dir=out_cls,
        command=[sys.executable, "-c", "print('end: interrupted', flush=True)"],
    )
    assert job_cls.wait(timeout=5.0) == 0
    written_cfg = (out_cls / "launch_config.yaml").read_text()
    assert "palingenesis.hooks:TrainerPlugin" in written_cfg
    assert pgs.attach(out_cls).status == "interrupted"

    # 3. Live in-memory tokenizer refused (never silently dropped)
    with pytest.raises(pgs.PalingenesisError, match="tokenizer"):
        pgs.launch(pgs.SFT(cfg, tokenizer=object()), output_dir=tmp_path / "tok")

    # 4. O(tail) reverse seek on a ~2 MB log file + cached history invalidation
    out_big = tmp_path / "big_log"
    out_big.mkdir()
    log = out_big / "train.log"
    with log.open("w", encoding="utf-8") as fh:
        for i in range(40_000):
            fh.write(f"step={i:05d} loss=0.1234567890 lr=1.00e-04 grad_norm=0.42\n")
    (out_big / "job.json").write_text(json.dumps({"pid": 0, "log_path": str(log)}))
    j = pgs.attach(out_big)
    t0 = time.perf_counter()
    tail = j.tail(5)
    dt_ms = (time.perf_counter() - t0) * 1000
    assert len(tail) == 5
    assert tail[-1].startswith("step=39999 ")
    assert tail[0].startswith("step=39995 ")
    assert dt_ms < 50.0, f"tail(5) took {dt_ms:.1f}ms (should be O(tail))"

    # 5. History cache refreshes when metrics.jsonl grows + checkpoints finds both step-N and step_N
    m = out_big / "metrics.jsonl"
    m.write_text(json.dumps({"step": 1, "loss": 1.0}) + "\n")
    assert len(j.history) == 1
    with m.open("a") as fh:
        fh.write(json.dumps({"step": 2, "loss": 0.5}) + "\n")
    assert len(j.history) == 2 and j.history[-1]["step"] == 2
    (out_big / "step-10").mkdir()
    (out_big / "step_20").mkdir()
    assert [p.name for p in j.result.checkpoints] == ["step-10", "step_20"]
