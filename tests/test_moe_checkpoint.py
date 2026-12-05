"""MoE layers under activation checkpointing when the backward runs on another thread than the forward, as autograd's
device thread does on a GPU: the recomputation must route as the forward did (palingenesis.moe.checkpoint_contexts).
Without it, torch.utils.checkpoint stopped with "a different number of tensors was saved" on every GPU run with
gradient checkpointing and a router balancer."""

import sys
import threading
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

pytest.importorskip("transformers")

from palingenesis.config import MoEConfig  # noqa: E402
from palingenesis.kernels import apply_activation_checkpointing  # noqa: E402
from palingenesis.moe import RouterBalancer, tiny_moe  # noqa: E402


def _model():
    torch.manual_seed(0)
    return tiny_moe("qwen3_moe").train()


def _replay(model, ids):
    """Recorded experts that disagree with the model's own routing: random distinct experts for every token and
    layer ([B, S, layers, top_k], as an engine's routing replay passes them)."""
    c = model.config
    g = torch.Generator().manual_seed(1)
    rows = [
        torch.randperm(c.num_experts, generator=g)[: c.num_experts_per_tok]
        for _ in range(ids.numel() * c.num_hidden_layers)
    ]
    return torch.stack(rows).reshape(*ids.shape, c.num_hidden_layers, c.num_experts_per_tok)


def _step(model, ids, backward_thread: bool, replay=None):
    """One micro-batch with the balancer: forward here, backward here or on another thread. Returns the gradients."""
    balancer = RouterBalancer.attach(model, MoEConfig())
    assert balancer is not None
    balancer.begin(None, 1, replay=replay)
    loss = model(input_ids=ids, use_cache=False).logits.float().logsumexp(-1).mean()  # as the trainers run it
    balancer.sync()
    errors = []
    if backward_thread:

        def run():
            try:
                loss.backward()
            except Exception as e:  # noqa: BLE001 — reported below
                errors.append(e)

        worker = threading.Thread(target=run)
        worker.start()
        worker.join()
    else:
        loss.backward()
    balancer.end()
    if errors:
        raise errors[0]
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("replay", [False, True], ids=["balancing", "replay"])
@pytest.mark.parametrize("mode", ["full", "selective"])
def test_recomputation_on_another_thread_routes_as_the_forward(mode, replay):
    """The gradients equal those of the same step without checkpointing; with routing replay the recomputation must
    route with the recorded experts too, not the model's own choice."""
    ids = torch.randint(0, 64, (2, 12))
    recorded = _replay(_model(), ids) if replay else None
    reference = _step(_model(), ids, backward_thread=False, replay=recorded)
    model = _model()
    apply_activation_checkpointing(model, mode=mode)
    grads = _step(model, ids, backward_thread=True, replay=recorded)
    names = {n.replace("_checkpoint_wrapped_module.", ""): g for n, g in grads.items()}
    assert names.keys() == reference.keys()
    for name, grad in reference.items():
        torch.testing.assert_close(names[name], grad, rtol=1e-5, atol=1e-6, msg=name)
    assert any("gate" in n for n in reference)  # the routers received gradients in both runs


def test_a_foreign_thread_outside_recomputation_is_still_ignored():
    """A rollout thread running the same model while a micro-batch is open must not count in its statistics."""
    model = _model()
    apply_activation_checkpointing(model, mode="full")
    balancer = RouterBalancer.attach(model, MoEConfig())
    balancer.begin(None, 1)
    model(input_ids=torch.randint(0, 64, (2, 12)), use_cache=False)
    counted = balancer._local.clone()

    def rollout():
        with torch.no_grad():
            model(input_ids=torch.randint(0, 64, (3, 7)), use_cache=False)

    worker = threading.Thread(target=rollout)
    worker.start()
    worker.join()
    torch.testing.assert_close(balancer._local, counted)
    balancer.end()
