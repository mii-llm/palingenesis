"""plugins.pre_rl: the KL reference is the model as training starts, evaluated on the batch being trained."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from palingenesis.plugins import ReferenceWeights  # noqa: E402


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_reference_weights_swap_is_exact(dtype):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8)).to(dtype)
    start = [p.detach().clone() for p in model.parameters()]
    reference = ReferenceWeights(model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p))
    trained = [p.detach().clone() for p in model.parameters()]
    for _ in range(3):
        with reference.active():
            for p, s in zip(model.parameters(), start):
                assert torch.equal(p.view(torch.uint8), s.view(torch.uint8))
        for p, t in zip(model.parameters(), trained):
            assert torch.equal(p.view(torch.uint8), t.view(torch.uint8))


def test_reference_weights_keep_gradients_flowing():
    model = torch.nn.Linear(4, 2)
    reference = ReferenceWeights(model)
    x = torch.randn(3, 4)
    with torch.no_grad(), reference.active():
        model(x)
    model(x).sum().backward()
    assert model.weight.grad is not None


def test_pre_rl_reference_is_the_starting_model_on_the_same_batch(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    import distill_helpers as H
    from transformers import AutoModelForCausalLM

    import palingenesis.train as T
    from palingenesis.hooks import TrainerPlugin

    tok = H.tokenizer()
    H.save_model(tmp_path / "student", tok, seed=0)
    c = H.cpu_config(tmp_path, tmp_path / "student", H.write_rows(tmp_path / "rows.jsonl"), steps=3)
    c.plugins.pre_rl = True
    c.data.packing = False

    batches, refs, currents = [], [], []

    class Record(TrainerPlugin):
        name = "record"

        def on_forward_start(self, model, batch, ctx):
            batches.append({k: v.detach().clone() for k, v in batch.items() if isinstance(v, torch.Tensor)})

    loss = T.pre_rl_loss

    def recording(logits, labels, ref_logits, **kw):
        refs.append(ref_logits.detach().clone())
        currents.append(logits.detach().clone())
        return loss(logits, labels, ref_logits, **kw)

    monkeypatch.setattr(T, "pre_rl_loss", recording)
    H.run_cpu(c, plugins=[Record()])
    assert len(refs) == len(batches) == 6  # 3 steps x 2 micro-batches

    base = AutoModelForCausalLM.from_pretrained(tmp_path / "student", dtype=torch.float32).eval()
    for batch, ref in zip(batches, refs):
        with torch.no_grad():
            expected = base(input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask")).logits
        scored = batch["labels"] != -100  # the tokens the loss reads (padding logits depend on the mask layout)
        assert scored.any()
        torch.testing.assert_close(ref[scored], expected[scored], rtol=1e-4, atol=1e-4)
    # the model trains away from the reference: by the last micro-batch the two differ
    assert torch.equal(refs[0], currents[0])
    assert not torch.allclose(refs[-1], currents[-1], atol=1e-4)
