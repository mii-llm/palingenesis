"""An online teacher on its own GPU (teachers.<name>.device) runs its forward, its output head and the
startup head check with that GPU current: Triton kernels (Liger, flash-linear-attention) launch on the
current GPU, and one launched on GPU 0 with another GPU's tensors faults (measured on MI250X). On the CPU
the scope is a no-op, so these tests record the device each scope is opened for."""

import contextlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

VOCAB = 96


class _Tok:
    def __len__(self):
        return VOCAB


def _recorder(monkeypatch, module):
    seen = []

    def scope(device):
        seen.append(torch.device(device))
        return contextlib.nullcontext()

    monkeypatch.setattr(module, "device_scope", scope)
    return seen


def test_teacher_forward_and_head_run_on_the_teachers_device(monkeypatch):
    import distill_helpers as H
    from palingenesis.distill import teachers
    from palingenesis.distill.config import TeacherSpec

    spec = TeacherSpec("t", model="in-memory", dtype="float32", placement="replicate")
    tok = _Tok()
    online = teachers.OnlineTeacher(
        spec, tok, torch.device("cpu"), "sdpa", model=H.tiny_llama(VOCAB, seed=1), tokenizer=tok, bf16=False
    )
    seen = _recorder(monkeypatch, teachers)
    ids = torch.randint(0, VOCAB, (2, 9))
    hidden = online.hidden_states(ids, {"attention_mask": torch.ones_like(ids)}, torch.float32, autocast=False)
    logits = online.logits(hidden[0])
    assert seen == [online.device, online.device]
    assert logits.shape == (9, VOCAB)


def test_head_check_runs_on_the_models_device(monkeypatch):
    import distill_helpers as H
    from palingenesis import accelerator
    from palingenesis.logits import output_head, verify_output_head

    model = H.tiny_llama(VOCAB, seed=2)
    seen = _recorder(monkeypatch, accelerator)
    assert verify_output_head(model, output_head(model), device=torch.device("cpu")) < 1e-4
    assert seen == [torch.device("cpu")]
