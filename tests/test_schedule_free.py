"""Schedule-Free in the training loop: its optimizer starts in eval mode and refuses to step there, and it evaluates and
saves its averaged weights, not the ones it trains."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

pytest.importorskip("transformers")
pytest.importorskip("schedulefree")

import distill_helpers as H  # noqa: E402


def _config(tmp_path, steps):
    tok = H.tokenizer()
    if not (tmp_path / "student").exists():
        H.save_model(tmp_path / "student", tok, seed=0)
    rows = H.write_rows(tmp_path / "rows.jsonl")
    c = H.cpu_config(tmp_path, tmp_path / "student", rows, steps=steps)
    c.plugins.schedule_free = True
    c.data.eval_dataset = rows
    c.data.eval_every = 2
    c.train.save_steps = 2
    return c


def _weights(path):
    from safetensors.torch import load_file

    return load_file(str(next(Path(path).glob("*.safetensors"))))


def test_schedule_free_trains_evaluates_and_saves_averaged_weights(tmp_path):
    result = H.run_cpu(_config(tmp_path, steps=4))
    assert result.global_step == 4
    out = Path(tmp_path / "out")
    final, last = _weights(out / "final"), _weights(out / "step-4")
    start = _weights(tmp_path / "student")
    # the saved model is the averaged one (x), the same in the last checkpoint and the final save
    shared = [name for name in final if name in last]  # a checkpoint leaves out a tied output head
    assert shared
    for name in shared:
        torch.testing.assert_close(final[name], last[name])
    assert any(not torch.equal(final[name], start[name]) for name in final if name in start)


def test_schedule_free_resume_continues_the_trained_sequence(tmp_path):
    """4 steps in one go and 2 + 2 with a resume from step-2 end on the same weights: the checkpoint holds the
    averaged weights, and resuming puts the training ones back before the next step."""
    straight = tmp_path / "straight"
    straight.mkdir()
    H.run_cpu(_config(straight, steps=4))

    split = tmp_path / "split"
    split.mkdir()
    H.run_cpu(_config(split, steps=2))
    c = _config(split, steps=4)
    c.train.resume_from = "auto"
    result = H.run_cpu(c)
    assert result.global_step == 4

    a, b = _weights(straight / "out" / "final"), _weights(split / "out" / "final")
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=1e-4, atol=1e-5)
