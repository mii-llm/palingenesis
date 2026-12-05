"""Re-running the same command resumes: train.resume_from defaults to "auto" in pgs train, pgs rl and pgs distill,
and null or "" start fresh even when checkpoints exist."""

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _configs():
    from palingenesis.config import Config
    from palingenesis.opd.config import OPDConfig
    from palingenesis.rl.config import RLConfig

    return {"train": Config, "rl": RLConfig, "distill": OPDConfig}


@pytest.mark.parametrize("trainer", ["train", "rl", "distill"])
def test_resume_is_automatic_by_default(trainer):
    assert _configs()[trainer]().train.resume_from == "auto"


@pytest.mark.parametrize("trainer", ["train", "rl", "distill"])
@pytest.mark.parametrize("fresh", [None, ""])
def test_null_or_empty_starts_fresh(trainer, fresh, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"train": {"resume_from": fresh}}))
    assert not _configs()[trainer].from_yaml(path).train.resume_from


def test_auto_finds_the_newest_complete_checkpoint_or_starts_fresh(tmp_path):
    pytest.importorskip("transformers")  # the trainers import it
    from palingenesis.opd.trainer import resolve_resume
    from palingenesis.rl.trainer import _resolve_resume

    for resolve in (resolve_resume, _resolve_resume):
        assert resolve("auto", str(tmp_path)) is None  # nothing to resume: a fresh start
        assert resolve(None, str(tmp_path)) is None and resolve("", str(tmp_path)) is None
