"""The tested transformers range (palingenesis.compat): SeCO and SeCO trees refuse an untested release instead of
training on gradients that can be wrong without an error (measured on transformers 5.15 to 5.25), configuration
validation says so before a run starts, an environment variable turns the refusal into a warning, and RL prompt
sharing in auto mode falls back to plain batches."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from palingenesis import compat  # noqa: E402


@pytest.fixture
def installed(monkeypatch):
    """Pretend another transformers is installed."""

    def use(version):
        monkeypatch.setattr(compat, "transformers_version", lambda: version)

    monkeypatch.delenv(compat.ALLOW_ENV, raising=False)
    return use


def test_the_tested_range():
    assert compat.untested_transformers("5.12.0") is None and compat.untested_transformers("5.12.1") is None
    assert compat.untested_transformers("5.12.3.dev0") is None
    for version in ("5.11.9", "5.13.0", "5.15.0", "5.25.1", "6.0.0", "nonsense"):
        assert compat.untested_transformers(version) == version
    assert compat.TESTED_TRANSFORMERS == ((5, 12), (5, 13))


def test_the_pinned_dependency_matches_the_tested_range():
    text = (ROOT / "pyproject.toml").read_text()
    assert '"transformers>=5.12,<5.13"' in text


def test_seco_refuses_an_untested_transformers(installed):
    from palingenesis.seco import seco_forward_backward
    from palingenesis.seco_tree import tree_forward_backward

    installed("5.25.1")
    with pytest.raises(compat.UntestedTransformersError, match="tested with transformers >=5.12,<5.13"):
        seco_forward_backward(None, None, None)  # refused before the model is touched
    with pytest.raises(compat.UntestedTransformersError, match="SeCO trees"):
        tree_forward_backward(None, None, [], None)


def test_the_override_warns_once(installed, monkeypatch, caplog):
    installed("5.25.1")
    monkeypatch.setenv(compat.ALLOW_ENV, "1")
    compat._warned.discard("check")
    compat.require_tested_transformers("check")
    compat.require_tested_transformers("check")
    assert caplog.text.count("untested transformers 5.25.1") == 1
    assert compat.transformers_error("memory.seco") == ""


def test_configuration_says_so_before_a_run(installed):
    from palingenesis.config import Config, ConfigError

    config = Config()
    config.memory.seco = True
    installed("5.25.1")
    with pytest.raises(ConfigError, match="memory.seco is tested with transformers"):
        config.validate()
    installed("5.12.1")
    try:
        config.validate()
    except ConfigError as e:
        assert "tested with transformers" not in str(e)
    installed(None)  # no transformers at all (the CI's configuration checks): nothing to say
    assert compat.transformers_error("memory.seco") == ""


def test_rl_prompt_sharing(installed):
    from palingenesis.rl.config import RLConfig, RLConfigError
    from palingenesis.rl.trainer import RLTrainer

    installed("5.25.1")
    config = RLConfig()
    config.set("train.prompt_sharing", "on")
    with pytest.raises(RLConfigError, match="train.prompt_sharing on"):
        config.validate()
    config.set("train.prompt_sharing", "auto")
    groups = [[SimpleNamespace(prompt_ids=[0] * 2048)] * 8]
    fake = SimpleNamespace(
        config=SimpleNamespace(
            train=SimpleNamespace(prompt_sharing="auto", optimizer="adamw", packing="none"),
            rollout=SimpleNamespace(group_size=8),
        ),
        parallel=SimpleNamespace(fsdp=False),
    )
    assert RLTrainer._share_prompts(fake, groups) is False  # long prompts, but the tree path is untested here
    installed("5.12.1")
    assert RLTrainer._share_prompts(fake, groups) is True
