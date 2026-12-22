"""Unit tests for shell_hygiene built-in reward and pass-gated group_turn_efficiency shaper."""

from __future__ import annotations

import json
from types import SimpleNamespace

from palingenesis.rl.rewards import (
    BUILTINS,
    group_turn_efficiency,
    load_object,
    shell_hygiene_reward,
)


def _msgs(cmd: str, as_json_str: bool = False) -> list[dict]:
    args = json.dumps({"command": cmd}) if as_json_str else {"command": cmd}
    return [
        {"role": "user", "content": "fix the bug"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "bash", "arguments": args}}]},
    ]


def test_shell_hygiene_registered_builtin():
    assert "shell_hygiene" in BUILTINS
    assert BUILTINS["shell_hygiene"] is shell_hygiene_reward
    assert load_object("palingenesis.rl.rewards:group_turn_efficiency") is group_turn_efficiency


def test_shell_hygiene_catches_root_scans_and_cat_dir():
    assert shell_hygiene_reward(messages=_msgs('find / -name "*.py" 2>/dev/null'), finish_reason="stop") == -1.0
    assert shell_hygiene_reward(messages=_msgs('grep -r "http://intra" / 2>/dev/null', as_json_str=True), finish_reason="stop") == -1.0
    assert shell_hygiene_reward(messages=_msgs("cd /tmp && ls -laR /"), finish_reason="stop") == -1.0
    assert shell_hygiene_reward(messages=_msgs("cat /workdir/ 2>/dev/null"), finish_reason="stop") == -0.5


def test_shell_hygiene_allows_scoped_paths_and_dev_null():
    assert shell_hygiene_reward(messages=_msgs('ls -la && grep -rn "Cmp" . && go test ./...'), finish_reason="stop") == 0.0
    assert shell_hygiene_reward(messages=_msgs("find /workdir -name '*.py' 2>/dev/null"), finish_reason="stop") == 0.0
    assert shell_hygiene_reward(messages=_msgs("cat /workdir/app.py"), finish_reason="stop") == 0.0
    assert shell_hygiene_reward(messages=[{"role": "assistant", "content": "done"}], finish_reason="stop") == 0.0


def test_shell_hygiene_skips_errors_and_respects_tasks_filter():
    assert shell_hygiene_reward(messages=_msgs("find / -name foo"), finish_reason="error") is None
    assert shell_hygiene_reward(messages=_msgs("find / -name foo"), finish_reason=None) is None
    assert shell_hygiene_reward(messages=_msgs("find / -name foo"), finish_reason="stop", task="math", tasks=["harbor"]) is None
    assert shell_hygiene_reward(messages=_msgs("find / -name foo"), finish_reason="stop", task="harbor", tasks=["harbor"]) == -1.0


def test_group_turn_efficiency_pass_gated_and_floor_protected():
    g = [
        SimpleNamespace(turns=3, reward=1.0, rewards={"env/reward": 1.0}, finish="stop", scored=True),
        SimpleNamespace(turns=4, reward=1.0, rewards={"env/reward": 1.0}, finish="stop", scored=True),
        SimpleNamespace(turns=16, reward=1.0, rewards={"env/reward": 1.0}, finish="stop", scored=True),
        SimpleNamespace(turns=2, reward=0.0, rewards={"env/reward": 0.0}, finish="stop", scored=True),
        SimpleNamespace(turns=20, reward=-0.2, rewards={"env/reward": 0.0}, finish="turns", scored=True),
    ]
    group_turn_efficiency(g, {"task": "harbor"})
    assert g[0].reward == 1.0 and g[1].reward == 1.0
    assert abs(g[2].reward - 0.75) < 1e-6
    assert g[3].reward == 0.0 and g[4].reward == -0.2
    assert min(x.reward for x in g[:3]) >= max(x.reward for x in g[3:]) + 0.15


def test_group_turn_efficiency_dominance_floor_clamps_penalty():
    g = [
        SimpleNamespace(turns=2, reward=1.0, rewards={"env/reward": 1.0}, finish="stop", scored=True),
        SimpleNamespace(turns=20, reward=0.60, rewards={"env/reward": 0.60}, finish="stop", scored=True),
        SimpleNamespace(turns=5, reward=0.40, rewards={"env/reward": 0.0}, finish="stop", scored=True),
    ]
    group_turn_efficiency(g, {"task": "harbor"}, dominance_margin=0.15)
    # floor = 0.40 + 0.15 = 0.55, so g[1] can lose at most 0.05 (not 0.25)
    assert abs(g[1].reward - 0.55) < 1e-6
    assert abs(g[1].rewards["turn_eff"] - (-0.05)) < 1e-6


def test_group_turn_efficiency_rescues_all_pass_and_protects_single_winner():
    g_all = [
        SimpleNamespace(turns=3, reward=1.0, rewards={"env/reward": 1.0}, finish="stop", scored=True),
        SimpleNamespace(turns=14, reward=1.0, rewards={"env/reward": 1.0}, finish="stop", scored=True),
    ]
    group_turn_efficiency(g_all, {"task": "harbor"})
    assert g_all[0].reward > g_all[1].reward

    g_single = [
        SimpleNamespace(turns=18, reward=1.0, rewards={"env/reward": 1.0}, finish="stop", scored=True),
        SimpleNamespace(turns=5, reward=0.0, rewards={"env/reward": 0.0}, finish="stop", scored=True),
    ]
    group_turn_efficiency(g_single, {"task": "harbor"})
    assert g_single[0].reward == 1.0
    assert g_single[0].rewards["turn_eff"] == 0.0
