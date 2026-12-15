# Reasoning & Steerable Thinking Effort

This recipe shows how to train a reasoning model that:

1. Scales thinking depth adaptively on hard math and logic tasks (using per-episode token budgets up to 64k),
2. Follows standard **5-level steerable reasoning effort** (`none`, `low`, `medium`, `high`, `max`) plus unsteered `auto`, and
3. Exposes `reasoning_effort` directly through vLLM's OpenAI-compatible API via `chat_template.jinja`.

## 1. Per-episode generation budgets in a custom RL environment

A single fixed `max_new_tokens` either wastes compute on easy prompts or truncates hard multi-step proofs. In `palingenesis`, any environment can return per-episode budget overrides inside `episode_info` (from `reset()`), and the rollout engine will apply them dynamically per prompt:

```python
# my_reasoning_env.py
class ReasoningEffortEnv:
    def reset(self, row: dict, seed: int = 0):
        effort = row.get("reasoning_effort", "auto")  # none | low | medium | high | max | auto
        budgets = {
            "none":   {"max_new_tokens": 2048,  "max_completion_tokens": 2048,  "enable_thinking": False},
            "low":    {"max_new_tokens": 2048,  "max_completion_tokens": 2048,  "enable_thinking": True},
            "medium": {"max_new_tokens": 4096,  "max_completion_tokens": 4096,  "enable_thinking": True},
            "auto":   {"max_new_tokens": 12288, "max_completion_tokens": 12288, "enable_thinking": True},
            "high":   {"max_new_tokens": 16384, "max_completion_tokens": 16384, "enable_thinking": True},
            "max":    {"max_new_tokens": 65536, "max_completion_tokens": 65536, "enable_thinking": True},
        }
        cfg = budgets[effort]
        system_prompt = row.get("system", "")
        if effort != "auto":
            # Canonical production cue compatible with vLLM / chat_template.jinja
            cue = f"Reasoning effort is set to {effort}."
            system_prompt = f"{cue}\n\n{system_prompt}".strip()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": row["prompt"]})

        episode_info = {
            "max_new_tokens": cfg["max_new_tokens"],
            "max_completion_tokens": cfg["max_completion_tokens"],
            "chat_template_kwargs": {"enable_thinking": cfg["enable_thinking"]},
        }
        return messages, episode_info
```

!!! note "Keep `none` strictly plain and leave room for the answer"
    For `none`, disable thinking (`enable_thinking: false`) and keep a generous visible-answer budget (`>= 2048` tokens) so long direct answers are never clipped. For `low`, shape the reward on the *thinking* length (e.g. target `<= 300` chars with smooth decay) rather than capping total output tokens too tightly.

## 2. RL configuration for long reasoning budgets

Set `rollout.max_model_len` high enough to cover your `max`-effort budget plus prompt tokens, and mask truncated rollouts (`loss.truncation: mask`) so incomplete reasoning chains do not corrupt gradients:

```yaml
# rl_reasoning.yaml
model:
  policy: outputs/sft_base/final
  gradient_checkpointing: selective
  use_liger_kernel: true
  match_vllm_norm: true

data:
  dataset: data/reasoning_screened.kept.jsonl
  prompt_field: prompt
  success_threshold: 1.0
  metrics_key: ["family"]               # logs per-family pass@1, pass@8, and completion_len
  retire_above: 1.0

env:
  type: path/to/my_reasoning_env.py:ReasoningEffortEnv
  max_turns: 1
  max_concurrent: 64

rollout:
  backend: vllm
  batch_prompts: 32
  group_size: 8
  duet: true
  duet_min_group: 2
  duet_max_group: 12
  temperature: 0.8
  max_new_tokens: 2560                  # default when episode_info does not override
  max_completion_tokens: 12288
  max_model_len: 69632                  # supports up to 64k max-effort rollouts + prompt
  gpu_memory_utilization: 0.45

loss:
  type: cispo
  aem_strength: 0.35
  kl_ref: start
  kl_coef: 0.025
  seq_mask: 0.1
  truncation: mask

train:
  output_dir: outputs/rl_reasoning
  steps: 250
  learning_rate: 8.0e-7
  lr_scheduler: cosine
  warmup_steps: 10
  max_grad_norm: 1.0
  packing: tree
  micro_tokens: 16384
  save_steps: 50
  keep_checkpoints: 1
  save_final: true

logging:
  dump_trajectories: 30
  dump_groups: 8
  behavior_metrics: true
```

## 3. Exposing `reasoning_effort` in `chat_template.jinja` for vLLM

To let serving clients pass standard OpenAI / vLLM `reasoning_effort` values (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`), map them at the top of your exported checkpoint's `chat_template.jinja`:

```jinja
{# Normalize standard vLLM / OpenAI reasoning_effort aliases #}
{%- set _effort_raw = (reasoning_effort | string | lower | trim) if (reasoning_effort is defined and reasoning_effort is not none) else "" -%}
{%- set _effort_map = {
    "none": "none", "off": "none",
    "minimal": "low", "low": "low",
    "medium": "medium",
    "high": "high", "hard": "high",
    "xhigh": "max", "max": "max"
} -%}
{%- set _effort = _effort_map.get(_effort_raw, "") -%}
{%- set _effort_cue = ("Reasoning effort is set to " ~ _effort ~ ".") if (_effort and _effort != "none") else "" -%}
```

When `_effort_cue` is non-empty, prepend it to the system prompt block; when `reasoning_effort` is omitted, the template stays byte-identical to the model's default chat template.

## 4. Prevent repetition loops

- **In SFT** (before RL): enable `data.loop_recovery: 0.2` and `data.reasoning_loop_recovery: 0.2`.
- **In RL**: watch `behavior/reasoning_loop` and `behavior/text_loop` every step, and add a negative reward penalty in your verifier when a rollout enters an n-gram loop inside `<think>...</think>`.
- **At evaluation**: always evaluate at deployment sampling (`temperature > 0`, `k >= 4`) in both `plain` and `think` modes — greedy decoding hides loops.
