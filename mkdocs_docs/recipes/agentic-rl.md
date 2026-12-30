# Agentic RL (Tools & Harbor Docker)

This recipe walks through training a multi-turn tool-using agent with verifiable rewards — from auditing the environment before spending GPU time, through screening prompts and training with CISPO + AEM + DUET, to auditing trajectories and verifying non-regression.

## 1. Audit the environment before training (no GPU)

Before launching RL, verify that the oracle passes every row and degenerate policies (empty response, refusal, tool spam, prompt repetition) receive zero reward:

```bash
# Built-in catalogue environment
pgs env list
pgs env test text-to-sql --json

# Or your own custom environment class
pgs env test path/to/my_env.py:SPEC --json

# Or Harbor Docker task sets
pgs harbor inspect path/to/harbor_tasks/task_001
pgs harbor check path/to/harbor_tasks --max-image-gb 8 --cleanup-images
```

Fix any reward-hacking holes reported by `pgs env test` (exit code 1) before starting RL.

## 2. Screen prompts to eliminate zero-variance groups

Groups where the model already passes `8/8` or fails `0/8` contribute zero advantage signal and waste rollout compute. Screen your dataset first to keep prompts in the learnable `0 < pass_rate < 1` band:

```bash
pgs screen --config rl_agent.yaml --k 8 --output data/screened.jsonl
# Writes learnable prompts to data/screened.kept.jsonl
```

## 3. Multi-turn Agentic RL config (CISPO + AEM + DUET + Tree Packing)

This configuration combines:

- **CISPO** (`loss.type: cispo`) with `kl_ref: start` for stable policy updates,
- **AEM** (`loss.aem_strength: 0.35`) for turn-level advantage modulation from rollout surprisal (zero extra forward pass),
- **DUET-style rollout allocation** (`rollout.duet: true`) using reward spread across epochs (early stopping not included),
- **Tree packing** (`train.packing: tree`) so shared multi-turn prefixes are forwarded once, and
- **Harbor multi-harness training** (`harness_profiles`) so the agent does not overfit to one tool wrapper.

```yaml
# rl_agent.yaml
model:
  policy: outputs/sft_agent/final
  gradient_checkpointing: selective
  use_liger_kernel: true
  match_vllm_norm: true                 # exact norm parity for hybrid models (e.g. Qwen3.5)

data:
  dataset: data/screened.kept.jsonl
  prompt_field: prompt
  success_threshold: 1.0
  retire_above: 1.0                     # retire mastered prompts automatically

env:
  type: harbor                          # or built-in catalogue name, or path/to/env.py:MyEnv
  args:
    agent_network: no-network           # train offline
    harness_profiles:
      - palingenesis-default@3
      - opencode
      - openhands
  max_turns: 16
  max_concurrent: 32

rollout:
  backend: vllm
  batch_prompts: 32
  group_size: 8
  duet: true                            # variance-adaptive rollout count per prompt
  duet_min_group: 2
  duet_max_group: 12
  temperature: 0.8
  max_new_tokens: 2048
  max_completion_tokens: 16384          # whole-session token budget
  gpu_memory_utilization: 0.45

loss:
  type: cispo
  aem_strength: 0.35                    # turn-level advantage modulation
  observation_weight: 0.03              # light auxiliary loss on tool outputs (helps multi-turn grounding)
  kl_ref: start
  kl_coef: 0.025
  seq_mask: 0.1
  truncation: mask

train:
  output_dir: outputs/rl_agent
  steps: 200
  learning_rate: 8.0e-7
  lr_scheduler: cosine
  warmup_steps: 10
  max_grad_norm: 1.0
  packing: tree                         # share prefixes across group rollouts
  micro_tokens: 16384
  save_steps: 50
  keep_checkpoints: 2
  save_final: true

logging:
  dump_trajectories: 20                 # inspect actual rollouts off the training thread
  dump_groups: 8
  behavior_metrics: true                # logs loops, repeated tool calls, grader access
```

Launch training:

```bash
pgs rl --config rl_agent.yaml
```

!!! tip "Optional layer compilation & tiled MLP in RL"
    For very long rollouts or variable-length trajectories, you can opt into `model.tiled_mlp: -1` (caps MLP memory) and `model.compile: true` (`dynamic=True` per-layer compilation, preserving exact vLLM weight-push keys; best with `train.packing: padded`).

## 4. Monitor, audit rollouts, and verify non-regression

During and after training, inspect both scalar metrics and actual trajectories:

```bash
# 1. Step health
pgs monitor --log_file outputs/rl_agent/train.log --max_steps 200

# 2. Rollout health (finish shares, tool error rate, loop share, zero-variance share)
pgs rollouts --dir outputs/rl_agent --json

# 3. Behavioral audit (flips between steps, wasteful loops, suspicious successes)
pgs audit outputs/rl_agent --out outputs/rl_agent/audit

# 4. Evaluate on held-out agent + general tasks and compare against the starting checkpoint
pgs eval --model outputs/rl_agent/final --tasks gsm8k,ifeval,bfcl_simple --k 4 --modes plain,think --out eval/rl_agent
pgs compare eval/base/bfcl_simple.think.jsonl eval/rl_agent/bfcl_simple.think.jsonl --require not_worse
```

Watch these alarms in the step log and `pgs rollouts`:

- `policy/mismatch_k3` should stay small (near `1e-4` – `1e-3`); spikes indicate engine/trainer tokenization or norm drift.
- `behavior/reasoning_loop` and `behavior/text_loop` should stay near `0`.
- `tool_error_rate > 0.3` usually indicates schema, argument, or timeout issues in the environment rather than the optimizer.
