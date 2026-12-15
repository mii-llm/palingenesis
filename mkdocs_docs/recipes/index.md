# Recipes

End-to-end, copy-pasteable training playbooks for **palingenesis**. Each recipe gives a complete YAML configuration, pre-flight checks, the exact metrics to watch during the run, and how to evaluate the resulting checkpoint.

For deep dives into individual subsystems, see the [Guides](../guides/single-gpu.md) and [Configuration Reference](../reference/configuration.md).

## Choose a recipe

| Goal | Typical Hardware | Recipe |
|---|---|---|
| Fast supervised fine-tuning (Full FT or LoRA/DoRA) | 12 GB – 80 GB single GPU, or multi-GPU PCIe / NVLink | [Fast SFT & LoRA](sft-and-lora.md) |
| Extending or training on 64k–256k+ token contexts | 1× 80 GB GPU or multi-GPU node | [Long-Context Training](long-context.md) |
| Training tool-using / coding agents in verifiable environments | 1× 80 GB GPU+ (with optional Docker / Harbor) | [Agentic RL (Tools & Harbor)](agentic-rl.md) |
| Adaptive reasoning & steerable `reasoning_effort` (`none` to `max`) | 1× 80 GB GPU+ | [Reasoning & Steerable Thinking](reasoning-rl.md) |
| Compressing a teacher, fixing stagnation, or quantizing for vLLM | 1× 24 GB – 80 GB GPU+ | [Distillation, ProD & QAT](distillation-and-qat.md) |

## Standard workflow across every recipe

Every recipe follows the same four-step loop:

```bash
# 1. Pre-flight check (memory estimate, masking, config sanity — no training started)
pgs diagnose --config run.yaml --mode pre

# 2. Launch training (use torchrun for multi-GPU)
pgs train --config run.yaml      # SFT, LoRA, DPO/ProD, Off-policy KD, QAT
pgs rl --config rl.yaml          # Agentic & reasoning RL
pgs distill --config opd.yaml    # On-policy distillation

# 3. Monitor active training or inspect rollouts
pgs monitor --log_file outputs/run/train.log --brief
pgs rollouts --dir outputs/rl --json

# 4. Evaluate and statistically compare against the base checkpoint
pgs eval --model outputs/run/final --tasks gsm8k,ifeval --k 4 --modes plain,think --out eval/cand
pgs compare eval/base/gsm8k.think.jsonl eval/cand/gsm8k.think.jsonl --require not_worse
```
