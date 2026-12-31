# Configuration Reference

*Every option of the four config files, with its type and default as defined in the code. `pgs train` reads
`palingenesis.config.Config`, `pgs rl` reads `palingenesis.rl.RLConfig`, `pgs distill` (and `pgs distill-score`)
reads `palingenesis.opd.OPDConfig`, and `pgs eval` reads `palingenesis.eval.EvalConfig`.*

All four load strictly: an unknown section or option, a value of the wrong type or an impossible combination is an
error that names the option. Any option can be set on the command line after the config file:
`--section.option value` (see [CLI overrides](#cli-overrides)). Features that are implemented but not yet fully
validated on a GPU are listed on the [status page](status.md).

| Config | Sections |
|---|---|
| [`pgs train`](#model) (SFT, DPO, off-policy distillation, pretraining) | [model](#model), [data](#data), [train](#train), [parallel](#parallel), [moe](#moe), [memory](#memory), [plugins](#plugins), [preprocess](#preprocess), [dpo](#dpo), [distill](#distill), [multimodal](#multimodal), [logging](#logging), [eval_tasks](#eval_tasks) |
| [`pgs rl`](#rl-config-pgs-rl) | model, data, rollout, env, rewards, sandbox, loss, train, lora, scenario, roles, logging, cmr, moe, plugins, eval_tasks |
| [`pgs distill`](#distillation-config-pgs-distill) | model, teachers, sources, rollout, loss, train, logging, cmr, moe, plugins, eval_tasks |
| [`pgs eval`](#evaluation-config-pgs-eval) | model, engine, run, sampling, modes, tasks |

---

## model

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `name_or_path` | str | `meta-llama/Llama-3.1-8B-Instruct` | Hugging Face model id or local path. Any `AutoModelForCausalLM`-compatible model; with [`multimodal.enabled`](#multimodal), a Qwen-VL family checkpoint in its multimodal architecture. |
| `trust_remote_code` | bool | `true` | Allow transformers to import and run Python code from the model repository (`auto_map` in its `config.json`). That code runs with your permissions: set `false` for repositories you do not trust. Architectures transformers implements itself (Llama, Mistral, Qwen2 / 3 / 3.5, Gemma, ...) do not need it. |
| `torch_dtype` | str | `bfloat16` | Dtype the weights are loaded in: `bfloat16`, `float16` or `float32`. `float32` keeps fp32 master weights (compute still runs in bf16 under `train.bf16`); DPO and SeCO warn without it. |
| `attn_implementation` | str | `sdpa` | Attention backend. `sdpa` works everywhere (packing included); `flash_attention_2`, `flash_attention_3` (Hopper) or `flash_attention_4` (Hopper / Blackwell) through transformers' flash path (if the package is not installed, training stops with a config error before loading the model) pack without an explicit mask; a Hub kernel `org/repo[@revision]` loaded through the `kernels` package, e.g. `kernels-community/aiter-flash-attn@v2` on [AMD GPUs](../getting-started/amd.md); `eager` for debugging. |
| `flash_kernel` | str | `builtin` | The flash kernel behind `sdpa` (dense, packed variable-length rows and SeCO chunks alike): `builtin` (torch's FlashAttention-2), `fa3` (FlashAttention-3, Hopper; the flash-attn-3 package), `fa4` (FlashAttention-4, Hopper / Blackwell; flash-attn-4), or `auto` (FA3 on Hopper, FA4 on Blackwell, when installed; else builtin). Swapped in through torch's `activate_flash_attention_impl` and checked at startup against the built-in kernel on the model's head shape; an explicit `fa3` / `fa4` that cannot run stops training with a config error. Only with `attn_implementation: sdpa`. See [Single GPU](../guides/single-gpu.md#attention-kernels-on-hopper-and-blackwell). |
| `use_liger_kernel` | bool | `true` | Liger's fused Triton kernels (RMSNorm, SwiGLU, RoPE, ...) for the model's `model_type`. Applied only when `compile` is false and `parallel.tp_degree` is 1: torch.compile fuses the same ops and cannot trace Liger's kernels. |
| `compile` | bool | `true` | `torch.compile` each transformer layer. The first steps are slow (compilation, and a recompilation for each new shape); fixed-shape batches (packing) benefit most. With rows of widely varying lengths, compare tokens/s against `compile: false` (which enables Liger's kernels) on your data. |
| `compile_backend` | str | `inductor` | Compiler backend: `inductor`, or `aot_eager` for debugging. |
| `compile_mode` | str | `default` | `default`, `reduce-overhead` (CUDA graphs; small batches) or `max-autotune` (longer compilation, autotuned kernels). |
| `init` | str | `pretrained` | Where the weights come from. `pretrained`: the checkpoint at `name_or_path`. `random`: the architecture of `name_or_path`'s `config.json` with freshly initialised weights (training from scratch); the path then needs only `config.json` and the tokenizer files, and weights found there are ignored. Each rank builds the model on the CPU in `torch_dtype` (host memory: one copy per rank, as when loading a checkpoint). `pgs train` only. Rejected with `dpo.enabled`, `multimodal.enabled`, `train.base_merge`, `train.freeze_non_attention`, `plugins.pre_rl` and model scoring in `preprocess`. See [Training from random weights](../guides/pretraining.md#training-from-random-weights). |
| `init_seed` | int | `-1` | Seed of the random initialisation, the same on every rank. `-1` = `train.seed`. |

---

## data

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dataset` | str | `HuggingFaceH4/ultrachat_200k` | Hugging Face dataset name, local `.jsonl` / `.json` / `.parquet` file, or a prepared-output directory from `pgs prepare`. |
| `dataset_split` | str | `train_sft` | Dataset split to use. |
| `streaming` | bool | `true` | Stream the data instead of loading it (Arrow, memory-mapped). Local JSONL and parquet files stream as many shards read in parallel by ranks and workers; the run is still sized from the files' metadata. |
| `max_seq_length` | int | `8192` | Maximum sequence length. Packing fills sequences up to this length. |
| `messages_field` | str | `messages` | JSON field containing chat messages. Also tries: `conversations`, `chat`, `dialogue`, `turns`. |
| `tools_field` | str | `tools` | Row field with the tool definitions (list or JSON string), passed to the chat template as `tools=`. Rows without it render without tools. |
| `num_workers` | int | `4` | DataLoader worker processes. Increase if data loading is the bottleneck. |
| `packing` | bool | `false` | Pack whole conversations into sequences of up to `max_seq_length` tokens, each attending only to itself (any `attn_implementation`; linear-attention hybrids need the `hybrid` extra). With `memory.seco`, every packed document is trained on its own, with no kernel requirement (see [Long Sequences](../guides/long-sequences.md#rows-of-very-different-lengths-packing)). See [first training](../getting-started/first-training.md#packing-when-to-use-it) for when it pays off. |
| `length_group_buffer` | int | `512` | Without packing, batches pad to their longest sample. Length-grouped batching buffers this many samples, sorts them by length and emits batch-aligned groups, so padding shrinks to the spread within a group. `0` disables. Off for `preprocess.strategy: curriculum` (its order is kept). |
| `seed` | int | `42` | Random seed for data shuffling. |
| `sources` | list | `[]` | Multi-dataset mode: a list of `{dataset, split, weight, mode, ...}` mappings (keys below). |
| `mix_epoch` | str | `total` | What an epoch of `sources` is: `total` = as many rows as the sources hold together, drawn by weight (a source without a weight gets its share of the rows; sources above their share repeat, those below contribute a fresh random subset each epoch). A row counts when its last training sequence is drawn, so a raw-text document that is split into several chunks counts once, with all its chunks: one raw-text source gives one pass over every chunk of every document. `first_exhausted` = until a source runs out. |
| `mix_weights` | str | `sequences` | What a source's `weight` is a share of. `sequences`: of the training sequences drawn, so a source of long sequences takes a larger share of the tokens than its weight. `tokens`: of the tokens trained on: each source is drawn in proportion to its weight divided by the mean length of its sequences, measured on the sequences read so far in the epoch, so `weight: 0.8` is 80% of the tokens whatever the documents' lengths (every token of a sequence counts, a conversation's prompt included). `tokens` needs a weight on every source. Sources without any weight are mixed by their rows either way. See [Mixing sources](../guides/pretraining.md#mixing-sources). |
| `include_observations` | bool | `false` | Observation loss (after ECHO, arXiv:2605.24517): the text of tool / observation messages also gets loss (never the template's markup), so the model is trained to predict what the environment returns. Not yet measured in SFT ([status](status.md)); see the [agentic guide](../guides/agentic-training.md#observation-loss-include_observations). |
| `observation_weight` | float | `0.05` | λ of the observation loss. |
| `observation_normalization` | str | `conversation` | `conversation`: each conversation adds λ × the mean NLL of its observation tokens to its assistant loss, and the loss's token count is the assistant's tokens only. `token`: observation tokens weigh λ each and count in the denominator (with `observation_weight: 1.0`, tool messages are trained like assistant tokens). |
| `train_on_reasoning` | bool | `true` | Put loss on reasoning blocks (`<think>` content or a `reasoning` / `reasoning_content` field) as well as on the answer. `false`: only the answer after the reasoning is trained. See [Reasoning and thinking modes](#reasoning-and-thinking-modes). |
| `think_tags` | list\|null | `null` | Delimiters of reasoning written inside the assistant content, e.g. `["[THINK]", "[/THINK]"]`. A leading block is the turn's reasoning (rendered once, by the template); tags later in the text are plain text. `null`: the chat template's own delimiters (detected), else `<think>` / `</think>`. Masking always uses the template's, so data written with another model's tags is converted to this model's format. Overridable per source. |
| `chat_template_kwargs` | dict | `{}` | Chat-template arguments for every row, e.g. `{enable_thinking: true}`. A row's own `chat_template_kwargs` column overrides them key by key, so thinking and non-thinking rows can be mixed in one dataset. Merged with a source's own. |
| `turn_scaling` | str | `uniform` | Per-turn loss weight. `uniform` (equal), `progressive` (later turns heavier, $\sqrt{\text{idx}/\text{total}}$), `last_heavy` (final turn 2×). Weights have mean 1 per conversation. Applied by CE, chunked CE, Cut Cross-Entropy, chunked DEFT and SeCO; rejected with other objectives and DPO. |
| `loop_recovery` | float | `0.0` | Share of agent rows (0–1) that get a repeated tool call: about one site per 10 calls, the call and its observations pasted again 1–3 times without loss, the gold continuation trained. Teaches the escape from a repeated action. Load-time only (files untouched); a row whose copies would not fit `max_seq_length` stays unaugmented. See [Agentic training](../guides/agentic-training.md#repetition-loops-and-runaway-episodes). |
| `reasoning_loop_recovery` | float | `0.0` | Share of rows (0–1) where one reasoning sentence in about every third trained turn is written again 1–4 times without loss; the rest of the reasoning is trained. Works with `reasoning_content` and `reasoning` fields. Needs a fast tokenizer. |
| `repeat_unlikelihood` | float | `0.0` | Weight of $-\log(1 - p)$ on the token that would continue a repeat, at the positions where the gold stops repeating: after an exact repeat of a call or sentence, or where a near-repeat diverges inside an argument value or sentence. Each target counts like this many tokens. Works on standard SFT, gated SFT objectives (`bv_sft`, `deft`, `dft`, `cadft`, `info_sft`), and `pre_rl` (chunked or plain loss), as well as SeCO (for standard SFT); incompatible with `data.pretokenize`, DPO, distillation, multimodal, and context/tensor/pipeline parallel. Logged as `train/repeat_p`, `train/repeat_targets`. |
| `stop_unlikelihood` | float | `0.0` | Weight of $-\log(1 - p)$ on starting another tool call in the final reply of a trace that used tools (the call opener at the reply start and after each separator, the separator at the end of the turn). The opener and separator are derived from the chat template (an added or special token is required, otherwise the term is off with a warning). Same requirements as `repeat_unlikelihood`; logged as `train/stop_p`, `train/stop_targets`. |
| `last_turn_only` | bool | `false` | Mask every assistant turn except the final one: in training, loss only on the last answer; in `eval_sources`, score only the last answer. Use when earlier assistant turns are a fixed context that must not be fitted or scored (e.g. few-shot exemplar answers). No-op for single-turn data. Overridable per source in `sources` / `eval_sources`. |
| `eval_dataset` | str | `""` | Single validation dataset. Enables best-model tracking. Empty = no validation (or `preprocess.eval_holdout`'s set when there is one). Superseded by `eval_sources` when set. |
| `eval_split` | str | `test` | Validation split. |
| `eval_samples` | int | `200` | Number of validation samples (a fixed subset). |
| `eval_every` | int | `100` | Evaluate every N optimizer steps. |
| `eval_sources` | list | `[]` | Per-capability validation: each source is scored independently and combined into a weighted composite for best-model tracking. Logged as `eval/<name>/loss` next to the composite `eval/loss`, and on the console line as `eval=<composite> eval_sources=<name>:<loss>,...`. A source that cannot be read, has an unknown `mode` or gives no usable sample stops the run with a config error. Keys below. |
| `pretrain_replay_dataset` | str | `""` | Raw text (split `train`, field `text`, loss on every token; no end-of-document token is appended, unlike `mode: pretrain` sources) mixed into SFT. An epoch is one pass over the target data's rows, with the replay sequences drawn alongside. Empty = off. For a chat model, replaying the model's own answers to general prompts (a second `sources` entry) is the alternative described in the [data guide](../guides/data.md#what-the-measurements-say). |
| `pretrain_replay_weight` | float | `0.1` | Per-sequence probability of drawing a replay sequence (not a token share: a replay document longer than `max_seq_length` is split into chunks of that length, each a sequence). |
| `msft_tracking`, `msft_eval_every`, `msft_decay_factor`, `msft_recovery_factor`, `msft_floor_ratio` | bool, int, float, float, float | `false`, `50`, `0.7`, `1.15`, `0.1` | No effect: adaptive per-source weighting (`palingenesis.msft`) is not wired into the training loop, and source weights stay at `sources[*].weight`. `msft_tracking: true` logs a warning, and is refused with `pretokenize` and DPO. |
| `pretokenize` | bool | `false` | Materialise the assembled stream (tokenize → mask → mix → pack) on disk once, then load the tensors directly on later runs: no per-step tokenization, and the exact step count from the cache's row count. A fingerprint over tokenizer, template, `max_seq_length`, sources and masking rebuilds a stale cache. |
| `pretokenize_path` | str | `./pretokenized` | Directory for the pre-tokenized cache (`train.parquet` + `pretokenized_meta.json`). Must be on a shared filesystem for multi-node: rank 0 builds it, every rank reads it. |

!!! note "`sources` per-source keys"
    Each entry in `sources` accepts: `dataset`, `split` (default `train`), `name`, `weight`
    (see `mix_weights`), `mode` (`sft`, the default, or `pretrain`), and per mode:

    - **`mode: sft`**: `messages_field`, `tools_field`, `last_turn_only`, `think_tags`,
      `chat_template_kwargs` (each overrides the `data` option of the same name).
    - **`mode: pretrain`**: `text_field` (default `text`) and `append_eos` (default `true`):
      the tokenizer's EOS token is appended to every document that does not already end
      with it, as the last token of the document's last chunk, and is trained like any
      other token (a warning is logged when that token is the chat template's end-of-turn
      token). `append_eos: "<|endoftext|>"` names another token of the vocabulary
      (for a chat model whose EOS is its end-of-turn token); `false` appends nothing.

!!! note "`eval_sources` per-source keys"
    Each entry in `eval_sources` accepts: `name`, `dataset` (a local `.jsonl`, `.json` or
    `.parquet` file, a `pgs prepare` output directory, or a Hub dataset), `split`, `weight`
    (composite importance), `samples` (fixed subset size), `regression_floor`
    (optional alarm), and a `mode`, as in the training `sources`:

    - **`mode: pretrain`** (+ `text_field`, `append_eos`): raw text, loss on every token, no chat
      template: a next-token perplexity of held-out documents, measured the way continued pretraining trains.
    - **`mode: sft`** (default, + `messages_field`, optional `last_turn_only`): chat-templated,
      assistant-only cross-entropy, for conversations and multiple-choice prompts.

    To measure the perplexity of plain text, use `mode: pretrain`; wrapping the text in an
    `assistant` message would condition it on the chat template's markup.

### Reasoning and thinking modes

`train_on_reasoning` is the only training-time control for reasoning content, whether or not the chat template marks
the trained span with `{% generation %}`. `enable_thinking` is a chat-template argument: it decides how a prompt is
rendered (for example whether an empty think block is added), not which tokens get loss. Pass it through
`chat_template_kwargs` (per dataset, per source or per row) when the data mixes thinking and non-thinking turns. The
in-training validation (`eval_dataset`, `eval_sources`) is teacher-forced cross-entropy on the same masked tokens and
never generates; generated evaluations choose their thinking modes in [`eval_tasks`](#eval_tasks) or `pgs eval`.

---

## train

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `output_dir` | str | `./checkpoints` | Where checkpoints and the final model are saved. Must be on a shared filesystem for multi-node runs. |
| `resume_from` | str\|null | `auto` | `auto`: resume from the newest complete checkpoint in `output_dir` (the log names the checkpoint), or start from scratch when there is none, so re-running the same command continues a run. A checkpoint path: resume from it. `null`: start from scratch even when `output_dir` holds checkpoints. |
| `epochs` | int | `1` | Number of training epochs. |
| `max_steps` | int | `-1` | Maximum optimizer steps. Overrides epochs if positive. When unset, the LR-schedule horizon (warmup + decay) is estimated from the data's row counts and a sample of rows through the pipeline (a few seconds; streaming included), so training starts at once; see the data guide's "Run length and streaming". A Hub stream without published sizes, or a `ga_ramp_start`, needs `max_steps`. |
| `exact_steps` | bool | `false` | Scan the whole assembled pipeline once to count the steps exactly instead of estimating them (an extra pass over the data before training; not possible when streaming). |
| `per_device_batch_size` | int | `1` | Sequences per GPU per forward pass (pairs with `dpo.enabled`). |
| `gradient_accumulation_steps` | int | `16` | Micro-batches per optimizer step. Effective batch = `per_device_batch_size` × this × data-parallel GPUs. |
| `ga_ramp_start` | int | `0` | Batch-size schedule: start accumulation at this value and ramp linearly to `gradient_accumulation_steps`. `0` = constant. |
| `learning_rate` | float | `2e-5` | Peak learning rate. Muon with `muon_scale: moonlight` uses the same rate as AdamW; Lion usually needs a 3–10× lower rate than AdamW (Lion paper). |
| `min_learning_rate` | float | `2e-6` | The learning rate at the end of the decay (an absolute value; the schedule's floor is `min_learning_rate / learning_rate`). Ignored by `constant` and by `plugins.schedule_free`. |
| `weight_decay` | float | `0.1` | Decoupled weight decay coefficient. |
| `warmup_ratio` | float | `0.05` | Fraction of total steps for linear LR warmup. |
| `max_grad_norm` | float | `1.0` | Global gradient clipping norm (`0` = off). Replaced by per-tensor clipping when `adagc: true`. |
| `lr_scheduler` | str | `cosine` | After warmup: `cosine` (to `min_learning_rate`), `linear`, `constant`, `power_decay` ($(1 - \text{progress})^4$ toward the floor) or `wsd` (peak for 80% of the post-warmup steps, then a power decay). See [Optimizers](optimizers.md#schedulers). |
| `optimizer` | str | `adamw` | `adamw`, `adamw_bf16`, `muon`, `adamw8bit`, `lion8bit`, `paged_adamw8bit`. `adamw_bf16`: AdamW on bf16 weights and bf16 moments with stochastic rounding, so updates smaller than a bf16 ulp still accumulate (needs `model.torch_dtype: bfloat16`; see [Optimizers](optimizers.md#adamw-bf16)). `muon`: Muon on the hidden weight matrices, AdamW on embeddings, head, norms and thin matrices. The 8-bit optimizers need bitsandbytes. |
| `bf16_rounding` | str | `stochastic` | With `optimizer: adamw_bf16`: `stochastic` (unbiased rounding of the weight, 6 B/param of weight and state) or `kahan` (a bf16 compensation buffer, 8 B/param: no rounding noise; for small learning rates such as RL or DPO). |
| `fused_optimizer` | bool | `false` | With `optimizer: adamw` or `adamw_bf16`: step every parameter with one multi-tensor Triton launch per dtype bucket instead of one kernel per parameter, gradient clipping folded into the step on one process. For `adamw_bf16` on CUDA (without `gradient_release` or `tp_degree`/`pp_degree` > 1), the multi-tensor Triton kernel is automatically used by default even when `fused_optimizer: false`. `adamw_bf16` keeps its exact bits (those of its eager update) and bit-exact resumes; `adamw` is torch AdamW's update and state. Falls back to the usual optimizer (logged) without CUDA or Triton. Not with `memory.gradient_release` or `parallel.tp_degree` / `pp_degree` > 1. See [Optimizers](optimizers.md#multi-tensor-kernels-trainfused_optimizer). |
| `muon_ns` | str | `gram` | `optimizer: muon`: `gram` (Gram Newton-Schulz with one restart, about half the FLOPs on rectangular matrices) or `standard`. |
| `muon_scale` | str | `moonlight` | `moonlight`: each update scaled to AdamW's RMS (0.2 · √max(rows, cols)), so the same learning rate and weight decay apply. `spectral`: √max(1, rows / cols), which needs a larger learning rate. |
| `muon_momentum` | float | `0.95` | Muon's (Nesterov) momentum. |
| `muon_min_dim` | int | `32` | Matrices with a dimension below this stay on AdamW. |
| `muon_backend` | str | `auto` | `auto` (quack symmetric-GEMM kernels on Hopper / Blackwell when installed, torch otherwise), `torch` or `quack`. |
| `muon_compile` | bool | `false` | `torch.compile` the Newton-Schulz step (one compilation per matrix shape). |
| `seed` | int | `42` | Training random seed. |
| `save_steps` | int | `500` | Save a resumable checkpoint (`step-N/`) every N steps. Old ones are deleted after each save, keeping the newest `keep_checkpoints`. |
| `keep_checkpoints` | int | `5` | Step checkpoints kept on disk; the oldest are deleted after each save. `best/` and `final/` are never deleted. `0` keeps all. A full checkpoint holds the weights and the optimizer state (about 3× the fp32 weights for AdamW): size the disk for `keep_checkpoints` of them. |
| `save_final` | bool | `true` | Save the final model to `output_dir/final` (Hugging Face format) at the end. |
| `logging_steps` | int | `1` | Log metrics every N steps. |
| `bf16` | bool | `true` | bf16 autocast for the forward and backward. |
| `stable_softmax` | bool | `false` | Cross-entropy, and the forward KL of off-policy distillation to an online teacher with the student's vocabulary, computed so the target token's gradient never rounds to zero (it does in fp32 once the target logit leads the others by about 17) and equal student and teacher logits give a zero gradient ([arXiv:2610.31642](https://arxiv.org/abs/2610.31642)). Covers plain, chunked and SeCO cross-entropy and the distillation gold cross-entropy; turns off Cut Cross-Entropy; refused with DPO, `plugins.pre_rl` and the token-weighting objectives. A few extra element-wise passes over the logits. Effect on training quality not measured ([status](status.md)). |
| `gradient_checkpointing` | str | `selective` | Activation checkpointing per transformer layer. `selective` saves the attention outputs and every other matmul and recomputes the rest (outer-compiled on graph-clean dense layers when `model.compile: true`, inner-compiled on hybrid GDN/Mamba and MoE layers); `full` recomputes each layer (least memory, most recomputation); `none` keeps every activation (most memory, fastest). |
| `gradient_checkpointing_keep_layers` | int | `0` | Leave the last N transformer layers uncheckpointed (partial checkpointing for continuous memory/speed trade-offs between `selective`/`full` and `none`). `0` checkpoints all layers. |
| `spike_detection` | bool | `true` | Skip the optimizer step when the gradient norm is anomalous (z-score against its running statistics). |
| `spike_z_threshold` | float | `5.0` | Z-score threshold for spike detection. Higher = fewer skips. |
| `adagc` | bool | `false` | Per-tensor adaptive gradient clipping (AdaGC) instead of global clipping. |
| `adagc_lambda` | float | `1.5` | Relative clip threshold: clip if the tensor's gradient norm $> \lambda \times$ its EMA, with $\lambda$ = `adagc_lambda`. |
| `adagc_beta` | float | `0.95` | EMA decay for per-tensor norm tracking. |
| `ema` | bool | `false` | Keep an exponential moving average of the weights (on the CPU). |
| `ema_decay` | float | `0.999` | EMA decay factor, applied at every EMA update. |
| `ema_every` | int | `10` | Update the EMA every N steps. |
| `base_merge` | bool | `false` | Periodically merge the weights toward the pretrained weights (anti-forgetting). |
| `base_merge_ratio` | float | `0.1` | Mix ratio $r$: $\theta \leftarrow (1-r)\,\theta + r\,\theta_{\text{base}}$ (with `lerp`). |
| `base_merge_every` | int | `500` | Steps between merges. |
| `base_merge_method` | str | `lerp` | Interpolation: `lerp` (linear) or `slerp` (spherical, preserves norms). |
| `adamc` | bool | `false` | AdamC (arXiv:2506.02285): weight decay scaled with the learning rate schedule for normalized layers. Needs a scheduler (not with `plugins.schedule_free`). |
| `llrd_decay` | float | `1.0` | Layer-wise LR decay. `1.0` = off; `0.9` = each layer below the top gets 0.9× the LR of the one above. Ignored with `optimizer: muon`. |
| `freeze_non_attention` | bool | `false` | Hybrid models (Qwen3.5, Qwen3-Next, Mamba hybrids): freeze the linear-attention / recurrent layers (all their parameters except the layer norms); full-attention layers, embeddings, final norm and head train. No-op, with a warning, on models without such layers. |
| `hyperball` | bool | `false` | Hyperball (arXiv:2606.16899): attention/MLP matrices keep their initial norm and move by a fixed angular step each update; embeddings, norms, biases and the head stay on the base optimizer. Any base optimizer. See [Optimizers](optimizers.md#hyperball). |
| `hyperball_lr` | float | `0.0` | Hyperball's angular step $\eta$ (fraction of each matrix norm moved per update, scaled by the LR schedule). `0` = per matrix, the base optimizer's first relative step (Adam/Lion: $\texttt{learning\_rate} / \operatorname{rms}(W)$). |
| `mona` | bool | `false` | MONA (arXiv:2605.26842): adds an EMA of gradient differences to the gradients before the step. |
| `mona_beta_a` | float | `0.975` | Decay of MONA's EMA. |
| `mona_lite` | bool | `true` | Keep MONA's buffers in bf16 and update them in a streaming pass (less memory). |

---

## parallel

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `fsdp` | bool | `true` | FSDP2 data parallelism (multi-GPU). Not used on a single GPU unless `cpu_offload` asks for it. |
| `strategy` | str | `auto` | Multi-GPU data-parallel strategy: `auto` (respects `parallel.fsdp`; selects `ddp` for LoRA when it fits on one GPU, `hsdp` across nodes when `nnodes > 1` — including 3-D `(dp_replicate, dp_shard, cp)` HSDP+CP when `local_world_size % cp_degree == 0`, else `fsdp`), `fsdp` (FSDP2), `hsdp` (2D FSDP2, or 3D with CP: shard within each node, replicate across nodes), or `ddp` (`DistributedDataParallel`: zero weight AllGathers, ideal for LoRA and small models on PCIe multi-GPU). |
| `reduce_dtype` | str | `float32` | Gradient reduction dtype for FSDP2/HSDP `MixedPrecisionPolicy`, DDP communication hook, and Context Parallel K/V gradient reduce-scatters: `float32` (exact accumulation, default) or `bfloat16` (halves gradient communication bandwidth). |
| `context_parallel` | bool | `false` | Split every sequence over a group of ranks; exact. Needs `fsdp: true` (works with 1-D FSDP2, multi-node 3-D HSDP+CP, and `expert_parallel` under 1-D FSDP). Supports full attention, sliding windows (P2P halo under `allgather`), Gemma 2/3 soft-capping (`ulysses`), `data.packing: true` (`ulysses`), and Gated DeltaNet hybrids (Qwen3.5, Qwen3-Next); refuses other recurrent / linear-attention layers (see [Multi-GPU](../guides/multi-gpu.md#context-parallel)). |
| `cp_degree` | int | `0` | Ranks per context-parallel group; must divide the world size (after TP/PP). `0` = auto-capped to `LOCAL_WORLD_SIZE` (largest divisor within one node, so CP stays on NVLink). |
| `cp_rotate_method` | str | `allgather` | Context-parallel attention schedule: `allgather` (head-tail K/V all-gather with AC recompute K/V reuse and P2P sliding-window halo), `ring` (Zigzag Ring Attention: `O(T/N)` K/V memory with overlapped P2P transfers), or `ulysses` (sequence↔head all-to-all: unlocks `data.packing: true`, Gemma 2/3 soft-capping, and native 1×-width Gated DeltaNet). |
| `cpu_offload` | bool | `false` | Keep parameters, gradients and optimizer state in pinned CPU memory (FSDP2's CPU offload; the optimizer steps on the CPU). Also on a **single GPU**, where FSDP2 runs over a one-rank process group: the GPU then holds one layer's weights at a time plus activations, for models whose weights and optimizer state do not fit it. Host RAM: about 16 B/param with `model.torch_dtype: float32` and `adamw` (weights, gradients, two moments), 8 B/param with `bfloat16` and `train.optimizer: adamw_bf16`, plus pinned staging. Speed is bound by PCIe and the CPU's AdamW step. Implies FSDP2 (also with `fsdp: false`); not with `memory.seco` or `memory.gradient_release`. See [Single GPU](../guides/single-gpu.md#models-larger-than-the-gpu-cpu-offload). |
| `reshard_after_forward` | bool | `true` | Reshard parameters after the forward. `false` = keep them gathered until the backward (more memory, less communication). |
| `tp_degree` | int | `1` | Tensor parallelism: every layer's attention heads, Gated DeltaNet heads and MLP / expert columns split over this many ranks (column / row parallel linears with sequence parallelism between them); the rest of the ranks are data parallel (FSDP2). Must divide the world size and the head counts. Llama, Mistral, Qwen2, Qwen3, Qwen3-MoE, Qwen3.5, Gemma 1 / 2 / 3. Needs `fsdp: true`. See [Tensor and pipeline parallelism](../guides/multi-gpu.md#tensor-and-pipeline-parallelism). |
| `async_tp` | bool | `false` | Overlap the tensor-parallel all-gathers / reduce-scatters with their matmuls (torch's micro-pipelined TP over symmetric memory, in the compiled layers). Needs `tp_degree > 1` and `model.compile: true`; NVLink GPUs. |
| `pp_degree` | int | `1` | Pipeline parallelism: the layers split into stages over this many rank groups (outermost mesh dimension). Untied embeddings only. Needs `fsdp: true`. |
| `pp_schedule` | str | `1f1b` | `gpipe`, `1f1b`, `interleaved_1f1b`, `looped_bfs`, `interleaved_zero_bubble`, `zbv` (zero bubble, V-shaped), `dualpipev` (torch.distributed.pipelining). |
| `pp_microbatches` | int | `0` | Pipeline micro-batches per `train.per_device_batch_size` rows (must divide it); `0` = one row each. More micro-batches, smaller bubble. |
| `pp_stages_per_rank` | int | `0` | Stages per pipeline rank; `0` = the schedule's default (1 for gpipe / 1f1b, 2 for the others; zbv / dualpipev exactly 2). |
| `pp_first_stage_less_layers`, `pp_last_stage_less_layers` | int | `1`, `1` | Layers the first / last stage gives up for the embeddings / the final norm and output head, to balance the stages. |
| `expert_parallel` | bool | `false` | MoE models: every rank keeps `experts / ranks` experts of each layer and the tokens are sent to the rank that owns their experts (all-to-all), instead of FSDP gathering all expert weights on every rank. Needs `fsdp: true` and a number of ranks that divides the number of experts; composes with `context_parallel` (under 1-D FSDP), not with `strategy: hsdp`, SeCO, or CPU offload. Experimental ([status](status.md)). See [Mixture-of-Experts Models](../guides/moe.md#expert-parallelism). |

---

## moe

Mixture-of-Experts models (ignored for dense models). The same section exists in RL (`pgs rl`) and distillation
(`pgs distill`) configs. See [Mixture-of-Experts Models](../guides/moe.md).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `balance` | bool | `true` | Router balancing and routing statistics (`moe/...` metrics). `false`: the routers train on the task loss alone. |
| `balance_loss_coef` | float | `-1` | Coefficient of the load-balancing loss (Switch Transformer), with the expert loads measured over the global batch: every rank and every micro-batch of the optimizer step. `-1`: the model config's `router_aux_loss_coef`, at most 0.01. `0`: off. |
| `z_loss_coef` | float | `0.0` | Coefficient of the router z-loss (ST-MoE used 0.001). `0`: off. |
| `bias_update_rate` | float | `-1` | Auxiliary-loss-free balancing: step of the routers' selection bias after every optimizer step, against the step's loads. Only for routers with a selection bias in their checkpoint (DeepSeek-V3 family). `-1`: 0.001 for those models, off for the others. `0`: off. |
| `log_layers` | bool | `false` | Also log the loads and router entropy of every MoE layer (`moe/layer_<i>/...`). |
| `experts_implementation` | str | `auto` | Expert compute: `auto` (transformers' default, a grouped GEMM where torch has one), `grouped` or `padded` (this library's forwards), or a transformers name (`eager`, `grouped_mm`, `batched_mm`). `pgs train`. Measure with `scripts/bench_moe_experts.py`. |

---

## memory

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `chunked_loss` | bool | `true` | Compute cross-entropy over slices of the sequence so the full [batch, sequence, vocabulary] logits never exist at once. On CUDA without custom token weights/softcap fallbacks, runs an in-place scalar-LSE `exp2` Triton Linear CE kernel (~320 MiB reusable buffer overwritten `logits -> d_logits` in place) with a zero-copy `grad_w` bridge. See [Loss Functions](loss.md). |
| `loss_num_chunks` | int | `8` | No effect: the chunk count is computed per batch (see `chunked_loss`). Still accepted so that older configs load; setting it logs a warning once. Remove it from your configs. |
| `tiled_mlp` | int | `0` | Sequence-tiled MLP to cap MLP intermediate activation memory across `batch × seq`: `0` = off, `-1` = auto (~256 MiB/tile), `> 0` = tile size in tokens. Under `gradient_checkpointing: full`, elides the redundant recompute forward on pure pre-norm decoder layers (2× MLP forwards instead of 3×) while keeping exact outputs on post-MLP-norm architectures (e.g. Gemma 2/3) and MoE shared experts. |
| `float32_matmul_precision` | str | `high` | CUDA matmul precision for fp32 matmuls. `highest` (exact fp32), `high` (TF32), `medium` (bf16 passes). |
| `float8_training` | bool | `false` | FP8 matmuls in training on `Linear` layers whose dimensions are multiples of 16 (embeddings excluded). Needs torchao and an NVIDIA GPU of compute capability 8.9 or higher (Ada, Hopper, Blackwell) or an AMD MI300 / MI350; elsewhere it is skipped with a warning. Not with `parallel.tp_degree` / `pp_degree` > 1. |
| `float8_recipe` | str | `auto` | Float8 scaling recipe when `float8_training: true`: `auto` (`mxfp8` on Blackwell SM100+ when TorchAO supports it, else `rowwise`), `rowwise`, `tensorwise`, or `mxfp8`. |
| `gradient_release` | bool | `false` | Step the optimizer inside the backward, one parameter at a time, using a single-kernel fused CUDA step so no full set of gradients is kept. Experimental. Requires `gradient_accumulation_steps: 1`; not with Muon, `ga_ramp_start`, `hyperball` or global gradient clipping. |
| `selective_diff` | bool | `true` | Skip activation saving for frozen layers. |
| `seco` | bool | `false` | SeCO chunk-wise training for long sequences: activation memory set by `seco_chunk_size`, not sequence length. Exact gradients. Single GPU. With `data.packing`, every packed document is trained on its own: long ones chunk by chunk, short ones batched (not with `spaco_budget`, `distill.enabled` or MoE router balancing). See [Long Sequences](../guides/long-sequences.md). |
| `seco_chunk_size` | int | `4096` | Tokens per SeCO chunk; with packing, also the padded tokens of a batch of short documents. |
| `seco_kv_offload` | bool | `false` | Keep full-attention K/V (and recurrent start states) in pinned CPU memory, streamed to the GPU block by block; GPU memory then grows only with the K/V gradient. Exact. Needs `attn_implementation: sdpa`. |
| `spaco_budget` | int | `0` | SpaCO: backpropagate only this many random chunks per sequence (a stochastic gradient estimate). `0` = exact SeCO. |
| `activation_offload` | bool \| str | `false` | Keep the activations the transformer layers save for the backward in pinned host memory: copied out in the forward and back in the backward on a side CUDA stream, overlapped with other layers' compute. Exact. Accepts `false`, `true`, or `auto` (enables boundary offload on discrete GPUs when `data.max_seq_length >= 32768` and not unified memory). Under `gradient_checkpointing: full`, uses boundary-offload `OffloadedCheckpointFunction` with zero `saved_tensors_hooks` and zero internal graph breaks; under `none` or `selective`, uses saved-tensor hooks. The last layer stays on the GPU. Host memory: about the moved activations, at most 40% of RAM per node. Not with `parallel.tp_degree` / `pp_degree` > 1. See [Single GPU](../guides/single-gpu.md#activation-offload). |
| `activation_offload_min_bytes` | int | `1048576` | Saved tensors smaller than this stay on the GPU. |
| `activation_offload_in_flight` | int | `1` | Layers whose device-to-host copies may still run while later layers compute (each keeps its activations on the GPU until done). >= 1. |
| `activation_offload_prefetch` | int | `1` | Layers fetched back ahead of the backward. `0`: a layer's tensors are fetched when its backward starts. |
| `activation_offload_boundaries_only` | bool | `false` | Offload only each checkpointed layer's inputs; what selective checkpointing keeps stays on the GPU. Needs `gradient_checkpointing: selective` or `full`. |
| `cache_attention_outputs` | bool \| str | `auto` | Under `gradient_checkpointing: full` with `attn_implementation: sdpa` (CUDA), save forward FlashAttention outputs and LSE so backward skips recomputing attention forward (supports both dense and `data.packing: true` varlen sequences, with zero `torch.compile` graph breaks; streams to host RAM alongside layer boundaries when `activation_offload` is active). `auto`: enabled when boundary offload is active at `max_seq_length >= 16384`; `true`: always enable when compatible; `false`: off. See [Single GPU](../guides/single-gpu.md#attention-output-caching-under-full-checkpointing-memorycache_attention_outputs). |

---

## plugins

The token-weighting objectives (`deft`, `dft`, `cadft`, `info_sft`, `bv_sft`) and `pre_rl` are exclusive with each other; see
[Loss Functions](loss.md) for what each computes and what is known about its effect.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `deft` | bool | `false` | DEFT (Dynamic Entropy Fine-Tuning): each token's cross-entropy multiplied by a gate computed from the model's own probability. No hyperparameters. The paper reports gains on base math models; on an already post-trained model it can hurt (see [Loss Functions](loss.md)). |
| `dft` | bool | `false` | DFT (Dynamic Fine-Tuning): each token's loss weighted by the model's probability of it. |
| `cadft` | bool | `false` | Compatibility-Aware DFT: DFT plus a sample-level compatibility weight. |
| `cadft_beta` | float | `1.0` | CADFT compatibility sensitivity. |
| `info_sft` | bool | `false` | InfoSFT (arXiv:2605.14967): information-aware token weighting. |
| `info_sft_pbar` | float | `0.93` | InfoSFT calibration constant. |
| `bv_sft` | bool | `false` | Bernoulli-Variance SFT: weights each token by $(4\,p_t(1-p_t))^\gamma$, normalized to mean 1 over valid tokens in the micro-batch. Peaks at the frontier ($p_t = 0.5$), suppressing both low-probability outliers and high-probability boilerplate to reduce forgetting and preserve `pass@k` diversity for downstream RL. |
| `bv_sft_gamma` | float | `0.5` | Exponent $\gamma > 0$ for `bv_sft` (`0.5` = Bernoulli standard deviation $2\sqrt{p_t(1-p_t)}$). |
| `sym_noise` | bool | `false` | Symmetric noise on the input embeddings during training (NEFTune-style regularisation). |
| `sym_noise_alpha` | float | `5.0` | Noise magnitude (the NEFTune paper's default). Higher = stronger noise. |
| `schedule_free` | bool | `false` | Schedule-Free AdamW: replaces both `train.optimizer` and `train.lr_scheduler` (iterate averaging, linear warmup over `warmup_ratio`; no decay). See [Plugins](plugins.md). |
| `pre_rl` | bool | `false` | Pre-RL objective: cross-entropy plus an entropy bonus and a KL anchor to the starting model, to keep output diversity for a later RL stage. Exclusive with the other objectives (a configuration error otherwise); materialises the full logits whatever `memory.chunked_loss` says. |
| `pre_rl_entropy_coeff` | float | `0.1` | Entropy bonus weight. |
| `pre_rl_kl_coeff` | float | `0.5` | KL penalty weight. |
| `custom` | list | `[]` | Your own trainer plugins (`palingenesis.hooks.TrainerPlugin`): `module:Class`, `path/file.py:Class`, an entry point of group `palingenesis.plugins`, or `{class: ..., args: {...}}`, run in order. See [Trainer plugins](plugins.md#trainer-plugins). |

---

## preprocess

Offline data preparation, driven by the **same config** as training (see the [Data Preparation guide](../guides/data.md)). With `mode: pretrain` entries in `data.sources`, `pgs prepare --config <file>` cleans each of them (exact and near-duplicate documents, n-gram decontamination, `min_chars`, `eval_holdout`, `max_samples`, `format`) into `output_dir/<source name>/` without loading a model, and logs the `data.sources` entries to train on; the other options of this section apply to conversations. See [Preparing the data](../guides/pretraining.md#preparing-the-data). `pgs prepare --config <file>` reuses `model.name_or_path`, `data.dataset`, `data.dataset_split`, `data.messages_field`, `data.max_seq_length` and the masking options of `data`; this section controls cleaning, selection and output. Nothing here runs the model unless `score` is set or a perplexity option needs it.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enabled` | bool | `false` | Train on the prepared output in `output_dir` instead of the raw `data.dataset`. Fails if nothing was prepared yet. Incompatible with `data.sources` (use `pgs prepare-multi` for that). |
| `output_dir` | str | `./prepared` | Where `pgs prepare` writes `scored_data.parquet`, `prepared_meta.json` and `dropped.jsonl`, and where training looks for the data. |
| `format` | str | `parquet` | Output format. `parquet` (order-preserving; falls back to jsonl if the sample schema can't be unified) or `jsonl`. |
| `max_samples` | int | `0` | Cap on samples read from the raw dataset. 0 = all. |
| `dedupe` | bool | `true` | Drop exact duplicate conversations (same messages and tool definitions; whitespace runs collapsed). The first row is kept. Raw-text sources: documents whose text is the same up to case and whitespace. |
| `near_dedupe` | float | `0.0` | Raw-text sources: also drop near-duplicate documents, those whose sets of word 5-grams have an estimated Jaccard similarity of at least this value (MinHash with 128 hashes; `0.8` is a common choice). The first document of a group is kept. 0 = off. Needs numpy. |
| `decontaminate` | list | `[]` | Raw-text sources: files of the evaluation sets you will report (JSONL, JSON, parquet; any other file is read as plain text). A document that shares a run of `decontaminate_ngram` words with any string in them (every column, nested values included, or `decontaminate_fields`; case and punctuation ignored) is dropped. Shared scaffolding is left out: see `decontaminate_shared_share`. |
| `decontaminate_fields` | list | `[]` | Columns of the evaluation files to read, e.g. `[question, answer]`. Empty = every string column. A file without any of them is an error. Naming the columns turns the shared-n-gram rule off by default. |
| `decontaminate_shared_share` | float | `-1` | N-grams found in more than this share of an evaluation file's rows (files of 10 rows or more) are not matched. `-1` = 0.2 when every column is read, off with `decontaminate_fields`. `0` = off: every n-gram is matched. |
| `decontaminate_ngram` | int | `13` | Words per decontamination n-gram. Evaluation strings shorter than this give no n-gram and protect nothing (the report counts them): lower it for short items. |
| `min_chars` | int | `0` | Raw-text sources: drop documents with fewer characters. 0 = keep all. |
| `max_per_prompt` | int | `0` | Keep at most N rows that share a system prompt and first user turn (a seeded random draw). 0 = no cap. |
| `group_field` | str | `""` | Row column that names a row's group (e.g. `source`). The group caps apply per value, and `prepared_meta.json` profiles each group (rows, tokens, mean response tokens; when scored, median response NLL and familiarity buckets) before and after caps and selection. |
| `max_per_group` | int | `0` | Keep at most N rows per `group_field` value. 0 = no cap. |
| `max_tokens_per_group` | int | `0` | Keep at most N tokens per `group_field` value. 0 = no cap. |
| `eval_holdout` | int | `0` | Reserve about N rows as a held-out eval set (`eval_data.parquet`), excluded from training and sharing no prompt with it. Training uses it when `data.eval_dataset` is empty. |
| `budget` | int | `0` | Rows to keep after cleaning and caps. 0 = keep all. |
| `token_budget` | int | `0` | Tokens to keep: a random subset whose rows add up to at most this many tokens. 0 = no limit. Only with `strategy: random`. |
| `score` | bool | `false` | Score every row with the model (response perplexity, familiarity bucket). One forward pass over the data. [Experimental](../guides/data.md#scoring-with-the-model-experimental). |
| `strategy` | str | `random` | How `budget` rows are chosen: `random` (uniform, seeded). Experimental, each turns scoring on and logs a warning: `optimal` (heuristic J-shaped familiarity mix; measured below `random`), `curriculum` (random subset ordered familiar→unfamiliar, order kept at train time), `balanced`, `medium_focus`, `hard_focus`, `flow` (lowest perplexity). Unknown names are an error. |
| `min_ppl` | float | `0.0` | Drop samples whose response perplexity is below this. 0 = off; above 0 turns scoring on. |
| `max_ppl` | float | `0.0` | Drop samples above this. 0 = off; above 0 turns scoring on. |
| `filter_score` | str | `response` | Perplexity the filters use: `response` (trained tokens only) or `full` (whole conversation). |
| `batch_size` | int | `4` | Max samples per scoring forward pass. Scoring is length-sorted and padded per batch, so large values (64–256) are safe: `max_batch_tokens` bounds memory, not this. |
| `max_batch_tokens` | int | `16384` | Padded-token cap per scoring forward. Logits are batch × sequence × vocabulary, so this is what bounds memory: 16K tokens × a 150K vocabulary in bf16 is about 5 GB of logits. |
| `hes` | bool | `false` | Also write High-Entropy Sum scores of the response (`_score_hes`, `_score_hes_mean`) from the scoring forward. Turns scoring on. No selection strategy reads them. |
| `hes_top_k_pct` | float | `0.5` | Top-k% highest-entropy response tokens summed for HES. |
| `num_workers` | int | `0` | Processes that render and tokenize the rows: 0 = the CPUs available, at most 8; 1 = in the calling process. Small datasets use fewer (at least 256 rows per process). The output is identical whatever the number. CLI: `--num_workers` (`pgs prepare`, `pgs prepare-multi`). |

---

## dpo

Preference optimization (DPO and variants), a mode of `pgs train`. When `enabled`, `data.dataset` and `data.eval_dataset` hold preference pairs; optimizer, schedule, FSDP, checkpoints and chat-template masking are shared with SFT. See the [DPO guide](../guides/dpo.md).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enabled` | bool | `false` | Train on preference pairs instead of SFT conversations. |
| `loss_type` | str | `sigmoid` | `sigmoid` (DPO), `hinge` (SLiC-HF), `ipo`, `robust` (rDPO), `sigmoid_norm` (length-normalised), `prod` (ProD, reference-free stagnation-aware preference distillation, arXiv:2610.19439). |
| `beta` | float | `0.1` | Inverse temperature $\beta$ of the implicit reward $\beta\,(\log \pi - \log \pi_{\text{ref}})$ (or length-normalised policy margin for `prod`). |
| `prod_c0` | float | `1.0` | `prod` only: scale $c_0$ of the adaptive stagnation margin $f(\tilde\tau, \tau)$. `0` disables the margin. |
| `prod_alpha` | float | `0.5` | `prod` only: weight $\alpha \in [0, 1]$ on the turn-level ROUGE-L stagnation gap vs the failure indicator $(1 - \alpha)$. |
| `label_smoothing` | float | `0.0` | Assumed label-flip rate, `robust` only. Must be < 0.5. |
| `ld_alpha` | float | `1.0` | LD-DPO: weight of the longer answer's tail beyond the shared length. `1.0` = off. |
| `sft_weight` | float | `0.0` | Adds `sft_weight` × mean NLL of the chosen answer, anchoring it (RPO). |
| `sft_scope` | str | `all` | Which chosen tokens the SFT term covers: `all` (RPO as published) or `edits` (only where chosen and rejected differ, ± `sft_edit_window` tokens: for minimal-edit pairs whose chosen side is mostly the policy's own text). |
| `sft_edit_window` | int | `8` | `sft_scope: edits`: tokens kept on each side of a difference. |
| `reference_model` | str | `""` | Frozen reference policy. Empty = `model.name_or_path`. |
| `prompt_field` | str | `prompt` | Prompt field. Missing/empty = implicit prompt (chosen and rejected are full conversations). |
| `chosen_field` | str | `chosen` | Preferred completion: messages, a multi-turn continuation, or a string. |
| `rejected_field` | str | `rejected` | Dispreferred completion, same forms. |
| `truncate_rejected` | bool | `true` | Truncate rejected answers longer than `data.max_seq_length` (else drop the pair). Chosen answers are never truncated. |
| `disable_dropout` | bool | `true` | Zero dropout in the policy, so its log-probs are deterministic like the reference's. |
| `packing` | str | `padded` | Layout of a micro-batch's forward: `padded` (`[2P, S]` rows), `varlen` (one packed row, no padding) or `tree` (one packed row, every pair's shared prefix forwarded once, by the policy and the reference). Same scores, loss and gradients up to floating-point order. Needs `model.attn_implementation: sdpa` and `model.compile: false`; refused with `multimodal.enabled`, `memory.activation_offload`, MoE policies and plugin loss terms. Checked on one A100 with Qwen3.5-0.8B (bf16 and float32) by `scripts/gpu_checks/dpo_tree.sh`; other models: [status](status.md). See the [DPO guide](../guides/dpo.md#prompt-sharing-packing-dpopacking). |
| `micro_tokens` | int | `0` | With `packing: varlen` / `tree`: packed tokens per micro-batch (a shared prefix counted once); pairs are taken in data order while they fit, and `train.per_device_batch_size` does not apply. `0` = `per_device_batch_size` pairs per micro-batch. Needs `train.max_steps` or a non-streaming dataset. |

`train.per_device_batch_size` counts **pairs**. Use `model.torch_dtype: float32` (a warning otherwise): without an
fp32 master copy, DPO-sized updates round to zero in bf16. Refused by validation: `data.packing`, `data.sources`,
`data.eval_sources`, `data.pretokenize`, `data.msft_tracking`, `data.pretrain_replay_dataset`, `preprocess.enabled`,
`parallel.context_parallel`, `memory.gradient_release`, `plugins.dft` / `cadft` / `deft` / `info_sft` / `bv_sft` / `pre_rl`
and `train.stable_softmax`.

---

## distill

Off-policy knowledge distillation, a mode of `pgs train`: the student trains on the data's sequences against one or more teachers' distributions at every trained token. See the [Off-Policy Distillation guide](../guides/offpolicy-distillation.md) (every teacher key is listed there).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enabled` | bool | `false` | Off-policy distillation in `pgs train`. |
| `teachers` | dict | `{}` | name → `{model: ...}` (online, frozen) or `{cache: ...}` (a `pgs distill-cache` top-k cache); per teacher: `weight`, `sources`, `dtype`, `placement` (`auto`/`replicate`/`shard`), `device`, `attn_implementation`, `tokenizer`, `eos_map`, `probe_texts`, `top_k`, and the teacher view keys `system_prompt`, `prefix_messages`, `privileged_field` / `privileged_template` / `privileged_role`, `tools` (`keep` / `drop`) / `tools_field`, `messages_field`, `chat_template_kwargs`, `view_fn`, `max_seq_length`. |
| `divergence` | str | `forward_kl` | `forward_kl`, `reverse_kl`, `jsd` (GKD), `skew_forward_kl`, `skew_reverse_kl` (DistiLLM), `tvd`. |
| `beta` | float | `0.5` | `jsd` mixture weight of the teacher / `skew_*` skew coefficient, in (0, 1). |
| `temperature` | float | `1.0` | Softmax temperature of both distributions. |
| `temperature_scale` | bool | `true` | Multiply the divergence by $T^2$, with $T$ = `temperature`. |
| `kd_weight` | float | `1.0` | Weight of the divergence per trained token. |
| `ce_weight` | float | `0.0` | Weight of cross-entropy on the gold token. |
| `topk_mode` | str | `tail` | Cached teachers: `tail` (top-k + gold + a tail bucket per side) or `renorm` (both renormalised over the support). |
| `missing` | str | `error` | A trained token no teacher covers: `error` or `skip` (CE only). |
| `features` | list | `[]` | Hidden-state / module-output matching: `{student, teacher, weight, loss: mse/nmse/cosine/lens_kl, projection: auto/linear/none, via}`. |
| `feature_lr` | float | `0.0` | Learning rate of the feature projections (0 = `train.learning_rate`). |
| `rows_per_slice` | int | `0` | Rows per slice of the chunked loss (0 = automatic, about 512 MB of fp32 logits per side). |

---

## multimodal

Images in the training data, for the Qwen-VL family (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5). See the [Multimodal guide](../guides/multimodal.md) for the data format and for what is supported and refused.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enabled` | bool | `false` | Load the checkpoint in its multimodal architecture and feed the images in the data's content parts to its vision tower. `false`: the language model alone is trained, image parts are ignored (with a warning) and exports copy the vision tower unchanged. Not supported with `memory.seco`, `parallel.context_parallel`, `data.pretokenize`, cached teachers or teacher views. |
| `train_vision_tower` | bool | `false` | Train the vision encoder (frozen otherwise). |
| `train_projector` | bool | `false` | Train the projector that maps vision features into the language model (Qwen: the patch merger). |
| `min_pixels` | int | `0` | Lower bound of the image processor's resize, in pixels (0: the checkpoint's). |
| `max_pixels` | int | `0` | Upper bound of the resize. An image takes at most `max_pixels / (patch · merge)²` tokens. Serve the model with the same bounds; exports record them in `preprocessor_config.json`. |

---

## logging

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `project` | str | `palingenesis` | Project name for wandb / trackio. |
| `run_name` | str\|null | `null` | Run name. Generated from the model name if null. |
| `use_wandb` | bool | `true` | Log to Weights & Biases. |
| `use_trackio` | bool | `true` | Log to trackio. |
| `trackers` | list | `[]` | Further metric backends, `module:Class` or `path/to/file.py:Class` ([Observability](../guides/observability.md#your-own-backend)). |
| `metrics_file` | bool | `true` | Append every logged value to `<output_dir>/metrics.jsonl`, with or without a tracker ([Observability](../guides/observability.md#metricsjsonl)). |
| `log_grad_norm` | bool | `true` | No effect: `train/grad_norm` is always logged. Still accepted so that older configs load; setting it logs a warning once. |
| `health_tier2_every` | int | `10` | Steps between tier-2 health checks (grad cosine sim, GNS, CUDA memory). Should be a multiple of `train.logging_steps`. See [Health Metrics](health.md). |
| `health_tier3_every` | int | `100` | Steps between tier-3 health checks (weight norms, stable rank, weight drift). Lower it for short runs: a run under 100 steps otherwise produces no tier-3 metrics. |
| `rl_readiness` | bool | `false` | Monitor output entropy for SFT → RL readiness. Warns if entropy collapses. |
| `update_ratio_every` | int | `0` | Every N steps, the size of the update relative to the weights (`update/ratio`, by part of the model), from sampled positions. 0: off. See [Optional measurements](../guides/observability.md#optional-measurements). |
| `train_probe_rows` | int | `0` | The loss on the first N training rows, the same ones at every `data.eval_every` (`train_probe/loss`). 0: off. |
| `source_loss_every` | int | `0` | Every N steps, the cross-entropy of the step's rows by `data.sources` entry (`source/<name>/loss`). 0: off. |
| `rl_entropy_floor` | float | `1.0` | Warning threshold: alert when the mean entropy drops below this. |

!!! info "Tracker behavior (automatic, no config)"
    - **Crash-resume continues the same run; fresh runs get a new one.** The wandb run id is persisted to `{output_dir}/tracker_run_id.json`. Resuming from a checkpoint (`train.resume_from`) appends to the existing wandb run; starting from scratch in the same `output_dir` creates a new run id (reattaching to the old run would make wandb drop every row below the old history step). trackio continues runs by name: without `logging.run_name`, the name carries the same run id (`sft-<model>-<id>`), so a resume continues its trackio run and a new run of the same model starts its own.
    - **Metrics are logged without an explicit wandb step**; the x-axis is the `train/global_step` value inside each payload (via `define_metric`), so rows are never dropped for being out of order.
    - **A broken tracker never stops training.** Both backends are wrapped: init or log failures degrade to a warning and training continues.
    - **All metrics share one x-axis.** `train/*`, `eval/*`, and `health/*` are aligned on `train/global_step`, across restarts.

---

## eval_tasks

Evaluation tasks during training ([Evaluation guide](../guides/evaluation.md#during-training)). The same section exists in `pgs train`, `pgs rl` and `pgs distill` configs. Off while `tasks` is empty.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `tasks` | list | `[]` | Built-in task names (`bbh`, `belebele_it`, `bfcl_simple`, `gpqa_diamond`, `gsm8k`, `humaneval`, `ifeval`, `math500`, `mbpp`, `mmlu`, `mmlu_pro`, `mmlu_pro_mc`, `mmmlu_it`; `pgs eval --list` shows them), task YAML files, or inline tasks. |
| `every` | int | `0` | Steps between evaluations. 0: the trainer's own interval (`data.eval_every` in `pgs train`, `train.eval_every` in `pgs rl` / `pgs distill`). |
| `k` | int | `1` | Samples per item. |
| `modes` | list | `[]` | Thinking modes (`default`, `plain`, `think`), each logged separately. Empty: the trainer's own chat template arguments. |
| `limit` | int | `200` | Items per task: a fixed-seed sample, the same at every evaluation (0 = all). |
| `sampling` | dict | `{}` | `temperature`, `top_p`, `top_k`, `presence_penalty`, `max_tokens`, `max_completion_tokens`, over each task's own. |
| `save_samples` | bool | `false` | Also write every completion (`<task>.<mode>.samples.jsonl`). |
| `final` | bool | `true` | Also evaluate at the last step. |
| `placement` | str | `inline` | `inline`: in the trainer, which pauses for it. `async`: a separate evaluator on GPUs that do not train ([guide](../guides/evaluation.md#asynchronous-evaluation-on-gpus-of-its-own)). |
| `devices` | list | `[]` | async: GPUs of rank 0's node (indices in the launching shell's view) where the trainer starts the evaluator. |
| `service` | str | `""` | async: `auto` (an evaluator found through `<output_dir>/eval_tasks/service.json`) or `host:port` (`pgs eval serve`). Exactly one of `devices` / `service`. |
| `transport` | str | `push` | async: `push` (the weights in memory, pinned staging on rank 0, 2 bytes per parameter) or `checkpoint` (the checkpoints `train.save_steps` writes; `every` a multiple of it). |
| `engine` | dict | `{}` | async: the evaluator's engine (the [`engine:` section of `pgs eval`](#engine)). |
| `final_timeout_s` | float | `3600` | async: after the last step, the seconds the trainer waits for the final result (0: none). |
| `push_gbps` | float | `0` | async push: a cap on the send rate in Gbit/s (0: none). |
| `select` | str | `""` | async checkpoint: `<task>/<mode>/<metric>`; the evaluator records the best step in `eval_tasks/best_tasks.json` and the purge keeps it. |
| `backlog` | str | `latest` | async checkpoint: `latest` (the newest checkpoint not evaluated) or `all` (every one, in order). |

Logged as `eval/tasks/<task>/<mode>/score`, `pass@k`, `truncated`, `loops`, `tokens`; result files in `<output_dir>/eval_tasks/step_<n>/` (the `pgs compare` format). Inline, `pgs rl` and `pgs distill` evaluate on their rollout engine with the newest weights; `pgs train` generates with the model itself, on a single process (multi-GPU runs skip the tasks with a warning; use `placement: async`). Async adds `eval/async/*` (alive, lag_steps, done, skipped, failed, snapshot_seconds, push statistics) to the step metrics.

---

## RL config (`pgs rl`)

`pgs rl --config rl.yaml` reads `palingenesis.rl.RLConfig`. Reward and role entries are named mappings, overridden as
`--rewards.<name>.<option>` and `--roles.<name>.<option>`. See the [RL guide](../guides/rl.md). The `moe`,
`eval_tasks` sections are those of `pgs train` ([moe](#moe), [eval_tasks](#eval_tasks)); `plugins` has only `custom`
(trainer plugins as in `pgs train`; the hooks that run are listed in [Plugins](plugins.md#in-pgs-distill-and-pgs-rl);
not with `lora.rank`); `cmr` is described [below](#cmr).

### model

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `policy` | str | `""` | The policy to train: a Hugging Face id or a local path. Required. |
| `chat_template_kwargs` | dict | `{}` | Extra `apply_chat_template` arguments, e.g. `{enable_thinking: false}`. |
| `stop_tokens` | list | `[]` | Tokens that end a turn besides the template's end-of-turn token and eos. |
| `gradient_checkpointing` | str | `auto` | `none`, `selective`, `full`, or `auto` (`full` with `train.cpu_offload`, else `none`). |
| `use_liger_kernel` | bool | `true` | Liger's fused kernels in the policy, on CUDA. |
| `compile` | bool | `false` | Compile each policy transformer layer in place with `dynamic=True` for variable rollout lengths. Takes precedence over `use_liger_kernel` (inductor fuses the same ops) and preserves exact vLLM weight-push keys. |
| `tiled_mlp` | int | `0` | Sequence-tiled MLP on the policy for long rollouts: `0` = off, `-1` = auto (~256 MiB/tile), `> 0` = tile size in tokens. |
| `match_vllm_norm` | bool | `true` | Compute the gated RMSNorm of linear-attention layers (Qwen3.5, Qwen3-Next, OLMo hybrid) in fp32 and round once, as vLLM does, instead of transformers' fallback that rounds to bf16 three times. |
| `multimodal` | bool | `false` | Load the policy in its multimodal architecture (Qwen-VL family): prompts may carry images and tools may return them. See the [Multimodal guide](../guides/multimodal.md). |
| `train_vision_tower`, `train_projector` | bool | `false` | Train the vision encoder / the projector (frozen otherwise). |
| `min_pixels`, `max_pixels` | int | `0` | Bounds of the image processor's resize (0: the checkpoint's); the rollout engine uses the same bounds. |

### data

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dataset` | str | `""` | JSONL / JSON / parquet path, or a Hugging Face dataset id. Every column reaches the reward functions and the environment's `reset()`. |
| `split` | str | `train` | Dataset split. |
| `format` | str | `auto` | `chat` (palingenesis rows), `nemo_gym` (NeMo Gym / Nemotron-RL rows with `responses_create_params`) or `auto` (detected). |
| `prompt_field` | str | `""` | The column holding the prompt: a chat (list of messages) or a string (one user turn). Empty = the first of `messages`, `prompt`, `question`, `problem`. |
| `system_prompt` | str | `""` | Prepended as a system message when the row has none. |
| `tools_field` | str | `tools` | A column with the row's own tool schemas (OpenAI or Responses-API form), used when the environment defines none. |
| `eval_dataset`, `eval_split` | str | `""`, `test` | Held-out rows. Without `eval_dataset`, `eval_size` rows are split off `dataset` (deterministic by content). |
| `eval_size` | int | `0` | Held-out rows split off `dataset` when there is no `eval_dataset`. |
| `max_prompt_tokens` | int | `0` | Rows whose rendered prompt is longer are dropped (0 = keep all that fit the context). |
| `retire_above` | float | `0.0` | Retire a prompt once a group's mean reward reaches this (0 = never). |
| `revisit_after_steps` | int | `0` | Retry queue (0 = off): a group with no success brings its row back this many policy versions later. |
| `revisit_partial_after_steps` | int | `-1` | Delay for a partly solved group (-1 = half of `revisit_after_steps`, at least 1). |
| `revisit_max_failed`, `revisit_max_partial` | int | `1`, `3` | Times a row may come back after an unsolved / partly solved group. |
| `revisit_partial_max_share` | float | `0.875` | A group solved at least this share of the time is not queued. |
| `revisit_share` | float | `0.5` | At most this share of the draws are revisits. |
| `success_threshold` | float | `0.5` | A rollout counts as a success at or above this reward (`outcome/*` metrics, retry queue). |
| `metrics_key` | list | `[]` | Dotted row paths (first present wins, e.g. `["vtask.vtype", "task"]`) that split the outcome metrics per family as `family/<name>/...`. |
| `seed` | int | `0` | Seed of the prompt order. |

### rollout: sampling and budget

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `batch_prompts` | int | `32` | Groups (prompts) per optimizer step. |
| `group_size` | int | `8` | Rollouts per prompt. |
| `temperature` | float | `1.0` | Sampling temperature of training rollouts. |
| `top_p` | float | `1.0` | Nucleus sampling of training rollouts (1 = off). Needs `top_k`. The trainer renormalises the policy over each token's support, returned by the engine. See [RL: truncated sampling](../guides/rl.md#truncated-sampling-top-p-top-k). |
| `top_k` | int | `0` | Top-k sampling of training rollouts (0 = off), at most 1024; the engine returns `top_k + 8` log-probs per sampled token (a warning above 64). |
| `max_new_tokens` | int | `2048` | Tokens per assistant turn. |
| `max_completion_tokens` | int | `0` | Tokens over a whole trajectory, all turns (0 = `max_new_tokens`). |
| `max_refill` | float | `2.0` | Dynamic sampling: groups whose rewards are all equal carry no gradient; more prompts are drawn until `batch_prompts` informative groups are collected, at most this multiple of `batch_prompts` extra (0 = never refill). |
| `duet` | bool | `false` | DUET-style rollout allocation (inspired by arXiv:2605.08441; early stopping is not included): uses the spread of rewards (online within-group std EMA) to allocate rollouts in `[duet_min_group, duet_max_group]`, calibrated once per batch so tracked prompts average `group_size` when `duet_max_group` allows. Retry-queue revisits of fully failed prompts get at least `group_size`. See [RL: DUET-style rollout allocation](../guides/rl.md#duet-style-rollout-allocation). |
| `duet_min_group`, `duet_max_group` | int | `2`, `0` | `duet`: per-prompt rollout floor (≥ 2) and ceiling (`0` = `2 × group_size`). |
| `duet_ema` | float | `0.5` | `duet`: EMA decay factor for each prompt's reward standard deviation estimate. |
| `think_skip` | float | `0.0` | On rows in thinking mode whose generation prompt opens the think block, this share of each group starts with `think_skip_prefix` forced (an immediately closed think block), so skipping the reasoning is sampled and can be reinforced (AdaptThink, arXiv:2505.13417). First assistant turn only. 0 = off. |
| `think_skip_prefix` | str | `"</think>\n\n"` | The forced prefix. |
| `stop_resample` | int | `0` | Evaluation and `run_episodes` only (refused in a training config): when a turn ends without a tool call, sample it again up to this many times and keep the first sample that calls a tool. 0 = off. |

Truncated sampling and score centering do not work with `loss.kl_ref` or a `scenario:` yet. With
`rollout.backend: remote`, start the workers with `--max-logprobs` at least the log-probs requested (`top_k + 8`, or
`loss.score_centering_k`; vLLM workers only). The SGLang backends return the support SGLang sampled from (its
sampling mask, SGLang ≥ 0.5.12), which is not vLLM's for the same `top_p` / `top_k`: see
[RL: rollout engines](../guides/rl.md#rollout-engines-vllm-or-sglang).

### rollout: engines

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `backend` | str | `vllm` | `vllm` (in-process vLLM, asleep while training), `vllm_server` (a vLLM server fed weights over CUDA IPC), `sglang` (in-process SGLang engine, asleep while training), `sglang_server` (an SGLang server on this GPU or at `url`), `remote` (pool workers on other GPUs or nodes: `python -m palingenesis.rl.pool.worker`, `--backend vllm`, `sglang` or `hf`), `hf` (the trainer's `generate`; tests and debugging). Feature table: [Rollout engines](../guides/rl.md#rollout-engines-vllm-or-sglang). |
| `gpu_memory_utilization` | float | `0.3` | The engine's GPU share for weights and KV cache (vLLM's `gpu_memory_utilization`, SGLang's `mem_fraction_static`). |
| `max_model_len` | int | `8192` | Prompt + completion tokens of a trajectory (SGLang's `context_length`). |
| `max_num_seqs` | int | `0` | Concurrent sequences (vLLM: 0 = `batch_prompts` × `group_size`, at least 256; SGLang: 0 = sized by SGLang). |
| `enforce_eager` | bool | `false` | No CUDA graphs. |
| `prefix_caching` | bool | `true` | vLLM's prefix caching / SGLang's radix cache (flushed after every weight update). |
| `sleep` | bool | `true` | `vllm` / `sglang` with `max_staleness: 0`: release the engine's memory while the trainer trains. |
| `url` | str | `""` | `vllm_server` / `sglang_server`: a running server instead of launching one. |
| `kv_cache_dtype`, `quantization` | str | `""` | FP8 rollouts (`fp8`; SGLang `fp8_e4m3`). Empty = bf16. |
| `fp32_head` | bool | `false` | Logits in fp32 (vLLM `head_dtype`, SGLang `enable_fp32_lm_head`). |
| `ssm_state_dtype` | str | `float32` | Recurrent state of hybrid models (vLLM `mamba_ssm_cache_dtype`, SGLang `mamba_ssm_dtype`): `float32`, `bfloat16`, or `auto` (the engine's choice). |
| `vllm_args` | dict | `{}` | Extra `vllm.LLM` arguments (`vllm`), e.g. `{max_num_batched_tokens: 2048}` or a `speculative_config`. |
| `sglang_args` | dict | `{}` | Extra SGLang engine arguments (ServerArgs fields; `sglang`, `sglang_server`). Those set by the options here are refused. |
| `weight_sync` | str | `auto` | `sglang_server`: `tensor` (CUDA IPC, same GPU), `distributed` (NCCL from the trainer), `disk` (a checkpoint in `weight_sync_dir`); `auto`: `tensor` for a launched server, `distributed` with `url`. |
| `weight_sync_dir` | str | `""` | `weight_sync: disk`: a directory the server reads too (default `<output_dir>/rollout_weights`). |
| `weight_bucket_mb` | int | `512` | SGLang backends: bf16 weights per update call (one CUDA IPC handle per bucket). |
| `micro_seqs` | int | `64` | `hf`: sequences per `generate()` call. |
| `routing_replay` | str | `off` | MoE policies: train each token through the experts the rollout engine routed it to. `auto` (on for MoE policies), `on` (an error without MoE layers) or `off`. The vLLM backends need `prefix_caching`. Off by default until the vLLM path is validated on a GPU ([status](status.md)). See [RL: routing replay](../guides/moe.md#rl-routing-replay). |

### rollout: asynchronous rollouts

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `max_staleness` | int | `0` | Policy versions a batch may lag behind the weights it trains (0 = on-policy). Above 0, rollouts (and environment / reward latency) overlap training. See [RL: asynchronous RL](../guides/rl.md#asynchronous-rl-at-high-staleness) and [status](status.md). |
| `stale` | str | `drop` | Past `max_staleness`: `drop` the group, or `mask` only the tokens sampled by too old a version. |
| `inflight` | str | `continue` | Generations in flight at a weight update: `continue` (under the new weights, each turn tagged with its oldest version), `tag` (the same, with per-token versions), `resume` (abort and continue from the tokens so far under the new weights). `vllm`, `remote`; the other backends continue. |
| `sync` | str | `batch` | When new weights reach the engine: `batch` (when the next batch starts) or `publish` (as soon as the trainer has stepped; `max_staleness > 0`, `vllm` or `remote`). |
| `token_allowance` | float | `0.0` | Speculative group launches start only while held and in-flight tokens stay within (1 + this) × a batch's tokens; `0` = off. Any backend. |

### rollout: remote engines and concurrency

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `engines` | list | `[]` | `remote`: the workers' `host:port` addresses; under torchrun rank *r* generates with `engines[r::ranks]`, rank 0 sends the weights to all. |
| `push` | str | `auto` | `remote`: what a weight update sends. `full`, `fold` (LoRA factors folded by each engine), `native` (LoRA factors as named adapters of the engine; not with `lora.dora`), `auto` (`full` without LoRA; `native` when a role has its own adapter or `partner: base`, else `fold`). The first fold / native update also sends the frozen base. |
| `push_link` | str | `tcp` | `remote`, full pushes: `tcp` (from pinned host memory), `nccl` (checksummed buckets GPU to GPU over a two-rank group per engine; TCP for an engine whose link fails; [status](status.md)), `gloo` (the same on CPU tensors: tests). |
| `push_verify` | bool | `false` | `remote`: pushes carry checksums; an engine applies a push only when it arrived intact, and restores its weights if applying fails. Always on with `push_link` nccl / gloo. |
| `push_bucket_mb` | int | `512` | `remote`: bucket size of verified / link pushes. |
| `push_dtype` | str | `""` | `remote`: `bfloat16` casts float weights on the trainer's device before staging. |
| `min_engines`, `reconnect_s` | int, float | `0`, `10.0` | `remote`: with n > 0 the run continues while n engines are alive; a lost worker's address is retried every `reconnect_s` seconds and it rejoins after a full push. `0`: a lost worker ends the run at the next update. |
| `concurrency` | str | `fixed` | `vllm_server`, `remote`: `fixed` (every request at once) or `kv` (a cap on the requests in flight to each engine, from its KV-cache use: start at KV tokens / `max_model_len`, cut by 30% above `kv_usage_high`, raised below `kv_usage_low`); see [Rollout concurrency](../guides/rl.md#rollout-concurrency). |
| `concurrency_min`, `concurrency_max` | int | `4`, `0` | `kv`: the cap's bounds per engine (`0`: `max_num_seqs`, or what one step generates at once, at least 256). |
| `kv_usage_low`, `kv_usage_high` | float | `0.6`, `0.8` | `kv`: KV-cache usage below which the cap grows (by 25%, 50% under half of it), above which it is cut by 30% (also on preemptions). |
| `concurrency_poll_s` | float | `5.0` | `kv`: seconds between reads of the engines' metrics (at most 1 s while the cap is being raised). |
| `concurrency_request_tokens` | int | `0` | `kv`: the prompt + completion tokens a request is expected to hold when it ends; the cap then starts at `kv_usage_high` × KV tokens / this. `0`: unknown. |

### env

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `type` | str | `single_turn` | `single_turn` (one completion per prompt), `tools` (multi-turn tool calling with the functions in `tools`), or `module:Class` / `path/to/file.py:Class` (your environment, `palingenesis.rl.env`; catalogue environments below). |
| `tools` | list | `[]` | `type: tools`: `module:function` or `file.py:function` names. |
| `max_turns` | int | `8` | Assistant turns per trajectory; a row's own `max_turns` overrides it. |
| `tool_parser` | str | `auto` | `hermes` (JSON), `xml` (Qwen3-Coder / Qwen3.5) or `auto`. |
| `max_tool_output_tokens` | int | `512` | Longer tool results keep their head and tail. |
| `tool_timeout` | float | `30.0` | Seconds per tool call. |
| `max_concurrent` | int | `0` | Live environment instances at once (0 = no limit). |
| `allowed_tools` | list | `[]` | The tools the policy gets: names or shell-style patterns (`search__*`), for any environment, MCP servers included. Empty: all of them. |
| `image_results` | str | `tool` | Multimodal policies: where a tool's images go: `tool` (inside the tool message) or `user` (a user message after the turn's tool results). |
| `image_tool_note`, `image_user_note` | str | `""` | `image_results: user`: the tool message's text when the tool returned only images, and the text that opens the user message with the images. |
| `max_images` | int | `0` | Images kept in the context (0 = all); older ones become `image_placeholder`. |
| `image_prune_slack` | int | `0` | Extra images allowed to accumulate before dropping back to `max_images`. |
| `image_placeholder` | str | `[image omitted]` | Text that replaces a pruned image. |
| `args` | dict | `{}` | Keyword arguments for the environment's constructor. |

#### Catalogue environments

An environment of the [catalogue](../guides/environments.md) is used like any other: `env.type` is the entry's class and `data.dataset` a file of its rows. `pgs env rows <name> -o rows.jsonl` writes the rows and prints the config lines; `pgs env info <name>` shows them too. The environments score their own episodes (`get_reward`), so no `rewards:` section is needed.

| Option | Value |
|---|---|
| `env.type` | The entry's class, e.g. `palingenesis.rl.catalog.envs.sql:SqlEnv` (`pgs env info <name>`) |
| `env.max_turns` | The entry's `max_turns` (rows may carry their own `max_turns` / `max_completion_tokens`: the games do) |
| `env.args` | The entry's `env_args`, if any (e.g. `{timeout: 6.0, max_tests: 20}` for the code environments) |
| `data.dataset` | Rows from `pgs env rows`; `data.success_threshold: 1` (every built-in reward is 0 or 1) |
| `sandbox.backend` | `docker` for `code-unit-tests` / `code-stdio`: the config's sandbox is passed to the environment |

`PGS_VERIFY_WORKERS` (environment variable) sets the worker processes of the batched verifier pool (`palingenesis.rl.catalog.verify`; default up to 4, 0 = threads).

### rewards

`rewards: {<name>: {fn, weight, args}}`: the reward is the weighted sum of the named terms.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `fn` | str | `""` | A built-in (`math`, `exact`, `choice`, `boxed_choice`, `qa_match`, `regex`, `code`, `judge`, `equivalence`, `whitespace`, `shell_hygiene`) or `module:function`. |
| `weight` | float | `1.0` | Weight of the term. |
| `args` | dict | `{}` | Keyword arguments bound to the function (e.g. `{field: answer}`). |

### sandbox

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `backend` | str | `docker` | `docker` (a warm pool of locked-down local containers: no network, read-only, capped), `agent_sandbox` (Kubernetes Agent Sandbox pods claimed from a SandboxWarmPool; `pip install 'k8s-agent-sandbox[async]'`), `subprocess` (the same limits without isolation: development only, needs `allow_unsafe`). |
| `image` | str | `python:3.12-slim` | `docker`: the container image. |
| `workers` | int | `4` | Containers / pods. |
| `slots_per_worker` | int | `4` | Concurrent programs per container / pod. |
| `memory_mb` | int | `1024` | Memory per program. |
| `timeout` | float | `6.0` | Seconds per program (tests may set their own). |
| `allow_unsafe` | bool | `false` | Allow `backend: subprocess`. |
| `warmpool`, `namespace`, `connection` | str | `""`, `default`, `in_cluster` | `agent_sandbox`: the SandboxWarmPool, its namespace, and how to reach the pods (`in_cluster`, `gateway:<name>[/<namespace>]`, `url:<router url>`). |

### loss

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `type` | str | `masked_is` | `masked_is` (importance weight capped at `is_cap`, PPO's clip applied as a mask), `cispo` (stop-gradient capped ratio × advantage × log π; MiniMax-M1), `aspo` (Asymmetric IS Policy Optimization, arXiv:2510.06062: flipped soft dual-clipped $1/\rho$ on $A>0$, lower-clipped $\rho$ on $A<0$), `icepop` (ratio × advantage inside [`icepop_low`, `icepop_high`], zero outside), `gspo` (sequence-level ratio with a tight clip), `ipo` (a trust region on the probability difference \|π − μ\| ≤ `ipo_eps`), `reinforce` (no ratio; needs `rollout.max_staleness: 0`), `decoupled` (decoupled PPO for stale rollouts, AReaL). See [RL: the objective](../guides/rl.md#the-objective). |
| `proximal` | str | `step` | `decoupled`: the proximal policy the trust region is around: `step` (the policy at the start of the optimizer step; with one optimizer step per batch the clip never applies, and with `behaviour_weight: clamp` the gradient equals `cispo`'s) or `reference` (the `kl_ref` policy; set `kl_ref_reset`). |
| `behaviour_weight` | str | `clamp` | `decoupled`: a behaviour weight above `is_cap` is clamped (`clamp`) or its token dropped (`mask`). |
| `eps_low`, `eps_high` | float | `0.2`, `0.28` | Clip range of the ratio (`masked_is`, `decoupled`). |
| `is_cap` | float | `5.0` | Cap of the importance weight. |
| `is_floor` | float | `0.0` | Optional lower importance-ratio bound for `cispo` on negative advantages ($A < 0 \land \rho < \text{is\_floor}$ masked). `0.0` = off. |
| `icepop_low`, `icepop_high` | float | `0.5`, `5.0` | `icepop`: the kept ratio range. |
| `gspo_eps` | float | `0.004` | `gspo`: clip range of the sequence-level ratio. |
| `ipo_eps` | float | `0.3` | `ipo`: bound of \|π − μ\|. |
| `seq_mask` | float | `0.1` | Drop a trajectory whose mean \|ratio − 1\| exceeds this (0 = off): a guard against sampler / trainer mismatch. |
| `baseline` | str | `mean` | Group baseline: `mean` (of the group, the rollout included) or `leave_one_out` (RLOO). |
| `pass_k` | int | `1` | Train for pass@k instead of pass@1 (PKPO): 1 = off, otherwise 2 ≤ k < `rollout.group_size`. See [RL: training for pass@k](../guides/rl.md#training-for-passk). |
| `advantage_std` | str | `batch` | Divide the advantage by the std of the `batch`, of each task `family` (`data.metrics_key`), of the `group`, not at all (`none`), or (scenarios) of the same `role`'s centred rewards over the batch. |
| `advantage_std_floor` | float | `0.0` | Minimum std denominator for `role`, `family`, `batch`, or `group` normalization (prevents micro-variance shaped rewards from blowing up to unit gradient). |
| `aggregation` | str | `prompt` | `prompt` (mean over a group's tokens, then over prompts), `token` (mean over all tokens), `sqrt_prompt` (geometric midpoint: prompt mass $\propto \sqrt{L_g}$, normalised to 1), `constant` (sum / (sequences × max tokens)). |
| `family_balance` | bool | `false` | Equal loss mass ($1 / |F_{\text{active}}|$) per active task family (`data.metrics_key`), composing with any `aggregation`. |
| `truncation` | str | `score` | A trajectory cut by the token budget is scored like any other (`score`) or left out of the loss (`mask`). |
| `overlong_buffer`, `overlong_penalty` | int, float | `0`, `1.0` | Soft overlong penalty: the last `overlong_buffer` tokens of the budget cost up to `overlong_penalty` reward, linearly (0 = off). |
| `log_entropy` | bool | `true` | Log the policy's entropy. |
| `kl_ref` | str | `""` | KL to a frozen reference: `""` = off, `start` = the policy as loaded, or a checkpoint path. Logged as `policy/kl_ref`. Not with FSDP. |
| `kl_coef` | float | `0.0` | Weight of the KL term in the loss (0 = logged only). |
| `kl_ref_reset` | int | `0` | Reset the reference to the current policy every N steps (0 = never). |
| `group_shaping` | str | `""` | A reward term that needs the whole group: `module:name` or `path/to/file.py:name`, called once per group after scoring as `fn(trajectories, row)`; it changes `.reward` in place. |
| `observation_weight` | float | `0.0` | Observation loss (ECHO, arXiv:2605.24517): λ × the cross-entropy of the tool results in the policy's own trajectories (0 = off). |
| `observation_exclude` | list | `[]` | Regular expressions of text inside observations that is not the environment's output (left out of the observation targets). |
| `score_centering` | str | `off` | `topk`: subtract each token's expected policy gradient under the sampler, estimated over its top `score_centering_k` tokens (arXiv:2609.20807). `masked_is`, `cispo`, `icepop`, `ipo` (and `decoupled` with `proximal: step`). Not yet validated: compare against `off` before use ([status](status.md)). See [RL: score centering](../guides/rl.md#score-centering). |
| `score_centering_k` | int | `8` | The sampler's most likely tokens per position the centering is estimated over. |
| `aem_strength` | float | `0.0` | Adaptive Entropy Modulation (AEM, arXiv:2605.00425): scale each assistant turn's advantage by $1 - \gamma\tanh(z_{i,t})$ from its standardised turn surprisal within the group. `0.0` = off; range `[0, 1)`. See [RL: AEM](../guides/rl.md#adaptive-entropy-modulation-aem). |
| `pos_adv_scale` | float | `1.0` | Multiplier on positive advantages ($A > 0$) in the policy loss (W-REINFORCE / PSR-NSR, arXiv:2506.01347). `1.0` = symmetric; `0.1` with `neg_adv_scale: 1.0` preserves pass@k diversity; `0.0` = pure negative reinforcement. |
| `neg_adv_scale` | float | `1.0` | Multiplier on negative advantages ($A < 0$) in the policy loss. `1.0` = symmetric; `< 1.0` damps negative push on hard low-pass-rate tasks to protect exploration. |

### train

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `output_dir` | str | `runs/rl` | Checkpoints, rollouts dumps, logs. |
| `steps` | int | `200` | Optimizer steps (one per batch). |
| `learning_rate` | float | `1e-6` | Peak learning rate. |
| `lr_scheduler` | str | `constant` | `constant` or `cosine`. |
| `warmup_steps` | int | `10` | Linear warmup. |
| `max_grad_norm` | float | `1.0` | Gradient clipping. |
| `adam_beta1`, `adam_beta2` | float | `0.9`, `0.95` | Adam betas. |
| `adam_eps` | float | `0.0` | 0 = automatic: 1e-15 for fp32 AdamW, 1e-8 for 8-bit moments (a smaller eps with 8-bit moments is refused). |
| `embed_eps` | float | `0.0` | Separate AdamW epsilon for input-embedding and LM-head parameters (`0` = inherit `adam_eps`). On large-vocabulary models with `adam_eps: 1e-15`, setting `embed_eps: 1e-8` damps softmax-tail drift on unseen token rows while keeping `1e-15` on the transformer trunk. |
| `weight_decay` | float | `0.0` | Decoupled weight decay. |
| `optimizer` | str | `adamw` | `adamw` (fp32 masters and moments), `adamw_bf16` (bf16 weights and moments, no fp32 copy; one GPU, no FSDP, no adapters), `actgra` (decoder linears trained through a low-rank activation basis; one GPU, no FSDP, no adapters; see [Optimizers](optimizers.md)), `muon`, `adamw8bit`, `paged_adamw8bit` (bitsandbytes; one GPU without FSDP). |
| `bf16_rounding` | str | `kahan` | `adamw_bf16`: `kahan` (a bf16 compensation buffer) or `stochastic`. |
| `actgra_rank`, `actgra_refresh`, `actgra_sketch_tokens` | int | `128`, `8`, `4096` | `actgra`: the basis rank, steps between refits, and tokens of the batch the basis is fitted on. |
| `actgra_rounding` | str | `kahan` | `actgra`: `kahan` (a bf16 buffer, 2 bytes per projected weight) or `remainder8` (a stochastically rounded 8-bit remainder, 1 byte; experimental, [status](status.md)). |
| `actgra_train_embeddings` | bool | `true` | `actgra`: `false` freezes the input embedding and the output head. |
| `muon_ns`, `muon_scale`, `muon_momentum`, `muon_min_dim`, `muon_backend`, `muon_compile` | | as in [`pgs train`](#train) | `optimizer: muon`. |
| `micro_tokens` | int | `16384` | Tokens per forward / backward micro-batch (padded tokens, or the packed row's tokens). |
| `packing` | str | `padded` | Micro-batch layout: `padded`, `varlen` (one row, sequences end to end) or `tree` (one row holding the prefix trie, so a group's prompt and any shared prefix is forwarded once). Same log-probs and gradients as `padded`. Needs `sdpa` attention and full-attention / Gated DeltaNet layers; not with `model.multimodal`, and `tree` not with `rollout.routing_replay`. `padded` is the default until the packed modes are validated on a GPU ([status](status.md)). See [RL: packing micro-batches](../guides/rl.md#packing-micro-batches). |
| `packing_gather_tokens` | int | `0` | `tree`: K/V rows a micro-batch's attention may gather per layer (0 = 8 × `micro_tokens`). |
| `fsdp` | bool | `false` | Shard the policy with FSDP2 (always under torchrun with more than one process; on one GPU only with `cpu_offload`). |
| `cpu_offload` | bool | `false` | Keep parameters, gradients and optimizer state in CPU memory. |
| `replicate_base` | bool | `false` | With `lora.rank` under torchrun: every rank holds the whole frozen base; only the adapters' gradients are summed over ranks, once per step, instead of FSDP. |
| `reshard_after_forward` | bool | `true` | FSDP: reshard after the forward. |
| `prompt_sharing` | str | `auto` | Forward a group's shared prompt once (`on`), never (`off`), or when prompts average at least 1024 tokens (`auto`). Not with FSDP. |
| `seed` | int | `0` | Seed. |
| `eval_every` | int | `0` | Held-out evaluation every N steps (0 = only at the end, when held-out rows exist). |
| `eval_samples` | int | `256` | Held-out prompts per evaluation. |
| `eval_temperature` | float | `0.0` | Sampling temperature of the held-out evaluation. |
| `save_steps` | int | `0` | Resumable `step_*` checkpoint every N steps (0 = none). |
| `keep_checkpoints` | int | `2` | Resumable checkpoints kept (0 = all). |
| `resume_from` | str\|null | `auto` | `auto`: the newest complete `step_*` checkpoint in `output_dir`, or from scratch when there is none, so re-running the same command continues a run. A `step_*` directory: resume from it. `null` or empty: start from scratch even when checkpoints exist. |
| `save_final` | bool | `true` | Export the trained policy at the end. |

### lora

Low-rank adapters instead of the full weights: see [LoRA in RL](../guides/lora.md#lora-in-rl) and [status](status.md).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `rank` | int | `0` | Adapter rank (0 = off: every weight trains). |
| `alpha` | float | `32.0` | Scaling = alpha / rank (`rslora`: alpha / √rank). |
| `rslora` | bool | `false` | Rank-stabilised scaling. |
| `dora` | bool | `false` | Weight-decomposed LoRA (a trained magnitude per output row). |
| `lr_ratio` | float | `1.0` | LoRA+: B learns at `lr_ratio` × `train.learning_rate`. |
| `targets` | list | `[]` | Regular expressions matched against the end of module names; empty = the attention and MLP projections and the Gated DeltaNet projections. |
| `exclude` | list | `[]` | Patterns searched anywhere in the name, e.g. `["layers\\.(0|1)\\."]`. |

### scenario and roles

RL configs run multi-role episodes when they have a `scenario:` section ([Multi-Agent RL](../guides/multi-agent.md); [status](status.md)).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `scenario.type` | str | `""` | A pattern over your own RL dataset (`solve_check`, `critique_revise`, `handoff`, `lead_workers`: scored by the `rewards:` section; `plan_execute`: Harbor rows, scored by the task's tests; `harbor_steps`: Harbor rows, a session per step of a multi-step task, paid Harbor's trial reward), a scenario with its own generator and verifier (`take_away`, `ledger_sum`, `checked_answer`, `swarm`, `foundry`, `sweep`, `channels`, `witness`, `switchboard`: no `rewards:` section), or `module:Class` / `path/to/file.py:Class`. Empty: single-agent RL. |
| `scenario.args` | dict | `{}` | The scenario's own options, e.g. `{weights: {lead: {coverage: 0.2}}}`. Patterns: `prompt_field`, `gold_field`, `answer_tag`, `language_field`, `language`, `threshold`, and each pattern's own (`pgs scenario patterns` lists them). |
| `scenario.timeout` | float | `600` | Seconds an episode may take; a slower one is cancelled and left out of training. |
| `scenario.outcome` | str | `""` | The role whose reward is the task's outcome (retire / retry, `outcome/*`); empty: the scenario's. |
| `rewards` | dict | `{}` | With `solve_check`, `critique_revise`, `handoff` or `lead_workers`: required, used as in single-agent RL (the final answer is the completion). With any other scenario: refused. |
| `roles.<name>.adapter` | str | `""` | A LoRA adapter of its own on the policy's base (needs `lora.rank`). |
| `roles.<name>.partner` | str | `""` | A frozen partner: `base`, `scripted:<name>`, an OpenAI-compatible endpoint URL or `module:callable`. |
| `roles.<name>.partner_args` | dict | `{}` | Arguments for an endpoint or class partner. |
| `roles.<name>.train` | bool | `true` | `false`: the policy plays the role, its tokens do not train. |
| `roles.<name>.system_prompt` | str | `""` | Put before the scenario's instructions. |
| `roles.<name>.max_turns` / `max_new_tokens` / `max_completion_tokens` | int | `0` | The role's limits (0: the scenario's or the rollout's). |
| `roles.<name>.chat_template_kwargs` | dict | `{}` | Template arguments for this role's sessions. |
| `roles.<name>.share` | float | `1.0` | The role's part of the loss, relative to the other trained roles. |

### logging

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `log_every` | int | `1` | Train-metric cadence. |
| `dump_trajectories` | int | `0` | Every N steps, write the batch's trajectories to `<output_dir>/rollouts/` (0 = never); read them with `pgs rollouts`. |
| `dump_groups` | int | `0` | Groups per dumped batch, drawn at random (0 = all). |
| `dump_content` | bool | `true` | `false`: counts, timings and rewards only. |
| `update_ratio_every` | int | `0` | Every N steps, the size of the update relative to the weights (`update/ratio`, by part of the model), from sampled positions. 0: off. See [Optional measurements](../guides/observability.md#optional-measurements). |
| `update_kl_every` | int | `0` | Every N steps, how far the update moved the policy (`policy/update_kl`), on one micro-batch of the step's rollouts. 0: off. |
| `behavior_metrics` | bool | `true` | `behavior/*` metrics every step: loops in text, reasoning and tool calls, calls without new information, the thinking share. |
| `use_wandb`, `use_trackio` | bool | `false` | Mirror metrics to wandb / trackio. |
| `trackers` | list | `[]` | Further metric backends ([Observability](../guides/observability.md#your-own-backend)). |
| `metrics_file` | bool | `true` | Append every logged value to `<output_dir>/metrics.jsonl`, with or without a tracker ([Observability](../guides/observability.md#metricsjsonl)). |
| `project` | str | `palingenesis-rl` | Tracker project. |
| `run_name` | str | `""` | Run name (empty = automatic). |

### cmr

Common-mode rejection ([guide](../guides/cmr.md)), in `pgs rl` and `pgs distill`: after every optimizer step, the
update's component along the gradient of a decision's overall propensity (measured on twin prompts that need and do
not need the decision) is removed, so a skill can be trained without moving that propensity.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enabled` | bool | `false` | Turn it on (needs `families`). |
| `families` | dict | `{}` | `{family: JSONL path}` of twins `{"pos": {"messages", "tools"?}, "neg": {...}}`. |
| `decision_token` | str | `<tool_call>` | The decision token (one token of the tokenizer). |
| `decision_tokens` | dict | `{}` | Per-family decision tokens. |
| `pos_only` | list | `[]` | Families held on the positive margin only. |
| `pairs_per_refresh` | int | `16` | Twins per family used to estimate the direction. |
| `micro_pairs` | int | `4` | Twins per forward / backward inside a refresh. |
| `refresh_every` | int | `1` | Optimizer steps between direction refreshes. |
| `mode` | str | `hold` | `hold` (common-mode change 0) or `target` (move the mean common margin toward `target`). |
| `target` | dict | `{}` | `mode: target`: `{family: mean common margin}`. |
| `gain` | float | `0.1` | `mode: target`: fraction of the remaining gap closed per step. |
| `min_residual` | float | `0.05` | Drop a family whose direction lies (nearly) inside the others'. |
| `chat_template_kwargs` | dict | `{enable_thinking: false}` | Template arguments of the twins (thinking twins are refused). |
| `seed` | int | `0` | Seed. |

---

## Distillation config (`pgs distill`)

`pgs distill` and `pgs distill-score` use their own config (`OPDConfig`) with the same strict YAML loading and command-line overrides. Teachers and prompt sources are named mappings, overridden as `--teachers.<name>.<option>` and `--sources.<name>.<option>` (names cannot contain dots). Examples: `configs/distill_math.yaml` (shared vocabulary), `configs/distill_xtok.yaml` (cross-tokenizer), `configs/distill_multi.yaml` (two teachers), `configs/distill_opd.yaml` (multiple choice), `configs/distill_chat.yaml` (generic chat). The `cmr`, `moe`, `plugins` and `eval_tasks` sections are those of the [RL config](#rl-config-pgs-rl).

A config in the first OPD format (`model.teacher`, `bridge:`, `data:`, `sampling:`, `train.loss_fn`) is rejected with a message saying where each option moved.

### model

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `student` | str | `""` | Student model (trained; fp32 master weights, bf16 autocast). Required. |
| `gradient_checkpointing` | bool | `false` | Recompute the student's activations in the scoring backward. |
| `use_liger_kernel` | bool | `true` | Liger's fused kernels (RMSNorm, SwiGLU, RoPE) in the student and `hf` teachers, on CUDA. |
| `compile` | bool | `false` | Compile each student transformer layer in place with `dynamic=True` for variable rollout lengths. Takes precedence over `use_liger_kernel`. |
| `tiled_mlp` | int | `0` | Sequence-tiled MLP on the student for long contexts: `0` = off, `-1` = auto (~256 MiB/tile), `> 0` = tile size in tokens. |
| `stop_tokens` | list | `[]` | Student tokens that end a completion, besides the chat template's end-of-turn token and the eos tokens of the tokenizer and generation config. |
| `chat_template_kwargs` | dict | `{}` | Extra `apply_chat_template` arguments for every model, e.g. `{enable_thinking: false}`. |

### teachers.&lt;name&gt;

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | str | `""` | Teacher model. Required. |
| `tokenizer` | str | `""` | Tokenizer to render and score with (empty = the model's). |
| `backend` | str | `hf` | `hf`: in-process, frozen bf16, full distribution. `vllm`: a vLLM server scoring prefill-only top-k log-probs (launched on the student's GPU, or reached at `url`). |
| `loss` | str | `""` | `full_rkl`, `topk_kl`, `sampled_rkl`, `xtok` or `rs_kd`. Empty = `full_rkl` (hf) or `topk_kl` (vllm) for a teacher sharing the student's vocabulary, `xtok` otherwise. `full_rkl` and `rs_kd` need the hf backend; all but `xtok` need a shared vocabulary (checked when the tokenizers load). agent_traces runs: `full_rkl` (hf) or `topk_kl` (vllm). |
| `device` | str | `""` | hf: device (empty = the student's), e.g. `cuda:1`. |
| `offload` | bool | `false` | hf: keep the model on CPU between scoring calls (the output head stays on the device). |
| `url` | str | `""` | vllm: an already running server. |
| `gpu_memory_utilization` | float | `0.15` | vllm: GPU fraction of a launched server. |
| `vllm_args` | list | `[]` | vllm: extra server arguments, e.g. `["--quantization", "fp8"]`. |
| `eos_map` | dict | `{}` | Shared vocabulary: student end-of-turn token → teacher's, e.g. `{"<\|im_end\|>": "<\|eot_id\|>"}`. Empty = auto (student eos → teacher eos when the student's lies outside the shared vocabulary). |
| `probe_texts` | list | `[]` | Extra texts that must tokenize identically for a shared vocabulary. |

### sources.&lt;name&gt;

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `format` | str | `messages` | `messages` (chat JSONL `{"messages": [...], "answer"?: ...}`: held-out reverse KL, plus greedy accuracy for rows with an answer), `mcqa` (pool-row JSONL: letter accuracy) or `agent_traces` (recorded agent conversations, JSONL or parquet: the student regenerates their assistant turns; see the distillation guide). An `agent_traces` run also takes `messages` sources, as one-turn traces. |
| `path` | str | `""` | Prompt file. Required. |
| `weight` | float | `1.0` | Sampling weight among the sources. |
| `teacher` | str | `""` | Teacher of this source's prompts (empty = the first teacher). |
| `topic_field` | str | `""` | Row field holding a topic (e.g. `domain`), for `topic_teachers`. |
| `topic_teachers` | dict | `{}` | `{teacher: [topics]}`: rows whose topic is listed go to that teacher, the others to `teacher`. A topic may be listed under one teacher only. |
| `privileged_field` | str | `""` | messages: a row field only the teacher sees (OPSD), placed by `privileged_template`; rows without it are ordinary rows. |
| `privileged_template` | str | `{content}\n\n{privileged}` | Where the privileged text goes. Placeholders: `{content}` (the rewritten turn), `{privileged}` (the field, required), `{question}` (the last user turn), `{system}` (the system turn). |
| `privileged_role` | str | `user` | `user` (rewrite the last user turn) or `system` (rewrite or create the system turn). |
| `privileged_views` | list | `[]` | Several kinds of privileged context instead of the three options above: `[{name, template, role, field, weight, tools, tools_field}]`. `tools: drop` / `tools_field: <row field>` change the tool schemas the teacher's prompt lists (no template needed); a view must change the text or the tools. A view with a `field` applies to rows that fill it; one without builds the teacher's turn from the conversation, e.g. a re-reading prompt (RE2, arXiv:2309.06275): `{content}\n\nRead the question again: {question}`. One applicable view per rollout, drawn by weight; logged as `privileged/<name>`. See [Privileged context](../guides/distillation.md#privileged-context-on-policy-self-distillation). |
| `privileged_template_field` | str | `""` | A row field with the row's own template, used instead of the view's where non-empty; checked at load. |
| `sampling_mix` | list | `[]` | `messages` sources: a sampling mixture drawn per rollout, `[{weight, temperature, top_p, top_k, presence_penalty}, ...]` (missing keys: weight 1, `rollout.temperature`, no truncation, no penalty), e.g. part of the rollouts at the deployment sampling. `full_rkl`, `topk_kl` and `rs_kd` stay exact; `sampled_rkl` and `xtok` need the student's own sampling. Empty = `rollout.temperature`. |
| `chat_template_kwargs` | dict | `{}` | Chat-template arguments for this source over `model.chat_template_kwargs` (e.g. `{enable_thinking: true}`). `messages` rows: a row's own kwargs win. `agent_traces` runs: every row of the source renders with them; a `messages` row that disagrees is an error. |
| `messages_field` / `tools_field` | str | `messages` / `tools` | agent_traces: the columns holding the conversation and the tool schemas (lists or JSON strings). |
| `think_tags` | list | `[]` | Delimiters of reasoning written inside the assistant content (empty = the student template's own, else `<think>` / `</think>`); as `data.think_tags` in `pgs train`. |
| `branches_per_trace` | int | `8` | agent_traces: assistant turns regenerated per sampled trace (0 = all). |
| `onset_branches` | int | `0` | agent_traces: extra regenerated turns per trace starting mid-turn where a recorded assistant turn begins to repeat earlier assistant text (`opd.traces.repetition_runs`; for the student's own episodes). Needs `loss.trace_branch_weight > 0`. 0 = off. |
| `onset_kd_tokens` | int | `-1` | agent_traces, with `trace_kd_weight`: recorded-turn distillation keeps this many tokens of each repetitive run (-1 = all). |
| `onset_ngram` / `onset_window` / `onset_threshold` / `onset_common` | int / int / float / float | `6` / `32` / `0.75` / `0.5` | The repetition scan: n-gram length, window, share of repeated tokens that starts a run, share of earlier turns above which an n-gram is scaffolding. |
| `error_patterns` | list | `[]` | agent_traces: regular expressions (`re.search`) on the observations answering an assistant turn (messages up to the next assistant turn with a role in `error_roles`); a match marks the turn's tool call as failed (`opd.traces.FailedTurns`). |
| `error_roles` | list | `[tool]` | agent_traces: roles of the observation messages `error_patterns` and `error_field` read. |
| `error_field` | str | `""` | agent_traces: a per-message key marking an error when truthy, on the assistant turn or its observations. |
| `error_invalid_calls` | bool | `false` | agent_traces: a call to a tool the trace does not declare, or with arguments that are not a JSON object, marks a failed turn. |
| `error_weight` | float | `1.0` | agent_traces: loss weight of a failed turn's tokens, regenerated and recorded (weights renormalized over the batch). Needs a failure signal above. |
| `first_error_weight` | float | `1.0` | agent_traces: loss weight of the first failed turn of a failed episode (replaces `error_weight` there). |
| `success_field` | str | `""` | agent_traces: row field telling whether the episode succeeded (falsy or <= 0 = failed); `first_error_weight` applies to failed episodes only. Empty = every episode. |
| `error_branches` | int | `0` | agent_traces: extra regenerated turns per trace at failed turns, the first one first. |
| `cutoff_logp` | float | `0.0` | agent_traces: teacher-reliability cutoff (`opd.traces.TeacherCutoff`, after STRIDE, arXiv:2609.14636): supervision stops after the first recorded turn where a statistic of the per-turn mean teacher log-probs falls below this (< 0; 0 = off). Training only. |
| `cutoff_window` | int | `0` | 0: the statistic is the sum of the per-turn means from the first turn (STRIDE's); W >= 1: their mean over the last W turns. |
| `cutoff_tokens` | int | `0` | Each turn's mean covers its first this many tokens (0 = all). |
| `cutoff_weight` | float | `0.0` | Loss weight of the turns after the cutoff, recorded and regenerated (0 = dropped; < 1). |
| `max_context` | int | `32768` | agent_traces: longest context (tokens) a regenerated turn may have; later turns are not sampled. |
| `max_new_tokens` | int | `512` | Completion budget (mcqa: fast-template prompts). |
| `dev_size` | int | `200` | Held-out rows split off `path` (deterministic, hash-ranked, unique). |
| `dev_path` | str | `""` | A separate held-out file instead (e.g. a benchmark's test split). |
| `system_message` | str | `""` | mcqa: system message (empty = library default). |
| `fast_template` / `cot_template` | str | `""` | mcqa: prompt templates; put the benchmark's verbatim template here. Placeholders `{question}`/`{options}` required, `{topic}`/`{merged_letters}` optional; validated at startup. |
| `shots_path` | str | `""` | mcqa: the benchmark's official few-shot file. |
| `p_reference_shots` / `p_pool_shots` | float | `0.5` / `0.25` | mcqa: probability of the official shots / of 1–k random pool shots; the remainder is zero-shot. |
| `pool_shots_max_k` | int | `5` | mcqa: max k for the pool-shot regime. |
| `cot_fraction` | float | `0.0` | mcqa: fraction of prompts rendered with the CoT template. |
| `cot_max_new_tokens` | int | `300` | mcqa: completion budget of CoT prompts. |

### rollout

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `backend` | str | `hf` | `hf` (the trainer's `generate`), `vllm` (in-process vLLM on the student's GPU, asleep while the trainer trains), `vllm_server` (a vLLM server fed weights over CUDA IPC; experimental), `sglang` (in-process SGLang engine, asleep while the trainer trains) or `sglang_server` (an SGLang server on this GPU or at `url`). See [Rollout engines](../guides/rl.md#rollout-engines-vllm-or-sglang). |
| `batch_prompts` | int | `32` | Prompts per optimizer step. |
| `group_size` | int | `1` | Rollouts per prompt. |
| `temperature` | float | `1.0` | Sampling temperature (the losses compare the teacher with the temperature-scaled student). |
| `max_staleness` | int | `0` | Policy versions a batch may lag behind the weights it trains. 0 = on-policy; ≥ 1 generates the next batch while the trainer trains (vllm backends). |
| `micro_seqs` | int | `64` | hf: sequences per `generate()` call. |
| `gpu_memory_utilization` | float | `0.3` | vllm: GPU fraction for the engine's weights and KV cache. |
| `max_model_len` | int | `4096` | vllm: prompt + completion tokens. |
| `max_num_seqs` | int | `0` | vllm: sequences decoded concurrently (0 = every sequence a step generates, at least 256). |
| `prefix_caching` | bool | `false` | vllm: automatic prefix caching. For agent traces: every turn of a trace reuses the trace's one prefill (Qwen3.5 hybrids included). |
| `enforce_eager` | bool | `false` | vllm: no CUDA graphs. |
| `sleep` | bool | `true` | vllm, `max_staleness: 0`: release the engine's weights and KV cache while the trainer trains. `false` keeps it resident (no wake-up each step) when its `gpu_memory_utilization` fits beside training. |
| `url` | str | `""` | vllm_server: a running server (started with `--weight-transfer-config '{"backend": "ipc"}'` on the trainer's GPU); sglang_server: a running SGLang server (started with `--skip-tokenizer-init`). |
| `sglang_args` | dict | `{}` | sglang backends: extra SGLang engine arguments (ServerArgs fields); those the options here set are refused. |
| `weight_sync` | str | `auto` | sglang_server: `tensor`, `distributed` or `disk`, as in `pgs rl`. |
| `weight_sync_dir` | str | `""` | `weight_sync: disk`: default `<output_dir>/rollout_weights`. |
| `weight_bucket_mb` | int | `512` | sglang backends: bf16 weights per update call. |

### loss

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `top_k` | int | `8` | Teacher top-k for `topk_kl` and the xtok dense term. |
| `beta` | float | `1.0` | `topk_kl` and dense term: weight of the reverse KL (1 − beta: forward KL). |
| `is_low` / `is_high` | float | `0.5` / `2.0` | `sampled_rkl`/`xtok`: tokens whose importance ratio to the rollout policy falls outside the range get no gradient (ICE-POP). |
| `length_norm` | bool | `false` | Mean per sequence, then over sequences, instead of per token over the batch. |
| `xtok_spread` | str | `chunk` | `chunk`: every token of a chunk gets the chunk's advantage. `proportional`: token $t$ gets $A_c \log p(t) / \log p(c)$, its share of the chunk $c$'s advantage $A_c$. |
| `xtok_dense_weight` | float | `0.0` | Weight of a top-k KL at chunks of exactly one token on each side. |
| `mask_whitespace` | bool | `true` | xtok: no loss on whitespace-only chunks. |
| `trace_kd_weight` | float | `0.0` | agent_traces: weight of distillation on the recorded assistant turns inside each trace (off-policy, from the teacher pass the regenerated turns need anyway). |
| `trace_branch_weight` | float | `1.0` | agent_traces: weight of distillation on the regenerated turns. 0 = no rollouts: distillation on the recorded turns only (with `trace_kd_weight > 0`). |
| `rs_rounds` | int | `50` | rs_kd: tokens drawn from the teacher's distribution per position. |
| `rs_temperature` | float | `1.0` | rs_kd: the draws' proposal is the teacher's distribution raised to this power; importance weights correct for it. |
| `token_weighting` | str | `none` | Which completion tokens the loss weighs, for every loss: `none`; `sure`: w = 1 + `sure_alpha` (1 − p), p the student's probability of the sampled token; `entropy`: only the `entropy_keep` fraction of tokens with the highest student entropy in each scoring micro-batch. |
| `sure_alpha` | float | `1.0` | `sure` weighting strength (0 = none). |
| `entropy_keep` | float | `0.2` | `entropy` weighting: fraction of tokens kept. |

### train

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `output_dir` | str | `./runs/opd` | Checkpoints, `opd_config.json` provenance, vLLM server logs. |
| `steps` | int | `1000` | Optimizer steps (one per batch). |
| `learning_rate` | float | `1e-6` | Peak learning rate (no weight decay). |
| `optimizer` | str | `adamw` | `adamw` (fp32 moments), `muon`, `adamw8bit` or `paged_adamw8bit` (bitsandbytes 8-bit moments: room for a large teacher on the same GPU). |
| `muon_ns`, `muon_scale`, `muon_momentum`, `muon_min_dim`, `muon_backend`, `muon_compile` | | as in [`pgs train`](#train) | `optimizer: muon`. |
| `warmup_steps` | int | `20` | Linear warmup. |
| `lr_scheduler` | str | `cosine` | `cosine` or `constant`. |
| `max_grad_norm` | float | `1.0` | Gradient clipping. |
| `seed` | int | `0` | Prompt sampling and vLLM seed. |
| `score_micro_seqs` | int | `16` | Sequences per scoring forward (student and teacher); gradient accumulation keeps the math identical. |
| `packing` | str | `padded` | Layout of a scoring micro-batch for the student's forward / backward and the hf teachers' forward: `padded` (one right-padded row per completion; agent_traces: the chunk-wise tree), `varlen` (one row, the sequences end to end: no padding) or `tree` (one row, the prefix trie: a prompt forwarded once for its `rollout.group_size` completions, a trace's trunk once for its regenerated turns and onset branches; each model packs its own token sequences). Same losses and gradients as `padded` up to floating-point order. Needs sdpa softmax attention and Gated DeltaNet recurrent layers (refused otherwise); `varlen` is refused with agent_traces; vLLM teachers score as before. See the [distillation guide](../guides/distillation.md#packed-scoring-trainpacking). |
| `packing_tokens` | int | `0` | `packing` varlen / tree: packed tokens per micro-batch. 0 = `score_micro_seqs` × the longest sequence of the batch (what a padded micro-batch holds at most); agent_traces: `tree_chunk_size + tree_branch_tokens`. |
| `packing_gather_tokens` | int | `0` | `packing: tree`: K/V rows a micro-batch's attention may gather per layer (every segment reads its whole root-to-segment path). 0 = 8 × the token budget; a group that exceeds it is spread over several micro-batches. |
| `eval_every` | int | `50` | Dev metrics before training, every N steps and at the end (0 = off). |
| `eval_samples` | int | `200` | Dev prompts per source and evaluation. |
| `eval_sampling` | dict | `{}` | Also sample each `messages` source's dev prompts at this sampling (`{temperature, top_p, top_k, presence_penalty}`, e.g. the model's deployment settings) and report `dev_loop` (share of answers that end in a repetition loop or hit the token budget) and `dev_len_deploy`. Empty = off. |
| `save_steps` | int | `0` | Resumable checkpoint (`step_N`: the model in HF format plus optimizer, policy version and random states) every N steps; 0 = only the `final` model export. |
| `keep_checkpoints` | int | `3` | Newest `step_*` dirs kept (0 = keep all; `final` exempt). |
| `tree_chunk_size` | int | `8192` | agent_traces: tokens per chunk of a trace's shared context (activation memory). |
| `tree_branch_tokens` | int | `8192` | agent_traces: padded tokens per batched forward of regenerated turns (0 = one at a time). |
| `tree_min_gap` | int | `1024` | agent_traces: the context is cut at a turn only this far past the previous cut; turns in between re-read the gap in their batched forward (fewer, larger passes; exact). |
| `resume_from` | str\|null | `auto` | `auto`: the newest complete `step_*` checkpoint in `output_dir`, or from scratch when there is none, so re-running the same command continues a run. A `step_*` directory: resume from it. `null` or empty: start from scratch even when checkpoints exist. |
| `stop_at` | int | `0` | Stop after this step (0 = run to `steps`). The LR schedule stays the one of `steps`, so a run can be done in chunks (`stop_at: 50`, then `resume_from: auto` with `stop_at: 100`, …) and follow one schedule; the stop step is evaluated and saved as a resumable `step_<stop_at>`, and `final` is written only at `steps`. |

### logging

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `log_every` | int | `1` | Train-metric cadence. |
| `use_wandb` | bool | `false` | Mirror metrics to wandb; failures degrade to console, never stop the run. |
| `use_trackio` | bool | `false` | Mirror metrics to trackio. |
| `trackers` | list | `[]` | Further metric backends, `module:Class` or `path/to/file.py:Class` ([Observability](../guides/observability.md#your-own-backend)). |
| `metrics_file` | bool | `true` | Append every logged value to `<output_dir>/metrics.jsonl`, with or without a tracker ([Observability](../guides/observability.md#metricsjsonl)). |
| `project` | str | `palingenesis-opd` | Tracker project. |
| `run_name` | str | `""` | Run name (empty = automatic). |
| `dump_trajectories` | int | `0` | Every N steps, write the batch's completions to `<output_dir>/rollouts/` (0 = never); read them with `pgs rollouts`. |
| `dump_groups` | int | `0` | Prompts (with all their rollouts) per dumped batch, drawn at random (0 = all). |
| `dump_content` | bool | `true` | `false`: counts and log-probs only, no prompts or completions. |
| `update_ratio_every` | int | `0` | Every N steps, the size of the update relative to the weights (`update/ratio`, by part of the model), from sampled positions. 0: off. See [Optional measurements](../guides/observability.md#optional-measurements). |
| `dev_kl_per_prompt` | bool | `false` | Score held-out completions one at a time, so that `dev_kl_se` is the error over completions. Slower evaluations, the same training steps. |

---

## Evaluation config (`pgs eval`)

`pgs eval --config eval.yaml` reads its own config (`palingenesis.eval.EvalConfig`), with the same strict loading: unknown options, wrong types and impossible combinations are errors that name the option. Command-line flags and `--section.option value` overrides apply on top. See the [Evaluation guide](../guides/evaluation.md).

```yaml
model: {path: runs/sft/final}
engine: {backend: vllm, max_model_len: 8192, gpu_memory_utilization: 0.9}
run: {k: 4, modes: [plain, think], output_dir: eval/sft}
sampling: {temperature: 0.7, top_p: 0.8, top_k: 20}
tasks:
  - gsm8k                               # a built-in task
  - tasks/store_math.yaml               # a task file (relative to this config or the working directory)
  - {task: mmlu_pro, limit: 2000}       # a task with options changed
  - {name: capitals, dataset: data/capitals.jsonl, prompt: "{{question}}", scorer: exact_match}   # inline
```

### model

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | str | required | The checkpoint: a Hugging Face id or a local path. |
| `stop_tokens` | list | `[]` | Tokens that end a turn besides the template's end-of-turn token and eos. |
| `chat_template_kwargs` | dict | `{}` | Chat template arguments under every mode's own. |

### engine

The rollout engine, with the engine options of the RL config's `rollout` section: `backend` (`vllm`, `sglang`, `hf`), `max_model_len` (8192), `gpu_memory_utilization` (0.9 here: evaluation alone on the GPU), `max_num_seqs`, `enforce_eager`, `prefix_caching`, `kv_cache_dtype`, `quantization`, `vllm_args`, `sglang_args`, `micro_seqs` (hf). Sampling options are not engine options (`sampling:`).

Evaluation defaults differ from RL's: `prefix_caching: true`, `max_num_seqs: 512`, `vllm_args.max_num_batched_tokens: 16384`. Options of the evaluation itself: `replicas` (engines per GPU), `devices` (GPU indices, one engine each; default every visible GPU when there are several), `tensor_parallel_size` (one engine over several GPUs), `speculative_config` (passed to vLLM), `max_logprobs` (32: next-token candidates per loglikelihood request).

### run

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `k` | int | `1` | Samples per item (a task's own `k` wins). |
| `modes` | list | `[default]` | Thinking modes, each a separate result (a task's own `modes` wins). |
| `limit` | int | `0` | Items per task, a fixed-seed sample (0 = the task's own `limit`). |
| `head` | bool | `false` | A limit keeps the first items instead of a fixed-seed sample (lm-eval's `--limit`). |
| `chunk` | int | `512` | Agentic tasks: items with episodes in flight at once. Single-turn tasks are submitted all at once. |
| `template` | str | `chat` | `chat` or `completion` (raw text) for tasks that do not set their own. |
| `num_fewshot` | int | `-1` | lm-eval tasks: few-shot examples (-1 = the task's). |
| `score_workers` | int | `-1` | Scorer processes: -1 automatic (from 256 samples), 0 = threads. |
| `cache_dir` | str | `""` | The generation cache directory (`""` = off in a config; the command line defaults to `~/.cache/palingenesis/eval`). |
| `contamination` | list | `[]` | Training data files or directories checked for n-gram overlap with the prompts. |
| `contamination_ngram` | int | `13` | Words per n-gram. |
| `output_dir` | str | `eval_results` | Where the result files go. |
| `save_samples` | bool | `true` | Write `<task>.<mode>.samples.jsonl`. |
| `resume` | bool | `false` | Keep the items already in the result files. |
| `resamples` | int | `10000` | Bootstrap resamples. |
| `confidence` | float | `0.95` | Interval level. |
| `seed` | int | `0` | The engine's and the bootstrap's seed. |

### sampling

Defaults for every task and mode; a task's `sampling:`, a mode's and the command line override them option by option.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `temperature` | float\|null | `null` | 0 = greedy. Unset everywhere: the model's `generation_config.json` (with its `top_p` / `top_k`); without one, 0 at k = 1 and 1 at k > 1. |
| `top_p` | float\|null | `null` | Nucleus sampling (1 = off). |
| `top_k` | int\|null | `null` | 0 = off. |
| `presence_penalty` | float\|null | `null` | 0 = off. |
| `max_tokens` | int\|null | `null` | Generated tokens per assistant turn, thinking included (2048). |
| `max_completion_tokens` | int\|null | `null` | Generated tokens of a whole episode (agentic tasks; default `max_tokens` × `env.max_turns`). |
| `stop` | list\|null | `null` | Stop strings: the completion is cut at the first one (completion-style prompts). |

### modes

Built in: `default` (`{}`), `plain` (`{enable_thinking: false}`), `think` (`{enable_thinking: true}`). Others, or these with their own sampling: `modes: {<name>: {chat_template_kwargs: {...}, sampling: {...}}}`.

### Task options

A task YAML file, or an entry of `tasks:` (`{task: <name or file>, ...}` changes options of an existing task). The
built-in tasks are the files of `configs/eval/` (`pgs eval --list`).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `name` | str | file name | Names the result files (letters, digits, `_`, `-`). |
| `description` | str | `""` | Shown by `pgs eval --list`. |
| `version` | str | `""` | Version of the task definition: part of the result cache key and of the report. |
| `dataset` | str | required | A Hugging Face dataset id, or a local `.jsonl` / `.json` / `.parquet` file. |
| `subset`, `split`, `revision` | str | `""`, `test`, `""` | The Hub dataset's configuration, split and revision. |
| `subsets` | list | `[]` | Several dataset configurations as one task (column `subset`). |
| `data_files` | str | `""` | One file of a Hub dataset repository (or of a local directory) instead of the dataset's loader. |
| `join` | dict | `{}` | `{data_files: <second file>, key: <column>}`: columns of a second file, matched by the key. |
| `limit`, `sample_seed` | int | `0`, `0` | At most `limit` items: a fixed-seed sample kept in file order (0 = all). |
| `fields` | dict | `{}` | Columns computed from the dataset's: a column name, or `{from / template / value, json, regex, group, replace, strip, map, choices, letter, tools, default}`. |
| `id_field` | str | `""` | The item's id column (default: its row number). Ids are `<task>/<value>` and must be unique. |
| `cluster_field` | str | `""` | Items with equal values are resampled together (not independent). |
| `category_field` | str | `""` | A column the report breaks scores down by (subject, difficulty, language). |
| `prompt` / `messages` / `prompt_field` | str / list / str | `""` | One user turn, a chat, or a column holding either; `{{name}}` placeholders in the first two. |
| `system_prompt` | str | `""` | Prepended when the chat has no system message. |
| `template` | str | `""` | `chat` (through the model's chat template) or `completion` (raw text a base model continues). Empty: `run.template`. |
| `output` | str | `generate` | `generate` (completions are sampled and scored) or `choices` (log-likelihood multiple choice: each row's continuations are scored after its prompt, no text is generated; needs the `vllm` or `hf` backend). |
| `choices_field`, `gold_field`, `target_delimiter` | str | `choices`, `gold`, `" "` | `output: choices`: the column of continuation strings, the column with the correct one's index, and the text between the prompt and a choice. |
| `scorer`, `scorer_args` | str, dict | `""`, `{}` | `exact_match`, `numeric`, `mcq`, `regex_match`, `json_schema`, `function_call`, `ifeval`, an RL reward (`math`, `code`, `judge`, ...) or `module:function`, and its arguments. |
| `rewards` | dict | `{}` | Instead of `scorer`: several weighted rewards, `{name: {fn, weight, args}}` as in an RL config. |
| `threshold` | float | `0.5` | A sample passes at or above this score (pass@k). |
| `judge_validation` | dict | `{}` | For LLM judges: `{file, label_field, threshold, min_agreement, min_examples}` or `{skip: true}`. |
| `k` | int | `0` | Samples per item (0 = the run's). |
| `modes` | list | `[]` | Thinking modes (empty = the run's). |
| `sampling` | dict | `{}` | Sampling options of this task. |
| `env`, `sandbox` | dict | `{}` | Agentic tasks: the RL config's `env` (`type`, `args`, `tools`, `max_turns`, `max_concurrent`, `tool_timeout`, ...) and `sandbox` sections. |
| `lmeval` | dict | `{}` | Set by the loader for a task file of lm-evaluation-harness (its parsed YAML); not written by hand. |

---

## CLI overrides

`pgs train`, `pgs rl`, `pgs distill`, `pgs distill-score` and `pgs eval` apply `--section.option value` (or
`--section.option=value`) after the config file is loaded. An option without a value, an unknown option and any other
argument are errors:

```bash
pgs train --config base.yaml \
    --train.learning_rate 1e-5 \
    --train.epochs 3 \
    --data.packing true \
    --plugins.deft true
```

Mapping options take nested keys: `--distill.teachers.big.placement shard`, `--teachers.<name>.<option>`,
`--rewards.<name>.weight 0.5`.
