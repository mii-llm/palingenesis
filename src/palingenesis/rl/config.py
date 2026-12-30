"""RL configuration — typed sections, YAML + CLI overrides, strict validation.

    config = RLConfig.from_yaml("configs/rl_math.yaml")
    pgs rl --config configs/rl_math.yaml --train.learning_rate 2e-6 --rollout.group_size 16

Rewards are a named mapping (``rewards: {name: {fn, weight, args}}``); each name is
logged separately. Everything else is a fixed section. Unknown options are errors,
and options that would do nothing in the selected mode are rejected up front.
"""

import dataclasses
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from palingenesis.cmr import CMRConfig
from palingenesis.config import MoEConfig
from palingenesis.config_base import ConfigBase
from palingenesis.errors import PalingenesisError
from palingenesis.eval.config import EvalTasksConfig
from palingenesis.hooks import PolicyPluginsConfig

LOSSES = ("masked_is", "cispo", "aspo", "icepop", "gspo", "ipo", "reinforce", "decoupled")
BASELINES = ("mean", "leave_one_out", "cips")
ADVANTAGE_STD = ("batch", "group", "none", "role", "family")
AGGREGATIONS = ("prompt", "token", "constant", "sqrt_prompt")
TRUNCATION = ("score", "mask")
ROLLOUT_BACKENDS = ("hf", "vllm", "vllm_server", "sglang", "sglang_server", "remote")
ENV_TYPES = ("single_turn", "tools")  # or "module:Class" / "path/to/file.py:Class"
TOOL_PARSERS = ("auto", "hermes", "xml")
SANDBOX_BACKENDS = ("docker", "agent_sandbox", "subprocess")
SSM_STATE_DTYPES = ("float32", "bfloat16", "auto")
PACKING_MODES = ("padded", "varlen", "tree")  # train.packing (palingenesis.tree_packing)
SCORE_CENTERING = ("off", "topk")
MAX_TOP_K = 1024
# Candidates the engine returns beyond rollout.top_k: vLLM keeps every token tied with the k-th logit in the
# support, so it can hold more than top_k tokens; a token whose support fills all the candidates may miss some
# and is left out of the loss (logged as sampling/support_incomplete). SGLang reports its support as ids (at most
# top_k tokens, see opd.sglang_rollout.candidates_from_output): the slack is never filled there.
CANDIDATE_SLACK = 8


@dataclass(slots=True)
class RLModelConfig:
    # The policy to train (a Hugging Face id or local path). No default on purpose.
    policy: str = ""
    # Extra apply_chat_template arguments, e.g. {enable_thinking: false}.
    chat_template_kwargs: dict = field(default_factory=dict)
    # Tokens that end a turn besides the template's end-of-turn token and eos.
    stop_tokens: list = field(default_factory=list)
    # Activation checkpointing: "none", "selective" (keep matmul outputs, recompute the cheap
    # ops: most of the memory for a few % compute), "full" (recompute every layer) or "auto"
    # ("full" with train.cpu_offload, which asks for the smallest footprint; otherwise "none").
    gradient_checkpointing: str = "auto"
    # Liger's fused kernels (RMSNorm, SwiGLU, RoPE, ...) in the policy, on CUDA.
    use_liger_kernel: bool = True
    # Compile each transformer layer in place with dynamic=True for variable rollout lengths.
    # Takes precedence over use_liger_kernel (inductor fuses the same ops). Off by default.
    compile: bool = False
    # Sequence-tiled MLP for long rollouts: 0 = off, -1 = auto (~256 MiB/tile), >0 = tile tokens.
    tiled_mlp: int = 0
    # The gated RMSNorm of linear-attention layers (Qwen3.5, Qwen3-Next, OLMo hybrid) computed in fp32 and rounded
    # once, as vLLM's RMSNormGated and flash-linear-attention's fused kernel do. transformers' pure-torch fallback
    # (used without flash-linear-attention) rounds to bf16 after the norm, after the weight and after the gate.
    match_vllm_norm: bool = True
    # Images (palingenesis.multimodal, Qwen-VL family): load the policy in its multimodal architecture.
    # Prompts may carry image parts and tools may return images (rl.env.ToolOutput). The vision tower
    # and the projector are frozen unless trained here. min_pixels / max_pixels bound the image
    # processor's resize (0: the checkpoint's); the rollout engine must use the same bounds.
    multimodal: bool = False
    train_vision_tower: bool = False
    train_projector: bool = False
    min_pixels: int = 0
    max_pixels: int = 0


@dataclass(slots=True)
class RLDataConfig:
    # JSONL / JSON / parquet path, or a Hugging Face dataset id. Every column reaches the
    # reward functions and the environment's reset().
    dataset: str = ""
    split: str = "train"
    # The rows' format: "chat" (palingenesis rows), "nemo_gym" (NeMo Gym / Nemotron-RL rows with
    # responses_create_params), or "auto" (detected). See palingenesis.rl.formats.
    format: str = "auto"
    # The column holding the prompt: a chat (list of messages) or a string (one user
    # turn). Empty = the first of messages, prompt, question, problem.
    prompt_field: str = ""
    # Prepended as a system message when the row has none.
    system_prompt: str = ""
    # A column with the row's own tool schemas (OpenAI or Responses-API form), used when the
    # environment defines none: e.g. function-calling data scored on the calls themselves.
    tools_field: str = "tools"
    # Held-out rows: `eval_dataset` (with `eval_split`), else `eval_size` rows split off
    # `dataset` (deterministic by content).
    eval_dataset: str = ""
    eval_split: str = "test"
    eval_size: int = 0
    # Rows whose rendered prompt is longer are dropped (0 = keep all that fit the context).
    max_prompt_tokens: int = 0
    # Retire a prompt once a group's mean reward reaches this (0 = never). With a 0/1
    # reward, 0.9 retires prompts the policy has learned (ScaleRL's no-positive-resampling).
    retire_above: float = 0.0
    # Retry queue (0 = off; PromptSampler). Delays count policy versions (training steps), not draws: a training group
    # with no success brings its row back `revisit_after_steps` versions later, up to `revisit_max_failed` times over the
    # run; a partly solved one after `revisit_partial_after_steps` (-1 = half the delay, at least 1), up to
    # `revisit_max_partial` times; a share >= `revisit_partial_max_share` (7/8) or a solved group is not queued. Success
    # is the raw task reward (before group shaping and the overlong penalty) >= success_threshold; groups whose verifier
    # failed are not judged. A row is never served twice at the same version (the cooldown, both paths).
    revisit_after_steps: int = 0
    revisit_partial_after_steps: int = -1
    revisit_max_failed: int = 1
    revisit_max_partial: int = 3
    revisit_partial_max_share: float = 0.875
    revisit_share: float = 0.5  # at most this share of draws are revisits (fresh rows keep flowing)
    # Rollout outcome metrics (pipeline._outcome_stats): a rollout counts as a success at or above this reward
    # (pass@1 / pass@G), and metrics_key (dotted row paths, first present wins, e.g. ["vtask.vtype", "task"]) splits
    # them per family as family/<name>/... (empty: global only).
    success_threshold: float = 0.5
    metrics_key: list = field(default_factory=list)
    seed: int = 0


@dataclass(slots=True)
class RLRolloutConfig:
    # "hf": the trainer's model.generate (no dependency, slow; tests and debugging).
    # "vllm": an in-process vLLM engine on the policy's GPU (sleeps while training).
    # "vllm_server": a separate vLLM server fed weights over CUDA IPC.
    # "sglang": an in-process SGLang engine on the policy's GPU (sleeps while training), "sglang_server": a separate
    # SGLang server, on this GPU or (rollout.url) another one; see the RL guide's backend table.
    backend: str = "vllm"
    batch_prompts: int = 32  # groups per optimizer step
    group_size: int = 8  # rollouts per prompt
    temperature: float = 1.0
    # Truncated sampling: nucleus top_p (1 = off) and top_k (0 = off). The sampler then draws from the policy
    # renormalised over its support (the tokens top-k / top-p keep), and the trainer renormalises over the same support
    # so the importance ratios stay exact: the engine returns the support of every sampled token (the top_k + 8 most
    # likely tokens' processed log-probs, finite ones). top_p needs top_k (it bounds the support the engine returns);
    # each candidate costs 4 bytes of ids and 4 of log-probs per sampled token, and vLLM's per-token log-prob output,
    # so keep top_k small (Qwen3's recommended 20). Off: plain temperature, as before.
    top_p: float = 1.0
    top_k: int = 0
    max_new_tokens: int = 2048  # per assistant turn
    # Tokens the policy may generate over a whole trajectory, all turns (0 = max_new_tokens).
    max_completion_tokens: int = 0
    # Policy versions a batch may lag behind the weights it trains (0 = on-policy).
    # > 0 overlaps rollouts (and environment/reward latency) with training.
    max_staleness: int = 0
    # What happens to rollouts older than max_staleness when they reach the trainer. "drop": a group with a turn
    # sampled more than max_staleness versions ago is dropped whole (stale_groups_dropped). "mask": the group trains
    # while one of its rollouts ended within the bound, and only the tokens sampled by too old a version leave the
    # loss (policy/stale_masked): long episodes that span several updates are kept instead of selected against.
    stale: str = "drop"
    # Generations in flight when new weights reach the engine (max_staleness > 0). "continue": they go on under the
    # new weights; each turn is tagged with the oldest version that sampled any of it. "tag": the same, with the
    # version of every token recorded (the engine streams token deltas): staleness, rollout.stale mask and the
    # current / stale mismatch statistics are then per token. "resume": the generation is aborted at the update and
    # continued from its tokens so far as a new request, so the rest is sampled by one policy on a context it
    # prefilled itself (one more prefill per update and generation; per-token versions). Every sampled token keeps
    # the log-prob of the weights that sampled it, so the importance ratio is exact per token in all three. Backends
    # vllm and remote (workers started with --inflight); the others continue.
    inflight: str = "continue"
    # When new weights reach the engine (max_staleness > 0). "batch": when the producer starts the next batch.
    # "publish": as soon as the trainer has stepped (colocated engines: between two engine steps; remote: staged and
    # sent at once), so rollouts in flight and the rest of the batch being collected sample newer weights. With
    # FSDP the trainer already pushes when it has stepped, but waits for the batch being collected to end first;
    # "publish" loads between two engine steps instead, so training never waits for rollouts.
    sync: str = "batch"
    # Dynamic sampling: groups whose rewards are all equal carry no gradient; draw more
    # prompts until batch_prompts informative groups are collected, at most this many
    # extra prompts per batch, as a multiple of batch_prompts (0 = never refill).
    max_refill: float = 2.0
    # Partial-rollout straggler carry-over (max_staleness > 0): once the batch's launch budget is spent and at least
    # one informative group is already kept, stop waiting when at most this many groups remain in flight, letting those
    # slowest stragglers continue across the training step into the next batch instead of draining the engine tail.
    # 0 = off (drain all in-flight groups when the batch is still below batch_prompts).
    straggler_carry: int = 0
    # Think-skip exploration (AdaptThink, 2505.13417): on rows in thinking mode whose generation prompt opens the think
    # block, this fraction of each training group starts with think_skip_prefix forced (an immediately closed think), so
    # the decision to skip thinking is sampled and the reward can reinforce it where skipping is as good. The forced
    # closing token is trained with behaviour log-prob log(think_skip) (importance sampling, capped by is_cap and the
    # clip); the rest of the prefix is context. First assistant turn only. 0 = off.
    think_skip: float = 0.0
    think_skip_prefix: str = "</think>\n\n"
    # Stop resampling, outside training only (evaluation, run_episodes): when an environment episode's turn ends without
    # a tool call (the model would stop), sample that turn again up to this many times and keep the first sample that
    # calls a tool; the episode stops only if every sample stops. Measures how many failed episodes ended on a sampling
    # draw and collects episodes that continued past such a stop, for verified recovery data. The discarded samples are
    # kept in trajectory.info["stop_resamples"]. Refused in a training config (a sample conditioned on calling biases
    # the policy ratios, and the run's evaluations would change); never applied to training rollouts. 0 = off.
    stop_resample: int = 0
    # vllm
    gpu_memory_utilization: float = 0.3
    max_model_len: int = 8192  # prompt + completion tokens of a trajectory
    enforce_eager: bool = False
    prefix_caching: bool = True  # a group's rollouts share their prompt's prefill
    sleep: bool = True  # release the engine's memory while training (max_staleness 0)
    max_num_seqs: int = 0  # concurrent sequences (0 = batch_prompts x group_size, >= 256)
    url: str = ""  # vllm_server: a running server (empty = launch one)
    # vllm: FP8 rollouts ("fp8") trade sampler precision for speed; the importance weights and
    # the sequence mask absorb the mismatch (watch policy/abs_ratio_dev). Empty = bf16.
    kv_cache_dtype: str = ""
    quantization: str = ""
    # vllm: compute the logits (and so the sampler's log-probs) in fp32, as the trainer does, instead of rounding them
    # to bf16: bf16 GEMM with fp32 output (vLLM's head_dtype, vLLM >= 0.26). Costs an fp32 [sequences, vocab] buffer.
    fp32_head: bool = False
    # vllm: dtype of the recurrent (SSM / linear-attention) state of hybrid models, kept between decoding steps:
    # "float32" (the trainer's chunked kernels keep it in fp32), "bfloat16" (less memory, more sampler/trainer
    # mismatch on recurrent layers) or "auto" (vLLM's choice: the model config's mamba_ssm_dtype, else the model
    # dtype). Other models ignore it.
    ssm_state_dtype: str = "float32"
    # Extra vllm.LLM arguments for the colocated engine, e.g. {max_num_batched_tokens: 2048}
    # (smaller prefill chunks: decoding sequences wait less behind new prompts) or
    # {speculative_config: {method: ngram, num_speculative_tokens: 4, prompt_lookup_max: 4}}.
    vllm_args: dict = field(default_factory=dict)
    # sglang / sglang_server: extra SGLang engine arguments (ServerArgs fields), e.g. {attention_backend: fa3},
    # {enable_deterministic_inference: true} or {rl_on_policy_target: fsdp}. Those the options above set are refused.
    sglang_args: dict = field(default_factory=dict)
    # sglang_server: how the weights reach the server after each step. "tensor": CUDA IPC handles (the server on
    # this GPU); "distributed": NCCL broadcast from the trainer (a server at rollout.url on another GPU or node);
    # "disk": a safetensors checkpoint in weight_sync_dir (a file system the server reads too; default
    # <output_dir>/rollout_weights). "auto": tensor for a server the trainer launches, distributed with rollout.url.
    weight_sync: str = "auto"
    weight_sync_dir: str = ""
    weight_bucket_mb: int = 512  # sglang backends: weights sent per update call (bf16 copies of this size)
    micro_seqs: int = 64  # hf: sequences per generate() call
    # MoE policies: train each token through the experts the rollout engine routed it to (the engine returns them:
    # vLLM's enable_return_routed_experts; the hf backend records them), with gate values from the trainer's own
    # router. Without it, the engine and the trainer pick different experts for a share of the tokens, which adds
    # noise to every importance ratio. "off" (default until the vLLM path has run end to end on a GPU); "auto": on
    # for MoE policies; "on": an error if the policy has no MoE layers. The vLLM backends need rollout.prefix_caching.
    routing_replay: str = "off"
    # remote (palingenesis.rl.pool): the rollout engines are other processes, on other GPUs or nodes, each started
    # with `python -m palingenesis.rl.pool.worker`. `engines`: their "host:port" addresses; under torchrun rank r
    # generates with engines[r::ranks] and rank 0 sends the weights to all of them. A weight update returns as soon
    # as the weights are staged in host memory: they travel while the trainer steps, each engine applies them when
    # they have arrived whole and tags what it samples with its version, and max_staleness decides what is trained
    # (max_staleness 0: the update waits for the engines; every rank for its own). `push`: what travels. "full":
    # every weight. "fold" (lora): the adapters' factors, folded into the base by each engine. "native" (lora, not
    # dora): the adapters as named LoRA adapters of the engine (vLLM's LoRA serving; several roles' adapters, and
    # the bare base, in one engine). "auto": full without lora, native with roles that have their own adapter or
    # play the frozen base (partner: base), else fold. The first fold or native update also sends the frozen base.
    # A worker that goes away ends the run at the next update unless rollout.min_engines lets it go on (below).
    engines: list = field(default_factory=list)
    push: str = "auto"
    # remote, how full weights travel and how a push is made safe:
    # push_link "tcp" (from pinned host memory, the default), "nccl" (GPU to GPU over a two-rank NCCL group per
    # engine, in buckets of push_bucket_mb; falls back to tcp for an engine whose link fails) or "gloo" (the same
    # protocol on CPU tensors: tests). push_verify: every push carries checksums; an engine applies it only when all
    # of it arrived intact, and if applying fails half-way it restores the weights it had (or, on its first push,
    # tags what it samples as untrainable): never a half-updated engine. Always on with nccl / gloo.
    # push_dtype "bfloat16": float weights are cast on the trainer's device before they are staged (half the bytes
    # of float32 masters; the engines compute in bf16 anyway). "": as the trainer holds them.
    push_link: str = "tcp"
    push_bucket_mb: int = 512
    push_verify: bool = False
    push_dtype: str = ""
    # remote, losing an engine. 0: the run ends at the next weight update (restart the worker, resume). n > 0: the
    # run goes on while at least n engines are alive: the lost engine's requests are sent again to the others (as
    # always), it gets no more pushes, and every reconnect_s seconds the trainer tries its address again: a
    # restarted worker rejoins after a full push (until then nothing it samples is trained).
    min_engines: int = 0
    reconnect_s: float = 10.0
    # Hint bootstrapping for zero-pass groups: when a training group achieves 0 successes and `row[hint_field]` is
    # non-empty, run `hint_rollouts` guided episodes with `hint_template` appended to the user turn (token-in =
    # token-out on the hinted context) and replace failed rollouts with any rescued passing ones. Empty = off.
    hint_field: str = ""
    hint_template: str = "Hint: {hint}"
    hint_rollouts: int = 1
    # Automatic reasoning-effort escalation for zero-pass groups: when every unaided rollout fails on a row whose
    # chat_template_kwargs sets reasoning_effort to a lower tier (none/low/medium) or enable_thinking=False, retry
    # `effort_escalation_rollouts` episodes at the next higher tier (none->medium, low->high, medium->max) inside
    # the same harness profile, replacing failed slots with any rescued passing trajectories.
    effort_escalation: bool = False
    effort_escalation_rollouts: int = 3
    # Mid-episode forking / Tree-GRPO (multi-turn environments): when a training episode hits a tool error
    # (`branch_at_error`) or enters an action loop (`branch_at_loop`) after >= 1 turn, replay the prefix up to the
    # offending turn (the earlier of the two if both are enabled) and fork `branch_size` sibling continuations sharing
    # that exact prefix (collapsing prefix prefill automatically with `train.packing: tree`). 0 = off.
    branch_at_error: bool = False
    branch_at_loop: bool = False
    branch_max_forks: int = 1
    branch_size: int = 4
    # Annealed grammar/schema-guided rollout warmup: when a row carries `guided_schema_field` (a JSON Schema dict or
    # regex string) and the policy version is below `guided_steps`, apply guided decoding with linearly decaying
    # probability `1 - version / guided_steps` so small models skip early syntax thrashing. 0 = off.
    guided_steps: int = 0
    guided_schema_field: str = ""
    # How many generation requests a vLLM server (backend vllm_server) or each engine worker (remote) gets at once.
    # "fixed": every request as soon as a rollout asks for it (the engine queues and preempts by itself). "kv": a cap
    # on the requests in flight per engine, started at the engine's KV-cache tokens / max_model_len and moved with
    # its load, polled every concurrency_poll_s seconds (palingenesis.rl.concurrency, after TRL's AsyncGRPOTrainer):
    # cut by 30% when its KV-cache usage passes kv_usage_high (or requests wait in its queue, or it preempts), raised
    # while usage stays under kv_usage_low with nothing waiting and the cap was reached (to what the finished
    # requests' lengths say fits, then by 25%, 50% under half of kv_usage_low). Kept in [concurrency_min,
    # concurrency_max]; concurrency_max 0 = rollout.max_num_seqs, or what one step generates at once (>= 256).
    # Remote workers report their load when their engine can (the vLLM worker does; others keep the starting cap).
    concurrency: str = "fixed"
    concurrency_min: int = 4
    concurrency_max: int = 0
    kv_usage_low: float = 0.6
    kv_usage_high: float = 0.8
    concurrency_poll_s: float = 5.0
    # kv: the context tokens (prompt and completion) a request is expected to hold when it ends. 0 = unknown: the
    # cap starts at KV-cache tokens / max_model_len, the worst case, and is raised once requests have finished and
    # their lengths are known. Set it when requests end far below max_model_len: the cap then starts at
    # kv_usage_high x KV-cache tokens / this.
    concurrency_request_tokens: int = 0
    # DUET-style rollout allocation (inspired by arXiv:2605.08441; early stopping is not included): uses the spread
    # of rewards (within-prompt reward std EMA) to allocate rollouts in [duet_min_group, duet_max_group], calibrated
    # once per batch toward group_size across tracked prompts. Unseen prompts get group_size; zero-variance prompts
    # stay at duet_min_group (except retry-queue revisits of fully failed prompts, which get at least group_size).
    duet: bool = False
    duet_min_group: int = 2
    duet_max_group: int = 0
    duet_ema: float = 0.5
    # Token allowance: launches beyond what the batch being collected still needs (the speculative refills, and
    # with them what is carried into later batches) start only while the tokens the pipeline holds and has in
    # flight stay within (1 + token_allowance) x one batch's tokens (prompt and completion, measured on the
    # rollouts so far): staleness bounded in tokens as well as in versions. 0 = off (launches bounded by
    # max_refill alone). Any backend.
    token_allowance: float = 0.0


@dataclass(slots=True)
class RLEnvConfig:
    # "single_turn": one completion per prompt.
    # "tools": multi-turn tool calling with the functions in `tools`.
    # "module:Class" or "path/to/file.py:Class": your environment (see palingenesis.rl.env).
    type: str = "single_turn"
    # For type "tools": "module:function" or "file.py:function" names.
    tools: list = field(default_factory=list)
    max_turns: int = 8  # assistant turns per trajectory (tools/custom envs); a row's own "max_turns" overrides it
    tool_parser: str = "auto"  # "hermes" (JSON), "xml" (Qwen3-Coder/Qwen3.5), or auto
    max_tool_output_tokens: int = 512  # longer tool results keep their head and tail
    tool_timeout: float = 30.0  # seconds per tool call
    max_concurrent: int = 0  # live environment instances at once (0 = no limit; remote envs have a capacity)
    # The tools the policy gets (and may call): names or shell-style patterns ("search__*"),
    # for any environment, MCP servers and remote ones included. Empty: all of them (or the
    # environment class's own `tools` pin).
    allowed_tools: list = field(default_factory=list)
    # Where a tool's images go (multimodal policies). "tool": inside the tool message, after its text
    # (Anthropic tool_result, Responses function_call_output; the Qwen3.5 and Qwen3-VL templates render
    # it). "user": the tool message keeps its text and one user message after the turn's tool results
    # carries the images (what OpenAI-style chat completions allow: opencode, qwen-code). An
    # environment's episode_info["image_results"] overrides it per episode (a harness profile's).
    image_results: str = "tool"
    # "user" mode: the tool message's text when the tool returned only images, and the text that opens
    # the user message with the images (qwen-code: "[media attached in following user message]" and
    # "(attached media from previous tool call)"; opencode: none).
    image_tool_note: str = ""
    image_user_note: str = ""
    # Keep at most this many images in the context (0 = all). Older ones are replaced by
    # image_placeholder; the turns sampled before stay trained on the context they saw (a context
    # rewrite: rl.trajectory). image_prune_slack: let that many extra images accumulate before
    # dropping back to max_images, so the context (and the engine's prefix cache) is rewritten once
    # every slack + 1 images instead of at every image.
    max_images: int = 0
    image_prune_slack: int = 0
    image_placeholder: str = "[image omitted]"
    # Keyword arguments for the environment's constructor.
    args: dict = field(default_factory=dict)


@dataclass(slots=True)
class RewardConfig:
    # A built-in (math, exact, choice, regex, code, judge), or "module:function".
    fn: str = ""
    weight: float = 1.0
    # Keyword arguments bound to the function (e.g. {field: answer} or {pattern: ...}).
    args: dict = field(default_factory=dict)


@dataclass(slots=True)
class SandboxConfig:
    # "docker": a warm pool of locked-down local containers (no network, read-only, capped).
    # "agent_sandbox": a pool of Kubernetes Agent Sandbox pods (agent-sandbox.sigs.k8s.io),
    #                  claimed once from a SandboxWarmPool and reused; isolation comes from
    #                  the pool's RuntimeClass (gVisor, Kata). pip install 'k8s-agent-sandbox[async]'.
    # "subprocess": the same limits without isolation. Untrusted code can read your files:
    #               development only, and only with allow_unsafe.
    backend: str = "docker"
    image: str = "python:3.12-slim"  # docker
    workers: int = 4  # containers / pods
    slots_per_worker: int = 4  # concurrent programs per container / pod
    memory_mb: int = 1024  # per program
    timeout: float = 6.0  # seconds per program (tests may set their own)
    allow_unsafe: bool = False
    # agent_sandbox: the SandboxWarmPool to claim from, its namespace, and how to reach the
    # pods: "in_cluster", "gateway:<name>[/<namespace>]" or "url:<router url>".
    warmpool: str = ""
    namespace: str = "default"
    connection: str = "in_cluster"


@dataclass(slots=True)
class RLLossConfig:
    # masked_is: policy gradient with the sampler's importance weight capped at is_cap and
    #            PPO's directional clip applied as a mask (ε_low/ε_high), anchored to the
    #            rollout policy (no recompute). The default.
    # cispo:     sg(min(ratio, is_cap)) · A · log π, no mask (MiniMax-M1, ScaleRL); optional is_floor > 0 masks
    #            A < 0 tokens whose ratio already fell below is_floor.
    # aspo:      Asymmetric IS Policy Optimization (Wang et al., arXiv:2510.06062): flips positive-advantage ratios
    #            to sg(clip(1/ratio, 1-eps_low, 1+eps_high)) so lagging tokens catch up and over-confident tokens
    #            are damped without killing gradient flow, while masking A < 0 tokens below 1-eps_low (capped at is_cap).
    # icepop:    ratio · A inside [icepop_low, icepop_high], zero outside (INTELLECT-3).
    # gspo:      sequence-level ratio (geometric mean) with a tight clip (Qwen GSPO).
    # ipo:       min(ratio, is_cap) · A where |π - μ| <= ipo_eps, zero outside: a trust region on the probability
    #            difference, not the ratio (a ratio mask drops a rare token moving 0.01 -> 0.06 and keeps a likely
    #            one falling 0.9 -> 0.2).
    # reinforce: A · log π, the score-function estimator: no importance ratio, no clip. Unbiased only for samples of
    #            the policy being trained, so it needs rollout.max_staleness 0 and no think-skip (refused otherwise);
    #            the sampler/trainer numerical mismatch is not corrected, only guarded by seq_mask.
    # decoupled: decoupled PPO (AReaL, arXiv:2505.24298) for stale rollouts (rollout.max_staleness 4-8): the
    #            sampler's ratio is split into a behaviour weight π_prox / μ (capped at is_cap: `behaviour_weight`
    #            clamp, or dropped above it: mask) and the trust-region ratio π / π_prox that eps_low / eps_high clip.
    #            `proximal`: "step" = the policy at the start of the optimizer step (the trainer's own forward: free;
    #            one optimizer step per batch never clips, and with clamp the gradient is cispo's), "reference" =
    #            loss.kl_ref's policy (set loss.kl_ref_reset: the trust region is then around the policy of the last
    #            reset, whatever the staleness of the data).
    type: str = "masked_is"
    proximal: str = "step"
    behaviour_weight: str = "clamp"
    eps_low: float = 0.2
    eps_high: float = 0.28
    is_cap: float = 5.0
    # Optional lower importance-ratio clip for cispo on negative advantages (A < 0 & ratio < is_floor -> masked).
    # 0.0 = off (vanilla CISPO); e.g. 0.5 or 0.8 stops pushing down already-suppressed negative tokens.
    is_floor: float = 0.0
    icepop_low: float = 0.5
    icepop_high: float = 5.0
    gspo_eps: float = 4e-3
    ipo_eps: float = 0.3
    # Sequence mask: drop a trajectory whose mean |ratio - 1| over its tokens exceeds this
    # (Trust Region Masking, "SER"; 0 = off). Guards against sampler/trainer mismatch.
    seq_mask: float = 0.1
    # The group baseline subtracted from a rollout's reward: "mean" (of the group's scored rollouts, itself included)
    # or "leave_one_out" (of the others: RLOO, the baseline is independent of the rollout it is subtracted from).
    # reward - leave-one-out mean = n / (n - 1) x (reward - mean) for a group of n scored rollouts: the same
    # direction, and a different estimator only where n varies between groups (failed rollouts) or the scale is kept
    # (advantage_std none); advantage_std group cancels it (refused).
    baseline: str = "mean"
    # Train for pass@k instead of pass@1 (PKPO, arXiv:2505.15201; Pass@k Training, arXiv:2508.10751): before the
    # baseline, each rollout's reward becomes (n / k) x the mean, over the k-subsets of its group's n scored rollouts
    # that contain it, of the subset's best reward. The group's mean is then the unbiased pass@k estimate (0 / 1
    # rewards; E[best of k] for others) and the policy gradient is the unbiased gradient of pass@k: a failure next to
    # successes is pushed down less than under pass@1 (with 0 / 1 rewards and c successes in n, a failure scores
    # 1 - C(n-c-1, k-1) / C(n-1, k-1), a success 1), so exploration that solves a prompt some of the time is kept. A
    # group whose pass@k is certain carries no gradient (dynamic sampling refills it), and a group with at most k
    # scored rollouts too. 1 = off (pass@1); otherwise 2 <= pass_k < rollout.group_size. Logged as outcome/pass@<k>
    # (unbiased). The papers anneal k back to 1 later in training (a second stage, or resume with pass_k 1).
    pass_k: int = 1
    # Advantage = reward - baseline, divided by the std of the batch / of the group / not. "role" (scenarios): the
    # std of the same role's centred rewards over the batch; "family" (single-agent with data.metrics_key): the std of
    # the same task family's centred rewards over the batch. Never divides by less than advantage_std_floor, so a
    # family or role whose rewards carry small shaping micro-variance is not blown up to unit gradient.
    advantage_std: str = "batch"
    advantage_std_floor: float = 0.0
    # prompt: mean over tokens within a prompt's group, then over prompts (ScaleRL);
    # token: mean over all tokens (DAPO); constant: sum / (sequences x max tokens) (Dr. GRPO);
    # sqrt_prompt: geometric midpoint (prompt weight proportional to sqrt(group_tokens), normalised to sum to 1),
    # bounding per-token leverage skew when mixing short single-turn and long multi-turn trajectories.
    aggregation: str = "prompt"
    # Equal loss mass per active task family (grouped by data.metrics_key): aggregates within each family using
    # `aggregation` and scales each active family by 1 / n_active_families, so rare or short families are not
    # drowned out by larger ones. Single-agent RL only (scenarios use roles.<name>.share).
    family_balance: bool = False
    # A trajectory cut by the token budget: scored like any other, or kept out of the loss.
    truncation: str = "score"
    # Soft overlong penalty (DAPO): the last `overlong_buffer` tokens of the budget cost up
    # to `overlong_penalty` reward, linearly (0 = off).
    overlong_buffer: int = 0
    overlong_penalty: float = 1.0
    log_entropy: bool = True
    # KL to a frozen reference (palingenesis.rl.reference): "" = off, "start" = the policy as loaded at step 0 (the
    # model.policy checkpoint), or a checkpoint path. Logged every step as policy/kl_ref (per-token k3 estimator);
    # kl_coef > 0 also adds it to the loss with the policy loss's token weights; kl_ref_reset > 0 resets the reference
    # to the current policy every N steps (ProRL 2505.24864). Not with FSDP.
    kl_ref: str = ""
    kl_coef: float = 0.0
    kl_ref_reset: int = 0
    # A reward term that needs the whole group (e.g. length relative to the group's shortest correct answer): a
    # function "module:name" or "path/to/file.py:name" called once per group after scoring, before the overlong
    # penalty, truncation masking and advantages, as fn(trajectories, row) with the group's scored trajectories
    # (.reward, .rewards, .messages, .finish, .tokens); it changes .reward in place and may log terms in .rewards.
    # Async functions are awaited; a function that raises leaves the group's rewards as they were (logged).
    group_shaping: str = ""
    # Observation loss (ECHO, arXiv:2605.24517): λ x the cross-entropy of the environment's output in the policy's own
    # trajectories (the tool results, not the chat template's glue), per trajectory summed over its observation
    # targets and divided by its observation length, averaged over the step's trajectories that have observations,
    # added to the policy loss. Trains the policy to predict what its actions return. 0 = off (no cost); the paper
    # used 0.05 (0.01-0.05 worked, 0.1 degraded, 0.2 could collapse). Logged as loss/observation (the mean NLL per
    # target token) and observation_tokens. Needs a fast tokenizer.
    observation_weight: float = 0.0
    # Regular expressions (Python re, DOTALL) of text inside observations that is not the environment's output
    # (a harness's warnings or notes): matched text is not a target, its tokens still count in the observation length
    # (the paper's normalisation by |O|, not |O'|). Always left out besides these: the trainer's own messages (the
    # error answering a malformed call, a text protocol's format error), the marker env.max_tool_output_tokens
    # writes where it cuts an output, and what the environment declares as its own text (observation_notes;
    # HarborEnv: the harness profile's, e.g. terminus-2's warning prefix).
    observation_exclude: list = field(default_factory=list)
    # Score centering (arXiv:2609.20807, Appendix A.2; TRL AsyncGRPOTrainer): subtract from each token's policy
    # gradient its expectation under the sampler, E_μ[f(ρ_v) ∇log π(v)], estimated over the sampler's
    # score_centering_k most likely tokens (their processed log-probs, returned by the engine) and one ratio for the
    # rest, so that a constant advantage does not pull the policy toward the sampler (see palingenesis.rl.losses).
    # "off" or "topk"; token-level ratio losses only (masked_is, cispo, icepop, ipo). Unvalidated in pgs: A/B it
    # against "off" before relying on it.
    score_centering: str = "off"
    score_centering_k: int = 8
    # Adaptive Entropy Modulation (AEM, NeurIPS 2026, arXiv:2605.00425): modulate each assistant turn's advantage by
    # the policy's relative confidence in that turn within the group: alpha_{i,t} = 1 - aem_strength * tanh(z_{i,t}).
    # 0.0 = off; 0.2-0.5 amplifies confident successes & suppresses overconfident failure loops while protecting
    # exploratory uncertain turns.
    aem_strength: float = 0.0
    # Asymmetric advantage scaling (W-REINFORCE / PSR-NSR, Zhu et al. NeurIPS 2025, arXiv:2506.01347): scale positive
    # (A > 0) and negative (A < 0) advantages independently in the policy loss (default 1.0 = symmetric).
    # Examples: pos_adv_scale: 0.1, neg_adv_scale: 1.0 (W-REINFORCE, preserves pass@k); neg_adv_scale: 0.5 (damps
    # negative push on hard low-pass-rate tasks to stabilize CISPO / exploration).
    pos_adv_scale: float = 1.0
    neg_adv_scale: float = 1.0
    # CIPS prefix-dependent baseline (arXiv:2612.36549v1; active when loss.baseline == "cips"):
    # contrasts LME log-likelihood of correct vs peer incorrect answers at reasoning paragraph boundaries.
    cips_beta: float = 0.95
    cips_init_coef: float = 0.045
    cips_max_boundaries: int = 16
    cips_gold_field: str = "answer"
    cips_answer_mode: str = "auto"  # "auto" | "boxed" | "after_think"
    cips_answer_prefix: str = ""
    cips_answer_suffix: str = ""
    cips_reward_threshold: float = 0.5
    cips_train_all_incorrect: bool = False  # keep all-incorrect groups (CIPS still provides prefix signal)


@dataclass(slots=True)
class RLTrainConfig:
    output_dir: str = "runs/rl"
    steps: int = 200
    learning_rate: float = 1e-6
    lr_scheduler: str = "constant"  # "constant" or "cosine"
    warmup_steps: int = 10
    max_grad_norm: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    # 0 = auto: 1e-15 for fp32 AdamW (RL gradients are tiny: MiniMax-M1, ScaleRL), 1e-8 for 8-bit
    # moments, which quantize small second moments to 0: with a tiny eps their updates explode
    # (measured: 22,000x the learning rate in 3 steps).
    adam_eps: float = 0.0
    # Separate epsilon for input-embedding and LM-head parameters (0 = inherit adam_eps). With a large vocabulary
    # and global adam_eps=1e-15, unseen vocabulary rows receive tiny softmax-tail gradients (~1e-10) that AdamW
    # normalises to +-lr, concentrating most L2 weight drift in unused token rows; embed_eps: 1e-8 damps tail-row
    # drift while keeping adam_eps=1e-15 on the transformer trunk.
    embed_eps: float = 0.0
    # "adamw" (fp32 moments: 8 bytes per parameter), "adamw8bit" (bitsandbytes' blockwise 8-bit
    # moments: 2 bytes per parameter) or "paged_adamw8bit" (8-bit, paged to CPU memory under
    # pressure). 8-bit states need one GPU without FSDP. "adamw_bf16" (palingenesis.bf16_adamw): the policy's bf16
    # parameters are stepped directly, with bf16 moments: no fp32 master copy and no fp32 gradients (one GPU, no
    # FSDP, no adapters); gradients accumulate over micro-batches in bf16.
    optimizer: str = "adamw"
    # adamw_bf16: "kahan" (a bf16 compensation buffer: no rounding noise, +2 bytes per parameter) or "stochastic".
    # kahan by default here: at RL learning rates an update is ~1/100 of a bf16 ulp, where stochastic rounding's
    # random walk outgrows the update itself.
    bf16_rounding: str = "kahan"
    # "actgra" (palingenesis.actgra): the decoder's Linear weights are trained through a rank-actgra_rank basis fitted
    # to their input activations, refitted every actgra_refresh steps from actgra_sketch_tokens tokens of the batch;
    # Adam state lives in the projected space and the bf16 weights take Kahan-compensated updates: about 4 bytes per
    # projected weight against 12 for adamw8bit (fp32 masters and gradients), no dense weight gradient. The other
    # parameters (embeddings, norms, biases) use adamw_bf16. One GPU, no FSDP or adapters. Use adamw's learning rate:
    # its per-row step is already larger than adamw's (measured on a 0.8B model in RL: at adamw's 1e-6 it matched
    # adamw8bit; at 3e-6 it overshot and lost held-out accuracy and tool use).
    # actgra_rounding: "kahan" (a bf16 buffer, 2 bytes per projected weight) or "remainder8" (experimental: a
    # stochastically rounded 8-bit remainder, 1 byte; not validated in training). actgra_train_embeddings: false
    # freezes the input embedding and the output head (10 bytes per parameter of BF16AdamW saved: with a large
    # vocabulary, most of the dense part; measured on a 0.8B model in RL at eps 1e-8: no loss).
    actgra_rank: int = 128
    actgra_refresh: int = 8
    actgra_sketch_tokens: int = 4096
    actgra_rounding: str = "kahan"
    actgra_train_embeddings: bool = True
    # Muon (optimizer: muon; palingenesis.muon). muon_ns: "gram" (Gram Newton-Schulz with a restart, ~half the FLOPs
    # on rectangular matrices) or "standard"; muon_scale: "moonlight" (update RMS matched to AdamW: the same learning
    # rate and weight decay apply) or "spectral" (needs a larger LR); muon_min_dim: thinner matrices stay on AdamW;
    # muon_backend: "auto" (quack symmetric-GEMM kernels on Hopper/Blackwell when installed, torch otherwise),
    # "torch" or "quack"; muon_compile: torch.compile the Newton-Schulz step (off: the step is GEMM-bound, compiling
    # gave 0-5% on an A100 for seconds of compile time per matrix shape).
    muon_ns: str = "gram"
    muon_scale: str = "moonlight"
    muon_momentum: float = 0.95
    muon_min_dim: int = 32
    muon_backend: str = "auto"
    muon_compile: bool = False

    def muon_options(self) -> dict:
        return {
            "ns_method": self.muon_ns,
            "scale": self.muon_scale,
            "momentum": self.muon_momentum,
            "min_dim": self.muon_min_dim,
            "backend": self.muon_backend,
            "compile": self.muon_compile,
        }

    weight_decay: float = 0.0
    # Tokens per forward/backward micro-batch: padded tokens (packing padded), or the packed row's tokens (varlen:
    # the sequences' lengths; tree: the trie's unique tokens; also at most this many trained tokens).
    micro_tokens: int = 16384
    # How a micro-batch's sequences are laid out for the forward (palingenesis.tree_packing):
    # "padded": right-padded rows of similar lengths, a power-of-two count (the default).
    # "varlen": one row, the sequences end to end, no padding (variable-length attention; Gated DeltaNet layers
    #           restart their state per sequence).
    # "tree":   one row holding the sequences' prefix trie: tokens shared with the same prefix (a group's prompt,
    #           a common system prompt, the conversation before turns branch) are forwarded once, across groups too.
    #           Only runs that save a tree level's cost are shared (2048 forwarded tokens): a micro-batch that
    #           shares little is laid out as varlen.
    # Both packed modes compute the same log-probs and gradients as padded (up to floating-point order); they need
    # the model's attention on sdpa (rerouted by palingenesis) and full-attention / Gated DeltaNet layers only.
    packing: str = "padded"
    # packing tree: K/V rows a micro-batch's attention may gather per layer (0 = 8 x micro_tokens). micro_tokens
    # counts a shared prefix once, but every branch's attention reads its whole root-to-branch path: about
    # (sequences x shared prefix) rows, transient per layer (a 12k-token prompt x 32 completions: ~13k packed
    # tokens, ~390k gathered rows). A group above it is spread over several micro-batches, its prefix forwarded
    # once in each. Raise it when memory allows and long prompts are being split.
    packing_gather_tokens: int = 0
    # FSDP2: shard the policy over data-parallel ranks (always under torchrun with > 1 process;
    # set it for one GPU only with cpu_offload). cpu_offload keeps parameters, gradients and
    # optimizer state in CPU memory: the largest model a GPU can train, at PCIe speed.
    fsdp: bool = False
    cpu_offload: bool = False
    # With lora.rank under torchrun: instead of FSDP, every rank holds the whole frozen base (bf16) and its own copy
    # of the adapters, runs its rollouts and its forward / backward without any collective, and the adapters'
    # gradients are summed over the ranks in one collective per step (megabytes), after which every rank takes
    # the same optimizer step. Each rank folds and loads its own engine's weights. Not with fsdp / cpu_offload.
    replicate_base: bool = False
    reshard_after_forward: bool = True
    # A group's rollouts share their prompt: "on" forwards it once per group (an exact tree
    # forward/backward, palingenesis.seco_tree) instead of once per rollout; "auto" does so
    # when prompts average >= 1024 tokens (short prompts run faster batched). Not with FSDP.
    prompt_sharing: str = "auto"
    seed: int = 0
    eval_every: int = 0  # steps (0 = only at the end, when eval rows exist)
    eval_samples: int = 256  # held-out prompts per evaluation
    eval_temperature: float = 0.0
    save_steps: int = 0
    keep_checkpoints: int = 2  # resumable step_* checkpoints kept (0 = all)
    # "auto" (the default): the newest complete step_* checkpoint in output_dir, or a fresh start when there is none;
    # a step_* dir; null or "": start fresh even when checkpoints exist
    resume_from: str | None = "auto"
    save_final: bool = True  # export the trained policy at the end (off: benchmarks, dry runs)
    # Online mismatch LR backoff (DriftSentinel): when `policy/mismatch_k3` exceeds `mismatch_backoff_threshold`
    # (> 0), multiply LR by `mismatch_backoff_factor` (down to 5% of scheduled LR) to stabilize diverging runs.
    mismatch_backoff_threshold: float = 0.0
    mismatch_backoff_factor: float = 0.5


@dataclass(slots=True)
class RLLoRAConfig:
    # Low-rank adapters (palingenesis.lora, palingenesis.rl.adapters): rank > 0 freezes the policy's weights and
    # trains a delta scaling * B A next to each targeted linear, B [out, rank] zero at the start, A [rank, in].
    # 0 = off: every weight trains. The rollout engine gets the folded weights after every step; checkpoints hold
    # the folded model (a plain checkpoint) and the adapter alone (<checkpoint>/adapter, PEFT layout).
    rank: int = 0
    alpha: float = 32.0  # scaling = alpha / rank (rslora: alpha / sqrt(rank))
    rslora: bool = False
    dora: bool = False  # weight-decomposed LoRA: a trained magnitude per output row
    lr_ratio: float = 1.0  # LoRA+: B learns at lr_ratio x train.learning_rate
    # Module name patterns (regular expressions matched against the end of a module's name) of the nn.Linear layers
    # to adapt; empty = the attention and MLP projections (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj,
    # down_proj) and the Gated DeltaNet projections of Qwen3.5 / Qwen3-Next (in_proj_qkv, in_proj_z, in_proj_qkvz,
    # out_proj). The output head and the embeddings are never adapted. `exclude`: patterns searched anywhere in the
    # name, e.g. ["layers\\.(0|1)\\."].
    targets: list = field(default_factory=list)
    exclude: list = field(default_factory=list)


@dataclass(slots=True)
class RLScenarioConfig:
    # A multi-role scenario (palingenesis.rl.scenarios). Empty = single-agent RL. With a scenario, every group is
    # rollout.group_size episodes of it on one row of data.dataset, and `roles:` says who plays each role.
    #   a pattern over your own RL dataset (solve_check, handoff, lead_workers): rows as for single-agent RL, final
    #     answers scored by the `rewards:` section; plan_execute: Harbor rows, scored by the task's tests;
    #     harbor_steps: Harbor rows, a session per step of a multi-step task, paid Harbor's trial reward
    #   a scenario with its own generator and verifier (take_away, ledger_sum, checked_answer): rows from
    #     `pgs scenario generate`, no `rewards:` section
    #   your own: "module:Class" / "path/to/file.py:Class"
    type: str = ""
    args: dict = field(default_factory=dict)  # the scenario's own options (e.g. weights: {role: {component: w}})
    timeout: float = 600.0  # seconds an episode may take; a slower one is cancelled and left out of training
    outcome: str = ""  # the role whose reward is the task's outcome (retire / retry, pass@k); empty = the scenario's


@dataclass(slots=True)
class RLRoleConfig:
    # Who plays one role of the scenario (roles.<name>). Default: the trained policy.
    # adapter: a LoRA adapter of its own on the policy's frozen base (needs lora.rank; roles naming the same
    #          adapter share it). Empty = the policy's own weights (or its default adapter).
    # partner: a frozen partner instead: "base" (the policy's base with its adapters off; needs lora.rank),
    #          "scripted:<name>" (one of the scenario's scripted partners, e.g. scripted:oracle), an
    #          OpenAI-compatible endpoint ("http://host:port/v1", partner_args: {model: ...}) or "module:callable".
    # train:   false = the policy plays the role and its tokens do not train (a frozen copy of the current policy).
    adapter: str = ""
    partner: str = ""
    partner_args: dict = field(default_factory=dict)
    train: bool = True
    system_prompt: str = ""  # put before the scenario's own instructions
    max_turns: int = 0  # 0 = the scenario's
    max_new_tokens: int = 0  # per turn; 0 = rollout.max_new_tokens
    max_completion_tokens: int = 0  # per session; 0 = the rollout's budget
    chat_template_kwargs: dict = field(default_factory=dict)
    share: float = 1.0  # the role's part of the loss, relative to the other trained roles


@dataclass(slots=True)
class RLLoggingConfig:
    log_every: int = 1
    # Every N steps, write the batch's trajectories (turns, tool calls and outputs, rewards, advantages,
    # per-turn and per-tool timing; zero-variance groups too) and the engine's concurrency timeline to
    # <output_dir>/rollouts/ (palingenesis.rollouts; read them with `pgs rollouts`). 0 = never.
    dump_trajectories: int = 0
    dump_groups: int = 0  # groups per dumped batch, drawn at random (0 = all of them)
    dump_content: bool = True  # false: counts, timings and rewards only (no prompts, texts, arguments or results)
    # behavior/* metrics every step, over every finished group (zero-variance ones too): loops in the text, the
    # reasoning and the tool calls, calls without new information, the thinking share (palingenesis.audit.live)
    behavior_metrics: bool = True
    # Online DriftSentinel: every N steps (0 = off), measure exact embed_head vs trunk L2^2 drift energy against the
    # starting weights (CPU float32 snapshot, zero extra GPU VRAM) and warn if embed_head exceeds 40% of drift.
    drift_sentinel_every: int = 0
    # ── Measurements that cost memory or compute: all off by default (palingenesis.probes) ──
    # Every N steps (0 = off), ||update|| / ||weights|| over the trained parameters, by part of the model, from at most
    # 16k random positions of every tensor (up to 17 MB while the optimizer steps, one read from the GPU).
    update_ratio_every: int = 0
    # Every N steps (0 = off), how far the update moved the policy: KL(before || after) per token on one micro-batch
    # of the step's rollouts, two forwards without gradient, one more every tenth time for what the bf16 rounding alone
    # gives (policy/update_kl, policy/update_kl_floor, time/update_kl).
    update_kl_every: int = 0
    # Every metric of every logged step in <output_dir>/metrics.jsonl, with or without a tracker
    metrics_file: bool = True
    use_wandb: bool = False
    use_trackio: bool = False
    # Further metric backends: `module:Class` or `file.py:Class` (palingenesis.logging.Tracker documents the interface)
    trackers: list = field(default_factory=list)
    project: str = "palingenesis-rl"
    run_name: str = ""


@dataclass(slots=True, repr=False)
class RLConfig(ConfigBase):
    model: RLModelConfig = field(default_factory=RLModelConfig)
    data: RLDataConfig = field(default_factory=RLDataConfig)
    rollout: RLRolloutConfig = field(default_factory=RLRolloutConfig)
    env: RLEnvConfig = field(default_factory=RLEnvConfig)
    rewards: dict = field(default_factory=dict)  # name -> RewardConfig
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    loss: RLLossConfig = field(default_factory=RLLossConfig)
    train: RLTrainConfig = field(default_factory=RLTrainConfig)
    logging: RLLoggingConfig = field(default_factory=RLLoggingConfig)
    cmr: CMRConfig = field(default_factory=CMRConfig)  # common-mode rejection (palingenesis.cmr); off by default
    moe: MoEConfig = field(default_factory=MoEConfig)  # MoE policies: router balancing (palingenesis.moe)
    scenario: RLScenarioConfig = field(default_factory=RLScenarioConfig)  # multi-role episodes; off by default
    roles: dict = field(default_factory=dict)  # scenario role name -> RLRoleConfig
    lora: RLLoRAConfig = field(
        default_factory=RLLoRAConfig
    )  # low-rank adapters instead of full weights; off by default
    # trainer plugins (palingenesis.hooks.PolicyPlugins), e.g. palingenesis.qat:FloatQAT: plugins: {custom: [...]}
    plugins: PolicyPluginsConfig = field(default_factory=PolicyPluginsConfig)
    # evaluation tasks during training (palingenesis.eval; `pgs eval` tasks every train.eval_every steps, on the
    # rollout engine); off by default
    eval_tasks: EvalTasksConfig = field(default_factory=EvalTasksConfig)

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RLConfig":
        """Load a YAML config. Unknown sections and options are errors (with a hint)."""
        from palingenesis.config import ConfigError

        with Path(path).open() as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: expected a mapping of sections (model:, data:, rewards:, ...).")
        config = cls()
        for section, options in raw.items():
            if options is None:
                continue
            if not isinstance(options, dict):
                raise ConfigError(f"{path}: `{section}:` must be a mapping.")
            if section == "roles":
                for name, entry in options.items():
                    if not isinstance(entry, dict | type(None)):
                        raise ConfigError(f"{path}: `roles.{name}:` must be a mapping.")
                    config.roles.setdefault(name, RLRoleConfig())
                    for key, value in (entry or {}).items():
                        config.set(f"roles.{name}.{key}", value, where=str(path))
            elif section == "rewards":
                for name, entry in options.items():
                    if isinstance(entry, str):  # rewards: {correct: math}
                        entry = {"fn": entry}
                    if not isinstance(entry, dict):
                        raise ConfigError(f"{path}: `rewards.{name}:` must be a function name or a mapping.")
                    for key, value in entry.items():
                        config.set(f"rewards.{name}.{key}", value, where=str(path))
            else:
                for key, value in options.items():
                    config.set(f"{section}.{key}", value, where=str(path))
        return config

    @classmethod
    def from_cli(cls, args: list[str] | None = None) -> "RLConfig":
        """--config file.yaml plus --section.option value overrides (--rewards.<name>.option too)."""
        import sys

        from palingenesis.config import cli_arguments

        args = sys.argv[1:] if args is None else args
        config = cls()
        path, overrides = cli_arguments(args)
        if path is not None:
            config = cls.from_yaml(path)
        for key, value in overrides:
            config.set(key, value, where="command line")
        return config

    def set(self, key: str, value, where: str = "code") -> None:
        """Set one option by dotted key: section.option, or rewards.<name>.option."""
        from palingenesis.config import ConfigError, _section, _set_option

        parts = key.split(".")
        if parts[0] == "rewards" and len(parts) == 2 and isinstance(value, str):
            self.rewards.setdefault(parts[1], RewardConfig()).fn = value
            return
        if parts[0] in ("rewards", "roles"):
            if len(parts) != 3:
                raise ConfigError(f"{where}: {key}: use {parts[0]}.<name>.<option> (names cannot contain dots).")
            table, kind = (self.rewards, RewardConfig) if parts[0] == "rewards" else (self.roles, RLRoleConfig)
            section, section_name, option = (
                table.setdefault(parts[1], kind()),
                key.rsplit(".", 1)[0],
                parts[2],
            )
        else:
            if len(parts) != 2:
                raise ConfigError(f"{where}: {key}: use <section>.<option>.")
            section, section_name, option = (
                _section(self, parts[0], where=where),
                parts[0],
                parts[1],
            )
        names = {f.name for f in dataclasses.fields(section)}
        if option in names and isinstance(getattr(section, option), (dict, list)) and isinstance(value, str):
            value = yaml.safe_load(value)  # mappings/lists given on the command line
        _set_option(section, section_name, option, value, where=where)

    # --------------------------------------------------------------- validation

    @property
    def completion_budget(self) -> int:
        return self.rollout.max_completion_tokens or self.rollout.max_new_tokens

    def validate(self, python_rewards: bool = False, python_env: bool = False) -> list[str]:
        """Raise RLConfigError on impossible or no-op settings; return warnings. The flags say
        rewards / an environment are passed in Python (RLTrainer(rewards=..., env=...)).
        """
        errors: list[str] = []
        warnings: list[str] = []
        from palingenesis.config import _merge_type_errors, validate_config_types

        type_errors = validate_config_types(self)
        try:
            self._validate_body(errors, warnings, python_rewards=python_rewards, python_env=python_env)
        except TypeError:
            if not type_errors:
                raise
        _merge_type_errors(errors, type_errors)
        if errors:
            raise RLConfigError("RL configuration has incompatible settings:\n" + "\n".join(f"  ✗ {x}" for x in errors))
        return warnings

    def _validate_body(
        self, errors: list[str], warnings: list[str], *, python_rewards: bool = False, python_env: bool = False
    ) -> None:
        m, d, r, e, s, loss, t = (
            self.model,
            self.data,
            self.rollout,
            self.env,
            self.sandbox,
            self.loss,
            self.train,
        )

        if isinstance(t.learning_rate, (int, float)) and not isinstance(t.learning_rate, bool):
            if not math.isfinite(t.learning_rate) or t.learning_rate <= 0:
                errors.append(f"train.learning_rate must be a finite number > 0, got {t.learning_rate!r}.")
        if isinstance(t.max_grad_norm, (int, float)) and not isinstance(t.max_grad_norm, bool):
            if not math.isfinite(t.max_grad_norm) or t.max_grad_norm < 0:
                errors.append(f"train.max_grad_norm must be a finite number >= 0, got {t.max_grad_norm!r}.")

        if not m.policy:
            errors.append("model.policy is required (see configs/rl_*.yaml).")
        if isinstance(m.tiled_mlp, bool) or not isinstance(m.tiled_mlp, int) or m.tiled_mlp < -1:
            errors.append(
                f"model.tiled_mlp must be an integer >= -1 (0 = off, -1 = auto, >0 = tile tokens), got {m.tiled_mlp!r}."
            )
        if m.compile and t.packing != "padded":
            warnings.append(
                f"model.compile with train.packing={t.packing!r}: packed micro-batches carry variable layout metadata "
                "which may trigger extra recompilations."
            )
        if r.backend not in ROLLOUT_BACKENDS:
            errors.append(f"rollout.backend must be one of {ROLLOUT_BACKENDS}, got {r.backend!r}.")
        if r.batch_prompts < 1 or r.group_size < 1:
            errors.append("rollout.batch_prompts and rollout.group_size must be >= 1.")
        if r.group_size == 1:
            warnings.append(
                "rollout.group_size 1: every advantage is 0 (the baseline is the sample itself); "
                "use >= 4 (8 is a good default)."
            )
        if not r.temperature > 0:
            errors.append(f"rollout.temperature must be > 0 for training rollouts, got {r.temperature}.")
        if isinstance(r.top_p, bool) or not isinstance(r.top_p, int | float) or not 0 < r.top_p <= 1:
            errors.append(f"rollout.top_p must be in (0, 1] (1 = off), got {r.top_p!r}.")
        elif isinstance(r.top_k, bool) or not isinstance(r.top_k, int) or r.top_k < 0:
            errors.append(f"rollout.top_k must be an integer >= 0 (0 = off), got {r.top_k!r}.")
        elif r.top_p < 1 and r.top_k == 0:
            errors.append(
                "rollout.top_p < 1 needs rollout.top_k > 0: the trainer renormalises over the support every token was "
                "sampled from, which the engine returns as its top_k most likely tokens (e.g. top_k: 20, top_p: 0.95)."
            )
        elif r.top_k > MAX_TOP_K:
            errors.append(
                f"rollout.top_k {r.top_k}: the engine returns top_k + {CANDIDATE_SLACK} log-probs per sampled token "
                f"for the trainer to renormalise over; at most {MAX_TOP_K}."
            )
        elif r.top_k > 64:
            warnings.append(
                f"rollout.top_k {r.top_k}: every sampled token carries its {r.top_k + CANDIDATE_SLACK} most likely "
                "tokens' log-probs from the engine to the trainer; vLLM's log-prob output slows generation as k grows."
            )
        if loss.score_centering not in SCORE_CENTERING:
            errors.append(f"loss.score_centering must be one of {SCORE_CENTERING}, got {loss.score_centering!r}.")
        elif loss.score_centering != "off":
            if (
                isinstance(loss.score_centering_k, bool)
                or not isinstance(loss.score_centering_k, int)
                or not 1 <= loss.score_centering_k <= MAX_TOP_K
            ):
                errors.append(
                    f"loss.score_centering_k must be an integer in [1, {MAX_TOP_K}], got {loss.score_centering_k!r}."
                )
            if loss.type == "decoupled" and loss.proximal == "step":
                pass  # the token coefficient is W(ρ) · A: centred like cispo's
            elif loss.type not in ("masked_is", "cispo", "icepop", "ipo"):
                errors.append(
                    f"loss.score_centering centers a token-level importance-weighted gradient: not defined for "
                    f"loss.type {loss.type!r} (use masked_is, cispo, icepop or ipo)."
                )
        try:
            candidates = sampler_candidates(self)
        except TypeError:  # a malformed top_p / top_k / score_centering_k, reported above
            candidates = 0
        if candidates:
            what = "rollout.top_p / top_k" if truncated_sampling(self) else "loss.score_centering"
            if loss.kl_ref:
                errors.append(
                    f"{what} with loss.kl_ref is not supported yet: the reference is scored over the whole vocabulary, "
                    "the policy over the sampler's candidates."
                )
            if self.scenario.type:
                errors.append(f"{what} is not supported with a multi-role scenario (scenario.type) yet.")
            if r.backend == "vllm_server" and r.url:
                warnings.append(
                    f"{what} with rollout.url: the running server must have been started with --logprobs-mode "
                    f"processed_logprobs and --max-logprobs >= {candidates}."
                )
            if r.backend == "sglang_server" and r.url and truncated_sampling(self):
                warnings.append(
                    "rollout.top_p / top_k with rollout.url: the running server must be SGLang >= 0.5.12 (it "
                    "reports each token's support, return_sampling_mask) without speculative decoding; an older "
                    "one fails at the first rollout."
                )
        if r.max_new_tokens < 1:
            errors.append("rollout.max_new_tokens must be >= 1.")
        if r.max_completion_tokens and r.max_completion_tokens < r.max_new_tokens:
            errors.append(
                "rollout.max_completion_tokens (whole trajectory) must be >= rollout.max_new_tokens (one turn)."
            )
        if r.backend != "hf" and r.max_new_tokens >= r.max_model_len:
            errors.append(
                f"rollout.max_new_tokens ({r.max_new_tokens}) must be < rollout.max_model_len "
                f"({r.max_model_len}), which also holds the prompt."
            )
        if r.max_staleness < 0:
            errors.append("rollout.max_staleness must be >= 0.")
        if r.backend == "remote" and not r.engines:
            errors.append(
                'rollout.backend remote needs rollout.engines: ["host:port", ...] (rl.pool.worker processes).'
            )
        if r.engines and r.backend != "remote":
            errors.append("rollout.engines is only used with rollout.backend remote.")
        if r.push not in ("auto", "full", "fold", "native"):
            errors.append(f"rollout.push must be auto, full, fold or native, got {r.push!r}.")
        elif r.push != "auto" and r.backend != "remote":
            errors.append("rollout.push is only used with rollout.backend remote.")
        elif r.push in ("fold", "native") and not self.lora.rank:
            errors.append(f"rollout.push {r.push} sends LoRA adapters: it needs lora.rank.")
        elif r.push == "native" and self.lora.dora:
            errors.append(
                "rollout.push native loads the adapters into the engines as plain LoRA: lora.dora magnitudes "
                "cannot travel that way. Use rollout.push fold (or full)."
            )
        elif r.push in ("fold", "native") and (t.fsdp or t.cpu_offload):
            errors.append(f"rollout.push {r.push} is not supported with FSDP: use train.replicate_base, or push full.")
        if r.backend == "remote" and r.engines and len(r.engines) < int(os.environ.get("WORLD_SIZE", "1")):
            errors.append("rollout.engines: every trainer rank needs at least one engine.")
        if r.backend == "remote" and (m.multimodal or r.routing_replay != "off"):
            errors.append("rollout.backend remote does not support model.multimodal or rollout.routing_replay yet.")
        errors += _concurrency_errors(r)
        if r.max_staleness > 0 and r.backend == "hf":
            errors.append(
                "rollout.max_staleness > 0 needs an inference engine backend (vllm, sglang, ...): hf generates with "
                "the trained model itself."
            )
        from palingenesis.opd.sglang_rollout import config_errors as sglang_errors

        errors += sglang_errors(r, "rollout", m.multimodal)
        if r.url and r.backend not in ("vllm_server", "sglang_server"):
            errors.append("rollout.url (a running server) applies to rollout.backend vllm_server or sglang_server.")
        if r.backend == "sglang_server" and r.url and r.routing_replay != "off":
            warnings.append(
                "rollout.routing_replay with rollout.url: a running SGLang server must have been started with "
                "--enable-return-routed-experts."
            )
        if r.backend == "sglang_server" and r.url and (r.fp32_head or r.ssm_state_dtype != "float32"):
            warnings.append(
                "rollout.fp32_head / ssm_state_dtype with rollout.url: a running SGLang server keeps its own settings; "
                "start it with --enable-fp32-lm-head (and --mamba-ssm-dtype for hybrid models)."
            )
        if r.stale not in ("drop", "mask"):
            errors.append(f"rollout.stale must be drop or mask, got {r.stale!r}.")
        if r.inflight not in ("continue", "tag", "resume"):
            errors.append(f"rollout.inflight must be continue, tag or resume, got {r.inflight!r}.")
        elif r.inflight != "continue" and r.backend not in ("vllm", "remote"):
            errors.append(f"rollout.inflight {r.inflight} needs rollout.backend vllm or remote, got {r.backend!r}.")
        elif r.inflight != "continue" and r.max_staleness == 0:
            errors.append("rollout.inflight tag / resume is for rollout.max_staleness > 0 (nothing is in flight at 0).")
        if r.sync not in ("batch", "publish"):
            errors.append(f"rollout.sync must be batch or publish, got {r.sync!r}.")
        elif r.sync == "publish" and (r.max_staleness == 0 or r.backend not in ("vllm", "remote")):
            errors.append("rollout.sync publish needs rollout.max_staleness > 0 and rollout.backend vllm or remote.")
        if r.push_link not in ("tcp", "nccl", "gloo"):
            errors.append(f"rollout.push_link must be tcp, nccl or gloo, got {r.push_link!r}.")
        if r.push_dtype not in ("", "bfloat16"):
            errors.append(f'rollout.push_dtype must be "" or bfloat16, got {r.push_dtype!r}.')
        if r.backend != "remote" and (
            r.push_link != "tcp" or r.push_verify or r.push_dtype or r.min_engines or r.push_bucket_mb != 512
        ):
            errors.append(
                "rollout.push_link / push_verify / push_dtype / push_bucket_mb / min_engines are only used with "
                "rollout.backend remote."
            )
        if r.push_link != "tcp" and self.lora.rank and r.push != "full":
            errors.append(
                f"rollout.push_link {r.push_link} sends full weights: with lora.rank set rollout.push full (adapter "
                "pushes are megabytes and stay on tcp)."
            )
        if r.push_bucket_mb < 1:
            errors.append("rollout.push_bucket_mb must be >= 1.")
        if r.min_engines < 0 or r.min_engines > len(r.engines) or r.reconnect_s <= 0:
            errors.append("rollout.min_engines must be in [0, len(rollout.engines)] and rollout.reconnect_s > 0.")
        if r.max_staleness > 8:
            warnings.append(
                f"rollout.max_staleness {r.max_staleness}: published recipes stay within 1-8 policy versions."
            )
        if r.max_refill < 0:
            errors.append("rollout.max_refill must be >= 0.")
        if isinstance(r.straggler_carry, bool) or not isinstance(r.straggler_carry, int) or r.straggler_carry < 0:
            errors.append(f"rollout.straggler_carry must be an integer >= 0 (0 = off), got {r.straggler_carry!r}.")
        elif r.straggler_carry > 0 and r.max_staleness == 0:
            errors.append(
                "rollout.straggler_carry > 0 requires rollout.max_staleness > 0 "
                "(straggler groups carry into the next batch as partial rollouts)."
            )
        if r.ssm_state_dtype not in SSM_STATE_DTYPES:
            errors.append(f"rollout.ssm_state_dtype must be one of {SSM_STATE_DTYPES}, got {r.ssm_state_dtype!r}.")
        if r.backend == "hf" and (r.fp32_head or r.ssm_state_dtype != "float32"):
            errors.append(
                "rollout.fp32_head and rollout.ssm_state_dtype set the vLLM engine's precision; the hf backend "
                "generates with the trainer's model."
            )
        if "mamba_ssm_cache_dtype" in r.vllm_args:
            errors.append("rollout.vllm_args.mamba_ssm_cache_dtype: set rollout.ssm_state_dtype instead.")
        if r.fp32_head and "head_dtype" in (r.vllm_args.get("hf_overrides") or {}):
            errors.append("rollout.fp32_head sets hf_overrides.head_dtype; remove it from rollout.vllm_args.")
        if r.ssm_state_dtype == "bfloat16":
            warnings.append(
                "rollout.ssm_state_dtype bfloat16: the recurrent state is rounded at every decoding step, while the "
                "trainer keeps it in fp32: more sampler/trainer mismatch on recurrent layers (watch policy/mismatch_k3)."
            )
        if r.backend == "vllm_server" and r.url and r.fp32_head:
            warnings.append(
                "rollout.fp32_head with rollout.url: a running server keeps its own settings; start it with "
                '--hf-overrides \'{"head_dtype": "float32"}\' (and --mamba-ssm-cache-dtype for hybrid models).'
            )
        if r.backend in ("vllm", "sglang") and r.max_staleness == 0 and not r.sleep:
            warnings.append(
                "rollout.sleep false with max_staleness 0: the engine keeps its memory while training; "
                "fine only if gpu_memory_utilization leaves room for the trainer."
            )

        if not d.dataset:
            errors.append(
                "data.dataset is required (JSONL/parquet path or a Hugging Face dataset id), "
                "or pass dataset= to RLTrainer."
            )
        from palingenesis.rl.formats import FORMATS

        if d.format not in FORMATS:
            errors.append(f"data.format must be one of {FORMATS}, got {d.format!r}.")
        if d.eval_size < 0 or t.eval_samples < 0:
            errors.append("data.eval_size and train.eval_samples must be >= 0.")
        if d.revisit_after_steps < 0 or d.revisit_max_failed < 0 or d.revisit_max_partial < 0:
            errors.append(
                "data.revisit_after_steps, data.revisit_max_failed and data.revisit_max_partial must be >= 0 "
                "(revisit_after_steps 0 = no retry queue)."
            )
        if d.revisit_after_steps > 0 and d.revisit_partial_after_steps != -1 and d.revisit_partial_after_steps < 1:
            errors.append(
                "data.revisit_partial_after_steps must be >= 1 or -1 (half of revisit_after_steps): delays count "
                "policy versions, and a row is never served twice at one version."
            )
        if not 0.0 < d.revisit_share <= 1.0 or not 0.0 < d.revisit_partial_max_share <= 1.0:
            errors.append("data.revisit_share and data.revisit_partial_max_share must be in (0, 1].")
        if d.retire_above < 0:
            errors.append("data.retire_above must be >= 0 (0 = never retire prompts).")

        custom_env = e.type not in ENV_TYPES or python_env
        if e.type not in ENV_TYPES and ":" not in e.type:
            errors.append(f"env.type must be one of {ENV_TYPES} or 'module:Class' / 'file.py:Class', got {e.type!r}.")
        if e.type == "tools" and not e.tools:
            errors.append("env.type tools needs env.tools: ['module:function', ...].")
        if e.tools and e.type != "tools":
            errors.append(
                "env.tools is only used with env.type tools (a custom environment's public methods are its tools)."
            )
        if e.type == "single_turn" and e.args:
            errors.append("env.args are constructor arguments for a custom environment; single_turn has none.")
        if e.max_turns < 1:
            errors.append("env.max_turns must be >= 1.")
        if e.type == "single_turn" and e.allowed_tools:
            errors.append("env.allowed_tools filters an environment's tools; single_turn has none.")
        if e.tool_parser not in TOOL_PARSERS:
            errors.append(f"env.tool_parser must be one of {TOOL_PARSERS}, got {e.tool_parser!r}.")

        # the policy is sharded with FSDP2: train.fsdp, train.cpu_offload, and under torchrun unless the frozen base
        # is replicated (train.replicate_base with lora.rank)
        replicated = bool(t.replicate_base) and bool(self.lora.rank)
        in_world = os.environ.get("WORLD_SIZE", "1") != "1" and not replicated
        if t.replicate_base and not self.lora.rank:
            errors.append("train.replicate_base replicates a frozen base: it needs lora.rank (adapters).")
        if not isinstance(self.plugins.custom, list):
            errors.append("plugins.custom must be a list of plugin entries (module:Class or {class, args}).")
        elif self.plugins.custom and self.lora.rank:
            errors.append(
                "plugins.custom with lora.rank: trainer plugins run on full-weight RL only (the adapters replace "
                "the layers a plugin would change)."
            )
        if t.replicate_base and (t.fsdp or t.cpu_offload):
            errors.append("train.replicate_base is the alternative to FSDP: not with train.fsdp or train.cpu_offload.")
        if self.scenario.type or self.roles or self.scenario != RLScenarioConfig():
            from palingenesis.rl.scenarios.config import validate as validate_scenario

            errors += validate_scenario(
                self, sharded=in_world or t.fsdp or t.cpu_offload, python_rewards=python_rewards
            )
        elif loss.advantage_std == "role":
            errors.append("loss.advantage_std role: need a scenario (scenario.type).")
        if loss.advantage_std == "family":
            if self.scenario.type:
                errors.append(
                    "loss.advantage_std family is for single-agent RL; use loss.advantage_std role with a scenario."
                )
            elif not d.metrics_key:
                errors.append(
                    "loss.advantage_std family needs data.metrics_key (row fields naming each prompt's family)."
                )
        if loss.family_balance:
            if self.scenario.type:
                errors.append("loss.family_balance is for single-agent RL; use roles.<name>.share with a scenario.")
            elif not d.metrics_key:
                errors.append("loss.family_balance needs data.metrics_key (row fields naming each prompt's family).")
        if not 0.0 <= loss.is_floor < 1.0:
            errors.append(f"loss.is_floor must be in [0, 1) (0 = off), got {loss.is_floor}.")
        elif loss.is_floor > 0 and loss.type != "cispo":
            errors.append("loss.is_floor belongs to loss.type cispo (masked_is / aspo already use eps_low).")
        if loss.advantage_std_floor < 0:
            errors.append("loss.advantage_std_floor must be >= 0.")
        elif loss.advantage_std_floor > 0 and loss.advantage_std == "none":
            errors.append("loss.advantage_std_floor does nothing with loss.advantage_std none.")
        if not self.rewards and not python_rewards and not custom_env and not self.scenario.type:
            errors.append(
                "at least one reward is required: rewards: {<name>: {fn: math}} (or an environment with get_reward)."
            )
        for name, spec in self.rewards.items():
            if not spec.fn:
                errors.append(f"rewards.{name}.fn is required (a built-in or 'module:function').")
            if spec.weight == 0:
                warnings.append(f"rewards.{name}.weight is 0: it is logged but does not train.")
        uses_code = any(spec.fn == "code" for spec in self.rewards.values())
        if not 0.0 <= loss.aem_strength < 1.0:
            errors.append(f"loss.aem_strength must be in [0, 1) (got {loss.aem_strength}; 0 = off).")
        if loss.pos_adv_scale < 0 or loss.neg_adv_scale < 0:
            errors.append("loss.pos_adv_scale and loss.neg_adv_scale must be >= 0 (1.0 = symmetric).")
        elif loss.pos_adv_scale == 0 and loss.neg_adv_scale == 0:
            errors.append("loss.pos_adv_scale and loss.neg_adv_scale cannot both be 0 (no gradient).")
        if r.duet:
            if r.duet_min_group < 2:
                errors.append(f"rollout.duet_min_group must be >= 2 (got {r.duet_min_group}).")
            if loss.pass_k > 1 and r.duet_min_group <= loss.pass_k:
                errors.append(
                    f"rollout.duet_min_group ({r.duet_min_group}) must be > loss.pass_k ({loss.pass_k}): "
                    "a group with at most pass_k rollouts carries no pass@k gradient."
                )
            if r.duet_max_group and r.duet_max_group < r.duet_min_group:
                errors.append(
                    f"rollout.duet_max_group ({r.duet_max_group}) must be >= rollout.duet_min_group ({r.duet_min_group})."
                )
            if not 0.0 < r.duet_ema <= 1.0:
                errors.append(f"rollout.duet_ema must be in (0, 1] (got {r.duet_ema}).")
            if loss.aggregation != "prompt":
                warnings.append(
                    f"rollout.duet with loss.aggregation={loss.aggregation!r}: prompts allocated larger groups "
                    "weigh more heavily in the loss (use loss.aggregation: prompt for equal per-prompt weight)."
                )
        from palingenesis.components import is_known_or_custom_component

        if not is_known_or_custom_component("sandboxes", s.backend):
            errors.append(
                f"sandbox.backend must be one of {SANDBOX_BACKENDS} or a custom 'module:attr' / entry point, "
                f"got {s.backend!r}."
            )
        if s.backend == "agent_sandbox" and uses_code and not s.warmpool:
            errors.append("sandbox.backend agent_sandbox needs sandbox.warmpool (the SandboxWarmPool to claim from).")
        if not (s.connection == "in_cluster" or s.connection.startswith(("gateway:", "url:"))):
            errors.append(
                f"sandbox.connection must be in_cluster, gateway:<name>[/<namespace>] or url:<router url>, "
                f"got {s.connection!r}."
            )
        if uses_code and s.backend == "subprocess" and not s.allow_unsafe:
            errors.append(
                "sandbox.backend subprocess runs untrained model code with your permissions "
                "(it can read and delete your files). Use docker, or set sandbox.allow_unsafe true "
                "for development."
            )

        if not is_known_or_custom_component("rl_objectives", loss.type):
            errors.append(
                f"loss.type must be one of {LOSSES} or a custom 'module:attr' / entry point, got {loss.type!r}."
            )
        if loss.baseline not in BASELINES:
            errors.append(f"loss.baseline must be one of {BASELINES}, got {loss.baseline!r}.")
        if loss.baseline == "cips":
            if loss.cips_answer_mode not in ("auto", "boxed", "after_think"):
                errors.append(
                    f"loss.cips_answer_mode must be 'auto', 'boxed', or 'after_think', got {loss.cips_answer_mode!r}."
                )
            if not (0.0 <= loss.cips_beta < 1.0):
                errors.append(f"loss.cips_beta must be in [0, 1), got {loss.cips_beta!r}.")
            if loss.cips_max_boundaries < 1:
                errors.append(f"loss.cips_max_boundaries must be >= 1, got {loss.cips_max_boundaries!r}.")
            if self.scenario.type:
                errors.append("loss.baseline cips is not supported with a multi-role scenario (scenario.type).")
            if m.multimodal:
                errors.append("loss.baseline cips scores text prefixes only: not supported with model.multimodal yet.")
        if loss.baseline == "leave_one_out" and loss.advantage_std == "group":
            errors.append(
                "loss.baseline leave_one_out with loss.advantage_std group does nothing: the leave-one-out advantage "
                "is n / (n - 1) x the mean-baseline one, and the group's std divides that factor out. Use "
                "advantage_std batch or none."
            )
        if isinstance(loss.pass_k, bool) or not isinstance(loss.pass_k, int) or loss.pass_k < 1:
            errors.append(f"loss.pass_k must be an integer >= 1 (1 = pass@1, off), got {loss.pass_k!r}.")
        elif loss.pass_k > 1:
            if loss.pass_k >= r.group_size:
                errors.append(
                    f"loss.pass_k {loss.pass_k} needs rollout.group_size > pass_k (got {r.group_size}): with k = n "
                    "every rollout of a group is credited with the group's best reward, and no advantage is left."
                )
            if self.scenario.type:
                errors.append("loss.pass_k is not supported with a multi-role scenario (scenario.type).")
        if loss.type == "reinforce":
            if r.max_staleness > 0:
                errors.append(
                    "loss.type reinforce has no importance ratio: it is unbiased only on samples of the policy being "
                    f"trained, and rollout.max_staleness {r.max_staleness} trains on samples of older versions. Set "
                    "rollout.max_staleness 0, or use cispo (the same estimator with the ratio, capped at is_cap)."
                )
            if r.think_skip:
                errors.append(
                    "loss.type reinforce cannot train rollout.think_skip: the forced token was not sampled from the "
                    "policy and needs its importance weight. Use masked_is or cispo."
                )
            if r.kv_cache_dtype or r.quantization:
                warnings.append(
                    "loss.type reinforce with FP8 rollouts (rollout.kv_cache_dtype / quantization): the sampler is a "
                    "quantized policy and reinforce does not correct for it (seq_mask only drops the worst "
                    "trajectories); cispo applies the ratio."
                )
        if loss.proximal not in ("step", "reference"):
            errors.append(f"loss.proximal must be step or reference, got {loss.proximal!r}.")
        if loss.behaviour_weight not in ("clamp", "mask"):
            errors.append(f"loss.behaviour_weight must be clamp or mask, got {loss.behaviour_weight!r}.")
        if loss.type != "decoupled" and (loss.proximal != "step" or loss.behaviour_weight != "clamp"):
            errors.append("loss.proximal and loss.behaviour_weight belong to loss.type decoupled.")
        if loss.type == "decoupled" and loss.proximal == "reference" and not loss.kl_ref:
            errors.append(
                'loss.proximal reference clips against loss.kl_ref\'s policy: set loss.kl_ref ("start" or a checkpoint) '
                "and loss.kl_ref_reset (steps between resets of the proximal policy to the current one)."
            )
        if not 0 < loss.ipo_eps < 1:
            errors.append(
                f"loss.ipo_eps is a bound on |π - μ| (probabilities): it must be in (0, 1), got {loss.ipo_eps}."
            )
        if loss.advantage_std not in ADVANTAGE_STD:
            errors.append(f"loss.advantage_std must be one of {ADVANTAGE_STD}, got {loss.advantage_std!r}.")
        if loss.aggregation not in AGGREGATIONS:
            errors.append(f"loss.aggregation must be one of {AGGREGATIONS}, got {loss.aggregation!r}.")
        if loss.type == "gspo" and loss.aggregation != "prompt":
            errors.append(
                "loss.type gspo is a sequence-level objective: its aggregation is fixed "
                "(mean over a group's sequences); leave loss.aggregation at prompt."
            )
        if loss.truncation not in TRUNCATION:
            errors.append(f"loss.truncation must be one of {TRUNCATION}, got {loss.truncation!r}.")
        if loss.kl_coef < 0 or loss.kl_ref_reset < 0:
            errors.append("loss.kl_coef and loss.kl_ref_reset must be >= 0.")
        if e.image_results not in ("tool", "user"):
            errors.append(f'env.image_results must be "tool" or "user", got {e.image_results!r}.')
        if e.max_images < 0 or e.image_prune_slack < 0:
            errors.append("env.max_images and env.image_prune_slack must be >= 0.")
        if m.multimodal:
            if r.backend == "vllm_server":
                errors.append(
                    "model.multimodal with rollout.backend vllm_server is not supported: the server is driven "
                    "through /v1/completions, which takes no images. Use backend vllm (in-process) or hf."
                )
            if loss.kl_ref:
                errors.append(
                    "model.multimodal with loss.kl_ref is not supported yet (the reference reads tokens only)."
                )
            if t.prompt_sharing == "on":
                errors.append("model.multimodal with train.prompt_sharing on is not supported: use auto or off.")
            for name in ("min_pixels", "max_pixels"):
                if getattr(m, name) < 0:
                    errors.append(f"model.{name} must be a number of pixels (0: the checkpoint's own).")
        elif m.train_vision_tower or m.train_projector or e.max_images:
            errors.append("model.train_vision_tower / train_projector and env.max_images need model.multimodal: true.")
        if not math.isfinite(loss.observation_weight) or loss.observation_weight < 0:
            errors.append(f"loss.observation_weight must be a finite number >= 0, got {loss.observation_weight}.")
        for pattern in loss.observation_exclude or []:
            try:
                re.compile(str(pattern))
            except re.error as error:
                errors.append(f"loss.observation_exclude: {pattern!r} is not a regular expression ({error}).")
        if (loss.kl_coef > 0 or loss.kl_ref_reset > 0) and not loss.kl_ref:
            errors.append('loss.kl_coef / kl_ref_reset need loss.kl_ref ("start" or a checkpoint).')
        # FSDP2 shards the policy with train.fsdp, with train.cpu_offload and under torchrun (rl.parallel)
        sharded = t.fsdp or t.cpu_offload or in_world
        if loss.kl_ref and sharded:
            errors.append("loss.kl_ref is not supported with FSDP yet (train.fsdp, train.cpu_offload, torchrun).")
        if loss.baseline == "cips" and sharded:
            errors.append(
                "loss.baseline cips is not supported with FSDP yet (train.fsdp, train.cpu_offload, torchrun)."
            )
        if not 0 < loss.eps_low < 1 or loss.eps_high <= 0:
            errors.append("loss.eps_low must be in (0, 1) and loss.eps_high > 0.")
        if loss.is_cap < 1:
            errors.append(f"loss.is_cap must be >= 1, got {loss.is_cap}.")
        if not 0 < loss.icepop_low < 1 < loss.icepop_high:
            errors.append("loss.icepop_low must be in (0, 1) and loss.icepop_high > 1.")
        if r.stop_resample < 0:
            errors.append("rollout.stop_resample must be >= 0.")
        elif r.stop_resample:
            errors.append(
                "rollout.stop_resample is for evaluation outside training (run_episodes): in a training run it would "
                "also change the run's own evaluations."
            )
        if not 0.0 <= r.think_skip < 1.0:
            errors.append("rollout.think_skip must be in [0, 1).")
        if r.hint_rollouts < 1:
            errors.append(f"rollout.hint_rollouts must be >= 1, got {r.hint_rollouts}.")
        if r.branch_max_forks < 0 or r.branch_size < 2:
            errors.append("rollout.branch_max_forks must be >= 0 and rollout.branch_size >= 2.")
        if r.guided_steps < 0:
            errors.append(f"rollout.guided_steps must be >= 0, got {r.guided_steps}.")
        if t.mismatch_backoff_threshold < 0 or not 0.0 < t.mismatch_backoff_factor < 1.0:
            errors.append("train.mismatch_backoff_threshold must be >= 0 and mismatch_backoff_factor in (0, 1).")
        if self.logging.drift_sentinel_every < 0:
            errors.append("logging.drift_sentinel_every must be >= 0.")
        for name in ("update_ratio_every", "update_kl_every"):
            if getattr(self.logging, name) < 0:
                errors.append(f"logging.{name} must be >= 0 (0 = off).")
        if self.logging.update_kl_every > 0 and self.model.multimodal:
            errors.append("logging.update_kl_every scores text rollouts only: not with model.multimodal.")
        if r.think_skip and loss.type == "gspo":
            errors.append("rollout.think_skip needs a token-level loss (its forced token has its own ratio), not gspo.")
        if loss.seq_mask < 0:
            errors.append("loss.seq_mask must be >= 0 (0 = off).")
        if loss.overlong_buffer < 0 or loss.overlong_buffer >= self.completion_budget:
            errors.append(f"loss.overlong_buffer must be in [0, the completion budget {self.completion_budget}).")

        if t.lr_scheduler not in ("constant", "cosine"):
            errors.append(f"train.lr_scheduler must be 'constant' or 'cosine', got {t.lr_scheduler!r}.")
        if t.prompt_sharing not in ("auto", "on", "off"):
            errors.append(f"train.prompt_sharing must be auto, on or off, got {t.prompt_sharing!r}.")
        if t.prompt_sharing == "on":
            from palingenesis.compat import transformers_error

            if message := transformers_error("train.prompt_sharing on (SeCO trees)"):
                errors.append(message)
        if t.packing not in PACKING_MODES:
            errors.append(f"train.packing must be one of {PACKING_MODES}, got {t.packing!r}.")
        elif t.packing != "padded":
            if m.multimodal:
                errors.append(
                    f"train.packing {t.packing} with model.multimodal: image placeholders expand inside the "
                    "model's forward, which a packed row does not lay out. Use train.packing padded."
                )
            if t.packing == "tree" and r.routing_replay != "off":
                errors.append(
                    "train.packing tree with rollout.routing_replay: the tree forwards a shared prefix once, so it "
                    "can replay one routing for it, while the engine routed every rollout by itself. Use "
                    "train.packing varlen (or padded) with routing replay."
                )
            if t.packing == "tree" and t.prompt_sharing == "on":
                errors.append(
                    "train.prompt_sharing on with train.packing tree: the tree already forwards every shared prefix "
                    "once (prompts included, across groups). Leave prompt_sharing at auto or off."
                )
        gather = t.packing_gather_tokens
        if isinstance(gather, bool) or not isinstance(gather, int) or gather < 0:
            errors.append(
                f"train.packing_gather_tokens must be an integer >= 0 (0 = 8 x train.micro_tokens), got {gather!r}."
            )
        elif gather and t.packing != "tree":
            errors.append("train.packing_gather_tokens: only used with train.packing tree.")
        elif 0 < gather < t.micro_tokens:
            errors.append(
                f"train.packing_gather_tokens ({gather}) must be >= train.micro_tokens ({t.micro_tokens}): a "
                "sequence alone gathers its own length."
            )
        if t.prompt_sharing == "on" and (t.fsdp or t.cpu_offload or in_world):
            errors.append("train.prompt_sharing on runs the tree forward on an unsharded model: not with FSDP.")
        if m.gradient_checkpointing not in ("auto", "none", "selective", "full"):
            errors.append(
                f"model.gradient_checkpointing must be auto, none, selective or full, got {m.gradient_checkpointing!r}."
            )
        world = int(os.environ.get("WORLD_SIZE", "1"))
        if world > 1 and r.batch_prompts % world:
            errors.append(f"rollout.batch_prompts ({r.batch_prompts}) must be divisible by the {world} ranks.")
        if world > 1 and r.backend == "hf" and not replicated:
            errors.append(
                "rollout.backend hf generates with the sharded model: under torchrun every rank would "
                "run FSDP collectives inside generate() out of step. Use vllm (one engine per rank)."
            )
        if world > 1 and r.backend in ("vllm_server", "sglang_server"):
            errors.append(
                f"rollout.backend {r.backend} is single-process; under torchrun use {r.backend.split('_')[0]} (one "
                "engine per rank) or remote."
            )
        if (t.fsdp or t.cpu_offload) and r.backend == "hf" and r.max_staleness:
            errors.append("rollout.backend hf generates with the sharded trainer model: max_staleness must be 0.")
        if t.bf16_rounding not in ("stochastic", "kahan"):
            errors.append(f"train.bf16_rounding must be stochastic or kahan, got {t.bf16_rounding!r}.")
        if t.optimizer not in ("adamw", "adamw_bf16", "actgra", "muon", "adamw8bit", "paged_adamw8bit"):
            errors.append(
                "train.optimizer must be adamw, adamw_bf16, actgra, muon, adamw8bit or paged_adamw8bit, got "
                f"{t.optimizer!r}."
            )
        elif t.optimizer == "actgra":
            if t.fsdp or t.cpu_offload or in_world:
                errors.append("train.optimizer actgra steps the bf16 weights of one GPU: not with FSDP, cpu_offload "
                              "or several ranks yet.")  # fmt: skip
            if self.lora.rank:
                errors.append("train.optimizer actgra trains full weights: not with lora.rank (adapters are small).")
            if self.cmr.enabled:
                errors.append("train.optimizer actgra: cmr corrects dense gradients, which actgra never forms.")
            if t.prompt_sharing == "on":
                errors.append("train.optimizer actgra: prompt_sharing on is not supported (use off or auto).")
            if t.actgra_rank < 1 or t.actgra_refresh < 1 or t.actgra_sketch_tokens < t.actgra_rank:
                errors.append("train.actgra_rank and actgra_refresh must be >= 1 and actgra_sketch_tokens >= the rank.")
            if t.actgra_rounding not in ("kahan", "remainder8"):
                errors.append(f"train.actgra_rounding must be kahan or remainder8, got {t.actgra_rounding!r}.")
        elif t.optimizer == "adamw_bf16":
            if t.fsdp or t.cpu_offload or in_world:
                errors.append(
                    "train.optimizer adamw_bf16 replaces the fp32 masters of one GPU; FSDP keeps fp32 shards (and "
                    "cpu_offload / several ranks run FSDP): use adamw there."
                )
            if self.lora.rank:
                errors.append(
                    "train.optimizer adamw_bf16 with lora.rank: the adapters are fp32 parameters already (megabytes); "
                    "use adamw."
                )
        elif t.optimizer not in ("adamw", "muon") and (t.fsdp or t.cpu_offload or in_world):
            errors.append(
                f"train.optimizer {t.optimizer} (bitsandbytes) steps local tensors: not with FSDP or cpu_offload."
            )
        if t.optimizer in ("adamw8bit", "paged_adamw8bit") and 0 < t.adam_eps < 1e-8:
            errors.append(
                f"train.adam_eps {t.adam_eps:g} with {t.optimizer}: 8-bit moments round small second moments to 0, "
                "and an eps below 1e-8 then lets their updates explode. Leave adam_eps at 0 (auto: 1e-8) or set >= 1e-8."
            )
        if t.adam_eps < 0:
            errors.append("train.adam_eps must be >= 0 (0 = auto).")
        if t.embed_eps < 0:
            errors.append("train.embed_eps must be >= 0 (0 = use train.adam_eps).")
        elif t.embed_eps > 0:
            if self.lora.rank:
                errors.append("train.embed_eps sets the epsilon of embeddings / LM head, which lora.rank freezes.")
            if t.optimizer in ("adamw8bit", "paged_adamw8bit") and t.embed_eps < 1e-8:
                errors.append(f"train.embed_eps {t.embed_eps:g} with {t.optimizer}: 8-bit moments need eps >= 1e-8.")
        if t.steps < 1 or t.micro_tokens < 1:
            errors.append("train.steps and train.micro_tokens must be >= 1.")
        errors += self.moe.validate()
        if r.routing_replay not in ("auto", "on", "off"):
            errors.append(f"rollout.routing_replay must be auto, on or off (got {r.routing_replay!r}).")
        if self.cmr.enabled:
            errors += self.cmr.validate()
            if sharded:
                errors.append(
                    "cmr is single-GPU only (the update correction needs the full parameters); turn off fsdp "
                    "(train.fsdp, train.cpu_offload, torchrun)"
                )
        if self.lora.rank != 0 or self.lora != RLLoRAConfig():
            from palingenesis.rl.adapters import validate as validate_lora

            lora_errors, lora_warnings = validate_lora(self, sharded)
            errors += lora_errors
            warnings += lora_warnings
        adapters = isinstance(self.lora.rank, int) and self.lora.rank > 0
        if adapters and t.learning_rate > 1e-3:
            warnings.append(f"train.learning_rate {t.learning_rate} with lora: high even for adapters.")
        elif not adapters and t.learning_rate > 1e-5:
            warnings.append(f"train.learning_rate {t.learning_rate}: RL recipes use 5e-7 to 2e-6.")

        errors.extend(self.eval_tasks.errors())
        errors.extend(
            self.eval_tasks.trainer_errors(
                save_steps=self.train.save_steps, eval_every=self.train.eval_every, trainer="rl"
            )
        )
        if self.eval_tasks.is_async and self.scenario.type:
            errors.append("eval_tasks.placement async is not supported with multi-role scenarios yet.")


CONCURRENCY = ("fixed", "kv")


def _concurrency_errors(r: RLRolloutConfig) -> list[str]:
    """rollout.concurrency and rollout.token_allowance (palingenesis.rl.concurrency)."""
    errors: list[str] = []
    defaults = RLRolloutConfig()
    tuning = (
        "concurrency_min",
        "concurrency_max",
        "kv_usage_low",
        "kv_usage_high",
        "concurrency_poll_s",
        "concurrency_request_tokens",
    )
    if r.concurrency not in CONCURRENCY:
        errors.append(f"rollout.concurrency must be one of {CONCURRENCY}, got {r.concurrency!r}.")
    elif r.concurrency == "kv":
        if r.backend not in ("vllm_server", "remote"):
            errors.append(
                f"rollout.concurrency kv sizes the requests sent to a vLLM server or to engine workers from their "
                f"KV-cache use (rollout.backend vllm_server or remote); rollout.backend {r.backend} "
                + {
                    "vllm": "adds every request to its own engine's batch, where vLLM admits and preempts by itself.",
                    "sglang": "adds every request to its own engine's queue, where SGLang admits by itself.",
                    "sglang_server": "is not read for its load yet (SGLang's metrics are not vLLM's): bound the "
                    "requests in flight with rollout.max_num_seqs.",
                }.get(r.backend, "generates with the trainer's model.")
            )
        if isinstance(r.concurrency_min, bool) or not isinstance(r.concurrency_min, int) or r.concurrency_min < 1:
            errors.append(f"rollout.concurrency_min must be an integer >= 1, got {r.concurrency_min!r}.")
        if isinstance(r.concurrency_max, bool) or not isinstance(r.concurrency_max, int) or r.concurrency_max < 0:
            errors.append(
                f"rollout.concurrency_max must be an integer >= 0 (0 = rollout.max_num_seqs or its automatic value), got "
                f"{r.concurrency_max!r}."
            )
        elif isinstance(r.concurrency_min, int) and 0 < r.concurrency_max < r.concurrency_min:
            errors.append(
                f"rollout.concurrency_max ({r.concurrency_max}) must be >= rollout.concurrency_min "
                f"({r.concurrency_min})."
            )

        def number(value) -> bool:  # (a quoted YAML value arrives as a string)
            return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)

        if not (number(r.kv_usage_low) and number(r.kv_usage_high) and 0.0 < r.kv_usage_low < r.kv_usage_high <= 1.0):
            errors.append(
                "rollout.kv_usage_low and kv_usage_high are KV-cache usage fractions with 0 < low < high <= 1, got "
                f"{r.kv_usage_low!r} and {r.kv_usage_high!r}."
            )
        expected = r.concurrency_request_tokens
        if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
            errors.append(
                f"rollout.concurrency_request_tokens must be an integer >= 0 (0 = unknown), got {expected!r}."
            )
        elif expected > r.max_model_len:
            errors.append(
                f"rollout.concurrency_request_tokens ({expected}) is above rollout.max_model_len ({r.max_model_len}): "
                "no request holds more."
            )
        if not (number(r.concurrency_poll_s) and r.concurrency_poll_s > 0):
            errors.append(f"rollout.concurrency_poll_s must be > 0 seconds, got {r.concurrency_poll_s!r}.")
    else:
        changed = [name for name in tuning if getattr(r, name) != getattr(defaults, name)]
        if changed:
            errors.append(
                f"rollout.{', rollout.'.join(changed)}: only used with rollout.concurrency kv (concurrency is fixed)."
            )
    allowance = r.token_allowance
    if (
        isinstance(allowance, bool)
        or not isinstance(allowance, int | float)
        or not math.isfinite(allowance)
        or allowance < 0
    ):
        errors.append(f"rollout.token_allowance must be a finite number >= 0 (0 = off), got {r.token_allowance!r}.")
    return errors


class RLConfigError(PalingenesisError):
    """Raised when the RL config has settings that would train wrongly or not at all."""


PACKING_GATHER_FACTOR = 8  # train.packing_gather_tokens 0: this many times train.micro_tokens


def packing_gather_tokens(config: RLConfig) -> int:
    """The gathered K/V rows a tree micro-batch may reach (train.packing_gather_tokens, or its automatic value)."""
    t = config.train
    return t.packing_gather_tokens or PACKING_GATHER_FACTOR * t.micro_tokens


def truncated_sampling(config: RLConfig) -> bool:
    """Whether training rollouts sample with top-p / top-k (the trainer renormalises over each token's support)."""
    return config.rollout.top_p < 1 or config.rollout.top_k > 0


def sampler_candidates(config: RLConfig) -> int:
    """The sampler's most likely tokens the engine returns per sampled token of a training rollout (0 = none):
    rollout.top_k + CANDIDATE_SLACK with truncated sampling (the whole support), loss.score_centering_k with score
    centering, the larger of the two with both."""
    need = config.rollout.top_k + CANDIDATE_SLACK if truncated_sampling(config) else 0
    if config.loss.score_centering != "off":
        need = max(need, config.loss.score_centering_k)
    return need


def training_sampling(config: RLConfig):
    """How training rollouts are sampled: rollout.temperature (a float) for plain sampling, as before; an
    opd.rollout.Sampling with top_p / top_k and the candidates the trainer needs otherwise."""
    r = config.rollout
    candidates = sampler_candidates(config)
    if not candidates:
        return r.temperature
    from palingenesis.opd.rollout import Sampling

    return Sampling(r.temperature, r.top_p, r.top_k, candidates=candidates)


def max_num_seqs(config: RLConfig) -> int:
    """vLLM's max_num_seqs for the policy engine: rollout.max_num_seqs, or every sequence one
    step generates at once (x the steps in flight), at least vLLM's own 256, at most 2048.
    """
    r = config.rollout
    if r.max_num_seqs > 0:
        return r.max_num_seqs
    # speculative refill launches up to ~2x the batch at once (see pipeline._collect)
    return min(2048, max(256, 2 * r.batch_prompts * r.group_size * (1 + r.max_staleness)))
