"""RL trainer: rollouts in the background, one policy-gradient step per batch.

Per step:
  1. the orchestrator hands over a batch of scored groups, sampled with weights at most
     rollout.max_staleness versions old (pipeline.py: rollouts, rewards, dynamic sampling)
  2. advantages are assigned (group-relative) and the policy scores its trained tokens:
     one forward/backward over token-budgeted micro-batches, the objective of losses.py
  3. clipped AdamW step on fp32 master weights (bf16 compute), then the new weights are
     published to the rollout engine

Launch:
    pgs rl --config configs/rl_math.yaml                                   # one GPU
    torchrun --nproc_per_node 8 -m palingenesis.rl.trainer --config ...    # data parallel, FSDP2
    (multi-node: examples/rl/slurm.sbatch)

Or from Python, with your own rewards and environment:
    from palingenesis.rl import RLConfig, RLTrainer
    RLTrainer(RLConfig.from_yaml("configs/rl_math.yaml"), rewards=[my_reward]).train()
"""

import contextlib
import copy
import functools
import inspect
import json
import logging
import os
import random
import shlex
import shutil
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import torch
from transformers import AutoTokenizer

from palingenesis import multimodal, runlog, runstats
from palingenesis.accelerator import check_visible_devices
from palingenesis.hooks import PolicyPlugins
from palingenesis.kernels import (
    apply_activation_checkpointing,
    apply_liger_kernel,
    match_vllm_gated_norm,
    model_type_of,
)
from palingenesis.logging import Tracker
from palingenesis.logits import final_hidden_states, output_head, verify_output_head
from palingenesis.lora import set_adapter
from palingenesis.memory import trim_host_memory
from palingenesis.moe import RouterBalancer, config_is_moe
from palingenesis.multimodal import VisionProcessor
from palingenesis.opd.fused_rkl import unwrap
from palingenesis.opd.orchestrator import Orchestrator, PublishedWeights
from palingenesis.opd.rollout import (
    HFRollout,
    VLLMColocateRollout,
    VLLMServer,
    VLLMServerRollout,
    checkpoint_named_parameters,
    engine_capabilities,
    precision_options,
    serve_flags,
)
from palingenesis.opd.sglang_rollout import (
    SGLangRollout,
    SGLangServer,
    SGLangServerRollout,
    server_option_errors,
)
from palingenesis.opd.sglang_rollout import engine_options as sglang_engine_options
from palingenesis.opd.teachers import end_of_turn_id, load_causal_lm, right_pad
from palingenesis.opd.trainer import (
    TRAINER_STATE_FILE,
    RunLog,
    checkpoint_steps,
    end_rows,
    kept_checkpoints,
    prunable_checkpoints,
    reproduce_rows,
    resume_hint,
    step_time,
    student_stop_ids,
    task_names,
    trainer_state,
)
from palingenesis.optim import clip_or_measure_grad_norm_, lr_scale_at
from palingenesis.rl.adapters import PolicyAdapters, is_adapter_checkpoint
from palingenesis.rl.chat import ChatFormat
from palingenesis.rl.config import (
    RLConfig,
    RLConfigError,
    max_num_seqs,
    packing_gather_tokens,
    sampler_candidates,
    training_sampling,
    truncated_sampling,
)
from palingenesis.rl.data import PromptSampler, check_row_limits, load_rows, prompt_messages, split_rows
from palingenesis.rl.env import EnvPool, ToolEnv, row_tools
from palingenesis.rl.formats import convert
from palingenesis.rl.losses import (
    LowPrecisionWeight,
    SamplerCandidates,
    assign_advantages,
    decoupled_metrics,
    mismatch_by_bucket,
    mismatch_metrics,
    observation_weights,
    policy_loss,
    sampled_logprobs,
    sampling_metrics,
    target_logprobs,
    token_weights,
)
from palingenesis.rl.parallel import MasterWeights, Parallel, mean_stats
from palingenesis.rl.pipeline import RLBatch, RLPipeline
from palingenesis.rl.rewards import code_reward, load_object, resolve_rewards
from palingenesis.rl.sandbox import make_sandbox
from palingenesis.rl.trajectory import Trajectory
from palingenesis.rollouts import DROPPED_METRIC, RolloutSink, rl_record
from palingenesis.seco import use_chunk_attention
from palingenesis.terminal import job_fact
from palingenesis.tree_packing import PackedRow, PackingError, forward_packed, pack_amortized

logger = logging.getLogger(__name__)

# Step 0 trains on rollouts of the initial weights scored by the same weights, so its policy/mismatch_k3 is the rollout
# engine's and the trainer's numerics alone (logged as policy/mismatch_k3_step0). bf16 rounding differences stay well
# below this; above it the two compute different distributions (weights not loaded, a chat template, stop token or
# temperature difference, FP8 rollouts, kernels that disagree), and the importance weights correct a bug, not rounding.
MISMATCH_K3_STEP0_WARN = 1e-2
REPLICA_CHECK_EVERY = 50  # steps between checks that the replicas of a replicated base hold the same adapters

# Step metrics with an alarm: the share of `pgs rollouts` whose limit and explanation they take
ALARMS = {  # over every finished group: a prompt whose rollouts are all cut is not among the groups that train
    "outcome/truncated": "length_share",
    "outcome/turn_limit": "turns_share",
    "outcome/tool_errors": "tool_error_rate",
    "outcome/rollout_errors": "error_share",
    "groups/zero_variance": "zero_variance_share",
    "behavior/text_loop": "loop_share",
}

# The numbers a decision is made on, at the start of the `step N |` line; the others follow by name
FIRST = (
    "outcome/reward_all",
    "outcome/pass@",
    "reward",
    "loss",
    "groups/zero_variance",
    "outcome/all_fail",
    "outcome/all_pass",
    "outcome/truncated",
    "outcome/completion_len",
    "policy/update_kl",
    "policy/kl_ref",
    "policy/clipped",
    "policy/mismatch_k3",
    "policy/entropy",
    "grad_norm",
    "lr",
    "time/step",
)
EVAL_FIRST = ("reward", "reward_se", "n", "pass@1", "reward_change", "reward_change_se")

# Limits of the policy's own metrics. Both are choices, not laws: the alarm says the limit it used
POLICY_ALARMS = {
    "policy/clipped": (
        0.3,
        "the importance weights of many tokens are cut: the rollouts are older than the policy can move; lower the "
        "learning rate or rollout.max_staleness",
    ),
    "policy/kl_ref": (
        0.5,
        "the policy is far from its reference (nats a token): check the held-out reward, lower the learning rate or "
        "raise loss.kl_coef",
    ),
}

# Statistics summed over data-parallel ranks (the rest are averaged)
_SUMMED = {
    "behavior/unmeasured",  # trajectories the behaviour metrics could not measure (palingenesis.audit.live)
    "rollout_tokens",
    "rollout_tok_s",
    "trained_tokens",
    "trained_sequences",
    "observation_tokens",
    "groups/launched",
    "groups/kept",
    "groups/carried",
    "groups/verifier_failed",
    "outcome/groups",
    "outcome/rollouts",
    "prompts_retired",
    # the prompt sampler's cumulative counters: each rank's shard is disjoint, so the run's totals are sums
    "sampler/rows_tried",
    "sampler/rows_ever_solved",
    "sampler/rows_failed_once",
    "sampler/rows_solved_after_fail",
    "sampler/revisits_pending",
    "sampler/revisits_served",
    "sampler/cooldown_overrides",
    DROPPED_METRIC,
    # rollout.concurrency kv: each rank's own engines (rollout/kv_usage, the highest of an engine's, is averaged)
    "rollout/concurrency_cap",
    "rollout/concurrency",
    "rollout/concurrency_peak",
    "rollout/requests_waiting",
    "rollout/requests_running",
    "rollout/preemptions",
    "rollout/gate_waits",
    "rollout/gate_wait_s",
    "rollout/launches_deferred",
}


class RLTrainer:
    """Reinforcement learning of a causal LM against rewards, single- or multi-turn.

    rewards        callables (or (callable, weight) pairs, or {name: callable}) added to the
                   config's `rewards:`; see palingenesis.rl.rewards for their signature
    env            an environment class (or factory) replacing env.type; see palingenesis.rl.env
    dataset        rows (a list of dicts or a datasets.Dataset) replacing data.dataset
    eval_dataset   held-out rows replacing data.eval_dataset / data.eval_size
    """

    plugins = PolicyPlugins([], None, "rl")  # replaced in __init__ (a default for partly built trainers)

    # lora.rank > 0: the policy's low-rank adapters (palingenesis.rl.adapters); None: every weight trains
    adapters: PolicyAdapters | None = None
    lr_scales: tuple[float, ...] = ()  # per optimizer group, with adapters (LoRA+); empty: one rate for all
    _families: tuple[str, ...] = ()  # sorted task family names for multi-rank advantage_std: family
    # scenario.type: multi-role episodes (palingenesis.rl.scenarios); None: single-agent RL
    scenario = None
    role_specs: dict = {}
    servers: dict = {}  # further vLLM servers: one per adapter with its own engine, one for the frozen base
    # rollout.top_p / top_k, loss.score_centering: the sampler's candidates per sampled token (0 = none), and whether
    # the policy is renormalised over them (truncated sampling)
    candidates: int = 0
    renormalise: bool = False
    proximal_reference: bool = False  # loss.type decoupled with loss.proximal reference: clip against loss.kl_ref
    mask_stale: bool = False  # rollout.stale mask: tokens older than max_staleness leave the loss, not their group

    # measurements with a cost (palingenesis.probes): None unless their logging option is on
    update_ratio = None
    update_kl = None

    def __init__(
        self,
        config: RLConfig,
        rewards: list | dict | None = None,
        env: Callable | None = None,
        dataset: Any = None,
        eval_dataset: Any = None,
    ):
        config = copy.deepcopy(config)
        if dataset is not None and not config.data.dataset:
            config.data.dataset = "<python>"
        for warning in config.validate(python_rewards=bool(rewards), python_env=env is not None):
            logger.warning(warning)
        self.config = config
        m, r, t = config.model, config.rollout, config.train
        check_visible_devices()
        self.parallel = Parallel(
            t.fsdp, t.cpu_offload, t.reshard_after_forward, replicated=t.replicate_base and bool(config.lora.rank)
        )
        rank, world = self.parallel.rank, self.parallel.world
        self.device = self.parallel.device
        # trainer plugins (palingenesis.hooks.PolicyPlugins), e.g. quantisation-aware training; no optimizer-step
        # hooks or parameter groups: with fp32 masters or FSDP shards the optimizer does not step the module's parameters
        self.plugins = PolicyPlugins(
            config.plugins.custom,
            config,
            "rl",
            rank=rank,
            world_size=world,
            device=torch.device(self.device),
            output_dir=t.output_dir,
            total_steps=t.steps,
            is_fsdp=t.fsdp,
            optimizer_hooks=False,
        )
        self.rng = random.Random(t.seed + rank)
        torch.manual_seed(t.seed + rank)
        os.makedirs(t.output_dir, exist_ok=True)

        # Tokenizer, data, rewards and environment first: mistakes surface before any weights load.
        self.tok = AutoTokenizer.from_pretrained(m.policy)
        # a multimodal policy: the tokenizer carries its image processor (palingenesis.multimodal), which the
        # rollout pipeline, the HF engine and the train step all expand and position images with
        self.vision = None
        if m.multimodal:
            self.vision = VisionProcessor.from_pretrained(m.policy, self.tok, m.min_pixels, m.max_pixels)
            multimodal.attach(self.tok, self.vision)
        if config.loss.observation_weight > 0 and not getattr(self.tok, "is_fast", False):
            raise RLConfigError(
                "loss.observation_weight needs a fast tokenizer: observation tokens are located by their character "
                "offsets in the rendered tool results."
            )
        kwargs = m.chat_template_kwargs
        self.stop_ids = student_stop_ids(self.tok, m.policy, m.stop_tokens, kwargs)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.stop_ids[0]
        self.chat = ChatFormat(self.tok, end_of_turn_id(self.tok, kwargs), kwargs, _think_tags(self.tok, kwargs))
        self.rewards = resolve_rewards(config.rewards, rewards)
        self.env_pool = self._env_pool(env)
        engine_keys: list[str] = []
        if config.scenario.type:  # multi-role episodes: the scenario's verifier rewards, its roles' models
            from palingenesis.rl.scenarios.base import build_scenario
            from palingenesis.rl.scenarios.config import adapter_names
            from palingenesis.rl.scenarios.pipeline import BASE, resolve_roles

            self.scenario = build_scenario(config.scenario.type, config.scenario.args)
            self.role_specs = resolve_roles(config, self.scenario)
            engine_keys = adapter_names(config)
            if any(spec.label == BASE for spec in self.role_specs.values()):
                engine_keys.append(BASE)
        if self.scenario is None and not self.rewards and not (self.env_pool and self.env_pool.has_reward):
            raise RLConfigError(
                "no reward: configure rewards:, pass rewards=[...], or use an environment with get_reward"
            )
        with runlog.phase(logger, "loading and measuring the prompts"):
            train_rows, eval_rows = self._rows(dataset, eval_dataset)
        eval_rows = _eval_subset(eval_rows, t.eval_samples, config.data.seed)
        self.eval_total = len(eval_rows)  # over all ranks
        # every rank owns a disjoint shard of the prompts (a group never spans ranks)
        self.eval_rows = eval_rows[rank::world]
        d = config.data
        from palingenesis.rl.pipeline import row_family

        self._families = tuple(sorted({row_family(row, d.metrics_key) for row in train_rows})) if d.metrics_key else ()
        self.sampler = PromptSampler(
            train_rows[rank::world],
            d.seed + rank,
            d.retire_above,
            revisit_after_steps=d.revisit_after_steps,
            revisit_max_failed=d.revisit_max_failed,
            revisit_partial_after_steps=None if d.revisit_partial_after_steps < 0 else d.revisit_partial_after_steps,
            revisit_share=d.revisit_share,
            revisit_max_partial=d.revisit_max_partial,
            revisit_partial_max_share=d.revisit_partial_max_share,
            family_keys=d.metrics_key,
        )
        self.batch_prompts = r.batch_prompts // world
        self.sandbox = make_sandbox(config.sandbox) if self._needs_sandbox() else None
        if self.scenario is not None:  # a pattern is scored by the run's rewards and reads the run's own rows
            self.scenario.bind(self.rewards, self.sandbox, config)
            problems = [problem for row in train_rows[:200] for problem in self.scenario.check_row(row)]
            if problems:
                raise RLConfigError(
                    f"{len(problems)} of the first {min(200, len(train_rows))} rows of {config.data.dataset or 'the dataset'} "
                    f"do not fit scenario {self.scenario.name}. The first: {problems[0]}"
                )
            self.scenario.prepare(train_rows)
        elif self.env_pool is not None:  # an environment that checks its rows (HarborEnv: multi-step tasks)
            problems = self.env_pool.check_rows(train_rows)
            if problems:
                raise RLConfigError(
                    f"{len(problems)} of the first {min(200, len(train_rows))} rows of "
                    f"{config.data.dataset or 'the dataset'} cannot run in {self.env_pool.name}. The first: {problems[0]}"
                )
        logger.info(
            "RL: %d training prompts, %d held out%s; rewards %s; env %s",
            len(train_rows),
            len(eval_rows),
            f" (over {world} ranks)" if world > 1 else "",
            ", ".join(f"{x.name} (x{x.weight:g})" for x in self.rewards),
            config.env.type if env is None else getattr(env, "__name__", "custom"),
        )

        # A vLLM server starts before the policy loads: it claims its share of free GPU memory.
        self.server = None
        precision: dict = {}
        if r.backend in ("vllm", "vllm_server") and not (r.backend == "vllm_server" and r.url):  # (their own settings)
            try:  # the installed vLLM must support what is asked (an fp32 head)
                overrides = r.vllm_args.get("hf_overrides") if r.backend == "vllm" else None
                precision = precision_options(r.fp32_head, r.ssm_state_dtype, overrides)
            except ValueError as e:
                raise RLConfigError(str(e)) from None
        # MoE routing replay: the engine returns the experts it routed every token to (palingenesis.moe)
        self.routing_replay = r.routing_replay != "off" and config_is_moe(m.policy)
        if r.routing_replay == "on" and not self.routing_replay:
            raise RLConfigError(f"rollout.routing_replay: on, but {m.policy} has no MoE layers.")
        if self.routing_replay and r.backend in ("vllm", "vllm_server") and not r.prefix_caching:
            if r.routing_replay == "on":
                raise RLConfigError("rollout.routing_replay with a vLLM backend needs rollout.prefix_caching: true.")
            logger.warning("MoE policy without rollout.prefix_caching: vLLM cannot return routing; no routing replay")
            self.routing_replay = False
        if r.backend == "vllm_server":
            import importlib.util

            if not r.url and importlib.util.find_spec("ray") is None:
                raise RLConfigError(
                    "rollout.backend vllm_server: vLLM's weight transfer into the server it "
                    "launches needs ray. Install it with: pip install 'palingenesis[vllm-server]'"
                )

            # the sampler's candidates (rollout.top_p / top_k, loss.score_centering): above vLLM's default of 20
            wanted = sampler_candidates(config)
            logprob_flags = ["--max-logprobs", str(wanted)] if wanted > 20 else []

            def launch(tag: str = "") -> VLLMServer:
                return VLLMServer(
                    m.policy,
                    url=r.url,
                    log_path=os.path.join(t.output_dir, f"vllm{tag}.log"),
                    args=(
                        "--gpu-memory-utilization",
                        str(r.gpu_memory_utilization),
                        "--max-model-len",
                        str(r.max_model_len),
                        "--logprobs-mode",
                        "processed_logprobs",
                        "--weight-transfer-config",
                        '{"backend": "ipc"}',
                        *(["--enforce-eager"] if r.enforce_eager else []),
                        *(["--enable-prefix-caching"] if r.prefix_caching else []),
                        *(["--max-num-seqs", str(r.max_num_seqs)] if r.max_num_seqs else []),
                        *(["--kv-cache-dtype", r.kv_cache_dtype] if r.kv_cache_dtype else []),
                        *(["--quantization", r.quantization] if r.quantization else []),
                        *(["--enable-return-routed-experts"] if self.routing_replay else []),
                        *serve_flags(precision),
                        *logprob_flags,
                    ),
                )

            self.server = launch()
            # one more server per engine key: each adapter's folded weights are a model of their own to vLLM
            self.servers = {key: launch(f"_{key}") for key in engine_keys}
        if r.backend == "sglang_server":
            self.server = self._sglang_server()
        model_type = model_type_of(m.policy) if m.match_vllm_norm or m.use_liger_kernel else None
        if m.use_liger_kernel and m.compile:
            logger.info(
                "Liger Kernel not applied: model.compile fuses the same ops (set model.compile: false to use Liger)"
            )
        elif m.use_liger_kernel and self.device.startswith("cuda") and model_type:
            apply_liger_kernel(model_type)  # patches classes: before the model loads
        if m.match_vllm_norm:
            match_vllm_gated_norm(model_type)  # also patches a class
        self.resume_path = _resolve_resume(t.resume_from, t.output_dir)
        fsdp = self.parallel.fsdp
        if config.lora.rank:  # low-rank adapters on a frozen base
            self.adapters = PolicyAdapters(config, self.device, rank, world, fsdp)
            if self.scenario is not None:  # roles with an adapter of their own on the same base
                from palingenesis.rl.scenarios.config import adapter_names

                self.adapters.names = adapter_names(config)
                self.adapters.default_trains = any(
                    spec.partner is None and spec.train and not spec.adapter for spec in self.role_specs.values()
                )
        if self.resume_path and (self.adapters is not None) != is_adapter_checkpoint(self.resume_path):
            raise RLConfigError(
                f"{self.resume_path} was saved "
                + (
                    "without adapters, and this run has lora.rank set"
                    if self.adapters is not None
                    else "by a run with LoRA adapters (lora.rank), and this run trains the full weights"
                )
                + ": resume with the configuration the checkpoint was trained with."
            )
        logger.info(
            "Loading policy %s (fp32 master weights, bf16 compute%s) on %s",
            m.policy if self.adapters is not None else self.resume_path or m.policy,  # adapters: always the base
            ", FSDP2" if fsdp else "",
            "cpu, then sharded" if fsdp else self.device,
        )
        cuda = not fsdp and self.device.startswith("cuda")
        bf16_optimizer = t.optimizer in ("adamw_bf16", "actgra")
        # For one-GPU LoRA or bf16 optimizers (adamw_bf16 / actgra) without custom plugins, load directly in
        # bf16 on CPU to avoid both the host RAM and startup GPU VRAM fp32 spikes. With custom plugins or
        # multimodal, load in fp32 and lower precision on CPU before moving the model to CUDA.
        load_dtype = (
            torch.bfloat16
            if cuda
            and self.vision is None
            and not config.plugins.custom
            and (self.adapters is not None or bf16_optimizer)
            else torch.float32
        )
        with runlog.phase(logger, "loading the policy"):
            if self.vision is not None:  # the checkpoint's own architecture: language model, vision tower, projector
                self.model = multimodal.load_model(self.resume_path or m.policy, dtype=torch.float32)
                multimodal.check_model(self.model, self.vision, "the policy")
                multimodal.set_vision_trainable(self.model, m.train_vision_tower, m.train_projector)
            elif self.adapters is not None:
                # the base is always the policy's own checkpoint: a resumed run adds the checkpoint's adapters to it
                self.model = self.adapters.apply(load_causal_lm(m.policy, load_dtype), self.resume_path)
            else:
                self.model = load_causal_lm(self.resume_path or m.policy, load_dtype)
        self.model = self.plugins.transform_model(self.model)  # before sharding, masters and checkpointing
        if self.resume_path:
            # exports follow the layout of the checkpoint the model was loaded from (checkpoint.save_hf_model,
            # source_layout): after a resume that would be a step_* dir, which checkpoint rotation deletes
            # mid-run (exports then silently lost the multimodal layout). The policy has the same layout and stays.
            self.model.config._name_or_path = m.policy
        # training forwards need no KV cache: building one costs memory, and a checkpointed layer
        # recomputed in the backward would append to it again (different shapes: a hard error)
        for model_config in (self.model.config, getattr(self.model.config, "text_config", None)):
            if model_config is not None and hasattr(model_config, "use_cache"):
                model_config.use_cache = False
        # MoE: router balancing over the global batch, routing statistics, routing replay
        self.router_balancer = RouterBalancer.attach(self.model, config.moe, replay=self.routing_replay)
        self.routing_replay = self.routing_replay and self.router_balancer is not None
        if self.router_balancer is not None and self.parallel.replicated:
            raise RLConfigError(
                "train.replicate_base is not supported for MoE policies yet: router balancing reduces its counts "
                "over the ranks at every micro-batch, and replicated ranks run different numbers of them. Use FSDP "
                "(train.replicate_base: false)."
            )
        if self.adapters is not None and self.router_balancer is not None and self.parallel.main:
            logger.warning(
                "lora on an MoE policy: the routers and any expert weights that are not nn.Linear layers stay frozen, "
                "so the balancing losses reach the routers only through the adapters before them (untested)."
            )
        if self.routing_replay and self.vision is not None:
            # the engine records routing per expanded position, the trajectory stores one placeholder per image
            if r.routing_replay == "on":
                raise RLConfigError(
                    "rollout.routing_replay is not supported with a multimodal policy (model.multimodal)."
                )
            logger.warning("multimodal MoE policy: no routing replay (router balancing stays on)")
            self.routing_replay = False
        # Lower precision on CPU before moving to CUDA so the GPU never holds an fp32 copy of the full model.
        # With adapters there are no masters: the frozen base is bf16 only and the adapters stay float32 (megabytes),
        # so nothing trained is rounded in the module (DoRA recomputes its starting magnitude from the bf16 base norm).
        if cuda and self.adapters is not None:
            self.adapters.lower_base_precision(self.model)
        if cuda and bf16_optimizer:
            # train.optimizer adamw_bf16 / actgra: the bf16 parameters are what the optimizer steps (stochastic rounding
            # or Kahan compensation keeps the updates below a bf16 ulp): no fp32 masters, no fp32 gradients
            for p in self.model.parameters():
                if p.requires_grad and p.dtype != torch.bfloat16:
                    p.data = p.data.to(torch.bfloat16)
        if not fsdp:
            self.model.to(self.device)
        if m.tiled_mlp != 0:
            from palingenesis.tiled_mlp import apply_tiled_mlp

            apply_tiled_mlp(self.model, tile_tokens=m.tiled_mlp)
        checkpointing = m.gradient_checkpointing
        if checkpointing == "auto":
            checkpointing = "full" if t.cpu_offload else "none"
        if checkpointing != "none":
            apply_activation_checkpointing(self.model, mode=checkpointing)
        use_chunk_attention(self.model)
        self._packing_support()  # train.packing varlen / tree: check the model and route its layers (fails fast)
        if t.cpu_offload:
            _check_host_memory(self.model, self.parallel.world)
        if fsdp:  # verify after sharding: the CPU-loaded model cannot run the (Triton) Liger kernels
            self.model = self.parallel.shard(self.model)
        verify_output_head(self.model, output_head(self.model), device=self.device)
        self.parallel.reshard(self.model)
        # one GPU: bf16 parameters, fp32 masters in the optimizer (FSDP2 does this across ranks)
        self.master = MasterWeights(self.model) if cuda and self.adapters is None and not bf16_optimizer else None
        if self.adapters is not None:
            self.adapters.start(self.model)  # logs the trainable-parameter count
        if m.compile:
            from palingenesis.kernels import compile_layers

            n_compiled = compile_layers(self.model, dynamic=True)
            logger.info("Compiled %d policy transformer layers (dynamic=True)", n_compiled)
        self.head = output_head(self.model)
        self.head_weight = LowPrecisionWeight()  # bf16 copy of the head, cast once per optimizer step
        # The policy is the one that samples: vLLM samples (and reports behaviour log-probs) at rollout.temperature,
        # so the trainer scores logits / T: the fp32 logits of the plain linear head are scaled (target_logprobs'
        # scale). Before, T != 1 compared an unscaled policy with a scaled sampler.
        self.inv_temperature = 1.0 / config.rollout.temperature
        # rollout.top_p / top_k, loss.score_centering: the sampler's candidates per sampled token (0 = none), scored
        # through gathered rows of the head (losses.sampled_logprobs), which needs a plain linear head
        self.candidates = sampler_candidates(config)
        self.renormalise = truncated_sampling(config)
        self.proximal_reference = config.loss.type == "decoupled" and config.loss.proximal == "reference"
        self.mask_stale = config.rollout.stale == "mask"
        if self.candidates and unwrap(self.head) is None:
            raise RLConfigError(
                "rollout.top_p / top_k and loss.score_centering need a plain linear output head (no bias): the trainer "
                "scores the sampler's candidates through gathered rows of its weight."
            )
        if self.inv_temperature != 1.0 and not _plain_linear(self.head):
            raise RLConfigError(
                f"rollout.temperature={config.rollout.temperature} needs a plain linear output head (no bias, no logit "
                "multiplier or soft-capping) so that the trained policy is the sampled one; use temperature 1."
            )
        self.reference = None
        self.cips_coef = None
        if config.loss.baseline == "cips":
            from palingenesis.rl.cips import CIPSCoefficient

            self.cips_coef = CIPSCoefficient(
                value=config.loss.cips_init_coef,
                beta=config.loss.cips_beta,
            )
        if config.loss.kl_ref:
            from palingenesis.rl.reference import ReferencePolicy

            ref_path = m.policy if config.loss.kl_ref == "start" else config.loss.kl_ref
            pack_mode = t.packing
            pack_gather = packing_gather_tokens(config) if pack_mode == "tree" else None
            if self.adapters is not None and config.loss.kl_ref == "start" and not config.loss.kl_ref_reset:
                from palingenesis.rl.reference import AdapterFreeReference

                # the frozen base is the starting policy: the reference is the model with its adapters off
                self.reference = AdapterFreeReference(
                    self.model,
                    self.adapters,
                    self.device,
                    self.pad_id,
                    t.micro_tokens,
                    temperature=config.rollout.temperature,
                    packing=pack_mode,
                    packing_support=self._packing_support(),
                    gather_budget=pack_gather,
                )
                ref_path = self.reference.path
            else:
                with runlog.phase(logger, "loading the KL reference"):
                    try:
                        self.reference = ReferencePolicy(
                            ref_path,
                            self.device,
                            self.pad_id,
                            t.micro_tokens,
                            temperature=config.rollout.temperature,
                            packing=pack_mode,
                            gather_budget=pack_gather,
                        )
                    except PackingError as error:
                        raise RLConfigError(f"train.packing {pack_mode}: the KL reference: {error}") from error
            logger.info(
                "KL reference: %s (kl_coef %g, reset every %d steps)",
                ref_path,
                config.loss.kl_coef,
                config.loss.kl_ref_reset,
            )

        if r.backend == "hf":
            self.engine = HFRollout(self.model, self.stop_ids, self.pad_id, r.micro_seqs, vision=self.vision)
            self.engine.record_routing = self.routing_replay
        elif r.backend == "vllm":
            extra = {k: v for k, v in (("kv_cache_dtype", r.kv_cache_dtype), ("quantization", r.quantization)) if v}
            if self.vision is not None:  # vLLM's processor must resize as the trainer's does
                extra["mm_processor_kwargs"] = {
                    "min_pixels": self.vision.min_pixels,
                    "max_pixels": self.vision.max_pixels,
                }
            extra.update(r.vllm_args)
            extra.update(precision)
            if sampler_candidates(config) > 20:  # vLLM's default max_logprobs
                extra.setdefault("max_logprobs", sampler_candidates(config))

            def colocated(engine_kwargs):
                return VLLMColocateRollout(
                    m.policy,
                    self.stop_ids,
                    r.gpu_memory_utilization,
                    r.max_model_len,
                    r.enforce_eager,
                    t.seed + rank,
                    sleep_mode=r.sleep and r.max_staleness == 0,
                    prefix_caching=r.prefix_caching,
                    max_num_seqs=max(256, max_num_seqs(config) // world),
                    # under torchrun (any world size) vLLM must join the launcher's rendezvous: its own
                    # tcp:// init would wait on the agent store torchrun tells every process to use
                    external_launcher=world > 1 or "TORCHELASTIC_RUN_ID" in os.environ,
                    engine_kwargs=engine_kwargs,
                )

            if self.routing_replay and r.routing_replay == "auto":
                try:  # a vLLM without the option, or a setup it refuses it for: train without replay
                    with runlog.phase(logger, "starting the rollout engine (vllm)"):
                        self.engine = colocated({**extra, "enable_return_routed_experts": True})
                except (TypeError, ValueError, NotImplementedError) as e:
                    logger.warning("vLLM cannot return the routed experts (%s): no routing replay", e)
                    self.routing_replay = False
                    with runlog.phase(logger, "starting the rollout engine (vllm)"):
                        self.engine = colocated(extra)
            else:
                with runlog.phase(logger, "starting the rollout engine (vllm)"):
                    self.engine = colocated(
                        {**extra, "enable_return_routed_experts": True} if self.routing_replay else extra
                    )
        elif r.backend == "remote":
            from palingenesis.rl.pool.client import RemotePool

            # engines in other processes: this rank generates with its share of them; rank 0 sends every engine
            # the weights, staged in host memory and sent while the trainer steps (max_staleness 0: it waits)
            from palingenesis.rl.pool.protocol import model_signature

            self.push_mode = self._push_mode()
            from palingenesis.rl.concurrency import settings_from

            with runlog.phase(logger, f"connecting to {len(r.engines)} engine worker(s)"):
                self.engine = RemotePool(
                    r.engines[rank::world],
                    push_to=list(r.engines) if self.parallel.main else [],
                    blocking=r.max_staleness == 0,
                    concurrency=settings_from(config),  # rollout.concurrency kv: caps sized from the engines' KV use
                    link=r.push_link,
                    verify=r.push_verify,
                    bucket_mb=r.push_bucket_mb,
                    wire_dtype=r.push_dtype,
                    min_engines=r.min_engines,
                    reconnect_s=r.reconnect_s,
                    identity={
                        "model": model_signature(self.model.config),
                        "stop_ids": sorted(int(i) for i in self.stop_ids),
                        "chat_template_kwargs": dict(m.chat_template_kwargs or {}),
                        "max_model_len": r.max_model_len,
                        "fp32_head": bool(r.fp32_head),
                        # the worker's --max-logprobs must cover the sampler's candidates (rollout.top_p / top_k, ...)
                        **({"max_logprobs": sampler_candidates(config)} if sampler_candidates(config) else {}),
                        **({"lora_rank": config.lora.rank} if self.push_mode == "native" else {}),
                        # the workers' --inflight: per-token versions come from the engine that samples
                        **({"inflight": r.inflight} if r.inflight != "continue" else {}),
                    },
                )
            # every rank goes on only after rank 0 has greeted every worker: from then on a worker tags what it
            # samples as not this run's until rank 0's first update has reached it
            self.parallel.sum([0.0])
            if self.push_mode != "full" and self.parallel.main:
                self.engine.payload = self._wire_frames
        elif r.backend == "sglang":
            with runlog.phase(logger, "starting the rollout engine (sglang)"):
                self.engine = self._sglang_engine(rank)
        elif r.backend == "sglang_server":
            self.engine = SGLangServerRollout(
                self.server,
                self.stop_ids,
                model=m.policy,
                max_model_len=r.max_model_len,
                weight_sync=r.weight_sync,
                bucket_mb=r.weight_bucket_mb,
                sync_dir=r.weight_sync_dir or os.path.join(t.output_dir, "rollout_weights"),
                routing_replay=self.routing_replay,
            )
        else:
            self.engine = VLLMServerRollout(self.server, self.stop_ids)
        named = self._engine_parameters if self.adapters is not None else None
        if self.plugins.transforms_rollout_weights():  # the engine samples from what the policy computes with

            def named():
                return checkpoint_named_parameters(
                    self.model, self.plugins.rollout_weights(self.model.named_parameters())
                )

        if getattr(self.engine, "payload", None) is not None or (r.backend == "remote" and not self.parallel.main):
            named = tuple  # nothing to fold here: the adapters travel as they are (or this rank does not push)
        self.weights = PublishedWeights(self.model, named)
        if fsdp:  # the trainer thread pushes the weights (collectives); the producer never gathers
            self.weights.sync = lambda engine: 0.0
        pipeline_args = (
            self.tok,
            self.chat,
            self.engine,
            self.weights,
            config,
            self.sampler,
            self.rewards,
            self.env_pool,
            self.sandbox,
            self.stop_ids,
        )
        if self.scenario is None:
            self.pipeline = RLPipeline(*pipeline_args)
        else:
            self.pipeline = self._scenario_pipeline(pipeline_args, engine_keys)
        # training rollouts: plain temperature, or a Sampling with top-p / top-k and the sampler's candidates
        self.orchestrator = Orchestrator(
            self.pipeline, lambda: self.batch_prompts, training_sampling(config), r.max_staleness
        )
        from palingenesis.rl.sentinel import DriftSentinel

        self.sentinel = DriftSentinel(
            self.model if config.logging.drift_sentinel_every > 0 and self.parallel.rank == 0 else None,
            drift_every=config.logging.drift_sentinel_every if self.parallel.rank == 0 else 0,
            mismatch_threshold=t.mismatch_backoff_threshold,
            backoff_factor=t.mismatch_backoff_factor,
        )
        if self.adapters is not None:
            groups, scales = self.adapters.param_groups(self._trainable(), self._trainable_names())
            self.lr_scales = tuple(scales)
            self.opt = _optimizer(groups, t, self.device)
        elif t.optimizer == "actgra":  # needs the module: it hooks the decoder's Linear layers
            from palingenesis.actgra import ActGRA

            self.opt = ActGRA(
                self.model,
                lr=t.learning_rate,
                rank=t.actgra_rank,
                refresh=t.actgra_refresh,
                sketch_tokens=t.actgra_sketch_tokens,
                betas=(t.adam_beta1, t.adam_beta2),
                eps=t.adam_eps or 1e-15,
                embed_eps=t.embed_eps or None,
                weight_decay=t.weight_decay,
                seed=t.seed,
                rounding=t.actgra_rounding,
                train_embeddings=t.actgra_train_embeddings,
            )
        else:
            self.opt = _optimizer(self._trainable(), t, self.device, self._trainable_names())
        self.plugins.param_groups(self.model, self.opt)  # refused here (see above): a clear error at startup
        self.cmr = None
        if config.cmr.enabled:  # common-mode rejection on the parameters the optimizer steps (fp32 masters)
            from palingenesis.cmr import CommonModeRejection

            self.cmr = CommonModeRejection(config.cmr, self.model, self.tok, list(self._trainable()), self.device)
        if config.logging.update_ratio_every > 0:
            from palingenesis.probes import UpdateRatio

            text = getattr(self.model.config, "text_config", None) or self.model.config
            layers = getattr(text, "num_hidden_layers", 0)
            self.update_ratio = UpdateRatio(config.logging.update_ratio_every, layers=layers)
        if config.logging.update_kl_every > 0:
            from palingenesis.probes import UpdateKL

            named = self.adapters.names if self.adapters is not None else []
            self.update_kl = UpdateKL(
                config.logging.update_kl_every,
                self.model,
                self.device,
                self.pad_id,
                t.micro_tokens,
                self.parallel,
                temperature=1.0 / self.inv_temperature,
                adapters=(*([""] if self.adapters.default_trains else []), *named) if named else (),
                set_adapter=set_adapter,
            )
        self.start_step, self.stale_groups, wandb_id = 0, 0, None
        if self.resume_path:
            wandb_id = self._load_state(self.resume_path)
            self.plugins.load_state(self.resume_path)
        self.stop_requested = False
        # metrics: wandb, trackio, logging.trackers (rank 0); the run id is saved with each checkpoint
        self.tracker = Tracker.for_run(config.logging, config.to_dict(), t.output_dir, wandb_id, self.parallel.main)
        # eval_tasks: `pgs eval` tasks on the rollout engine (inline), or in an evaluator of their own (async)
        self.async_eval = self._make_async_eval()
        self.task_eval = self._make_task_eval() if self.async_eval is None else None
        self.held_out = runstats.HeldOut(
            Path(t.output_dir) / "held_out" if t.output_dir else None, resumed=bool(self.resume_path)
        )
        self.dumps = None  # logging.dump_trajectories: the trajectories' writer (palingenesis.rollouts)
        if config.logging.dump_trajectories:
            self.dumps = RolloutSink(
                Path(t.output_dir) / "rollouts",
                "rl",
                functools.partial(
                    rl_record, content=config.logging.dump_content, family_keys=tuple(config.data.metrics_key)
                ),
                self.parallel.rank,
                self.parallel.world,
            )

    # ------------------------------------------------------------------ setup

    def _sglang_options(self, routing_replay: bool) -> dict:
        """SGLang server arguments from the rollout options (palingenesis.opd.sglang_rollout.engine_options)."""
        r, t = self.config.rollout, self.config.train
        try:
            return sglang_engine_options(
                self.config.model.policy,
                gpu_memory_utilization=r.gpu_memory_utilization,
                max_model_len=r.max_model_len,
                enforce_eager=r.enforce_eager,
                seed=t.seed,
                sleep_mode=False,
                prefix_caching=r.prefix_caching,
                max_num_seqs=r.max_num_seqs,
                fp32_head=r.fp32_head,
                ssm_state_dtype=r.ssm_state_dtype,
                kv_cache_dtype=r.kv_cache_dtype,
                quantization=r.quantization,
                routing_replay=routing_replay,
                extra=r.sglang_args,
            )
        except ValueError as e:
            raise RLConfigError(str(e)) from None

    def _sglang_server(self) -> SGLangServer:
        """rollout.backend sglang_server: a server at rollout.url, or one launched on this GPU (before the policy
        loads: it claims its share of free GPU memory)."""
        r, t = self.config.rollout, self.config.train
        options: dict = {}
        if not r.url:
            replay = self.routing_replay and r.routing_replay == "auto"
            if replay and server_option_errors({"enable_return_routed_experts": True}):
                logger.warning("the installed SGLang cannot return the routed experts: no routing replay")
                self.routing_replay = False
            options = self._sglang_options(self.routing_replay)
            problems = server_option_errors(options)
            if problems:
                raise RLConfigError(problems[0])
            if torch.cuda.is_available():
                options.setdefault("base_gpu_id", torch.cuda.current_device())
        return SGLangServer(
            self.config.model.policy, url=r.url, options=options, log_path=os.path.join(t.output_dir, "sglang.log")
        )

    def _sglang_engine(self, rank: int) -> SGLangRollout:
        """rollout.backend sglang: an SGLang engine on this rank's GPU (palingenesis.opd.sglang_rollout)."""
        r, m, t = self.config.rollout, self.config.model, self.config.train

        def build(replay: bool) -> SGLangRollout:
            return SGLangRollout(
                m.policy,
                self.stop_ids,
                gpu_memory_utilization=r.gpu_memory_utilization,
                max_model_len=r.max_model_len,
                enforce_eager=r.enforce_eager,
                seed=t.seed + rank,
                sleep_mode=r.sleep and r.max_staleness == 0,
                prefix_caching=r.prefix_caching,
                max_num_seqs=r.max_num_seqs,
                fp32_head=r.fp32_head,
                ssm_state_dtype=r.ssm_state_dtype,
                kv_cache_dtype=r.kv_cache_dtype,
                quantization=r.quantization,
                routing_replay=replay,
                engine_kwargs=r.sglang_args,
                bucket_mb=r.weight_bucket_mb,
            )

        try:
            if self.routing_replay and r.routing_replay == "auto":
                try:  # an SGLang without the option: train without replay
                    return build(True)
                except ValueError as e:
                    logger.warning("SGLang cannot return the routed experts (%s): no routing replay", e)
                    self.routing_replay = False
            return build(self.routing_replay)
        except ValueError as e:
            raise RLConfigError(str(e)) from None

    def _env_pool(self, env: Callable | None) -> EnvPool | None:
        e = self.config.env
        if env is not None:
            factory = env
        elif e.type == "single_turn":
            return None
        elif e.type == "tools":
            functions = [load_object(spec) for spec in e.tools]
            return EnvPool(lambda: ToolEnv(functions), max_concurrent=e.max_concurrent, allowed=e.allowed_tools)
        else:
            factory = load_object(e.type)
        args = dict(e.args)
        if "sandbox" in _parameters(factory) and "sandbox" not in args:
            self._env_wants_sandbox = True
            args["sandbox"] = _LazySandbox(self)
        return EnvPool(factory, args, max_concurrent=e.max_concurrent, allowed=e.allowed_tools)

    def _needs_sandbox(self) -> bool:
        return getattr(self, "_env_wants_sandbox", False) or any(
            r.fn is code_reward or "sandbox" in _parameters(r.fn) for r in self.rewards
        )

    def _rows(self, dataset, eval_dataset) -> tuple[list[dict], list[dict]]:
        d = self.config.data
        rows = convert([dict(x) for x in dataset] if dataset is not None else load_rows(d.dataset, d.split), d.format)
        if eval_dataset is not None:
            train, held = rows, convert([dict(x) for x in eval_dataset], d.format)
        elif d.eval_dataset:
            train, held = rows, convert(load_rows(d.eval_dataset, d.eval_split), d.format)
        else:
            train, held = split_rows(rows, d.eval_size)
        try:  # a row's own max_turns / budgets: a bad value fails here, naming the row, not as rollout errors later
            check_row_limits(rows, d.dataset or "dataset", self.config.completion_budget)
            if held and (eval_dataset is not None or d.eval_dataset):
                check_row_limits(held, d.eval_dataset or "eval_dataset", self.config.completion_budget)
        except ValueError as e:
            raise RLConfigError(str(e)) from None
        limit = d.max_prompt_tokens or (self.config.rollout.max_model_len - self.config.rollout.max_new_tokens)
        dynamic = self.env_pool is not None and (self.env_pool.reusable or self.env_pool.dynamic)
        if (
            not dynamic and self.scenario is None
        ):  # (a scenario writes its prompts itself, per role)  # reset() or tool_schemas() may change the prompt: rollouts check the room instead
            static = self.env_pool.schemas if self.env_pool else None
            kwargs = self.config.model.chat_template_kwargs
            texts = [
                self.tok.apply_chat_template(
                    prompt_messages(row, d.prompt_field, d.system_prompt),
                    tools=static or row_tools(row, d.tools_field),
                    add_generation_prompt=True,
                    tokenize=False,
                    **{**kwargs, **(row.get("chat_template_kwargs") or {})},
                )
                for row in train
            ]
            lengths = [len(ids) for ids in self.tok(texts, add_special_tokens=False)["input_ids"]]  # one batched call
            before = len(train)
            train = [row for row, n in zip(train, lengths) if n + 1 <= limit]
            if len(train) < before:
                logger.info("Dropped %d prompts longer than %d tokens", before - len(train), limit)
        return train, held

    # -------------------------------------------------------------------- step

    def _lr_at(self, step: int) -> float:
        t = self.config.train
        return t.learning_rate * lr_scale_at(
            step, t.steps, t.lr_scheduler, warmup_steps=t.warmup_steps, min_lr_ratio=0.0, warmup_first_step="one"
        )

    def _trainable(self) -> list[torch.nn.Parameter]:
        """The parameters the optimizer steps: the fp32 masters, or the module's own (with adapters: the adapters
        alone, the frozen base holds no optimizer state)."""
        if self.master is not None:
            return self.master.parameters()
        if self.adapters is not None:
            return [p for p in self.model.parameters() if p.requires_grad]
        return list(self.model.parameters())

    def _trainable_names(self) -> list[str]:
        """Names of _trainable(), in order (the fp32 masters mirror the module's trainable parameters)."""
        if self.master is not None or self.adapters is not None:
            return [n for n, p in self.model.named_parameters() if p.requires_grad]
        return [n for n, _ in self.model.named_parameters()]

    def _scenario_pipeline(self, pipeline_args: tuple, engine_keys: list[str]):
        """The pipeline of a scenario run, with one rollout engine per engine key besides the policy's own: the
        trainer's model itself under the hf backend (one adapter per call), a vLLM server per key otherwise (fed
        that adapter's folded weights; the frozen base's server keeps the weights it loaded)."""
        from palingenesis.rl.scenarios.pipeline import BASE, AdapterEngine, ScenarioPipeline, WeightsView

        engines = {}
        caps = engine_capabilities(self.engine)
        if engine_keys and caps.fsdp_push == "noop":
            lock = threading.Lock()  # one model: one generate call at a time, whichever adapter
            self.engine = AdapterEngine(self.engine, "", lock, self.adapters)
            pipeline_args = (*pipeline_args[:2], self.engine, *pipeline_args[3:])
            for key in engine_keys:
                engines[key] = (AdapterEngine(self.engine.engine, key, lock, self.adapters), WeightsView(self.weights))
        elif not caps.is_remote:  # (a remote pool serves every adapter by name)
            for key in engine_keys:
                named = None if key == BASE else functools.partial(self.adapters.engine_parameters, self.model, key)
                weights = WeightsView(self.weights, named, frozen=key == BASE)
                engines[key] = (VLLMServerRollout(self.servers[key], self.stop_ids), weights)
        self.role_shares = {name: spec.share for name, spec in self.role_specs.items()}
        return ScenarioPipeline(*pipeline_args, scenario=self.scenario, roles=self.role_specs, engines=engines)

    def _push_mode(self) -> str:
        """What a weight update sends to remote engines (rollout.push)."""
        mode = self.config.rollout.push
        if self.adapters is None:
            return "full"
        # an engine that folds holds one policy: roles on other adapters, or on the bare base (partner: base),
        # need the adapters next to the base
        several = bool(self.adapters.names) or not self.adapters.default_trains
        several = several or any(spec.label == "base" for spec in self.role_specs.values())
        if self.parallel.fsdp:
            if several:
                raise ValueError(
                    "roles on their own adapter or on the frozen base need the adapters served next to the base "
                    "(rollout.push native), which FSDP cannot send: use train.replicate_base."
                )
            return "full"
        if mode == "auto":
            mode = "native" if several else "fold"
        if mode == "fold" and several:
            raise ValueError("rollout.push fold serves one policy per engine: roles need native (or auto).")
        if mode == "native" and self.config.lora.dora:
            raise ValueError("rollout.push native does not carry lora.dora magnitudes: use push fold (or full).")
        return mode

    def _wire_frames(self, first: bool) -> list[tuple[dict, dict]]:
        """With adapters and remote engines: the frames of a weight update (palingenesis.rl.pool.worker). The
        adapters' factors only, megabytes: per adapted weight for the engines to fold ("fold"), or per named
        adapter ("native"); on the first update the frozen base goes first, which the engine applies together
        with what follows it."""
        plugin, c = self.adapters.plugin, self.config.lora
        suffixes = (".lora_A", ".lora_B", ".lora_magnitude")
        base = ((n, p) for n, p in self.model.named_parameters() if not n.endswith(suffixes))
        named = dict(checkpoint_named_parameters(self.model, base))
        frames = [({"mode": "base"}, named)] if first else []  # a worker may hold another run's base
        if self.push_mode == "native":
            names = ([""] if self.adapters.default_trains else []) + self.adapters.names
            tensors = {
                f"{name}|{module}|{part}": tensor.detach()
                for name in names
                for module, parts in plugin.adapter_tensors(name).items()
                for part, tensor in parts.items()
            }
            lora = {
                "rank": c.rank,
                "alpha": c.alpha,
                "rslora": c.rslora,
                "targets": list(c.targets),
                "exclude": list(c.exclude),
            }
            return [*frames, ({"mode": "native", "lora": lora}, tensors)]
        by_weight = {m.weight.data_ptr(): m for m in plugin.modules.values()}
        tensors, scaling = {}, {}
        for name, tensor in named.items():
            m = by_weight.get(tensor.data_ptr()) if tensor.numel() else None
            if m is None or tensor.shape != m.weight.shape:
                continue
            scaling[name] = m.scaling
            tensors[f"{name}|A"], tensors[f"{name}|B"] = m.lora_A.detach(), m.lora_B.detach()
            if m.lora_magnitude is not None:
                tensors[f"{name}|m"] = m.lora_magnitude.detach()
        if len(scaling) != len(by_weight):
            raise RuntimeError(
                "lora: some adapted weights were not found under their checkpoint names (rollout.push fold)"
            )
        frames.append(({"mode": "fold", "scaling": scaling}, tensors))
        return frames

    def _engine_parameters(self):
        """With adapters: the policy as a rollout engine loads it, the adapters folded into new weight tensors
        (W + scaling * B A from the float32 adapters; the trainer's weights are not written)."""
        return self.adapters.engine_parameters(self.model)

    def _folded_state(self) -> dict[str, torch.Tensor]:
        """With adapters: the model's state with the adapters folded in (a plain model's state)."""
        return self.adapters.folded_state(self.model)

    def _packing_support(self):
        """train.packing varlen / tree: the model checked and its layers routed for packed rows (once; None for
        padded). Raises RLConfigError when the model cannot run packed rows exactly."""
        mode = self.config.train.packing
        if mode == "padded":
            return None
        support = self.__dict__.get("_packing")
        if support is None:
            from palingenesis.tree_packing import PackingError, prepare_model

            try:
                support = prepare_model(self.model, self.device)
            except PackingError as error:
                raise RLConfigError(f"train.packing {mode}: {error}") from error
            self._packing = support
        return support

    def _micro_batches(self, trajectories: list[Trajectory]) -> list[list[Trajectory]]:
        """Micro-batches of at most train.micro_tokens padded tokens, longest trajectories first,
        each with a power-of-two number of rows. Triton kernels (flash-linear-attention's among
        them) autotune per batch size: arbitrary row counts would re-autotune all run long,
        powers of two do it a handful of times. Similar lengths share a micro-batch, so padding
        stays small.

        train.packing varlen / tree: micro-batches of at most train.micro_tokens packed tokens (and trained
        tokens), each one packed row (palingenesis.tree_packing.plan)."""
        budget = self.config.train.micro_tokens
        mode = self.config.train.packing
        if mode != "padded":
            from palingenesis.tree_packing import plan

            support = self._packing_support()
            sequences = [t.prompt_ids + t.tokens[:-1] for t in trajectories]
            trained = [sum(t.mask) for t in trajectories]
            # tree: the K/V rows the attention gathers (every branch's whole path) are bounded too
            parts = plan(
                sequences,
                [t.group for t in trajectories],
                trained,
                budget,
                share=mode == "tree",
                gather_budget=packing_gather_tokens(self.config) if mode == "tree" else None,
                min_saved=support.min_saved if mode == "tree" else 0,
                cascade=support.cascade if mode == "tree" else False,
            )
            return [[trajectories[i] for i in part] for part in parts]
        ordered = sorted(trajectories, key=lambda t: t.context_tokens, reverse=True)  # images expanded
        batches, i = [], 0
        while i < len(ordered):
            width = ordered[i].context_tokens - 1
            rows = min(len(ordered) - i, max(1, budget // width))
            rows = 1 << (rows.bit_length() - 1)
            batches.append(ordered[i : i + rows])
            i += rows
        return batches

    def _refit_projection(self, groups: list[list[Trajectory]]) -> dict[str, float]:
        """train.optimizer actgra: refit the projection bases to this batch's activations: whole sequences, one per
        group in turn (different prompts first), forwarded without gradient until actgra_sketch_tokens tokens."""
        t0 = time.perf_counter()
        order = [g[i] for i in range(max((len(g) for g in groups), default=0)) for g in groups if i < len(g)]
        order = [t for t in order if not t.images]  # the pixels are not processed here: text sequences fit the bases
        if not order:  # nothing to train on this step (every group had one reward): refit at the next one with data
            return {}
        cuda = self.device.startswith("cuda")

        def forward() -> None:
            for trajectory in order:
                if self.opt.sketch_done():
                    break
                ids = torch.tensor([trajectory.prompt_ids + trajectory.tokens[:-1]], device=self.device)
                with torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16, enabled=cuda):
                    final_hidden_states(self.model, ids, None)

        self.model.eval()
        try:
            self.opt.refit(forward)
        finally:
            self.model.train()
        return {"time/actgra_refit": time.perf_counter() - t0}

    def _train_step(self, groups: list[list[Trajectory]]) -> dict[str, float]:
        """Accumulate the batch's gradient; returns the step's statistics ({} when this rank had
        nothing to train on)."""
        loss_config = self.config.loss
        reduce = self.parallel.sum if self.parallel.world > 1 else None
        if self.scenario is not None:
            # each row's episodes split into the groups a baseline is valid in (same role, same place of the
            # episode); advantages scaled per role, each role's part of the loss set by its share
            from palingenesis.rl.scenarios import credit

            groups = credit.comparison_groups(groups)
            advantage_stats = credit.assign_advantages(
                groups,
                loss_config.advantage_std,
                loss_config.advantage_std_floor,
                reduce=reduce,
                baseline=loss_config.baseline,
                roles=self.scenario.roles,
            )
            weights = credit.token_weights(
                groups,
                loss_config.aggregation,
                self.config.completion_budget,
                self.role_shares,
                sequence_level=loss_config.type == "gspo",
                reduce=reduce,
            )
        elif loss_config.baseline == "cips":
            advantage_stats = self._assign_cips_advantages(groups, reduce=reduce)
            weights = token_weights(
                groups,
                loss_config.aggregation,
                self.config.completion_budget,
                sequence_level=loss_config.type == "gspo",
                reduce=reduce,
                family_balance=loss_config.family_balance,
                family_keys=self.config.data.metrics_key,
                families=getattr(self, "_families", ()),
            )
        else:
            advantage_stats = assign_advantages(
                groups,
                loss_config.advantage_std,
                reduce=reduce,
                baseline=loss_config.baseline,
                pass_k=loss_config.pass_k,
                aem_strength=loss_config.aem_strength,
                floor=loss_config.advantage_std_floor,
                family_keys=self.config.data.metrics_key,
                families=getattr(self, "_families", ()),
            )
            weights = token_weights(
                groups,
                loss_config.aggregation,
                self.config.completion_budget,
                sequence_level=loss_config.type == "gspo",
                reduce=reduce,
                family_balance=loss_config.family_balance,
                family_keys=self.config.data.metrics_key,
                families=getattr(self, "_families", ()),
            )
        trajectories = [t for g in groups for t in g if id(t) in weights]
        observed = observation_weights(trajectories, loss_config.observation_weight, reduce)
        if any(t.segments for t in trajectories):
            # a trajectory whose context was rewritten (old images dropped) trains as its segments, each on
            # the context its tokens were sampled from, with the trajectory's advantage and token weight
            views = []
            for t in trajectories:
                for view in t.training_views():
                    weights[id(view)] = weights[id(t)]
                    if id(t) in observed:
                        observed[id(view)] = observed[id(t)]
                    views.append(view)
            trajectories = views
        totals: dict[str, torch.Tensor] = {}
        reference = getattr(self, "reference", None)
        self.ref_lp = reference.logprobs(trajectories) if reference is not None and trajectories else {}
        if self._share_prompts(groups):
            trajectories = self._train_trees(groups, weights, totals, observed)  # the rest: groups too small to share
            set_adapter("")  # (the trees select each group's adapter)
        micro_adapters: list[str] = []  # with several adapters: the adapter each micro-batch trains
        if self.adapters is not None and self.adapters.names:
            micro_batches: list[list[Trajectory] | None] = []
            for name in sorted({t.adapter for t in trajectories}):
                part = self._micro_batches([t for t in trajectories if t.adapter == name])
                micro_batches += part
                micro_adapters += [name] * len(part)
        else:
            micro_batches = list(self._micro_batches(trajectories))
        # FSDP's gathers are collectives: the same count on every rank (a replicated base has none in its forward)
        count = len(micro_batches) if self.parallel.replicated else self.parallel.max(len(micro_batches))
        micro_batches += [None] * (count - len(micro_batches))
        device = self.device
        current = self._current_version()
        stale_limit = self.config.rollout.max_staleness if self.mask_stale else None
        self.model.train()
        balancer = getattr(self, "router_balancer", None)
        packing = self._packing_support()
        for i, micro in enumerate(micro_batches):
            if micro_adapters and i < len(micro_adapters):
                set_adapter(micro_adapters[i])  # this micro-batch's forward and backward use its role's adapter
            self.parallel.gradient_sync(self.model, i == count - 1)
            if micro is None:  # this rank ran out: a zero-weight pass keeps the collectives in step
                if balancer is not None:  # no real token; the count all-reduce stays in step too
                    balancer.begin(torch.zeros(1, 2, dtype=torch.bool), grad_accum=count)
                with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    hidden = final_hidden_states(self.model, torch.full((1, 2), self.pad_id, device=device), None)
                lp, _ = target_logprobs(
                    hidden[0, -1:], self.head, torch.tensor([self.pad_id], device=device), low=self.head_weight
                )
                if balancer is not None:
                    balancer.sync()
                (lp.sum() * 0.0).backward()
                if balancer is not None:
                    balancer.end()
                continue
            sequences = [t.prompt_ids + t.tokens[:-1] for t in micro]
            forward_kwargs, index, packed = {}, None, None  # images, or the packed layout
            if packing is not None:  # one row: the sequences end to end (varlen) or their prefix trie (tree)
                packed = pack_amortized(
                    sequences,
                    share=self.config.train.packing == "tree",
                    min_saved=packing.min_saved,
                )
                forward_kwargs = packed.forward_kwargs(device)
                ids = forward_kwargs.pop("input_ids")
                real = torch.ones(ids.shape, dtype=torch.bool)
            elif any(t.images for t in micro):
                # placeholders expanded with the processor the engine used; the pixels are processed again here
                ids, forward_kwargs, index = multimodal.batch_sequences(
                    self.vision, sequences, [t.images for t in micro], self.pad_id, device
                )
                # a row's real positions end at its last token's expanded position
                positions = torch.arange(ids.shape[1], device=device)
                real = torch.stack([positions <= rows[-1] for rows in index])
            else:
                ids, real = right_pad(sequences, self.pad_id, device)
            if balancer is not None:
                replay = None
                if self.routing_replay:
                    replay = _routing_batch(micro, ids.shape[1]) if packed is None else _packed_routing(micro, packed)
                # a tree forwards a shared token once: it counts for every sequence through it in the expert
                # loads and the balancing losses, as in the padded rows
                shared = None
                if packed is not None and not packed.flat:
                    shared = torch.from_numpy(packed.multiplicity())[None]
                balancer.begin(real, grad_accum=count, replay=replay, token_weight=shared)
            # the hidden states the loss reads: a mask over the padded rows (row-major, ascending positions), or
            # the packed positions in that same order
            positions = torch.zeros(ids.shape, dtype=torch.bool) if packed is None else []
            targets, behaviour, advantage, weight, seq, forced = [], [], [], [], [], []
            completion_pos, sampled_by = [], []
            # the observation loss: its targets' positions, tokens and weights (none when it is off)
            echo = any(id(t) in observed and t.observation_targets for t in micro)
            echo_positions = (torch.zeros(ids.shape, dtype=torch.bool) if packed is None else []) if echo else None
            echo_targets, echo_weight = [], []

            def select(where, row: int, before: list[int], packed=packed, index=index) -> None:
                if packed is not None:
                    where += packed.positions(row)[before].tolist()
                else:
                    where[row, [index[row][p] for p in before] if index else before] = True

            candidates = []  # the sampler's candidates of the trained tokens (rollout.top_p / top_k, centering)
            for row, t in enumerate(micro):
                if echo and id(t) in observed and t.observation_targets:
                    select(echo_positions, row, [len(t.prompt_ids) + j - 1 for j in t.observation_targets])
                    echo_targets += [t.tokens[j] for j in t.observation_targets]
                    echo_weight += [observed[id(t)]] * len(t.observation_targets)
                sampled = [j for j, trained in enumerate(t.mask) if trained]
                forced += [j in t.forced for j in sampled] if t.forced else [False] * len(sampled)
                select(positions, row, [len(t.prompt_ids) + j - 1 for j in sampled])  # the outputs predicting j
                completion_pos += sampled
                sampled_by += _sampled_by(t, sampled, current, stale_limit)
                targets += [t.tokens[j] for j in sampled]
                behaviour += [t.logprobs[j] for j in sampled]
                advantage += t.token_advantages(sampled)
                weight += [weights[id(t)]] * len(sampled)
                seq += [row] * len(sampled)
                if self.candidates:
                    candidates.append(_candidates_of(t, sampled))
            floats = torch.tensor([behaviour, advantage, weight], dtype=torch.float32).to(device, non_blocking=True)
            longs = torch.tensor([targets, seq, completion_pos, sampled_by], dtype=torch.long).to(
                device, non_blocking=True
            )
            seq_len = torch.tensor([float(t.sampled_tokens) for t in micro]).to(device, non_blocking=True)
            with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                if packed is None:
                    # right-padded rows need no mask: padding comes after every position scored.
                    # Compute flat indices on CPU so gathering hidden states never triggers a GPU nonzero() sync.
                    pos_idx = positions.reshape(-1).nonzero().squeeze(1).to(device, non_blocking=True)
                    echo_idx = (
                        echo_positions.reshape(-1).nonzero().squeeze(1).to(device, non_blocking=True) if echo else None
                    )
                    states = final_hidden_states(self.model, ids, None, **forward_kwargs)
                    flat_states = states.reshape(-1, states.shape[-1])
                    hidden = flat_states.index_select(0, pos_idx)
                    echo_hidden = flat_states.index_select(0, echo_idx) if echo_idx is not None else None
                else:
                    states = self._packed_forward(packing, packed, ids, forward_kwargs)[0]
                    hidden = states[torch.tensor(positions, dtype=torch.long).to(device, non_blocking=True)]
                    echo_hidden = None
                    if echo:
                        echo_hidden = states[
                            torch.tensor(echo_positions, dtype=torch.long).to(device, non_blocking=True)
                        ]
                del states
            inv_t = getattr(self, "inv_temperature", 1.0)  # applied to the fp32 logits
            scored = None
            if self.candidates:  # log π renormalised over the sampler's support; the candidates' log-probs
                sampler = SamplerCandidates.build(candidates, self.candidates, self.renormalise, device)
                scored = sampled_logprobs(
                    hidden, self.head, longs[0], sampler, loss_config.log_entropy, self.head_weight, scale=inv_t
                )
                lp, entropy = scored.lp, scored.entropy
            else:
                lp, entropy = target_logprobs(
                    hidden, self.head, longs[0], loss_config.log_entropy, self.head_weight, scale=inv_t
                )
            forced_t = torch.tensor(forced, dtype=torch.bool).to(device, non_blocking=True) if any(forced) else None
            reference_lp = torch.cat([self.ref_lp[id(t)] for t in micro]) if self.ref_lp else None
            loss_details = {} if self.scenario is not None else None
            fresh_t = _fresh_tokens(longs[3]) if self.mask_stale else None
            loss, stats = policy_loss(
                lp,
                floats[0],
                floats[1],
                floats[2],
                longs[1],
                len(micro),
                seq_len,
                loss_config,
                forced_t,
                scored,
                proximal=reference_lp if self.proximal_reference else None,
                fresh=fresh_t,
                details=loss_details,
            )
            stats.update(mismatch_by_bucket(lp, floats[0], longs[2], longs[3], _unmeasured(forced_t, scored)))
            if self.scenario is not None:  # the same statistics per role
                names = self.scenario.roles
                of_row = torch.tensor([names.index(t.role) for t in micro], device=device)
                stats.update(
                    credit.role_statistics(
                        lp,
                        floats[0],
                        floats[1],
                        of_row[longs[1]],
                        names,
                        loss_config,
                        entropy,
                        reference_lp,
                        forced_t,
                        clipped=loss_details["clipped"],
                        log_ratio=loss_details["log_ratio"],
                        ratio=loss_details["ratio"],
                    )
                )
            if self.ref_lp:
                kl_w = floats[2] * fresh_t.to(floats[2].dtype) if fresh_t is not None else floats[2]
                loss = self._kl_term(loss, stats, lp, reference_lp, kl_w)
            if echo:
                loss = loss + self._observation_term(stats, echo_hidden, echo_targets, echo_weight)
            if balancer is not None:
                balancer.sync()  # the ranks' expert counts, before the routers' backward
            loss.backward()
            if balancer is not None:
                balancer.end()
            _accumulate(totals, stats, loss, entropy)
        if micro_adapters:
            set_adapter("")
        if not totals:
            return {}
        values = dict(zip(totals, torch.stack(list(totals.values())).tolist()))  # the step's one host sync
        tokens = max(values["tokens"], 1.0)
        metrics = {
            "loss": values["loss"],
            "policy/ratio": values["ratio"] / tokens,
            "policy/ratio_max": values["ratio_max"],
            "policy/abs_ratio_dev": values["abs_ratio_dev"] / tokens,
            "policy/mismatch_k3": values["mismatch_k3"] / tokens,
            "policy/clipped": values["clipped"] / tokens,
            "policy/seq_masked": values["seq_masked"] / max(values["sequences"], 1.0),
            "trained_tokens": values["tokens"],
            "trained_sequences": values["sequences"],
            **mismatch_metrics(values),
            **decoupled_metrics(values),
            **sampling_metrics(values),
            **advantage_stats,
        }
        if self.scenario is not None:
            from palingenesis.rl.scenarios.credit import role_metrics

            metrics.update(role_metrics(values, self.scenario.roles, "entropy" in values, "kl_ref" in values))
        if "entropy" in values:
            metrics["policy/entropy"] = values["entropy"] / tokens
        if "kl_ref" in values:
            metrics["policy/kl_ref"] = values["kl_ref"] / tokens
            metrics["policy/kl_ref_max"] = values["kl_ref_max"]
        if loss_config.observation_weight > 0:
            metrics["observation_tokens"] = values.get("observation_tokens", 0.0)
            if values.get("observation_tokens"):
                metrics["loss/observation"] = values["observation_nll"] / values["observation_tokens"]
        return metrics

    def _assign_cips_advantages(
        self,
        groups: list[list[Trajectory]],
        *,
        reduce=None,
    ) -> dict[str, float]:
        """Score prefix boundaries with a frozen base scorer (zero-VRAM adapter disable with LoRA,
        else reference policy if configured, else detached current policy) and assign CIPS advantages."""
        from palingenesis.rl.cips import (
            CIPSCoefficient,
            assign_cips_advantages,
            prefill_prompt_cache_hf,
            score_answer_logprobs_hf,
        )

        loss_config = self.config.loss
        if self.cips_coef is None:
            self.cips_coef = CIPSCoefficient(
                value=loss_config.cips_init_coef,
                beta=loss_config.cips_beta,
            )

        reference = getattr(self, "reference", None)
        if self.adapters is not None:
            scorer = self.model
            ctx = self.adapters.disabled()
        elif reference is not None and hasattr(reference, "model"):
            scorer = reference.model
            ctx = contextlib.nullcontext()
        else:
            scorer = self.model
            ctx = contextlib.nullcontext()

        # Share prompt KV/state prefill across all K rollouts in each group (K-fold prompt savings)
        cached_prompt_key: tuple[int, ...] | None = None
        cached_prompt_state: tuple[Any, Any] | None = None

        def score_fn(traj: Trajectory, boundaries: list[int], answers: list[str]) -> dict[str, list[float]]:
            nonlocal cached_prompt_key, cached_prompt_state
            key = tuple(traj.prompt_ids)
            if key != cached_prompt_key:
                cached_prompt_state = prefill_prompt_cache_hf(scorer, traj.prompt_ids, device=self.device)
                cached_prompt_key = key
            return score_answer_logprobs_hf(
                scorer,
                self.tok,
                traj.prompt_ids,
                traj.tokens,
                boundaries,
                answers,
                device=self.device,
                answer_prefix=loss_config.cips_answer_prefix,
                answer_suffix=loss_config.cips_answer_suffix,
                prompt_cache=cached_prompt_state,
            )

        with ctx:
            return assign_cips_advantages(
                groups,
                score_fn=score_fn,
                tokenizer=self.tok,
                coef=self.cips_coef,
                gold_field=loss_config.cips_gold_field,
                reward_threshold=loss_config.cips_reward_threshold,
                answer_mode=loss_config.cips_answer_mode,
                max_boundaries=loss_config.cips_max_boundaries,
                reduce=reduce,
            )

    def _packed_forward(self, support, packed: PackedRow, ids: torch.Tensor, kwargs: dict) -> torch.Tensor:
        """The final hidden states [1, N, H] of a packed row. transformers builds no attention mask for it
        (seco.PACKED_VARLEN): the layers read the row's layout from the forward's keyword arguments. Every
        attention and Gated DeltaNet layer must have followed the layout (checked: one that did not would have
        mixed the sequences)."""
        return forward_packed(self.model, support, packed, ids.device)

    def _observation_term(self, stats: dict, hidden: torch.Tensor, targets: list[int], weight: list[float]):
        """The observation loss of a micro-batch (or branch): its targets' NLL under the model's own logits (not
        scaled by the sampling temperature: this is the likelihood of the environment's text, which the policy
        did not sample), each times its trajectory's weight (observation_weights). Logs the NLL's sum and count."""
        device = hidden.device
        lp, _ = target_logprobs(hidden, self.head, torch.tensor(targets, device=device), low=self.head_weight)
        nll = -lp
        stats["observation_nll"] = nll.detach().sum()
        stats["observation_tokens"] = torch.tensor(float(nll.numel()), device=device)
        return (nll * torch.tensor(weight, dtype=nll.dtype, device=device)).sum()

    def _kl_term(self, loss: torch.Tensor, stats: dict, lp: torch.Tensor, ref_lp: torch.Tensor, weight: torch.Tensor):
        """Log the per-token k3 KL to the reference; with loss.kl_coef > 0 add it with the policy loss's weights."""
        from palingenesis.rl.reference import kl_k3

        kl = kl_k3(lp, ref_lp)
        stats["kl_ref"] = kl.detach().sum()
        stats["kl_ref_max"] = kl.detach().max()
        coef = self.config.loss.kl_coef
        return loss + coef * (kl * weight).sum() if coef > 0 else loss

    def _share_prompts(self, groups: list[list[Trajectory]]) -> bool:
        mode = self.config.train.prompt_sharing
        # routing replay: the recorded routing is per row, the tree computes a group's prompt once
        # train.packing tree: the packed trie already forwards every shared prefix once
        if (
            mode == "off"
            or self.config.train.optimizer == "actgra"  # its hooks are not checked against the tree's backward
            or self.config.train.packing == "tree"
            or self.parallel.fsdp
            or getattr(self, "routing_replay", False)
            or getattr(self, "vision", None) is not None
        ):
            return False
        if mode == "on":
            return True
        from palingenesis.compat import untested_transformers

        if untested_transformers() is not None:  # the tree forward/backward is only checked on the tested release
            if not getattr(self, "_warned_untested_trees", False):
                self._warned_untested_trees = True
                logger.warning(
                    "train.prompt_sharing auto: off on transformers %s (the tree path is tested on the pinned "
                    "release; palingenesis.compat)",
                    untested_transformers(),
                )
            return False
        lengths = [len(g[0].prompt_ids) for g in groups if g]
        return bool(lengths) and sum(lengths) / len(lengths) >= 1024 and self.config.rollout.group_size >= 4

    def _train_trees(
        self,
        groups: list[list[Trajectory]],
        weights: dict[int, float],
        totals: dict[str, torch.Tensor],
        observed: dict[int, float] | None = None,
    ) -> list[Trajectory]:
        """Each group's trained rollouts as branches off their shared prompt (the trunk), one
        exact tree forward/backward per group: the prompt is computed once, not once per
        rollout. Returns the trajectories left for the plain path (groups with < 2 to train)."""
        from palingenesis.seco_tree import Branch, tree_forward_backward

        credit = None
        if self.scenario is not None:
            from palingenesis.rl.scenarios import credit

        loss_config, device = self.config.loss, self.device
        current = self._current_version()
        stale_limit = self.config.rollout.max_staleness if self.mask_stale else None
        rest: list[Trajectory] = []
        self.model.train()
        for group in groups:
            trained = [t for t in group if id(t) in weights]
            prompt = trained[0].prompt_ids if trained else []
            # a tree needs one trunk: a group whose members start from different prompts (a scenario's sessions
            # compared across episodes) goes the plain way
            if len(trained) < 2 or len(prompt) < 2 or any(t.prompt_ids != prompt for t in trained[1:]):
                rest += trained
                continue
            if self.adapters is not None and self.adapters.names:
                set_adapter(trained[0].adapter)
            # the trunk ends one token early: branch position j (the prompt's last token, then the
            # completion) predicts completion token j, exactly as in the full sequence
            trunk = torch.tensor([prompt[:-1]], device=device)
            branches = [
                Branch(len(prompt) - 1, torch.tensor([[prompt[-1]] + t.tokens[:-1]], device=device)) for t in trained
            ]

            def loss_fn(i: int, hidden: torch.Tensor, trained=trained) -> torch.Tensor:
                t = trained[i]
                sampled = [j for j, m in enumerate(t.mask) if m]
                echo = bool(observed) and id(t) in observed and bool(t.observation_targets)
                echo_hidden = hidden[0, t.observation_targets] if echo else None  # branch position j predicts j
                rows = hidden[0, sampled]
                targets = torch.tensor([t.tokens[j] for j in sampled], device=device)
                floats = torch.tensor(
                    [[t.logprobs[j] for j in sampled], t.token_advantages(sampled), [weights[id(t)]] * len(sampled)],
                    device=device,
                )
                inv_t = getattr(self, "inv_temperature", 1.0)  # applied to the fp32 logits
                scored = None
                if self.candidates:  # log π renormalised over the sampler's support; the candidates' log-probs
                    sampler = SamplerCandidates.build(
                        [_candidates_of(t, sampled)], self.candidates, self.renormalise, device
                    )
                    scored = sampled_logprobs(
                        rows, self.head, targets, sampler, loss_config.log_entropy, self.head_weight, scale=inv_t
                    )
                    lp, entropy = scored.lp, scored.entropy
                else:
                    lp, entropy = target_logprobs(
                        rows, self.head, targets, loss_config.log_entropy, self.head_weight, scale=inv_t
                    )
                seq = torch.zeros(len(sampled), dtype=torch.long, device=device)
                seq_len = torch.tensor([float(len(sampled))], device=device)
                forced = (
                    torch.tensor([j in t.forced for j in sampled], dtype=torch.bool, device=device)
                    if t.forced
                    else None
                )
                where = torch.tensor(
                    [sampled, _sampled_by(t, sampled, current, stale_limit)], dtype=torch.long, device=device
                )
                loss_details = {} if self.scenario is not None else None
                fresh_t = _fresh_tokens(where[1]) if self.mask_stale else None
                loss, stats = policy_loss(
                    lp,
                    floats[0],
                    floats[1],
                    floats[2],
                    seq,
                    1,
                    seq_len,
                    loss_config,
                    forced,
                    scored,
                    proximal=self.ref_lp[id(t)] if self.proximal_reference else None,
                    fresh=fresh_t,
                    details=loss_details,
                )
                stats.update(mismatch_by_bucket(lp, floats[0], where[0], where[1], _unmeasured(forced, scored)))
                if self.scenario is not None:
                    names = self.scenario.roles
                    of_token = torch.full((len(sampled),), names.index(t.role), dtype=torch.long, device=device)
                    reference_lp = self.ref_lp[id(t)] if self.ref_lp else None
                    stats.update(
                        credit.role_statistics(
                            lp,
                            floats[0],
                            floats[1],
                            of_token,
                            names,
                            loss_config,
                            entropy,
                            reference_lp,
                            forced,
                            clipped=loss_details["clipped"],
                            log_ratio=loss_details["log_ratio"],
                            ratio=loss_details["ratio"],
                        )
                    )
                if self.ref_lp:
                    kl_w = floats[2] * fresh_t.to(floats[2].dtype) if fresh_t is not None else floats[2]
                    loss = self._kl_term(loss, stats, lp, self.ref_lp[id(t)], kl_w)
                if echo:
                    targets = [t.tokens[j] for j in t.observation_targets]
                    loss = loss + self._observation_term(stats, echo_hidden, targets, [observed[id(t)]] * len(targets))
                _accumulate(totals, stats, loss, entropy)
                return loss

            balancer = getattr(self, "router_balancer", None)
            if balancer is not None:  # averaged over the group's tokens, loads from the trunk
                tree_tokens = trunk.shape[1] + sum(b.input_ids.shape[1] for b in branches)
                balancer.begin(None, grad_accum=len(groups), tokens=tree_tokens)
            with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                tree_forward_backward(
                    self.model,
                    trunk,
                    branches,
                    loss_fn,
                    chunk_size=max(len(prompt), 1),
                    branch_tokens=self.config.train.micro_tokens,
                )
            if balancer is not None:
                balancer.end()
        return rest

    def _current_version(self) -> int:
        """The policy version being trained: rollouts sampled by it differ from the trainer by numerics alone."""
        weights = getattr(self, "weights", None)
        return weights.version if weights is not None else 0

    @contextlib.contextmanager
    def _pause_colocated_engine(self):
        """Hold any in-process colocated rollout engine thread while the trainer runs forward/backward/optimizer.

        PyTorch's torch._dynamo / FX tracing (used by BF16AdamW, Muon, fast Gated DeltaNet, model.compile,
        and vLLM's sampler) holds process-global tracing state that is not thread-safe across concurrent
        threads in the same Python process. Remote and *_server backends run in separate processes and
        are unaffected. Lock order: engine_lock -> weights.lock (matching pipeline/sync callers).
        """
        r = self.config.rollout
        if r.max_staleness <= 0 or r.backend not in ("vllm", "sglang", "hf"):
            yield
            return
        clients = []
        client = getattr(self.pipeline, "client", None)
        if client is not None and hasattr(client, "hold"):
            clients.append(client)
        for extra in (getattr(self.pipeline, "clients", None) or {}).values():
            if extra is not client and hasattr(extra, "hold"):
                clients.append(extra)
        with contextlib.ExitStack() as stack:
            for c in clients:
                stack.enter_context(c.hold())
            yield

    def _push_weights(self, version: int) -> float:
        """FSDP: gather the new weights (one parameter at a time, on every rank) and load them into
        this rank's engine, on the trainer thread, routed by `engine_capabilities(self.engine)`. Seconds spent."""
        start = time.perf_counter()
        caps = engine_capabilities(self.engine)
        if caps.fsdp_push == "pause_and_gather":
            # no batch is being collected and the engine does not step: partial rollouts (max_staleness > 0) keep
            # decoding between batches, and continue with the new weights. rollout.sync publish: between two engine
            # steps of the batch being collected, without waiting for it to end
            publish = getattr(getattr(getattr(self, "config", None), "rollout", None), "sync", "batch") == "publish"
            batch = contextlib.nullcontext() if publish else self.pipeline.lock
            with batch, self.pipeline.client.paused():
                full = self.plugins.rollout_weights(self.parallel.full_parameters(self.model))
                if self.adapters is not None:  # gathered on every rank (collectives), folded as they arrive
                    full = self.adapters.fold_stream(full, measure=True)
                named = checkpoint_named_parameters(self.model, full)
                self.engine.update_weights(named, version)
        elif caps.fsdp_push == "gather":  # remote engines: every rank gathers, rank 0 stages and sends
            full = self.plugins.rollout_weights(self.parallel.full_parameters(self.model))
            if self.adapters is not None:
                full = self.adapters.fold_stream(full, measure=True)
            self.engine.update_weights(checkpoint_named_parameters(self.model, full), version)
        elif caps.fsdp_push == "noop":  # HFRollout generates directly from the trainer's module
            self.engine.update_weights((), version)
        else:
            raise ValueError(f"unsupported EngineCapabilities.fsdp_push={caps.fsdp_push!r}")
        return time.perf_counter() - start

    # ------------------------------------------------------------------- train

    def train(self) -> None:
        for _ in self.train_steps(None):
            pass

    def train_steps(self, step_ctrl=None):
        """Two-phase steppable RL training generator: update -> pause/yield (before publish) -> publish/eval/save."""
        config = self.config
        t = config.train
        failed = True  # until the run ends normally (a stop request included)
        if self.start_step >= t.steps:
            logger.warning("the checkpoint is at step %d of %d: nothing to train", self.start_step, t.steps)
        run = self.run_log = self._start_run_log()
        self.plugins.on_train_start(self.model, self.start_step)  # every rank (a plugin may gather)
        if self.plugins.transforms_rollout_weights() and self.start_step == 0:
            # the engine started from the checkpoint: it samples from the plugins' weights from the first rollout
            # (a resumed run syncs anyway: its engine is behind the restored policy version)
            if self.parallel.fsdp:
                self._push_weights(self.weights.version)
            else:
                with self.weights.lock:
                    self.engine.update_weights(self.weights.named(), self.weights.version)
        if self.parallel.fsdp and self.engine.version < self.weights.version:
            self._push_weights(self.weights.version)  # resumed: the engine holds the initial weights
        previous = (
            {sig: signal.signal(sig, self._request_stop) for sig in (signal.SIGUSR1, signal.SIGTERM)}
            if threading.current_thread() is threading.main_thread()
            else {}
        )
        run.rollouts = self.pipeline.in_progress
        self.orchestrator.on_wait = lambda seconds: run.waiting(seconds, f", {self.pipeline.in_progress()}")
        self.orchestrator.start(end=t.steps)
        try:
            if t.eval_every and self.start_step == 0:
                self._log("eval", self.evaluate(0), 0)
            if self.start_step == 0:
                self._eval_tasks(0)
            start_time = time.time()
            t_loss = self.config.loss
            consecutive_high_error_steps = 0
            _step_cls = None
            _step_num = [self.start_step]
            if step_ctrl is not None:
                from palingenesis.sdk.run import Step as _Step
                from palingenesis.sdk.run import sample_model_completions

                _step_cls = _Step
                _is_parallel = bool(self.parallel.fsdp or self.parallel.world > 1)

                def _rl_sample(prompts, **kw):
                    with self._pause_colocated_engine():
                        return sample_model_completions(
                            self.model, self.tok, prompts, device=self.device, is_parallel=_is_parallel, **kw
                        )

                step_ctrl.evaluate_fn = lambda: self.evaluate(_step_num[0])
                step_ctrl.save_fn = lambda name=None: self.save(name or f"step_{_step_num[0]}", _step_num[0])
                step_ctrl.sample_fn = _rl_sample
            for step in range(self.start_step, t.steps):
                t0 = time.perf_counter()
                run.at = f"waiting for the rollouts of step {step + 1}"
                batch: RLBatch = self.orchestrator.next(self.weights.version)
                waited = time.perf_counter() - t0
                run.at = f"in step {step + 1}"
                groups = self._fresh(batch.samples)
                user_lr_scale = step_ctrl.lr_scale if step_ctrl is not None else 1.0
                lr = self._lr_at(step) * getattr(getattr(self, "sentinel", None), "lr_scale", 1.0) * user_lr_scale
                for i, group in enumerate(self.opt.param_groups):
                    group["lr"] = lr * self.lr_scales[i] if self.lr_scales else lr
                t1 = time.perf_counter()
                with self._pause_colocated_engine():
                    if self.cmr is not None:  # its own forward / backward on the twins; grads cleared before the task's
                        self.cmr.pre_step()
                    self.plugins.on_step_start(self.model, step)
                    if getattr(self.opt, "needs_refit", False):  # actgra: bases fitted to this batch's activations
                        metrics_refit = self._refit_projection(groups)
                    else:
                        metrics_refit = {}
                    measure_kl = self.update_kl is not None and self.update_kl.due(step + 1)
                    kl_time = 0.0
                    if measure_kl:
                        t2 = time.perf_counter()
                        with self.weights.lock:
                            self.update_kl.before(groups, step + 1)
                        kl_time = time.perf_counter() - t2
                    metrics = self._train_step(groups)
                    metrics.update(metrics_refit)
                    if self.dumps is not None and batch.dump is not None:  # advantages assigned: written off-thread
                        self.dumps.submit(step + 1, batch.dump, batch.timeline)
                    trained = self.parallel.sum([metrics.get("trained_sequences", 0.0)])[0]
                    if self.parallel.replicated:  # the batch's gradient: the ranks' summed, the same on every replica
                        self.parallel.sum_gradients(self._trainable())
                    with self.weights.lock:
                        if self.adapters is not None and self.adapters.names:
                            # each adapter clipped by itself: one role's large gradient does not shrink another's
                            norms = [
                                clip_or_measure_grad_norm_(group["params"], t.max_grad_norm)
                                for group in self.opt.param_groups
                            ]
                            grad_norm = torch.stack([n.float() for n in norms]).norm()
                            metrics.update(
                                {f"grad_norm/{name}": float(n) for name, n in zip(self.adapters.group_names, norms)}
                            )
                        elif t.optimizer == "actgra":  # the projected gradients and the dense ones, together
                            grad_norm = self.opt.clip_grad_norm_(t.max_grad_norm)
                            projected_norm, dense_norm = self.opt.last_norms
                            metrics["actgra/projected_grad_norm"] = float(projected_norm)
                            metrics["actgra/dense_grad_norm"] = float(dense_norm)
                        else:
                            grad_norm = clip_or_measure_grad_norm_(self._trainable(), t.max_grad_norm)
                        grad_norm = grad_norm.full_tensor() if hasattr(grad_norm, "full_tensor") else grad_norm
                        if trained:  # every rank steps (or none does): the parameters are sharded
                            measure_ratio = self.update_ratio is not None and self.update_ratio.due(step + 1)
                            if measure_ratio:
                                self.update_ratio.before(zip(self._trainable_names(), self._trainable()))
                            self.opt.step()
                            if self.cmr is not None:  # correct the masters before they are published
                                metrics.update(self.cmr.post_step())
                            if self.master is not None:
                                self.master.publish()
                            if measure_ratio:
                                metrics.update(self.update_ratio.after())
                        self.opt.zero_grad(set_to_none=True)
                        if measure_kl:  # the gradients are released: above the weights only this forward
                            t2 = time.perf_counter()
                            if trained:
                                metrics.update(self.update_kl.after())
                            else:
                                self.update_kl.drop()
                            kl_time += time.perf_counter() - t2
                        if self.router_balancer is not None:
                            metrics.update(self.router_balancer.metrics())
                            self.router_balancer.step()
                        if self.reference is not None and t_loss.kl_ref_reset and (step + 1) % t_loss.kl_ref_reset == 0:
                            self.reference.reset_to(
                                self.model, self._folded_state() if self.adapters is not None else None
                            )
                            logger.info("KL reference reset to the policy at step %d", step + 1)
                        if self.device.startswith("cuda"):
                            torch.cuda.synchronize()
                train_time = time.perf_counter() - t1 - kl_time
                if measure_kl:
                    metrics["time/update_kl"] = kl_time
                if step_ctrl is not None:
                    # Two-phase RL step boundary (Section 5.5): pause AFTER update and BEFORE publishing
                    # weights so the background rollout thread does not race ahead into the next batch.
                    _step_num[0] = step + 1
                    step_metrics = {k: float(v) for k, v in batch.stats.items() if isinstance(v, (int, float))}
                    for k, v in metrics.items():
                        if isinstance(v, (int, float)):
                            step_metrics[k] = float(v)
                    yield _step_cls(
                        n=step + 1,
                        logged=step % config.logging.log_every == 0,
                        metrics=step_metrics,
                        skipped=not bool(trained),
                        lr=float(lr),
                        grad_norm=float(grad_norm),
                    )
                    if step_ctrl.stop_requested:
                        self.stop_requested = True
                stopping = self._should_stop()
                if stopping:
                    # Stop the producer before publishing so an on-policy (max_staleness == 0)
                    # producer waiting on weights.version exits instead of starting an unconsumed
                    # rollout batch that holds pipeline.lock across save() and mutates sampler state.
                    self.orchestrator.stop_event.set()
                    self.weights.notify()
                will_eval = bool(t.eval_every and (step + 1) % t.eval_every == 0 and step + 1 < t.steps)
                will_save = bool(t.save_steps and (step + 1) % t.save_steps == 0)
                push = self._push_weights(self.weights.version + 1) if (self.parallel.fsdp and not stopping) else 0.0
                staleness = self.weights.version - batch.version
                # When max_staleness == 0 and this step evaluates or checkpoints, hold pipeline.lock
                # across publish -> evaluate -> save so the producer waits for evaluate()/save()
                # instead of grabbing pipeline.lock first (delaying save behind a full rollout batch
                # and mutating sampler state before save() snapshots it).
                hold_pipeline = not stopping and config.rollout.max_staleness == 0 and (will_eval or will_save)
                with self.pipeline.lock if hold_pipeline else contextlib.nullcontext():
                    if not stopping:
                        self.weights.publish()
                        if config.rollout.sync == "publish" and not self.parallel.fsdp:
                            # the engine gets the weights now, not when the producer starts its next batch
                            metrics["time/sync_publish"] = self.pipeline.sync_now()
                    metrics.update(batch.stats)
                    metrics.update(
                        {
                            "lr": lr,
                            "grad_norm": float(grad_norm),
                            "staleness": staleness,
                            "stale_groups_dropped": self.stale_groups,
                            "time/train": train_time,
                            "time/push": push,
                            "time/wait_batch": waited,
                            "time/step": time.perf_counter() - t0,
                            "prompts_retired": len(self.sampler.retired),
                            **self.sampler.retirement_metrics(),
                            "epoch": self.sampler.epoch,
                            "elapsed": time.time() - start_time,
                            **self._memory(),
                            **trim_host_memory(),  # after the step: frees what the batch held, then reads the RSS
                        }
                    )
                    if self.dumps is not None:
                        metrics[DROPPED_METRIC] = self.dumps.dropped
                    if self.adapters is not None:
                        metrics.update(self.adapters.metrics(self.model, step + 1))
                    if hasattr(self.engine, "metrics"):  # remote engines: push time and size, versions behind
                        metrics.update(self.engine.metrics())
                    if self.parallel.replicated and (step + 1) % REPLICA_CHECK_EVERY == 0:
                        with self.weights.lock:  # the replicas must stay one policy: checked, and repaired from rank 0
                            metrics["replica/drift"] = self.parallel.replica_drift(self._trainable())
                    if self.plugins and step % config.logging.log_every == 0:  # every rank: plugin metrics may gather
                        metrics.update(self.plugins.metrics(self.model, step + 1))
                    metrics = self._combine(metrics)
                    if getattr(self, "sentinel", None) is not None:
                        metrics.update(
                            self.sentinel.observe_step(
                                step + 1, metrics, self.model if self.parallel.rank == 0 else None
                            )
                        )
                    self._async_results(step + 1, metrics)
                    if step == 0:
                        self._parity_check(metrics)
                    error_share = max(
                        metrics.get("outcome/rollout_errors", 0.0),
                        metrics.get("outcome/reward_errors", 0.0),
                        metrics.get("episode/failed", 0.0),
                    )
                    if error_share >= 1.0:
                        self._log("step", metrics, step + 1)
                        detail = batch.first_error or "see rollout errors in log"
                        raise RuntimeError(
                            f"step {step + 1}: every rollout failed ({detail}); "
                            "stopping instead of finishing with an untrained model"
                        )
                    if error_share >= 0.8:
                        consecutive_high_error_steps += 1
                        if consecutive_high_error_steps >= 3:
                            self._log("step", metrics, step + 1)
                            detail = batch.first_error or "see rollout errors in log"
                            raise RuntimeError(
                                f"step {step + 1}: {100 * error_share:.0f}% of rollouts failed for "
                                f"{consecutive_high_error_steps} consecutive steps ({detail}); stopping"
                            )
                    else:
                        consecutive_high_error_steps = 0
                    if not trained:
                        if error_share > 0:
                            detail = f" ({batch.first_error})" if batch.first_error else ""
                            logger.warning(
                                "step %d: no informative group and %.0f%% of rollouts failed%s; "
                                "check the environment or reward errors",
                                step + 1,
                                100 * error_share,
                                detail,
                            )
                        else:
                            logger.warning(
                                "step %d: no informative group (every rollout of every prompt got the same "
                                "reward); raise rollout.max_refill or check the rewards",
                                step + 1,
                            )
                    # a step that was measured is logged, whatever log_every: the figure is paid for
                    logged = (
                        step % config.logging.log_every == 0
                        or "policy/update_kl" in metrics
                        or "update/ratio" in metrics
                    )
                    if logged:
                        self._log("step", metrics, step + 1)
                    run.step(step + 1, metrics, _progress, logged=logged)
                    if stopping or self._should_stop():
                        if not stopping:
                            self.orchestrator.stop_event.set()
                            self.weights.notify()
                        logger.warning("stop requested: saving a resumable checkpoint at step %d and exiting", step + 1)
                        self.save(f"step_{step + 1}", step + 1)
                        run.end("stopped", [("resume", resume_hint(t.resume_from, run.checkpoint))])
                        failed = False
                        return
                    if will_eval:
                        self._log("eval", self.evaluate(step + 1), step + 1)
                    if step + 1 < t.steps:
                        self._eval_tasks(step + 1)
                    if will_save:
                        self.save(f"step_{step + 1}", step + 1)
                        if self.async_eval is not None:
                            self.async_eval.saved(step + 1, Path(t.output_dir) / f"step_{step + 1}")
            self._log("eval", self.evaluate(t.steps), t.steps)
            self._eval_tasks(t.steps)
            self.plugins.on_train_end(self.model)
            if t.save_final:
                self.save("final")
            last = Path(t.output_dir) / f"step_{t.steps}"
            final = Path(t.output_dir) / "final" if t.save_final else (last if last.is_dir() else None)
            if self.async_eval is not None:
                run.waiting_for_eval(self.async_eval, config.eval_tasks.final_timeout_s)
                self._async_finish(str(final) if final else None)
            run.end("finished", end_rows(t.output_dir, str(final) if final else None, config.logging.dump_trajectories))
            failed = False
        except GeneratorExit:
            self.orchestrator.stop_event.set()
            self.weights.notify()
            run.end("interrupted", [("resume", resume_hint(t.resume_from, run.checkpoint))])
            failed = False
            raise
        except BaseException as error:  # before the teardown, which can take minutes
            run.failed(error)
            raise
        finally:
            if self.async_eval is not None:
                self.async_eval.close(wait=False)
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            self.orchestrator.stop()
            self.pipeline.close()
            if self.dumps is not None:
                self.dumps.close()
            self.tracker.finish(1 if failed else 0)
            if engine_capabilities(self.engine).needs_close and callable(getattr(self.engine, "close", None)):
                self.engine.close()  # SGLang / RemotePool / custom engines that own external processes
            if self.server is not None:
                self.server.close()
            for server in self.servers.values():
                server.close()
            self.parallel.close()

    def _start_run_log(self) -> RunLog:
        """The run's readable lines: what it does, before the first rollouts (palingenesis.runlog)."""
        config, main = self.config, self.parallel.main
        t, r, turn = config.train, config.rollout, config.rollout.max_new_tokens
        saves = f"every {t.save_steps} steps ({kept_checkpoints(t.keep_checkpoints)})" if t.save_steps else "none"
        evaluation = f"{self.eval_total} held-out prompts, " + (f"every {t.eval_every} steps and " * bool(t.eval_every))
        rows = [
            ("started", job_fact()[1]),
            ("policy", config.model.policy + (f", LoRA rank {config.lora.rank}" if config.lora.rank else "")),
            ("output", str(t.output_dir)),
            ("steps", f"{self.start_step} to {t.steps}, learning rate {t.learning_rate:g} ({t.lr_scheduler})"),
            (
                "rollouts",
                f"{r.batch_prompts} prompts x {r.group_size} a step, at most {turn} tokens a turn, {r.backend}, "
                f"max_staleness {r.max_staleness}",
            ),
            ("evaluation", evaluation + "at the end" if self.eval_total else "no held-out prompts"),
            *([("eval tasks", task_names(config.eval_tasks))] if config.eval_tasks.enabled else []),
            ("checkpoints", f"{saves}; SIGUSR1 or SIGTERM during training saves one and stops"),
            *([("ranks", str(self.parallel.world))] if self.parallel.world > 1 else []),
            ("data", f"{config.data.dataset or 'rows given by the caller'}{runstats.file_fact(config.data.dataset)}"),
            ("rewards", _reward_fact(config)),
            ("loss", _loss_fact(config)),
            ("sampling", f"temperature {r.temperature:g}, held out {t.eval_temperature:g}, seed {t.seed}"),
        ]
        if main:
            rows += reproduce_rows(config, t.output_dir, "rl_config.json", self.tracker)
        if main:
            runlog.summary(logger, "run", rows)
        from palingenesis.agent_tooling.rollouts import EXPLAIN, THRESHOLDS

        limits = {name: (THRESHOLDS[share], EXPLAIN[share]) for name, share in ALARMS.items()} | POLICY_ALARMS
        pause = max(t.eval_every, t.save_steps)
        return RunLog(logger, self.start_step, t.steps, limits, self.resume_path, main, pause, held_out=self.held_out)

    def _parity_check(self, metrics: dict[str, float]) -> None:
        """Step 0 of a fresh run: log the sampler/trainer mismatch before any update, and warn when it is large."""
        if "policy/mismatch_k3" not in metrics:
            return
        k3 = metrics["policy/mismatch_k3_step0"] = metrics["policy/mismatch_k3"]
        if k3 > MISMATCH_K3_STEP0_WARN and self.parallel.main:
            logger.warning(
                "step 0: sampler/trainer mismatch k3 %.3g (> %g) before any update: the rollout engine and the "
                "trainer compute different distributions. Check that the engine loaded the policy's weights, the "
                "chat template and stop tokens, FP8 rollouts (rollout.kv_cache_dtype / quantization) and the "
                "precision options (rollout.fp32_head, rollout.ssm_state_dtype, model.match_vllm_norm).",
                k3,
                MISMATCH_K3_STEP0_WARN,
            )

    def _memory(self) -> dict[str, float]:
        """Peak GPU memory of the trainer since the last step (the engine's own is not counted)."""
        if not self.device.startswith("cuda"):
            return {}
        peak = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.reset_peak_memory_stats()
        return {"memory/peak_gb": peak}

    def _request_stop(self, signum, frame) -> None:
        """SIGUSR1 (Slurm's warning before the time limit) or SIGTERM: checkpoint after this step."""
        self.stop_requested = True

    def _should_stop(self) -> bool:
        return self.parallel.max(int(self.stop_requested)) > 0  # every rank stops at the same step

    def _fresh(self, groups: list[list[Trajectory]]) -> list[list[Trajectory]]:
        """Groups within rollout.max_staleness of the current policy (carried groups can be older)."""
        limit = self.config.rollout.max_staleness
        current = self.weights.version  # (a version below 0 or above the trainer's is another run's: never trained)

        def _traj_versions(t: Trajectory) -> list[int]:
            # Only consider trajectories that actually ran at least one turn (have recorded versions);
            # a rollout that failed before turn 1 has versions=[] / version=0 and must not mark its group stale.
            # Fall back to [t.version] only for lightweight stubs that omit the `versions` attribute.
            vs = getattr(t, "versions", None)
            return list(vs) if vs is not None else [t.version]

        def _versions(g: list[Trajectory]) -> list[int]:
            return [v for t in g for v in _traj_versions(t)]

        if getattr(self, "mask_stale", False):
            # a group stays while one of its rollouts ended on a version young enough: its older tokens are masked
            # in the loss (an episode that spans more than max_staleness updates is not dropped whole, which
            # would select for short episodes)
            def young(t: Trajectory) -> bool:
                tvs = _traj_versions(t)
                return bool(tvs) and 0 <= current - max(tvs) <= limit

            fresh = []
            for g in groups:
                vs = _versions(g)
                if vs and any(young(t) for t in g) and min(vs) >= 0 and max(vs) <= current:
                    fresh.append(g)
            self.stale_groups += len(groups) - len(fresh)
            return fresh
        fresh = []
        for g in groups:
            vs = _versions(g)
            if vs and 0 <= min(vs) and current - min(vs) <= limit and max(vs) <= current:
                fresh.append(g)
        self.stale_groups += len(groups) - len(fresh)
        return fresh

    def _combine(self, metrics: dict[str, float]) -> dict[str, float]:
        """One step's statistics over all ranks: summed counts, averaged rates."""
        if self.parallel.world == 1:
            return metrics
        per_rank = self.parallel.gather(metrics)
        combined = mean_stats(per_rank)
        for key in combined:
            family = key.startswith("family/") and key.endswith(("/n", "/groups"))
            if (
                key in _SUMMED
                or family
                or key == "pool/engines"
                or (key.startswith("role/") and key.endswith("/trained_tokens"))
            ):
                combined[key] = sum(s.get(key, 0.0) for s in per_rank)
            elif key.startswith("role/") and "/policy/" in key:  # per-token means: weighted by each rank's tokens
                count = key.split("/policy/")[0] + "/trained_tokens"
                total = sum(s.get(count, 0.0) for s in per_rank if key in s)
                if total > 0:
                    combined[key] = sum(s[key] * s.get(count, 0.0) for s in per_rank if key in s) / total
        tokens = sum(s.get("trained_tokens", 0.0) for s in per_rank)
        for key in combined:
            if key.startswith("policy/") and tokens > 0:  # per-token means: weighted by each rank's tokens
                having = [(s[key], s.get("trained_tokens", 0.0)) for s in per_rank if key in s]
                if total := sum(n for _, n in having):
                    combined[key] = sum(v * n for v, n in having) / total
            if key.endswith("_max"):  # a maximum over the batch (policy/ratio_max, policy/kl_ref_max), not a rate
                combined[key] = max(s[key] for s in per_rank if key in s)
        return combined

    def evaluate(self, step: int | None = None) -> dict[str, float]:
        """Mean rewards on the held-out prompts (every rank its shard), one rollout each at
        train.eval_temperature. With `step`, also what the mean is worth: its standard error and its change since the
        first evaluation, prompt by prompt (runstats.HeldOut)."""
        if self.eval_rows and getattr(self, "run_log", None) is not None:
            self.run_log.evaluating(f"{self.eval_total} held-out prompts")
        self.model.eval()
        try:
            stats = self.pipeline.evaluate(self.eval_rows, self.config.train.eval_temperature) if self.eval_rows else {}
        finally:
            self.model.train()
        results = getattr(self.pipeline, "eval_results", []) if self.eval_rows else []
        if self.parallel.world > 1:
            gathered = self.parallel.gather((stats, len(self.eval_rows), results))
            stats = mean_stats([s for s, _, _ in gathered], [float(n) for _, n, _ in gathered])
            results = [row for _, _, rows in gathered for row in rows]
        held_out = getattr(self, "held_out", None)
        if step is not None and held_out is not None and self.parallel.main:
            stats = {**stats, **held_out.add(step, results, self.config.data.success_threshold)}
        return stats

    def _make_task_eval(self):
        """The eval_tasks: hook (palingenesis.eval.training), on the main rank; None when the section is empty."""
        config = self.config
        if not config.eval_tasks.enabled or not self.parallel.main:
            return None
        if config.scenario.type or not hasattr(self.pipeline, "client"):
            logger.warning("eval_tasks: skipped (not run with multi-role scenarios); use `pgs eval` on checkpoints")
            return None
        from palingenesis.eval.training import TrainingEval

        return TrainingEval(
            config.eval_tasks,
            config.model.policy,
            self.tok,
            config.train.output_dir,
            every=config.train.eval_every,
            engine_options={"max_model_len": config.rollout.max_model_len},
            chat_template_kwargs=config.model.chat_template_kwargs,
            stop_tokens=config.model.stop_tokens,
            seed=config.train.seed,
        )

    def _make_async_eval(self):
        """eval_tasks.placement async (palingenesis.eval.async_eval); every rank (the ranks' GPUs are gathered)."""
        config = self.config
        if not config.eval_tasks.is_async:
            return None
        from palingenesis.eval.async_eval import RunInfo, engine_gpus, make_async_eval

        info = RunInfo(
            trainer="rl",
            model=config.model.policy,
            output_dir=config.train.output_dir,
            every=config.eval_tasks.every or config.train.eval_every,
            total_steps=config.train.steps,
            start_step=self.start_step,
            chat_template_kwargs=config.model.chat_template_kwargs,
            stop_tokens=config.model.stop_tokens,
            seed=config.train.seed,
            max_model_len=config.rollout.max_model_len,
            base_step=True,
            checkpoints={"prefix": "step_", "complete": TRAINER_STATE_FILE},
            weights_bytes=2 * sum(p.numel() for p in self.model.parameters()),
        )
        return make_async_eval(
            config.eval_tasks,
            info,
            main=self.parallel.main,
            world=self.parallel.world,
            device=self.device,
            extra_gpus=engine_gpus(self.engine) if self.parallel.main else (),
        )

    def _served_weights(self):
        """The weights an engine serves, under their checkpoint names (as rollout engines get them): a generator
        every rank iterates under FSDP (the gathers are collectives)."""
        if self.parallel.fsdp:
            full = self.plugins.rollout_weights(self.parallel.full_parameters(self.model))
            if self.adapters is not None:
                full = self.adapters.fold_stream(full)
            yield from checkpoint_named_parameters(self.model, full)
            return
        with self.weights.lock:
            yield from (
                self.weights.named() if self.weights.named is not None else checkpoint_named_parameters(self.model)
            )

    def _async_eval(self, step: int) -> None:
        """eval_tasks async at a due step: a snapshot for the evaluator (push), or nothing (checkpoint: the save)."""
        evaluator = self.async_eval
        if step >= self.config.train.steps:
            return  # the final step: _async_finish, after the final save
        if evaluator.wants_push(step, self.config.train.steps):
            evaluator.push(step, self._served_weights())

    def _async_results(self, step: int, metrics: dict | None = None) -> None:
        """Evaluations that arrived: logged at their own steps; eval/async/* into this step's metrics."""
        evaluator = self.async_eval
        if evaluator is None or not self.parallel.main:
            return
        for evaluated, results in evaluator.poll(step):
            self._log("eval", results, evaluated)
        if metrics is not None:
            metrics.update(evaluator.metrics())

    def _async_finish(self, final: str | None) -> None:
        """After the last step: the final evaluation (every rank: a push gathers), waited for up to
        eval_tasks.final_timeout_s."""
        evaluator = self.async_eval
        if evaluator is None:
            return
        named = self._served_weights() if evaluator.transport == "push" else None
        for evaluated, results in evaluator.finish(self.config.train.steps, final, named):
            self._log("eval", results, evaluated)

    def _eval_tasks(self, step: int) -> None:
        """Run the eval_tasks: tasks when they are due at `step`: the newest weights through the rollout engine,
        sharing the training pipeline's generation client (one driver per engine)."""
        if getattr(self, "async_eval", None) is not None:
            self._async_eval(step)
            return
        task_eval = getattr(self, "task_eval", None)
        if task_eval is None or not task_eval.due(step, self.config.train.steps):
            return
        if getattr(self, "run_log", None) is not None:
            self.run_log.evaluating(task_names(self.config.eval_tasks))
        p = self.pipeline
        self.model.eval()
        try:
            with p.lock:
                with p.client.paused():  # groups still decoding from the last batch: load between engine steps
                    self.weights.sync(self.engine)
                self.engine.wake()
                try:
                    metrics = task_eval.run(self.engine, step, client=p.client)
                finally:
                    self.engine.sleep()
        finally:
            self.model.train()
        self._log("eval", metrics, step)

    # ------------------------------------------------------------- bookkeeping

    def _log(self, kind: str, metrics: dict[str, float], step: int) -> None:
        if not self.parallel.main or not metrics:
            return
        logger.info("%s %d | %s", kind, step, runlog.metric_line(metrics, EVAL_FIRST if kind == "eval" else FIRST))
        if kind == "eval" and getattr(self, "run_log", None) is not None:
            self.run_log.evaluated(step, metrics)
        self.tracker.log({(f"eval/{k}" if kind == "eval" else k): v for k, v in metrics.items()}, step)

    def save(self, name: str, step: int | None = None) -> None:
        """The policy in Hugging Face format; with `step`, also the state to resume from: the
        optimizer (sharded DCP under FSDP), each rank's prompt sampler and random states.
        trainer_state.pt is written last, so a checkpoint with it is complete.

        The save's transient GPU memory (gathered tensors, state-dict copies) goes back to the
        device before each barrier: an awake rollout engine (rollout.max_staleness > 0) may hold
        the rest of the GPU, and NCCL allocates for a barrier. On one process there is no
        barrier at all, so trainer_state.pt follows rank0.pt directly."""
        from palingenesis.checkpoint import _save_gathered_or_local, _set_config_dtype
        from palingenesis.distributed import release_cuda_memory

        path = Path(self.config.train.output_dir) / name
        if self.parallel.main:
            logger.info("Saving checkpoint -> %s", path)
        start, run = time.monotonic(), getattr(self, "run_log", None)
        if run is not None:
            run.at = f"saving {path}"
        # The rollout engine idle (no generation with the trained model, no weight copy), in the
        # pipeline's lock order: pipeline, then weights.
        with self.pipeline.lock, self.weights.lock:
            self.parallel.reshard(self.model)
            with self.master.fp32() if self.master is not None else contextlib.nullcontext():
                if self.adapters is None:
                    if self.plugins:  # final: the plugins' export; resume checkpoints: the architecture's tensors
                        export = (
                            self.plugins.export(self.model, path) if step is None else self.plugins.checkpoint_state
                        )
                        _save_gathered_or_local(self.model, self.tok, path, self.parallel.fsdp, export)
                    else:
                        _save_gathered_or_local(self.model, self.tok, path, self.parallel.fsdp)
                else:  # the folded model in float32 (a plain checkpoint) and <path>/adapter
                    # All ranks enter _save_gathered_or_local so its distributed barriers stay matched;
                    # only rank 0 exports and writes the model weights.
                    export = self.adapters.export(path) if self.parallel.main else None
                    _save_gathered_or_local(self.model, self.tok, path, self.parallel.fsdp, export)
                    if self.parallel.main:
                        _set_config_dtype(path / "config.json", torch.float32)  # the live base may be bf16
            if step is not None and self.plugins:
                self.plugins.save_state(path, self.parallel.main)  # every rank (a state may gather)
            if step is not None and self.parallel.fsdp:
                from torch.distributed.checkpoint import save as dcp_save
                from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

                dcp_save({"optimizer": get_optimizer_state_dict(self.model, self.opt)}, checkpoint_id=str(path / "dcp"))
        if step is not None:
            duet = getattr(self.pipeline, "duet", None)
            local = {
                "sampler": self.sampler.state(),
                "duet": duet.state_dict() if duet is not None else None,
                "rng": self.rng.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if self.device.startswith("cuda") else None,
            }
            if not self.parallel.fsdp:
                local["optimizer"] = self.opt.state_dict()
            rank_dst = path / f"rank{self.parallel.rank}.pt"
            rank_tmp = path / f"rank{self.parallel.rank}.pt.tmp"
            try:
                torch.save(local, rank_tmp)
                os.replace(rank_tmp, rank_dst)
            except BaseException:
                rank_tmp.unlink(missing_ok=True)
                raise
            del local
            release_cuda_memory()  # on every rank, before the barrier: no collective in it
            self.parallel.barrier()  # every rank's files written before rank 0 marks the checkpoint complete
        if self.parallel.main:
            with open(path / "rl_config.json", "w") as f:
                json.dump(self.config.to_dict(), f, indent=2)
            if step is not None:
                state = {
                    "step": step,
                    "world": self.parallel.world,
                    "stale_groups": self.stale_groups,
                    "wandb_id": self.tracker.run_id,  # the tracker's run id (key kept for older checkpoints)
                    "sentinel": self.sentinel.state_dict() if getattr(self, "sentinel", None) is not None else None,
                    "cips_coef": self.cips_coef.state_dict() if getattr(self, "cips_coef", None) is not None else None,
                }
                torch.save(state, path / (TRAINER_STATE_FILE + ".tmp"))
                os.replace(path / (TRAINER_STATE_FILE + ".tmp"), path / TRAINER_STATE_FILE)
            for old in prunable_checkpoints(self.config.train.output_dir, self.config.train.keep_checkpoints):
                shutil.rmtree(old, ignore_errors=True)
        self.parallel.barrier()
        if run is not None:
            run.saved(path, time.monotonic() - start, resumable=step is not None)

    def _load_state(self, path: str) -> str | None:
        """Restore the optimizer, samplers and random states (the weights came with the model)."""
        path = Path(path)
        state = torch.load(path / TRAINER_STATE_FILE, map_location="cpu", weights_only=False)
        if state.get("world", 1) != self.parallel.world:
            raise RLConfigError(
                f"{path} was saved by {state.get('world', 1)} rank(s); resume with the same number "
                f"(now {self.parallel.world})"
            )
        local = torch.load(path / f"rank{self.parallel.rank}.pt", map_location="cpu", weights_only=False)
        if self.parallel.fsdp:
            from torch.distributed.checkpoint import load as dcp_load
            from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict

            optimizer = {"optimizer": get_optimizer_state_dict(self.model, self.opt)}
            dcp_load(optimizer, checkpoint_id=str(path / "dcp"))
            set_optimizer_state_dict(self.model, self.opt, optimizer["optimizer"])
        else:
            self.opt.load_state_dict(local["optimizer"])
        self.sampler.load_state(local["sampler"])
        duet = getattr(self.pipeline, "duet", None)
        if duet is not None and local.get("duet"):
            duet.load_state_dict(local["duet"])
        self.rng.setstate(local["rng"])
        torch.set_rng_state(local["torch_rng"])
        if local["cuda_rng"] is not None and self.device.startswith("cuda"):
            torch.cuda.set_rng_state_all(local["cuda_rng"])
        self.start_step = state["step"]
        self.pipeline.batches = state["step"]  # trajectory dumps continue the first leg's step numbers
        self.weights.version = state["step"]  # the engine holds older weights: the first rollout (or push) syncs
        self.stale_groups = state["stale_groups"]
        if getattr(self, "sentinel", None) is not None and state.get("sentinel"):
            self.sentinel.load_state_dict(state["sentinel"])
        if getattr(self, "cips_coef", None) is not None and state.get("cips_coef"):
            self.cips_coef.load_state_dict(state["cips_coef"])
        logger.info("Resumed from %s at step %d", path, self.start_step)
        return state["wandb_id"]


def _reward_fact(config: RLConfig) -> str:
    named = ", ".join(f"{name} ({r.fn or name}, weight {r.weight:g})" for name, r in config.rewards.items())
    return named or f"from the environment ({config.env.type}) or the caller"


def _loss_fact(config: RLConfig) -> str:
    loss = config.loss
    reference = f", KL to {loss.kl_ref} (coefficient {loss.kl_coef:g})" if loss.kl_ref else ""
    clip = f", gradients clipped at {config.train.max_grad_norm:g}" if config.train.max_grad_norm > 0 else ""
    return f"{loss.type}{reference}, {config.train.optimizer}{clip}"


def _progress(metrics: dict[str, float], recent: Callable[[str, float], str]) -> str:
    """The RL step in words: rewards over every finished group (`reward` covers only the groups that train, whose mix
    shifts), how rollouts went, where the time went."""
    parts = []
    for name, key in (("reward", "outcome/reward_all"), ("pass@1", "outcome/pass@1")):
        if key in metrics:
            parts.append(f"{name} {recent(name, metrics[key])}")
    if "truncated" in metrics:
        parts.append(f"{metrics['truncated']:.0%} truncated")
    if "groups/zero_variance" in metrics:
        parts.append(f"{metrics['groups/zero_variance']:.0%} of groups all the same reward")
    return "; ".join([*([", ".join(parts)] if parts else []), step_time(metrics)])


def _plain_linear(head) -> bool:
    """A bias-free nn.Linear head whose logits the model uses as they are (scaling its input scales its logits)."""
    return isinstance(head, torch.nn.Linear) and head.bias is None


def _routing_batch(micro: list[Trajectory], width: int) -> torch.Tensor | None:
    """The rollout engine's expert choices for a micro-batch's rows, [rows, width, MoE layers, top_k] (int64), -1
    where a position has none (padding, positions the engine never forwarded, trajectories without routing); None
    when no row has any."""
    recorded = [t.routing for t in micro]
    shape = next((r.shape[1:] for r in recorded if r is not None and len(r)), None)
    if shape is None:
        return None
    out = torch.full((len(micro), width, *shape), -1, dtype=torch.long)
    for row, r in enumerate(recorded):
        if r is not None and len(r) and r.shape[1:] == shape:
            n = min(len(r), width)
            out[row, :n] = torch.from_numpy(r[:n].astype("int64"))
    return out


def _packed_routing(micro: list[Trajectory], packed: PackedRow) -> torch.Tensor | None:
    """_routing_batch for a packed row: [1, N, MoE layers, top_k]. Flat rows (train.packing varlen) only: a tree
    is refused with routing replay (RLConfig.validate), and PackedRow.routing raises when sequences that share a
    position recorded different experts."""
    recorded = [t.routing for t in micro]
    shape = next((r.shape[1:] for r in recorded if r is not None and len(r)), None)
    return None if shape is None else packed.routing(recorded, shape)


def _sampled_by(t: Trajectory, sampled: list[int], current: int, limit: int | None = None) -> list[int]:
    """Per sampled token index: 0 if version `current` (the policy being trained) sampled it, 1 if an older version
    did, -1 when unknown (see Trajectory.token_versions: per token with rollout.inflight tag / resume, else the oldest
    version of the token's turn). With `limit` (rollout.stale mask): 2 for a token more than `limit` versions old,
    or of a version the trainer has not published (another run's)."""
    versions = t.token_versions()
    out = [-1 if versions[j] < 0 else int(versions[j] < current) for j in sampled]
    if limit is not None:
        out = [2 if versions[j] >= 0 and not 0 <= current - versions[j] <= limit else k for k, j in zip(out, sampled)]
    return out


def _fresh_tokens(sampled_by: torch.Tensor) -> torch.Tensor:
    """rollout.stale mask: the tokens young enough to train (see _sampled_by)."""
    return sampled_by != 2


def _unmeasured(forced: torch.Tensor | None, scored) -> torch.Tensor | None:
    """The tokens whose ratio is not a sampler mismatch: forced ones (think-skip) and, with the sampler's
    candidates, those left out of the loss (support incomplete or without the sampled token)."""
    if scored is None:
        return forced
    return ~scored.valid if forced is None else forced | ~scored.valid


def _candidates_of(t: Trajectory, sampled: list[int]):
    """The sampler's candidates at a trajectory's trained tokens `sampled` (none where it recorded none)."""
    from palingenesis.opd.rollout import Candidates

    if t.candidates is None:
        return Candidates.empty(len(sampled))
    return t.candidates.select(sampled)


def _accumulate(totals: dict[str, torch.Tensor], stats: dict, loss: torch.Tensor, entropy: torch.Tensor) -> None:
    """Add a micro-batch's (or branch's) statistics to the step's, on the GPU."""
    stats["loss"] = loss.detach()
    if entropy.numel():
        stats["entropy"] = entropy.sum()
    for k, v in stats.items():
        if k not in totals:
            totals[k] = v
        else:
            totals[k] = torch.maximum(totals[k], v) if k.endswith("_max") else totals[k] + v


def _check_host_memory(model: torch.nn.Module, world: int) -> None:
    """Warn when CPU offload will not fit in this node's RAM. The state is 16 bytes per
    parameter (fp32 parameters and gradients, pinned, and AdamW's two moments), split over the
    ranks; pinned staging and load-time copies add more (a 4B policy on one A100 held 83 GB,
    about 21 bytes per parameter, when the kernel killed it), so budget 24."""
    from palingenesis.accelerator import host_available_bytes, is_unified_memory

    if is_unified_memory():
        logger.warning(
            "train.cpu_offload on a GPU that shares the host's RAM (unified memory) saves no memory: the offloaded "
            "state comes out of the same pool. Turn it off."
        )
    available = host_available_bytes()
    if available is None:
        return
    local = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    need = sum(p.numel() for p in model.parameters()) * 24 * local / world
    if need > 0.9 * available:
        logger.warning(
            "train.cpu_offload needs about %.0f GB of host RAM on this node (about 24 bytes per parameter), "
            "%.0f GB is available: the kernel may kill the run at its first optimizer step. Free host "
            "memory (tmpfs files count), spread the ranks over more nodes, or use a smaller model.",
            need / 1e9,
            available / 1e9,
        )


class _LazySandbox:
    """The trainer's sandbox, handed to environment constructors before it exists."""

    def __init__(self, trainer: RLTrainer):
        self._trainer = trainer

    def __getattr__(self, name):
        return getattr(self._trainer.sandbox, name)


def _split_vocab_groups(
    params: list[torch.nn.Parameter], names: list[str] | None, eps: float, embed_eps: float
) -> list[dict] | list[torch.nn.Parameter]:
    """Split parameters into trunk (eps) and vocab/LM-head (embed_eps) groups when embed_eps > 0."""
    if not embed_eps or not names or len(names) != len(params) or (params and isinstance(params[0], dict)):
        return params
    from palingenesis.merge import is_vocab_param

    trunk, vocab = [], []
    for name, p in zip(names, params):
        (vocab if is_vocab_param(name) else trunk).append(p)
    if not vocab or not trunk:
        return params
    logger.info(
        "optimizer split eps: %.1fM vocab/LM-head params at eps=%.1e, %.1fM trunk params at eps=%.1e",
        sum(p.numel() for p in vocab) / 1e6,
        embed_eps,
        sum(p.numel() for p in trunk) / 1e6,
        eps,
    )
    return [{"params": trunk, "eps": eps}, {"params": vocab, "eps": embed_eps}]


def _optimizer(
    params: list[torch.nn.Parameter], t: Any, device: str, names: list[str] | None = None
) -> torch.optim.Optimizer:
    """AdamW over the trained parameters (the fp32 masters on one GPU), with fp32 or 8-bit moments; or Muon on the
    hidden matrices with AdamW on the rest (`names` route the parameters, palingenesis.muon)."""
    eps = t.adam_eps or (1e-15 if t.optimizer in ("adamw", "adamw_bf16", "muon") else 1e-8)
    embed_eps = float(getattr(t, "embed_eps", 0.0) or 0.0)
    kwargs = dict(lr=t.learning_rate, betas=(t.adam_beta1, t.adam_beta2), eps=eps, weight_decay=t.weight_decay)
    if t.optimizer == "adamw_bf16":  # bf16 parameters and moments (palingenesis.bf16_adamw)
        from palingenesis.bf16_adamw import BF16AdamW

        params = list(params)
        named = list(zip(names, params)) if names and len(names) == len(params) else None
        grouped = _split_vocab_groups(params, names, eps, embed_eps)
        return BF16AdamW(grouped, **kwargs, named=named, seed=t.seed, rounding=t.bf16_rounding)
    if t.optimizer == "muon":
        from palingenesis.muon import build_muon

        params = list(params)
        named = (
            list(zip(names, params))
            if names and len(names) == len(params)
            else [(str(i), p) for i, p in enumerate(params)]
        )
        return build_muon(
            named,
            t.learning_rate,
            t.weight_decay,
            betas=kwargs["betas"],
            eps=eps,
            embed_eps=embed_eps or None,
            **t.muon_options(),
        )
    grouped = _split_vocab_groups(list(params), names, eps, embed_eps)
    if t.optimizer == "adamw":
        return torch.optim.AdamW(grouped, fused=device.startswith("cuda") and not t.cpu_offload, **kwargs)
    import bitsandbytes as bnb

    cls = bnb.optim.PagedAdamW8bit if t.optimizer == "paged_adamw8bit" else bnb.optim.AdamW8bit
    return cls(grouped, **kwargs)


def _parameters(fn: Callable) -> set[str]:
    try:
        target = fn.__init__ if isinstance(fn, type) else fn
        return set(inspect.signature(target).parameters)
    except (TypeError, ValueError):
        return set()


def _think_tags(tok, kwargs: dict) -> tuple[str, str]:
    from palingenesis.data import detect_think_tags

    tags = detect_think_tags(lambda m, **kw: tok.apply_chat_template(m, tokenize=False, **{**kwargs, **kw}))
    return tags or ("<think>", "</think>")


def _eval_subset(rows: list[dict], k: int, seed: int) -> list[dict]:
    """At most k held-out rows: a fixed-seed sample in file order (the same rows at every evaluation and on resume), so
    families appended at the end of a dev file are evaluated too (a head slice silently dropped them)."""
    if not k or k >= len(rows):
        return rows
    keep = sorted(random.Random(seed).sample(range(len(rows)), k))
    return [rows[i] for i in keep]


def _resolve_resume(resume_from: str | None, output_dir: str) -> str | None:
    """None to start fresh; "auto": the newest complete step_* checkpoint in output_dir, if any."""
    if not resume_from:
        return None
    if resume_from == "auto":
        found = checkpoint_steps(output_dir)
        if not found:
            logger.info("resume_from auto: no checkpoint in %s, starting fresh", output_dir)
            return None
        logger.info("resuming from %s (train.resume_from: auto, the default; set it to null to start fresh)", found[-1])
        return found[-1]
    if not os.path.exists(os.path.join(resume_from, TRAINER_STATE_FILE)):
        raise RLConfigError(
            f"train.resume_from: {resume_from} is not a complete checkpoint "
            f"(no {TRAINER_STATE_FILE}; `final` holds the model only)"
        )
    return resume_from


def main():
    from palingenesis.logging import setup_logging

    rank = int(os.environ.get("RANK", "0"))
    setup_logging(rank=rank)
    config, trainer = RLConfig.from_cli(), None
    if rank == 0:
        runlog.launched(logger, f"pgs rl {shlex.join(sys.argv[1:])}")
    try:
        with runlog.status(lambda: trainer_state(trainer)) if rank == 0 else contextlib.nullcontext():
            trainer = RLTrainer(config)
            trainer.train()
    except BaseException as error:
        if not getattr(error, "in_log", False):
            runlog.failed(logger, error, "during startup", None)
        raise


if __name__ == "__main__":  # torchrun
    from palingenesis import terminal
    from palingenesis._entry import ending

    sys.argv[1:] = terminal.take_plain_flag(sys.argv[1:])
    with ending("pgs rl", sys.argv[1:]):
        main()
