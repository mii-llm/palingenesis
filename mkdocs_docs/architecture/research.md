# Research

*The papers behind palingenesis's options, what each contributes, and the ones left out.*

Implemented does not mean reproduced: unless a page says otherwise, the gains below are the papers' own claims, mostly from pretraining or other settings. Each technique is opt-in or documented as such, and checked against its paper's definition in the test suite.

## Implemented techniques

### Optimizers

| Technique | Paper | Key insight | Implementation |
|-----------|-------|-------------|-------------------|
| Hyperball | Wen et al., Stanford, Jun 2026 | Scale-invariant layers only care about weight *direction*. Fix the norm, optimize the angle. | `optim.Hyperball` — wraps any base optimizer; projection after each step (Algorithm 1) |
| MONA | Li et al., Meituan, May 2026 | EMA of gradient differences $\approx H\,\Delta\theta$ (Hessian times the parameter step). Augments gradients with curvature before orthogonalization. | `optim.MONAAcceleration` — bf16 buffers, streaming computation |
| Muon | Jordan et al., 2024; Liu et al., 2025 (Moonlight) | Newton-Schulz polar decomposition on momentum = steepest descent under spectral norm. | `palingenesis.muon`: Muon for hidden matrices, AdamW for the rest; Moonlight update scaling, Gram Newton-Schulz |
| Lion 8-bit | Chen et al., 2023 + bitsandbytes | Sign-based update, one momentum buffer (8-bit: 1 byte/param). | `bitsandbytes.optim.Lion8bit` |
| AdamC | Defazio, 2025 | Weight decay $\times\, \gamma_t / \gamma_{\max}$ (current over peak learning rate) prevents gradient explosion at end of training. | `optim.AdamCCorrection` |
| SAGE | Lee & Kim, Apr 2026 | $O(d)$ adaptive damper for embeddings. Bounded $\le 1$. Fixes Lion/Muon on sparse gradients. | `optim.SAGE` |

### Schedulers

| Technique | Paper | Key insight |
|-----------|-------|-------------|
| Power-decay | Li et al., Peking, Feb 2026 | $\eta(z) = \eta_{\text{peak}}\,(1 - z/N)^{\gamma}$ at step $z$ of $N$, with $\gamma \approx 4$, derived as better than cosine in a functional-scaling-law model of pretraining (capacity $\beta > 3$). |
| WSD | Hu et al., 2024 | Maintain peak LR for 80% of training, decay only at end. Optimal for hard tasks. |

### Loss

| Technique | Paper | Key insight |
|-----------|-------|-------------|
| DEFT | Wang et al., Feb 2026 (arXiv:2602.11424) | CE gated by $p^{\alpha}$, $\alpha = \sum_v p_v^2$ (Rényi-2 collision probability), stop-gradient. Parameter-free; NLL and DFT are its $\alpha \to 0$ and $\alpha = 1$ ends. Reports math-reasoning gains from base models; not reproduced here. |
| DFT | Wu et al., 2025 | CE weighted by the (stop-gradient) target probability $p$. |
| InfoSFT | Sabbaghi et al., May 2026 (arXiv:2605.14967) | Weight $q\,\big[\operatorname{logit}(\bar p) - \operatorname{logit}(q)\big]_+$ with $q$ the target probability, stop-gradient, $\bar p = 0.93$ (palingenesis also normalises it to mean 1 per batch). |
| Chunked CE | Aligned with torchtitan | Split the $[B, S, V]$ logit computation into $N$ chunks. FSDP-aware reshard management. |
| Cut Cross-Entropy | Apple, ICLR 2025 | Computes CE without materializing logits. $O(1)$ memory. Triton kernel. |

### Memory

| Technique | Paper | Key insight |
|-----------|-------|-------------|
| Gradient release | FORGE, Jun 2026 | Fuse optimizer step into backward hook. Peak grad memory = one tensor. |
| Selective differentiation | Apr 2024 | Frozen layers skip activation saving entirely. |
| FSDP2 per-layer sharding | Meta (torchtitan) | Each layer is an independent FSDP unit → communication overlaps with compute. |

### Stability

| Technique | Paper | Key insight |
|-----------|-------|-------------|
| AdaGC | ICML 2026 | Per-tensor EMA of gradient norms. Clips relative to each tensor's own history. |
| Spike detection | ZClip-inspired, 2025 | Z-score on grad norms. Skip update if anomalous. Only updates stats with non-spike values. |
| EMA | TMLR 2024 | Shadow weights on CPU. Better generalization, noise robustness. |
| Base model SLERP | SFA, Jan 2025 | Periodic merge-back toward pretrained weights. Spherical interpolation preserves norms. |

### Data

| Technique | Paper | Key insight |
|-----------|-------|-------------|
| TFP packing | Dong et al., Aug 2024 | Greedy TSP ordering with threshold filtering, so related samples share a packed sequence. Needs packed documents to see each other, which palingenesis prevents: available as a standalone utility only. |
| ECHO | arXiv:2605.24517 | Loss on the environment's observations (weight 0.05), added to GRPO on the policy's own rollouts: TerminalBench-2.0 pass@1 roughly doubled from base models, small gains from an SFT'd policy. Here as `loss.observation_weight` in `pgs rl` (the paper's setting) and `data.include_observations` (λ = `data.observation_weight`, per conversation) on SFT traces; the effect of neither has been measured in this library. |
| J-shaped difficulty | Heuristic, loosely after 2605.12906 and 2502.02797 | 20% easy + 50% medium + 25% hard + 5% very hard. Neither paper tests a difficulty *mixture*: 2605.12906 trains base math models on single-difficulty subsets and finds the best difficulty moves harder as data grows; 2502.02797 (FLOW) re-weights the loss toward low-loss samples. Below a random subset in the [data guide's comparison](../guides/data.md#what-the-measurements-say); published replications (2410.09335, 2410.15225) find loss- and perplexity-based selection inside the range of random draws. Experimental. |
| HES scoring | Li et al., May 2026 (arXiv:2605.22389) | Sum of the top 0.5% token entropies of each *response*; top-20% selection ≈ full-set SFT on math/STEM, worse on code. Validated on long math/STEM reasoning with one base model; the paper has no agentic data. palingenesis writes it per response (`preprocess.hes`); no selection strategy uses it. |
| mSFT | Koh et al., Mar 2026 (arXiv:2603.21606) | Exclude the earliest-overfitting sub-dataset and roll back to its best checkpoint; +1.8 points on 10 small tasks (base models). `msft.AdaptiveSourceTracker` (a soft-decay variant) exists but is **not wired into training**: `data.msft_tracking` has no effect. |

### SFT → RL

| Finding | Paper | Implication |
|---------|-------|-------------|
| Entropy collapse kills GRPO | Aphale & Liu, Jun 2026 (arXiv:2606.18487) | Over-trained SFT lowers entropy and later GRPO peaks; their threshold (0.18 nats mean next-token entropy, Qwen2.5-Coder-3B) is "not universal". |
| Excessive SFT destroys plasticity | Liu et al., Jun 2026 (arXiv:2606.09932) | A 32-epoch SFT checkpoint trains worse under RL than a 2-epoch one; the paper gives no general epoch limit. |
| Data quality > RL algorithm | CacheRL, Jun 2026 (arXiv:2606.14179) | In one tool-calling study (Qwen3-4B-Thinking, GRPO on cached environments) RL added stability but little accuracy over strong SFT. |

## Papers not implemented (and why)

| Paper | Why not |
|-------|---------|
| AdEMAMix (dual EMA) | Needs thousands of steps for slow EMA to fill. SFT runs are too short. |
| AdamS (momentum as normalizer) | Reported on par with AdamW; no reason to add it. |
| GaLore (low-rank gradient) | For SFT, lion8bit and gradient release cover the memory. For full-parameter RL of large models, `palingenesis.actgra` (ActGRA, `train.optimizer: actgra` in `pgs rl`) projects gradients onto low-rank bases fitted to each layer's input activations instead. |
| RASFT (rollout-adaptive SFT) | Not implemented. Training on the model's own rollouts is covered by `pgs distill` (on-policy distillation) and `pgs rl`. |
| PACT (privileged traces) | Not implemented as such. A related setting, a teacher that sees privileged context the student does not, is on-policy self-distillation in `pgs distill` (`sources.<name>.privileged_field`). |
| ScheduleFree+ | Not implemented. Schedule-Free AdamW is (`plugins.schedule_free`); it replaces the optimizer, so it does not combine with Muon. |
| MegaTrain (100B on 1 GPU) | CPU-streamed layer-by-layer. Too slow for practical SFT iteration. |

## How to read the source

Code that implements a technique from a paper cites it in a comment block or docstring. From `optim.py`:

```python
# ==============================================================================
# HYPERBALL: NORM-CONSTRAINED OPTIMIZATION
# Paper: "Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball
# Optimization" (arXiv:2606.16899), Algorithm 1, over ANY base optimizer.
#
# For each constrained matrix (attention / MLP weights), with R = ||W_0||_F and
# u_t the base optimizer's update direction (Adam: m_hat/(sqrt(v_hat)+eps), Lion:
# sign(...), Muon: orthogonalised momentum):
#     W_{t+1} = R * Normalize(W_t - eta_t * R * Normalize(u_t))
# eta_t is an ANGULAR step (fraction of the norm moved per update); the norm never
# changes, which replaces weight decay. Embeddings, norms, biases and the head
# stay on the base optimizer, as in the paper.
# ==============================================================================
```
