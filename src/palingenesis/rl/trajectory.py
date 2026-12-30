"""The trajectory record: token-native and append-only.

A trajectory is its prompt's token ids followed by everything after it, in the order
the policy saw it: the tokens it sampled (trained, with the sampler's log-probs) and
the context appended between turns (tool results and the chat template's glue; not
trained). Tokens are appended verbatim and never re-tokenized, so what the trainer
scores is exactly what the sampler produced (token-in, token-out).

Images. The tokens hold one placeholder per image (what the chat template writes and what vLLM
takes next to the raw images); `images` are the pictures in placeholder order. The trainer expands
the placeholders with the model's own image processor (palingenesis.multimodal).

Context rewrites. Dropping old screenshots changes tokens the policy has already read, so the
sequence is no longer append-only. A rewrite closes the current segment (its prompt and the turns
sampled on it) and starts a new one whose prompt is the rewritten context. Every sampled token
belongs to exactly one segment and is trained on the context it was sampled from: `training_views`.

Candidates (rollout.top_p / top_k, loss.score_centering). The sampler's most likely tokens at each sampled token,
with their processed log-probs (opd.rollout.Candidates), aligned with `tokens` (no candidates at context and forced
tokens): with top-p / top-k the support the token was drawn from, which the trainer renormalises the policy over.

Observations (loss.observation_weight). With the observation loss on, the context appended after a tool turn
records which of its tokens are the environment's output (`observation_targets`, indices into `tokens`) and how
many tokens the observations hold in all (`observation_tokens`, the loss's per-trajectory normaliser).
"""

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Segment:
    """A closed stretch of a trajectory: the context as it was, and the turns sampled on it."""

    prompt_ids: list[int]
    tokens: list[int]
    mask: list[bool]
    logprobs: list[float]
    first_versions: list[int]
    turn_starts: list[int]
    forced: list[int]
    images: list[Any]
    image_tokens: list[int]
    observation_targets: list[int] = field(default_factory=list)
    candidates: Any = None  # opd.rollout.Candidates aligned with `tokens`, or None
    turn_versions: list[Any] = field(default_factory=list)  # Trajectory.turn_versions of the segment's turns


@dataclass
class Trajectory:
    row: dict[str, Any]  # the dataset row (every column reaches rewards and the env)
    group: int  # rollouts of the same prompt share a group id
    prompt_ids: list[int]
    messages: list[dict[str, Any]]  # the conversation, assistant turns included (for rewards)
    tokens: list[int] = field(default_factory=list)  # everything after the prompt
    mask: list[bool] = field(default_factory=list)  # True: sampled by the policy (trained)
    logprobs: list[float] = field(default_factory=list)  # sampler log-probs (0.0 where not sampled)
    versions: list[int] = field(default_factory=list)  # policy version of each assistant turn
    # Per assistant turn: the version that sampled its first token (older than `versions` when weights were loaded
    # while it decoded: partial rollouts), and where it starts in `tokens`.
    first_versions: list[int] = field(default_factory=list)
    turn_starts: list[int] = field(default_factory=list)
    # Per assistant turn: its tokens' policy versions as runs [(first token index in the turn, version), ...] when
    # the engine followed them across weight updates (rollout.inflight tag / resume), else None.
    turn_versions: list[Any] = field(default_factory=list)
    finish: str = ""  # stop | length | turns | error
    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    rewards: dict[str, float | None] = field(default_factory=dict)
    reward: float = 0.0
    advantage: float = 0.0
    # Optional per-assistant-turn modulated advantages (AEM, arXiv:2605.00425); empty = uniform t.advantage.
    turn_advantages: list[float] = field(default_factory=list)
    # Optional per-prefix-segment advantages (CIPS, arXiv:2612.36549v1); empty = fall back to turn_advantages / scalar.
    prefix_starts: list[int] = field(default_factory=list)
    prefix_advantages: list[float] = field(default_factory=list)
    # Optional per-assistant-turn additive reward/penalty offsets (e.g. deterministic tool/hygiene penalties on the
    # exact offending turn); scaled by the same advantage denominator and added into turn_advantages by assign_advantages.
    turn_rewards: list[float] = field(default_factory=list)
    scored: bool = True  # False: no reward (infrastructure failure); out of baseline and loss
    trained: bool = True  # False: out of the loss (unscored, or a masked truncation)
    forced: list[int] = field(default_factory=list)  # token indices trained with a forcing probability (think-skip)
    info: dict[str, Any] = field(default_factory=dict)  # environment / reward extras, logged
    # MoE routing replay: the experts the rollout engine routed each position of prompt_ids + tokens to, as far as
    # it forwarded them: an integer array [positions, MoE layers, top_k] (one byte per choice up to 256 experts), or
    # None (not recorded).
    routing: Any = field(default=None, compare=False, repr=False)
    images: list[Any] = field(default_factory=list)  # the context's images, in placeholder order
    image_tokens: list[int] = field(default_factory=list)  # tokens each image expands to
    segments: list[Segment] = field(default_factory=list)  # closed by context rewrites (image pruning)
    # The observation loss: indices into `tokens` of its targets (the environment's output), and the observation
    # tokens of the whole trajectory, targets or not (its normaliser |O|, shared by the segments)
    observation_targets: list[int] = field(default_factory=list)
    observation_tokens: int = 0
    # The sampler's candidates per token of `tokens` (opd.rollout.Candidates; none at context and forced tokens), or
    # None when the sampling did not ask for them (Sampling.candidates 0)
    candidates: Any = field(default=None, compare=False, repr=False)
    # Scenarios (palingenesis.rl.scenarios): the role this context window played, the model and the LoRA adapter
    # that played it ("": the policy's own weights), its episode among the row's and its session in it, and the
    # comparison group (the sessions its baseline is computed over) with the unit it counts as in it.
    role: str = ""
    model: str = ""
    adapter: str = ""
    episode: int = 0
    session: str = ""
    comparison: tuple = ()
    unit: tuple = ()

    def append_generated(
        self,
        ids: list[int],
        logprobs: list[float],
        version: int,
        first_version: int | None = None,
        candidates=None,
        versions: list | None = None,
    ) -> None:
        """A sampled turn; `candidates`: the sampler's candidates of its tokens (opd.rollout.Candidates), if any;
        `versions`: its tokens' policy versions as runs (opd.rollout.Rollout.versions), if the engine followed
        them."""
        if len(logprobs) != len(ids):
            raise ValueError(
                f"{len(ids)} sampled tokens but {len(logprobs)} log-probs: the rollout engine must "
                "return the sampler's log-prob of every token (temperature > 0)"
            )
        if candidates is not None and len(candidates) != len(ids):
            raise ValueError(f"{len(ids)} sampled tokens but candidates for {len(candidates)}")
        if candidates is not None or self.candidates is not None:
            self._extend_candidates(len(ids), candidates)
        self.first_versions.append(version if first_version is None else first_version)
        self.turn_starts.append(len(self.tokens))
        self.turn_versions.append([tuple(run) for run in versions] if versions else None)
        self.tokens += ids
        self.mask += [True] * len(ids)
        self.logprobs += [lp if math.isfinite(lp) else 0.0 for lp in logprobs]
        self.versions.append(version)
        self.turns += 1

    def extend_routing(self, routed) -> None:
        """Record a turn's routing, after append_generated. `routed` covers the positions the engine forwarded for
        the turn: the whole context and the turn's tokens but the last, one row each. Positions recorded by earlier
        turns keep their record (their tokens were sampled under that routing; a later turn may re-prefill them with
        other weights); the positions of a turn without routing (None) take a later turn's record of them."""
        if routed is None or len(routed) == 0:
            return
        import numpy as np

        routed = np.asarray(routed)
        positions = len(self.prompt_ids) + len(self.tokens) - 1
        have = 0 if self.routing is None else len(self.routing)
        if len(routed) != positions or (have and self.routing.shape[1:] != routed.shape[1:]):
            # not the layout this was written for (one row per forwarded position): a record that does not line
            # up would route tokens through other tokens' experts, so the trajectory goes without replay
            self.routing = None
            self.info["routing_dropped"] = [int(len(routed)), positions]
            return
        if "routing_dropped" in self.info or positions <= have:
            return
        self.routing = routed.copy() if not have else np.concatenate([self.routing, routed[have:]])

    def append_forced(self, ids: list[int], logprob: float) -> None:
        """A prefix the sampler was made to write (think-skip): its first token is trained with the given behaviour
        log-prob (the forcing probability), the rest is context."""
        self.forced.append(len(self.tokens))
        if self.candidates is not None:
            self._extend_candidates(len(ids))
        self.tokens += ids
        self.mask += [True] + [False] * (len(ids) - 1)
        self.logprobs += [logprob] + [0.0] * (len(ids) - 1)

    def append_context(self, ids: list[int]) -> None:
        if self.candidates is not None:
            self._extend_candidates(len(ids))
        self.tokens += ids
        self.mask += [False] * len(ids)
        self.logprobs += [0.0] * len(ids)

    def _extend_candidates(self, n: int, candidates=None) -> None:
        """Candidates for the `n` tokens about to be appended (none when `candidates` is None); before the first
        candidates, the tokens already there get none."""
        from palingenesis.opd.rollout import Candidates

        have = self.candidates if self.candidates is not None else Candidates.empty(len(self.tokens))
        self.candidates = Candidates.join([have, candidates if candidates is not None else Candidates.empty(n)])

    def append_observations(self, start: int, marked: list[tuple[int, int]]) -> None:
        """The observation tokens of the context appended at `start` in `tokens`: (index in it, kind), as
        ChatFormat.continuation marks them (kind 1: a target, 2: counted in the observation length only)."""
        self.observation_targets += [start + i for i, kind in marked if kind == 1]
        self.observation_tokens += len(marked)

    def append_images(self, images: list[Any], tokens: list[int]) -> None:
        """Images of the context just appended (one placeholder token each), and their token counts."""
        self.images += images
        self.image_tokens += tokens

    @property
    def context_tokens(self) -> int:
        """Tokens the policy reads now: the sequence with every image placeholder expanded."""
        return len(self.prompt_ids) + len(self.tokens) + sum(n - 1 for n in self.image_tokens)

    def rewrite_context(
        self, prompt_ids: list[int], images: list[Any], image_tokens: list[int], image_token_id: int | None = None
    ) -> None:
        """Replace what the policy reads from now on (old screenshots dropped): the turns sampled so
        far stay with the context they were sampled from, as a closed segment. The segment ends at
        its last sampled token: the context after it (and its images, counted by `image_token_id`)
        conditions nothing that is trained, except observation targets (kept with the segment: the new context
        holds them as prompt)."""
        end = max((j + 1 for j, sampled in enumerate(self.mask) if sampled), default=0)
        end = max(end, self.observation_targets[-1] + 1 if self.observation_targets else 0)
        shown = len(self.images)
        if image_token_id is not None:
            shown = sum(1 for token in self.prompt_ids + self.tokens[:end] if token == image_token_id)
        self.segments.append(
            Segment(
                self.prompt_ids,
                self.tokens[:end],
                self.mask[:end],
                self.logprobs[:end],
                self.first_versions,
                self.turn_starts,
                self.forced,
                self.images[:shown],
                self.image_tokens[:shown],
                self.observation_targets,
                self.candidates.head(end) if self.candidates is not None else None,
                self.turn_versions,
            )
        )
        self.prompt_ids, self.images, self.image_tokens = list(prompt_ids), list(images), list(image_tokens)
        self.tokens, self.mask, self.logprobs = [], [], []
        self.first_versions, self.turn_starts, self.forced = [], [], []
        self.turn_versions = []
        self.observation_targets = []
        self.candidates = None

    def training_views(self) -> list["Trajectory"]:
        """The sequences to train on: the trajectory itself, or one per segment when its context was
        rewritten (each with the context its tokens were sampled from; reward, advantage and group
        are the trajectory's). Segments without sampled tokens are left out."""
        if not self.segments:
            return [self]
        views = []
        turn_offset = 0
        for segment in self.segments:
            n_turns = len(segment.turn_starts)
            seg_adv = self.turn_advantages[turn_offset : turn_offset + n_turns] if self.turn_advantages else []
            turn_offset += n_turns
            views.append(
                dataclasses.replace(
                    self,
                    segments=[],
                    prompt_ids=segment.prompt_ids,
                    tokens=segment.tokens,
                    mask=segment.mask,
                    logprobs=segment.logprobs,
                    first_versions=segment.first_versions,
                    turn_starts=segment.turn_starts,
                    forced=segment.forced,
                    images=segment.images,
                    image_tokens=segment.image_tokens,
                    observation_targets=segment.observation_targets,
                    candidates=segment.candidates,
                    turn_versions=segment.turn_versions,
                    turn_advantages=seg_adv,
                    prefix_starts=[],
                    prefix_advantages=[],
                )
            )
        rem_adv = self.turn_advantages[turn_offset:] if self.turn_advantages else []
        views.append(
            dataclasses.replace(
                self,
                segments=[],
                turn_advantages=rem_adv,
                prefix_starts=[],
                prefix_advantages=[],
            )
        )
        return [v for v in views if any(v.mask)]

    @property
    def sampled_tokens(self) -> int:
        return sum(self.mask) + sum(sum(segment.mask) for segment in self.segments)

    @property
    def observation_target_count(self) -> int:
        """Observation targets in the whole trajectory (every segment)."""
        return len(self.observation_targets) + sum(len(s.observation_targets) for s in self.segments)

    def token_versions(self) -> list[int]:
        """Per token of `tokens`, the policy version that sampled it when the engine followed its turn's tokens
        across weight updates (rollout.inflight tag / resume), else the oldest policy version that sampled any token
        of its assistant turn (a turn decoded across a weight update counts as sampled by the older weights); -1
        outside generated turns (context, a forced prefix) and for trajectories built without append_generated."""
        out = [-1] * len(self.tokens)
        ends = self.turn_starts[1:] + [len(self.tokens)]
        runs = self.turn_versions + [None] * (len(self.turn_starts) - len(self.turn_versions))
        for start, end, version, turn_runs in zip(self.turn_starts, ends, self.first_versions, runs):
            exact = None
            if turn_runs:
                from palingenesis.opd.rollout import token_versions

                exact = token_versions(turn_runs, end - start)
            for j in range(start, end):
                if not self.mask[j]:  # the turn ended: context follows
                    break
                out[j] = version if exact is None else exact[j - start]
        return out

    def turn_surprisals(self) -> list[float]:
        """Mean response-level surprisal (-mean log mu) of each assistant turn across all segments (AEM)."""
        out: list[float] = []
        blocks = [(s.turn_starts, s.mask, s.logprobs) for s in self.segments] + [
            (self.turn_starts, self.mask, self.logprobs)
        ]
        for starts, mask, logprobs in blocks:
            if not starts:
                continue
            ends = starts[1:] + [len(mask)]
            for start, end in zip(starts, ends):
                total = 0.0
                count = 0
                for j in range(start, end):
                    if not mask[j]:
                        break
                    total -= logprobs[j]
                    count += 1
                out.append(total / count if count else 0.0)
        return out

    def token_advantages(self, sampled: list[int]) -> list[float]:
        """Advantage of each sampled token index in `sampled`: per-prefix (CIPS), per-turn (AEM), or scalar."""
        if self.prefix_advantages and self.prefix_starts:
            import bisect

            starts = self.prefix_starts
            padv = self.prefix_advantages
            n_adv = len(padv)
            return [
                padv[idx] if 0 <= (idx := bisect.bisect_right(starts, j) - 1) < n_adv else self.advantage
                for j in sampled
            ]
        if not self.turn_advantages or not self.turn_starts:
            return [self.advantage] * len(sampled)
        import bisect

        starts = self.turn_starts
        tadv = self.turn_advantages
        n_adv = len(tadv)
        out: list[float] = []
        for j in sampled:
            idx = bisect.bisect_right(starts, j) - 1
            out.append(tadv[idx] if 0 <= idx < n_adv else self.advantage)
        return out

    @property
    def version(self) -> int:
        """The oldest policy version that sampled any of its tokens."""
        return min(self.versions) if self.versions else 0

    @property
    def completion(self) -> str:
        """The final assistant message's text."""
        for message in reversed(self.messages):
            if message.get("role") == "assistant":
                return message.get("content") or ""
        return ""


def group_is_informative(group: list[Trajectory], tol: float = 1e-6, pass_k: int = 1) -> bool:
    """Whether a group's scored rollouts disagree on reward (and one of them trains): with
    equal rewards every advantage is 0 and the group carries no gradient. pass_k > 1 (loss.pass_k): on their pass@k
    rewards, which are all equal once pass@k is certain (or with at most k scored rollouts)."""
    parts = getattr(group, "comparison_groups", None)
    if parts is not None:  # a row's episodes of several roles (scenarios): informative if any role's group is
        return any(group_is_informative(part, tol) for part in parts)
    rewards = [t.reward for t in group if t.scored]
    if pass_k > 1 and len(rewards) >= 2:
        from palingenesis.evalstats import pass_at_k_rewards

        rewards = pass_at_k_rewards(rewards, min(pass_k, len(rewards)))
    return (
        (
            (len(rewards) >= 2 and max(rewards) - min(rewards) > tol)
            or any(abs(r) > tol for t in group if t.scored for r in (getattr(t, "turn_rewards", None) or ()))
        )
        and any(t.trained for t in group)
    )
