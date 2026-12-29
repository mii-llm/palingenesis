"""Measurements that cost memory or compute: off by default, and this module is imported only when one is on.

    logging.update_kl_every     pgs rl       how far one update moves the policy: UpdateKL
    logging.update_ratio_every  all three    the size of an update relative to the weights: UpdateRatio
    logging.train_probe_rows    pgs train    the loss on fixed training rows, at every evaluation: RowScorer, TrainProbe
    logging.source_loss_every   pgs train    the loss of a step's rows by data source: RowScorer
    logging.dev_kl_per_prompt   pgs distill  the held-out KL's error over completions (in the trainers themselves)

A trainer with an option off holds None in its place: no tensor, no forward and no wait for the GPU is added. With one
on, the steps in between cost nothing either. Nothing here changes what is trained: no gradient is computed, the random
state of the run is not used, and the model is left in the mode it was found in."""

from __future__ import annotations

import logging
import math
import random
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from palingenesis import runstats
from palingenesis.logits import final_hidden_states

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100


def _world() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


# ─────────────────────────────────────────────────────────────── the size of an update


class UpdateRatio:
    """||change of the weights|| / ||weights|| of one optimizer step, over all trained parameters and by part of the model.

    Read from the same `sample` random positions of every tensor before and after the step (a copy of the weights would
    be as large as the model): sample x 12 bytes per tensor, for the duration of the step. Tensors of at most `sample`
    elements are read whole. A usual rule of thumb is about 1e-3 per step for training from scratch; fine-tuning is
    far below it."""

    PARTS = ("embed", "first", "middle", "last", "head", "other")

    def __init__(self, every: int, sample: int = 16_384):
        self.every, self.sample = every, sample
        self._before: list[tuple[int, torch.Tensor, torch.Tensor | None, torch.Tensor]] = []

    def due(self, step: int) -> bool:
        return step % self.every == 0

    @torch.no_grad()
    def before(self, named: Iterable[tuple[str, torch.Tensor]]) -> None:
        named = list(named)
        layers = 1 + max((i for n, _ in named if (i := _layer(n)) is not None), default=0)
        self._before = []
        for index, (name, p) in enumerate(named):
            w = _local(p).reshape(-1)
            if not w.numel():
                continue
            where = None
            if w.numel() > self.sample:  # random positions: a stride could fall on the same columns of every row
                generator = torch.Generator(device=w.device).manual_seed(index)
                where = torch.randint(w.numel(), (self.sample,), device=w.device, generator=generator)
            old = (w if where is None else w[where]).float().clone()
            self._before.append((self.PARTS.index(_part(name, layers)), p, where, old))

    @torch.no_grad()
    def after(self) -> dict[str, float]:
        """The metrics; every rank must call it (one all-reduce)."""
        if not self._before and _world() == 1:
            return {}
        device = self._before[0][3].device if self._before else _collective_device()
        sums = torch.zeros(len(self.PARTS), 2, dtype=torch.float64, device=device)
        for part, p, where, old in self._before:
            w = _local(p).reshape(-1)
            scale = w.numel() / old.numel()
            new = (w if where is None else w[where]).float()
            pair = torch.stack([(new - old).square().sum(), old.square().sum()]).double() * scale
            sums[part] += pair.to(device)
        self._before = []
        if _world() > 1:
            sums = sums.to(_collective_device())
            dist.all_reduce(sums)
        rows = sums.tolist()
        out = {"update/ratio": _ratio(sum(r[0] for r in rows), sum(r[1] for r in rows))}
        out.update({f"update/ratio_{name}": _ratio(*row) for name, row in zip(self.PARTS, rows) if row[1] > 0})
        return out

    def drop(self) -> None:
        """The step was skipped: nothing to compare with."""
        self._before = []


def _ratio(change: float, weight: float) -> float:
    return math.sqrt(change / weight) if weight > 0 else 0.0


def _local(p: torch.Tensor) -> torch.Tensor:
    p = p.detach()
    return p.to_local() if hasattr(p, "to_local") else p


def _collective_device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else torch.device("cpu")


def _layer(name: str) -> int | None:
    parts = name.split(".")
    return next((int(b) for a, b in zip(parts, parts[1:]) if a in ("layers", "h", "blocks") and b.isdigit()), None)


def _part(name: str, layers: int) -> str:
    if (layer := _layer(name)) is not None:
        return ("first", "middle", "last")[min(2, 3 * layer // max(layers, 1))]
    if "lm_head" in name or "output_head" in name:
        return "head"
    return "embed" if "embed" in name or "wte" in name else "other"


# ─────────────────────────────────────────────────────────────── how far an update moves the policy


class UpdateKL:
    """KL(policy before the update || after it) per token, on tokens of the step's own rollouts.

    One micro-batch (at most train.micro_tokens padded tokens, whole rollouts, different prompts first) is scored without
    gradient before the step's first backward and again after the optimizer step, by the same code on the same padded
    rows, so an update of nothing gives exactly 0. Neither pass falls on the step's memory peak: no gradient is held at
    either time. Per named adapter one such micro-batch. The estimator is k3, exp(r) - r - 1 with
    r = log π_new - log π_old (>= 0, low variance)."""

    def __init__(
        self,
        every: int,
        model: torch.nn.Module,
        device: str,
        pad_id: int,
        micro_tokens: int,
        parallel: Any,
        temperature: float = 1.0,
        adapters: tuple[str, ...] = (),
        set_adapter: Callable[[str], None] | None = None,
    ):
        from palingenesis.rl.reference import ReferencePolicy

        self.every, self.model, self.parallel = every, model, parallel
        self.device, self.pad_id, self.micro_tokens = device, pad_id, micro_tokens
        self.adapters, self.set_adapter = adapters, set_adapter
        self._scorer = ReferencePolicy.of(model, device, pad_id, micro_tokens, temperature)
        self._rows: list[list[Any]] = []
        self._old: list[dict[int, torch.Tensor]] = []

    def due(self, step: int) -> bool:
        return step % self.every == 0

    def choose(self, groups: list[list[Any]], step: int, adapter: str = "") -> list[Any]:
        """Whole rollouts that make one micro-batch: one of every group, then a second of each, ... in random order."""
        rng = random.Random(step)
        groups = [[t for t in g if t.scored and any(t.mask) and not t.images and not t.segments] for g in groups]
        if self.adapters:
            groups = [[t for t in g if t.adapter == adapter] for g in groups]
        groups = [rng.sample(g, len(g)) for g in rng.sample(groups, len(groups)) if g]
        chosen: list[Any] = []
        width = 0
        for t in (g[i] for i in range(max(map(len, groups), default=0)) for g in groups if i < len(g)):
            wider = max(width, len(t.prompt_ids) + len(t.tokens) - 1)
            if wider * (len(chosen) + 1) <= self.micro_tokens or not chosen:
                chosen.append(t)
                width = wider
        # a power of two of rows, as in training: some attention kernels are tuned again for every new batch size
        return chosen[: 1 << (len(chosen).bit_length() - 1)] if chosen else []

    def before(self, groups: list[list[Any]], step: int) -> None:
        self._rows = [self.choose(groups, step, name) for name in self.adapters or ("",)]
        self._old = self._score()

    def after(self) -> dict[str, float]:
        """The metrics; every rank must call it."""
        units: list[tuple[float, float]] = []
        for rows, old, new in zip(self._rows, self._old, self._score()):
            if not rows:
                continue
            sums = []
            for t in rows:
                r = (new[id(t)] - old[id(t)]).double()
                sums.append((torch.exp(r) - r - 1.0).sum())
            units += zip(torch.stack(sums).tolist(), (float(old[id(t)].numel()) for t in rows))
        self._rows, self._old = [], []
        units = [u for part in self.parallel.gather(units) for u in part]
        if not units:
            return {}
        mean, error = runstats.mean_error(units)
        out = {"policy/update_kl": mean, "policy/update_kl_rollouts": float(len(units))}
        return out if error is None else {**out, "policy/update_kl_se": error}

    def drop(self) -> None:
        self._rows, self._old = [], []

    @torch.no_grad()
    def _score(self) -> list[dict[int, torch.Tensor]]:
        training = self.model.training
        self.model.eval()
        out = []
        try:
            for name, rows in zip(self.adapters or ("",), self._rows):
                if self.adapters:
                    self.set_adapter(name)
                if rows:
                    out.append(self._scorer.logprobs(rows))
                    continue
                if self.parallel.fsdp:  # the forward gathers the weights: the same number of them on every rank
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
                        final_hidden_states(self.model, torch.full((1, 2), self.pad_id, device=self.device), None)
                out.append({})
        finally:
            if self.adapters:
                self.set_adapter("")
            self.model.train(training)
            self.parallel.reshard(self.model)
        return out


# ─────────────────────────────────────────────────────────────── the loss on chosen training rows


def documents(batch: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
    """The trained documents of a micro-batch as rows of their own, on the CPU: a packed row is cut where its positions
    start again. `source`: the index of the document's data.sources entry (-1: none)."""
    ids, labels = batch["input_ids"].cpu(), batch["labels"].cpu()
    mask, positions, sources = (batch[k].cpu() if k in batch else None for k in ("attention_mask", "position_ids", "source_ids"))  # fmt: skip
    out = []
    for row in range(ids.shape[0]):
        n = ids.shape[1]
        starts = [0]
        if positions is not None:
            starts = (positions[row] == 0).nonzero().flatten().tolist() or [0]
        elif mask is not None:
            n = int(mask[row].sum())  # right-padded
        for a, b in zip(starts, [*starts[1:], n]):
            if (labels[row, a + 1 : b] != IGNORE_INDEX).any():  # the first token is never predicted
                source = int(sources[row, a]) if sources is not None else -1
                out.append({"input_ids": ids[row, a:b].clone(), "labels": labels[row, a:b].clone(), "source": source})
    return out


class RowScorer:
    """The cross-entropy of documents under the model as it is, with its error, by data source.

    `loss`: (collated batches) -> [(sum of the loss, tokens)] per batch, the trainer's evaluation. The ranks share the
    batches: every rank knows all documents, scores its part, and the sums are added up. (A forward gathers the weights
    under FSDP, so the ranks run the same number of them.)"""

    ROWS = 4  # documents per forward, as in the trainer's evaluation

    def __init__(self, loss: Callable[[list[dict]], list[tuple[float, int]]], pad_id: int, names: list[str]):
        self.loss, self.pad_id, self.names = loss, pad_id, names

    def gather(self, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Every rank's documents, in the same order everywhere. A collective."""
        if _world() == 1:
            return docs
        parts: list[Any] = [None] * _world()
        dist.all_gather_object(parts, docs)
        return [d for part in parts for d in part]

    def score(self, docs: list[dict[str, Any]]) -> dict[int, list[tuple[float, float]]]:
        """{source: [(loss, tokens) of each of its batches]}, the same on every rank. A collective."""
        from palingenesis.data import _collate_fn

        batches, owner = [], []
        for source in sorted({d["source"] for d in docs}):
            rows = sorted((d for d in docs if d["source"] == source), key=lambda d: d["input_ids"].numel())
            for i in range(0, len(rows), self.ROWS):
                owner.append(source)
                batches.append(
                    [{k: d[k] for k in ("input_ids", "labels")} | {"attention_mask": torch.ones_like(d["input_ids"])}
                     for d in rows[i : i + self.ROWS]]
                )  # fmt: skip
        if not batches:
            return {}
        world, rank = _world(), dist.get_rank() if dist.is_initialized() else 0
        mine = list(range(rank, len(batches), world))
        each = math.ceil(len(batches) / world)
        idle = each - len(mine)  # a rank that ran out scores its first batch again, and it does not count
        found = self.loss([_collate_fn(batches[i], self.pad_id, pad_to_multiple=64) for i in mine + [0] * idle])
        sums = torch.zeros(len(batches), 2, dtype=torch.float64)
        for i, (loss, tokens) in zip(mine, found):
            sums[i, 0], sums[i, 1] = loss, tokens
        if world > 1:
            sums = sums.to(_collective_device())
            dist.all_reduce(sums)
        units: dict[int, list[tuple[float, float]]] = {}
        for source, (loss, tokens) in zip(owner, sums.tolist()):
            units.setdefault(source, []).append((loss, tokens))
        return units

    def by_source(self, units: dict[int, list[tuple[float, float]]], prefix: str) -> dict[str, float]:
        out = {}
        for source, found in units.items():
            name = self.names[source] if 0 <= source < len(self.names) else "other"
            mean, error = runstats.mean_error(found)
            out[f"{prefix}/{name}/loss"] = mean
            out[f"{prefix}/{name}/tokens"] = sum(n for _, n in found)
            if error is not None:
                out[f"{prefix}/{name}/loss_se"] = error
        return out


class TrainProbe:
    """The loss on fixed training rows: the first `rows` documents the run trains on (over all ranks), scored at every
    evaluation. The training loss of a step is of other rows each time; this one moves only when the model does, and
    held-out loss - probe loss is the generalisation gap without the noise of the batches.

    The rows are kept on the CPU and in `path`: a resumed run scores the same ones."""

    def __init__(self, rows: int, scorer: RowScorer, path: Path, resumed: bool):
        self.rows, self.scorer, self.path = rows, scorer, path
        self.share = math.ceil(rows / _world())  # of this rank
        self.docs: list[dict[str, Any]] = []
        self.full = False  # nothing more to take
        self.fixed = False  # every rank has the same rows
        self._evaluations = runstats.Evaluations()
        if resumed and path.is_file():
            self.docs = torch.load(path, weights_only=True)
            self.full = self.fixed = True
        elif resumed:
            logger.warning(f"logging.train_probe_rows: no {path}: the probe takes the first rows after the resume")

    def see(self, batch: dict[str, torch.Tensor]) -> None:
        """A micro-batch about to be trained on. Until the first evaluation, or until there are enough."""
        if not self.full:
            self.docs = (self.docs + documents(batch))[: self.share]
            self.full = len(self.docs) >= self.share

    def evaluate(self, step: int) -> dict[str, float]:
        """Metrics train_probe/*. A collective."""
        if not self.fixed:
            self.docs = self.scorer.gather(self.docs)[: self.rows]
            self.full = self.fixed = True
            if not dist.is_initialized() or dist.get_rank() == 0:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self.docs, self.path)
        units = self.scorer.score(self.docs)
        if not units:
            return {}
        every = [u for found in units.values() for u in found]
        out = {"train_probe/loss": runstats.mean_error(every)[0]}
        out.update({f"train_probe/loss_{k}": v for k, v in self._evaluations.add(step, [(1.0, every)]).items()})
        if len(units) > 1:
            out.update(self.scorer.by_source(units, "train_probe"))
        return out


def metric_names(sources: list[dict]) -> list[str]:
    """A name for each data.sources entry that can be part of a metric's: its `name`, or the end of its path."""
    names: list[str] = []
    for i, src in enumerate(sources):
        name = str(src.get("name") or Path(str(src.get("dataset", ""))).stem or f"source_{i}")
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        names.append(f"{name}_{i}" if name in names else name)
    return names
