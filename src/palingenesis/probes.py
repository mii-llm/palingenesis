"""Measurements that cost memory or compute: off by default, and this module is imported only when one is on.

    logging.update_kl_every     pgs rl       how far one update moves the policy: UpdateKL
    logging.update_ratio_every  all three    the size of an update relative to the weights: UpdateRatio
    logging.train_probe_rows    pgs train    the loss on fixed training rows, at every evaluation: RowScorer, TrainProbe
    logging.source_loss_every   pgs train    the loss of a step's rows by data source: RowScorer
    logging.dev_kl_per_prompt   pgs distill  the held-out KL's error over completions (in the trainers themselves)

A trainer with an option off holds None in its place: no tensor, no forward and no wait for the GPU is added. With one
on, the steps in between run no forward and do not wait for the GPU; with data.sources, the two row options also have the
data workers tag every token with its source (8 bytes each, kept on the CPU). Nothing here changes what is trained: no
gradient is computed, the random state of the run is not used, and every module is left in the mode it was found in."""

from __future__ import annotations

import contextlib
import logging
import math
import random
import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from palingenesis import runstats
from palingenesis.logits import final_hidden_states

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
MIN_ERROR_UNITS = 8  # batches of rows an error is taken from: from a handful it would be a guess


def _world() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def _rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


@contextlib.contextmanager
def kept_modes(model: torch.nn.Module) -> Iterator[None]:
    """Every module back in its own mode afterwards: `model.train()` would also switch one that is held in eval()."""
    training = [m for m in model.modules() if m.training]
    try:
        yield
    finally:
        model.eval()
        for m in training:
            m.training = True


# ─────────────────────────────────────────────────────────────── the size of an update


class UpdateRatio:
    """||change of the weights|| / ||weights|| of one optimizer step, over all trained parameters and by part of the model.

    Read from the same random positions of every tensor before and after the step (a copy of the weights would be as
    large as the model): at most `sample` of each and about `total` of all together, 4 bytes each, for the duration of
    the step. Smaller tensors are read whole. A usual rule of thumb is about 1e-3 per step for training from scratch;
    fine-tuning is far below it. It is the change of the weights as they are stored: with bf16 weights stepped directly
    (adamw_bf16) that includes their rounding.

    `layers`: the model's number of layers (else the highest trained one counts as the last)."""

    PARTS = ("embed", "first", "middle", "last", "head", "other")

    def __init__(self, every: int, sample: int = 16_384, total: int = 4_194_304, layers: int = 0):
        self.every, self.sample, self.total, self.layers = every, sample, total, layers
        self._before: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []  # part, seed, parameter, old values
        self._generators: dict[torch.device, torch.Generator] = {}

    def due(self, step: int) -> bool:
        return step % self.every == 0

    @torch.no_grad()
    def before(self, named: Iterable[tuple[str, torch.Tensor]]) -> None:
        named = list(named)
        layers = max(self.layers, 1 + max((i for n, _ in named if (i := _layer(n)) is not None), default=0))
        self._each = min(self.sample, max(64, self.total // max(len(named), 1)))
        self._before = []
        for index, (name, p) in enumerate(named):
            if _local(p).numel():
                self._before.append((self.PARTS.index(_part(name, layers)), index, p, self._read(p, index)))

    def _read(self, p: torch.Tensor, seed: int) -> torch.Tensor:
        """A copy of the tensor's sampled values: the same positions for the same seed."""
        w = _local(p).reshape(-1)
        if w.numel() <= self._each:
            return w.to(torch.float32, copy=True)
        generator = self._generators.get(w.device)
        if generator is None:
            generator = self._generators[w.device] = torch.Generator(device=w.device)
        # random positions: a stride could fall on the same columns of every row
        return w[
            torch.randint(w.numel(), (self._each,), device=w.device, generator=generator.manual_seed(seed))
        ].float()

    @torch.no_grad()
    def after(self) -> dict[str, float]:
        """The metrics; every rank must call it (one all-reduce)."""
        if not self._before and _world() == 1:
            return {}
        device = self._before[0][3].device if self._before else _collective_device()
        sums = torch.zeros(len(self.PARTS), 2, dtype=torch.float64, device=device)
        for part, seed, p, old in self._before:
            new = self._read(p, seed)
            pair = torch.stack([(new - old).square().sum(), old.square().sum()]).double()
            pair *= _local(p).numel() / old.numel()
            sums[part] += pair.to(device)
        self._before = []
        if _world() > 1:
            sums = sums.to(_collective_device())
            dist.all_reduce(sums)
        rows = sums.tolist()
        out = {"update/ratio": _ratio(sum(r[0] for r in rows), sum(r[1] for r in rows))}
        out.update({f"update/ratio_{name}": _ratio(*row) for name, row in zip(self.PARTS, rows) if row[1] > 0})
        return out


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
    r = log π_new - log π_old (>= 0, low variance); its error is over prompts. The tokens are those the engine sampled:
    with stale rollouts, or top-p / top-k, their distribution is only close to the policy's.

    A bf16 forward rounds: change the weights by almost nothing and other roundings follow, which gives a KL of about
    1e-4 however small the update was. policy/update_kl_floor is that figure, from the same rows with 1% of the
    embeddings' output moved by one bf16 step and the weights untouched. An update_kl near it says "too small to see"."""

    FLOOR_EVERY = 10  # measurements: the floor is one more forward, and moves little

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
        self.rounds = device.startswith("cuda") or any(p.dtype != torch.float32 for p in model.parameters())
        self._floor: float | None = None
        self._measured = 0
        self._warned = False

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
            if chosen and wider * (len(chosen) + 1) > self.micro_tokens:
                break  # not on to a shorter one: that would make a sample of short rollouts
            chosen.append(t)
            width = wider
        # a power of two of rows, as in training: some attention kernels are tuned again for every new batch size
        return chosen[: 1 << (len(chosen).bit_length() - 1)] if chosen else []

    def before(self, groups: list[list[Any]], step: int) -> None:
        self._rows = [self.choose(groups, step, name) for name in self.adapters or ("",)]
        self._old = self._score()
        if self.rounds and self._measured % self.FLOOR_EVERY == 0:
            with self._nudged():
                prompts = self._compare(self._score())
            self._floor = runstats.mean_error([u[:2] for u in prompts])[0] if prompts else None
        self._measured += 1

    def after(self) -> dict[str, float]:
        """The metrics; every rank must call it."""
        prompts = self._compare(self._score())
        self.drop()
        if not prompts:
            if not self._warned:
                logger.warning("logging.update_kl_every: no rollout to score (none scored by the rewards, or all with a rewritten context)")  # fmt: skip
                self._warned = True
            return {}
        mean, error = runstats.mean_error([u[:2] for u in prompts])
        out = {"policy/update_kl": mean, "policy/update_kl_rollouts": float(sum(u[2] for u in prompts))}
        if error is not None:
            out["policy/update_kl_se"] = error
        if self._floor is not None:
            out["policy/update_kl_floor"] = self._floor
        return out

    def _compare(self, new: list[dict[int, torch.Tensor]]) -> list[tuple[float, float, int]]:
        """(sum of k3 against the scores before the update, tokens, rollouts) of every prompt, over all ranks."""
        mine: dict[tuple, list[float]] = {}
        for i, (rows, a, b) in enumerate(zip(self._rows, self._old, new)):
            if not rows:
                continue
            r = [(b[id(t)] - a[id(t)]).double() for t in rows]
            sums = torch.stack([(torch.exp(x) - x - 1.0).sum() for x in r]).tolist()
            for t, total in zip(rows, sums):
                unit = mine.setdefault((i, t.group), [0.0, 0.0, 0])
                unit[0], unit[1], unit[2] = unit[0] + total, unit[1] + a[id(t)].numel(), unit[2] + 1
        return [tuple(u) for part in self.parallel.gather(list(mine.values())) for u in part]

    @contextlib.contextmanager
    def _nudged(self) -> Iterator[None]:
        """1% of the numbers the embeddings give move by one bf16 step, up or down."""

        def nudge(module, args, out):
            u = torch.rand(out.shape, device=out.device, generator=generator)
            return (out * (1.0 + 2**-7 * ((u < 0.005).float() - (u > 0.995).float()))).to(out.dtype)

        generator = torch.Generator(device=self.device).manual_seed(0)
        handle = self.model.get_input_embeddings().register_forward_hook(nudge)
        try:
            yield
        finally:
            handle.remove()

    def drop(self) -> None:
        self._rows, self._old = [], []

    @torch.no_grad()
    def _score(self) -> list[dict[int, torch.Tensor]]:
        out = []
        with kept_modes(self.model):
            self.model.eval()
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
    under FSDP, so the ranks run the same number of them.) `tokens`: of a batch, padding included, at most (one document
    may be longer): a training micro-batch, so that a forward without gradient stays below the training step's peak."""

    ROWS = 8  # documents per forward at most: more batches give a better error
    WIDTH = 64  # rows are padded to a multiple of it

    def __init__(
        self, loss: Callable[[list[dict]], list[tuple[float, int]]], pad_id: int, names: list[str], tokens: int
    ):
        self.loss, self.pad_id, self.names, self.tokens = loss, pad_id, names, tokens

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
            for d in rows:  # ascending: the next one sets the width
                width = math.ceil(d["input_ids"].numel() / self.WIDTH) * self.WIDTH
                last = batches[-1] if owner and owner[-1] == source else None
                if last is None or len(last) == self.ROWS or width * (len(last) + 1) > self.tokens:
                    owner.append(source)
                    batches.append(last := [])
                last.append(
                    {
                        "input_ids": d["input_ids"],
                        "labels": d["labels"],
                        "attention_mask": torch.ones_like(d["input_ids"]),
                    }
                )
        if not batches:
            return {}
        world, rank = _world(), _rank()
        mine = list(range(rank, len(batches), world))
        each = math.ceil(len(batches) / world)
        idle = each - len(mine)  # a rank that ran out scores its first batch again, and it does not count
        found = self.loss([_collate_fn(batches[i], self.pad_id, pad_to_multiple=self.WIDTH) for i in mine + [0] * idle])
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
            if error is not None and len(found) >= MIN_ERROR_UNITS:
                out[f"{prefix}/{name}/loss_se"] = error
        return out


class TrainProbe:
    """The loss on fixed training rows: the first `rows` documents the run trains on (over all ranks), scored at every
    evaluation. The training loss of a step is of other rows each time; this one moves only when the model does. Held-out
    loss - probe loss (train_probe/gap) holds the generalisation gap plus a constant, the difference between the two sets
    of rows: its growth says something, its level does not.

    The rows are kept on the CPU and in `path`: a resumed run scores the same ones."""

    def __init__(self, rows: int, scorer: RowScorer, path: Path | None, resumed: bool):
        self.rows, self.scorer, self.path = rows, scorer, path
        self.share = math.ceil(rows / _world())  # of this rank
        self.docs: list[dict[str, Any]] = []
        self.full = False  # nothing more to take
        self.fixed = False  # every rank has the same rows
        self._evaluations = runstats.Evaluations()
        found = [
            torch.load(path, weights_only=True)
            if resumed and path is not None and _rank() == 0 and path.is_file()
            else None
        ]
        if resumed and path is not None and _world() > 1:  # rank 0's file: the output folder may be on its node only
            dist.broadcast_object_list(found, src=0)
        if found[0] is not None:
            self.docs = found[0]
            self.full = self.fixed = True
            if len(self.docs) != rows:
                logger.warning(
                    f"logging.train_probe_rows {rows}: the run goes on with the {len(self.docs)} rows of {path}"
                )
        elif resumed and path is not None:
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
            if self.path is not None and _rank() == 0:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self.docs, self.path)
        units = self.scorer.score(self.docs)
        if not units:
            return {}
        every = [u for found in units.values() for u in found]
        out = {"train_probe/loss": runstats.mean_error(every)[0]}
        found = self._evaluations.add(step, [(1.0, every)])
        out.update(
            {f"train_probe/loss_{k}": v for k, v in found.items() if k == "change" or len(every) >= MIN_ERROR_UNITS}
        )
        if len(units) > 1:
            out.update(self.scorer.by_source(units, "train_probe"))
        return out


def metric_names(sources: list[dict]) -> list[str]:
    """A name for each data.sources entry that can be part of a metric's: its `name`, or the end of its path."""
    names: list[str] = []
    taken = {"other"}  # RowScorer's name for rows of no source
    for i, src in enumerate(sources):
        name = str(src.get("name") or Path(str(src.get("dataset", ""))).stem or f"source_{i}")
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        while name in taken:
            name = f"{name}_{i}"
        taken.add(name)
        names.append(name)
    return names
