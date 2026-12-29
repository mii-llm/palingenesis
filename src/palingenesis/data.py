"""Data pipeline: multi-dataset mixing, chat masking, pretraining, packing, collation.

Supports three data modes:
  1. SFT (default): chat template masking, only assistant tokens get loss
  2. Pretraining/CPT: loss on ALL tokens (continued pretraining)
  3. Mixed: multiple datasets with weighted sampling, each with its own mode

Config examples:

  # Single SFT dataset (simple mode, backward compatible)
  data:
    dataset: HuggingFaceH4/ultrachat_200k
    dataset_split: train_sft
    messages_field: messages

  # Multiple datasets with mixing weights
  data:
    sources:
      - dataset: your-org/agentic-traces
        split: train
        weight: 0.80
        mode: sft
        messages_field: messages
      - dataset: your-org/general-instruct
        split: train
        weight: 0.15
        mode: sft
        messages_field: messages
      - dataset: your-org/pretraining-data
        split: train
        weight: 0.05
        mode: pretrain
        text_field: text
"""

import bisect
import functools
import hashlib
import json
import logging
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, IterableDataset
from transformers import PreTrainedTokenizerBase

from palingenesis.config import DATA_STREAM_VERSION, DataConfig
from palingenesis.multimodal import (
    PIXEL_FIELDS,
    POSITION_FIELD,
    MultimodalError,
    collate_images,
    has_image_parts,
    image_fields,
    mask_image_labels,
    split_images,
    vision_of,
)
from palingenesis.terminal import duration
from palingenesis.validate_data import THINK_TAGS

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
# Per-token bool of chat samples under data.include_observations: the token is an observation target (a tool's
# output). Its loss weight carries the observation term, and the trainer leaves it out of the token count.
OBSERVATION_FIELD = "observation_mask"
OBSERVATION_ROLES = frozenset({"tool", "observation", "ipython", "function"})


def _load_dataset_source(dataset_id: str, split: str, streaming: bool):
    from datasets import load_dataset

    path = Path(dataset_id)

    # Prepared-output directory (from `pgs prepare`): resolve to the data file
    if path.is_dir():
        from palingenesis.prepare import find_prepared_dataset

        prepared = find_prepared_dataset(path)
        if prepared is not None:
            path = prepared

    if streaming and path.is_file() and path.suffix in {".parquet", ".jsonl", ".json"}:
        # one file as many shards (byte ranges / row groups): ranks and workers read their
        # own parts in parallel instead of one worker reading it all (see data_size)
        from palingenesis.data_size import local_stream

        stream = local_stream(path)
        if stream is not None:
            return stream

    if path.exists() and path.suffix == ".parquet":
        return load_dataset("parquet", data_files=str(path), split="train", streaming=streaming)

    if path.exists() and path.suffix in {".jsonl", ".json"}:
        return load_dataset("json", data_files=str(path), split="train", streaming=streaming)

    return load_dataset(dataset_id, split=split, streaming=streaming)


def _shard_streaming_dataset(dataset, rank: int, world_size: int):
    """Shard a dataset across processes (rank) and dataloader workers.

    Two dataset shapes need different handling:

    * **Streaming** (``datasets.IterableDataset``): calling ``.shard(num_shards=N)``
      with ``N`` greater than the dataset's own ``num_shards`` (e.g. a single-file
      JSONL has 1 shard) creates empty sub-shards that crash on ``.features``
      (``IndexError: list index out of range``). So we shard across processes with
      ``split_dataset_by_node`` (which degrades to a strided skip when there are
      fewer shards than nodes) and let HF's own DataLoader integration handle the
      per-worker split — it assigns shards to workers when possible and otherwise
      stops the surplus workers, which is exactly what we want.
    * **Map-style** (``datasets.Dataset``): contiguous ``.shard()`` is safe and
      cheap for both rank and worker, so we keep the original behaviour.
    """
    worker_info = torch.utils.data.get_worker_info()

    try:
        from datasets import IterableDataset as _HFIterableDataset

        is_streaming = isinstance(dataset, _HFIterableDataset)
    except Exception:
        is_streaming = False

    if is_streaming:
        # Per-worker sharding is handled automatically by HF when this streaming
        # dataset is iterated inside a worker, so we only shard across processes.
        if world_size > 1:
            try:
                from datasets.distributed import split_dataset_by_node

                dataset = split_dataset_by_node(dataset, rank=rank, world_size=world_size)
            except Exception:
                # Best-effort fallback; never over-shard (that is what crashes).
                num_shards = getattr(dataset, "num_shards", None) or getattr(dataset, "n_shards", None)
                if hasattr(dataset, "shard") and (num_shards is None or num_shards >= world_size):
                    dataset = dataset.shard(num_shards=world_size, index=rank)
        return dataset

    # Map-style dataset: contiguous shard across both rank and worker.
    shard_index = rank
    shard_count = world_size
    if worker_info is not None and worker_info.num_workers > 1:
        shard_index = shard_index * worker_info.num_workers + worker_info.id
        shard_count *= worker_info.num_workers

    if shard_count <= 1:
        return dataset

    if hasattr(dataset, "shard"):
        return dataset.shard(num_shards=shard_count, index=shard_index)

    dataset = dataset.skip(shard_index)
    return dataset.take_every(shard_count)


def _is_streaming(dataset) -> bool:
    try:
        from datasets import IterableDataset as _HFIterableDataset

        return isinstance(dataset, _HFIterableDataset)
    except ImportError:
        return False


def _shard_then_shuffle(
    dataset, rank: int, world_size: int, shuffle_buffer: int, shuffle_seed: int, shuffle: bool = False, epoch: int = 0
):
    """This worker's part of `dataset`, in this epoch's order (seed + epoch: a new order
    every epoch).

    Map-style (`shuffle`): a global permutation first, the same on every rank and worker, so
    their contiguous shards stay disjoint. Streaming (`shuffle_buffer`): shard first, THEN
    buffer-shuffle; `shuffle().shard()` on a streaming dataset leaves every worker except
    the first with an empty shard list (datasets 5.x), and each worker streams its own
    files anyway. set_epoch also reshuffles the order of the shards themselves."""
    if shuffle and not _is_streaming(dataset):
        dataset = dataset.shuffle(seed=shuffle_seed + epoch)
    dataset = _shard_streaming_dataset(dataset, rank, world_size)
    if shuffle_buffer > 0:
        try:
            dataset = dataset.shuffle(seed=shuffle_seed + epoch, buffer_size=shuffle_buffer, max_buffer_input_shards=1)
        except TypeError:
            dataset = dataset.shuffle(seed=shuffle_seed + epoch, buffer_size=shuffle_buffer)
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
    return dataset


class _Epochs:
    """set_epoch(epoch) for a dataset stage: every stage derives its randomness from
    seed + epoch, and passes the epoch to the stages it wraps. Called before each epoch's
    DataLoader iterator is created (the workers receive a copy with the epoch set)."""

    epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        for name in ("dataset", "base", "sources"):
            inner = getattr(self, name, None)
            for stage in inner if isinstance(inner, list) else [inner]:
                if isinstance(stage, _Epochs):
                    stage.set_epoch(epoch)


# ══════════════════════════════════════════════════════════════════════════════
# CHAT-TEMPLATE TURN MARKERS
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class TurnMarkers:
    """Where a chat template opens and closes an assistant turn.

    header:    text written before every assistant turn whatever it contains, e.g.
               "<|im_start|>assistant\\n". What follows it is what the model generates.
    end:       the marker that closes an assistant turn, e.g. "<|im_end|>".
    turn_open: the special token that opens every turn, e.g. "<|im_start|>" ("" if the
               header has none); an assistant turn never extends past the next one.
    """

    header: str
    end: str
    turn_open: str


# Probe strings: plain ASCII words that no template rewrites and no tokenizer splits oddly.
_PROBE_USER, _PROBE_ANSWER, _PROBE_USER2, _PROBE_ANSWER2, _PROBE_REASONING = (
    "PgsProbeUserOne",
    "PgsProbeAnswerOne",
    "PgsProbeUserTwo",
    "PgsProbeAnswerTwo",
    "PgsProbeReasoningOne",
)


def renders_reasoning(render) -> bool:
    """Whether a chat template puts an assistant turn's reasoning field into the text."""
    try:
        text = render(
            [
                {"role": "user", "content": _PROBE_USER},
                {
                    "role": "assistant",
                    "content": _PROBE_ANSWER,
                    "reasoning_content": _PROBE_REASONING,
                    "reasoning": _PROBE_REASONING,
                },
            ]
        )
    except Exception:
        return False
    return _PROBE_REASONING in text


def renders_turns_as_prefixes(render) -> bool:
    """Whether a chat template renders the first turns of a conversation with one user turn as a
    prefix of the whole conversation's render, on a probe with reasoning, a tool call and a tool
    result. Templates that rewrite earlier turns as the conversation goes on (reasoning shown on the
    last turn only, markers on the last message) do not."""
    reasoning = {"reasoning_content": _PROBE_REASONING, "reasoning": _PROBE_REASONING}
    call = {"type": "function", "function": {"name": _PROBE_FN, "arguments": {_PROBE_ARG: _PROBE_VALUE}}}
    messages = [
        {"role": "system", "content": _PROBE_USER2},
        {"role": "user", "content": _PROBE_USER},
        {"role": "assistant", "content": _PROBE_ANSWER, "tool_calls": [call], **reasoning},
        {"role": "tool", "content": _PROBE_VALUE},
        {"role": "assistant", "content": _PROBE_ANSWER2, **reasoning},
        {"role": "tool", "content": _PROBE_VALUE},
        {"role": "assistant", "content": _PROBE_ANSWER, **reasoning},
    ]
    try:
        full = render(messages)
        return all(full.startswith(render(messages[:k])) for k in (3, 5))
    except Exception:
        return False


def detect_think_tags(render) -> tuple[str, str] | None:
    """The delimiters a chat template puts around an assistant turn's reasoning, read off a
    probe render: the text between the reasoning and the answer is the closing tag, and the
    opening tag is the closing one without its slash ("</think>", "[/THINK]", "◁/think▷",
    "</seed:think>"). None when the template does not render reasoning or its delimiters
    do not follow that pattern (the caller then uses the configured tags)."""
    try:
        text = render(
            [
                {"role": "user", "content": _PROBE_USER},
                {
                    "role": "assistant",
                    "content": _PROBE_ANSWER,
                    "reasoning_content": _PROBE_REASONING,
                    "reasoning": _PROBE_REASONING,
                },
            ]
        )
    except Exception:
        return None
    i = text.find(_PROBE_REASONING)
    j = text.find(_PROBE_ANSWER, i + len(_PROBE_REASONING)) if i != -1 else -1
    if j == -1:
        return None
    close = text[i + len(_PROBE_REASONING) : j].strip()
    if "/" not in close or any(c.isspace() for c in close):
        return None
    open_ = close.replace("/", "", 1)
    return (open_, close) if text[:i].rstrip().endswith(open_) else None


def derive_turn_markers(render, tokenizer) -> TurnMarkers | None:
    """Derive the assistant-turn markers of a chat template by rendering probe turns.

    The header is the longest common prefix of the text the template puts before an
    assistant turn in every situation: the generation prompt, a final turn, a turn in
    the history, and a turn with reasoning. Templates differ exactly there (Qwen3.x open
    the generation prompt with "<think>\\n" and drop it from history), so the common
    prefix is the part that never belongs to the model's output. The end marker is the
    first special token after a final turn's text. Returns None when the template
    cannot be probed this way; callers then locate turns by their text.
    """
    user = {"role": "user", "content": _PROBE_USER}
    answer = {"role": "assistant", "content": _PROBE_ANSWER}
    try:
        base = render([user])
        gen = render([user], add_generation_prompt=True)
        final = render([user, answer])
        history = render(
            [user, answer, {"role": "user", "content": _PROBE_USER2}, {"role": "assistant", "content": _PROBE_ANSWER2}]
        )
    except Exception:
        return None
    try:
        with_reasoning = render(
            [user, {**answer, "reasoning_content": _PROBE_REASONING, "reasoning": _PROBE_REASONING}]
        )
    except Exception:
        with_reasoning = None

    heads = [gen]
    for text, probe in ((final, _PROBE_ANSWER), (history, _PROBE_ANSWER), (with_reasoning, _PROBE_REASONING)):
        if text is None:
            continue
        i = text.find(probe, len(base))
        if not text.startswith(base) or i == -1:
            if probe == _PROBE_REASONING:
                continue  # templates that do not render reasoning
            return None
        heads.append(text[:i])
    if not gen.startswith(base):
        return None
    header = os.path.commonprefix([h[len(base) :] for h in heads])
    if not header.strip():
        return None

    special_ids = special_token_ids(tokenizer)

    def first_special(text: str) -> tuple[int, int] | None:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        for tid, (o0, o1) in zip(enc["input_ids"], enc["offset_mapping"]):
            if tid in special_ids and o1 > o0:
                return o0, o1
        return None

    after = final[final.index(_PROBE_ANSWER) + len(_PROBE_ANSWER) :]
    found = first_special(after)
    if found is None or after[: found[0]].strip():
        return None
    end = after[found[0] : found[1]]
    after_history = history[history.index(_PROBE_ANSWER) + len(_PROBE_ANSWER) :]
    if not after_history.lstrip().startswith(end):
        return None
    opener = first_special(header)
    turn_open = header[opener[0] : opener[1]] if opener is not None and not header[: opener[0]].strip() else ""
    return TurnMarkers(header=header, end=end, turn_open=turn_open)


_PROBE_FN, _PROBE_ARG, _PROBE_VALUE = "zqprobefn", "zqprobearg", "zqprobevalue"
# A sentence end in reasoning: ". ! ?" before blanks, or a full-width end (CJK, no space after it).
_SENTENCE_END = re.compile(r"[.!?](?=\s+\S)|[。！？](?=\s*\S)")


@dataclass(frozen=True)
class CallOpener:
    """How a chat template starts a tool call: `opener` (first token of the call, e.g. "<tool_call>") and `separator`
    (first token of what the template puts between a reply's text and the call, e.g. "\n\n"; None when nothing)."""

    opener: int
    separator: int | None
    separator_text: str = ""


def derive_call_opener(render, tokenizer) -> CallOpener | None:
    """How a chat template starts a tool call after a reply's text, read from the template itself: the probe answer is
    rendered without and with a probe call (also with `tools=` declaring the probe function, and with the arguments as
    a JSON string, for templates that need either), and what the call render inserts after the answer, up to the
    function name, is split into its leading blanks (the separator) and the rest, which starts with the opener.

    The opener must be an added or special token (e.g. "<tool_call>", "[TOOL_CALLS]"): a template whose calls start
    with ordinary text (a code fence, "{") gives None, since pushing that text down would suppress ordinary replies.
    None as well when the template drops the text of a turn with calls or renders no calls."""
    schema = {"type": "object", "properties": {_PROBE_ARG: {"type": "string"}}}
    tools = [{"type": "function", "function": {"name": _PROBE_FN, "description": "probe", "parameters": schema}}]
    user, answer = {"role": "user", "content": _PROBE_USER}, {"role": "assistant", "content": _PROBE_ANSWER}
    special = set(getattr(tokenizer, "all_special_ids", []) or []) | set((tokenizer.get_added_vocab() or {}).values())
    for args in ({_PROBE_ARG: _PROBE_VALUE}, json.dumps({_PROBE_ARG: _PROBE_VALUE})):
        call = {"type": "function", "function": {"name": _PROBE_FN, "arguments": args}}
        for kw in ({}, {"tools": tools}):
            try:
                without = render([user, answer], **kw)
                with_call = render([user, {**answer, "tool_calls": [call]}], **kw)
            except Exception:
                continue
            a = with_call.find(_PROBE_ANSWER)
            b = with_call.find(_PROBE_FN, a + 1) if a >= 0 else -1
            if a < 0 or b < 0 or without.find(_PROBE_ANSWER) < 0:
                continue
            between = with_call[a + len(_PROBE_ANSWER) : b]
            opener = between.lstrip()
            separator = between[: len(between) - len(opener)]
            ids = tokenizer.encode(opener, add_special_tokens=False)
            if not ids or ids[0] not in special:
                return None
            sep = tokenizer.encode(separator, add_special_tokens=False) if separator else []
            return CallOpener(ids[0], sep[0] if sep else None, separator)
    return None


def _argument_texts(msg: dict) -> list[str]:
    """The argument values of a turn's tool calls as a template may render them: strings as they are and JSON-escaped,
    other values as JSON."""
    out = []
    for call in msg.get("tool_calls") or []:
        args = (call.get("function") or {}).get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"": args}
        for value in (args or {}).values() if isinstance(args, dict) else []:
            if isinstance(value, str):
                out += [value, json.dumps(value, ensure_ascii=False)[1:-1]]
            else:  # JSON (true, 1.5, {...}) or the Python form some templates print (True)
                out += [json.dumps(value, ensure_ascii=False), str(value)]
    return [v for v in dict.fromkeys(out) if v.strip()]


def special_token_ids(tokenizer) -> set[int]:
    """Ids of every special token. `all_special_ids` lists only the named ones in
    transformers 5 (Qwen3.5 leaves out <|im_start|>); added tokens flagged special
    complete it."""
    ids = set(getattr(tokenizer, "all_special_ids", None) or [])
    added = getattr(tokenizer, "added_tokens_decoder", None) or {}
    ids.update(i for i, tok in added.items() if getattr(tok, "special", False))
    return ids


class _TokenSpans:
    """Character → token lookups over a fast tokenizer's offset mapping."""

    def __init__(self, offsets: list[tuple[int, int]]):
        self.offsets = offsets
        self._starts = [o0 for o0, _ in offsets]
        self._ends = [o1 for _, o1 in offsets]

    def overlapping(self, c0: int, c1: int) -> list[int]:
        """Tokens overlapping the characters [c0, c1). Overlap, not containment: a
        byte-level BPE token that merges a leading space into the first character of the
        span (o0 == c0 - 1) belongs to it."""
        if c1 <= c0:
            return []
        lo = bisect.bisect_right(self._ends, c0)
        hi = bisect.bisect_left(self._starts, c1)
        return [ti for ti in range(lo, hi) if self._ends[ti] > self._starts[ti]]

    def within(self, text: str, c0: int, c1: int) -> list[int]:
        """Tokens of `text` that cover characters of [c0, c1) and nothing else but whitespace: a token that merges
        the space before a word belongs to the word, one that reaches into the next markup does not."""
        out = []
        for ti in self.overlapping(c0, c1):
            o0, o1 = self.offsets[ti]
            if not text[o0:c0].strip() and not text[c1:o1].strip():
                out.append(ti)
        return out

    def first_at(self, c: int) -> int:
        """First non-empty token starting at or after character c."""
        ti = bisect.bisect_left(self._starts, c)
        while ti < len(self.offsets) and self._ends[ti] <= self._starts[ti]:
            ti += 1
        return ti


@functools.lru_cache(maxsize=16)
def _think_block(tags: tuple[str, str]) -> re.Pattern:
    """A reasoning block and the whitespace after it; an unclosed block runs to the end."""
    return re.compile(rf"{re.escape(tags[0])}.*?(?:{re.escape(tags[1])}\s*|$)", re.DOTALL)


def _subtract_intervals(span: tuple[int, int], excluded: list[tuple[int, int]]) -> list[tuple[int, int]]:
    pieces, pos = [], span[0]
    for e0, e1 in sorted(excluded):
        if e0 > pos:
            pieces.append((pos, min(e0, span[1])))
        pos = max(pos, e1)
    if pos < span[1]:
        pieces.append((pos, span[1]))
    return [(a, b) for a, b in pieces if b > a]


# Tool-output regions that templates embed inside other turns (Qwen wraps a tool
# message in <tool_response> inside a user turn); trained under include_observations.
_ECHO_MARKERS = (
    ("<tool_response>", "</tool_response>"),
    ("<|tool▁output|>", "<|tool▁output▁end|>"),
    ("<observation>", "</observation>"),
    ("[Tool Output]", "[/Tool Output]"),
    ("```output\n", "```"),
)


def _echo_text_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the tool outputs between the markers, without the markers and the whitespace the
    template writes around the content."""
    spans = []
    for start_marker, end_marker in _ECHO_MARKERS:
        pos = 0
        while (start := text.find(start_marker, pos)) != -1:
            c0 = start + len(start_marker)
            c1 = text.find(end_marker, c0)
            c1 = len(text) if c1 == -1 else c1
            pos = c1 + len(end_marker)
            while c0 < c1 and text[c0].isspace():
                c0 += 1
            while c1 > c0 and text[c1 - 1].isspace():
                c1 -= 1
            if c1 > c0:
                spans.append((c0, c1))
    return spans


# ══════════════════════════════════════════════════════════════════════════════
# CORE DATASETS
# ══════════════════════════════════════════════════════════════════════════════


_MAX_STOP_POINTS = 32  # stop targets per reply at most (templates whose separator is "\n" mark every line)
UNTRAINED_REASONING = "_untrained_reasoning"
REASONING_KEYS = ("reasoning_content", "reasoning")  # (start, end) characters of reasoning_content that get no loss


def inject_loop(messages: list[dict], share: float, seed: int = 0, reasoning_share: float = 0.0) -> list[dict]:
    """Loop-recovery augmentation. Rows are chosen by a hash of their content and `seed`, so a row is augmented the
    same way on every pass and in every cache; the input is not modified.

    share (data.loop_recovery): assistant tool calls with their observations are pasted again 1-3 times right after
    themselves with `"loss": false` (one site per 10 eligible calls, at least one); the next gold turn keeps its loss
    and is learned after a repeated action.
    reasoning_share (data.reasoning_loop_recovery): in trained turns' reasoning (one turn in three, at least one), a
    sentence is written 1-4 more times right after itself; those characters get no loss (UNTRAINED_REASONING), the rest
    of the gold reasoning does, so the model learns to continue after a repeated sentence. Rows without a place for
    either stay unchanged."""
    if share <= 0 and reasoning_share <= 0:
        return messages
    digest = hashlib.sha256(f"{seed}:{json.dumps(messages, sort_keys=True, default=str)}".encode()).digest()
    rng = random.Random(digest)
    turn_draw, reasoning_draw = rng.random(), rng.random()
    if turn_draw < share:
        messages = _repeat_turn(messages, rng)
    if reasoning_draw < reasoning_share:
        messages = _repeat_sentence(messages, rng)
    return messages


def _repeat_turn(messages: list[dict], rng: random.Random) -> list[dict]:
    from palingenesis.validate_data import is_trained_message

    points = []
    for i, m in enumerate(messages):
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            continue
        j = i + 1
        while j < len(messages) and messages[j].get("role") == "tool":
            j += 1
        after = messages[j] if j < len(messages) else {}
        if j > i + 1 and after.get("role") == "assistant" and is_trained_message(after):
            points.append((i, j))
    if not points:
        return messages
    out = list(messages)
    for i, j in sorted(rng.sample(points, max(1, len(points) // 10)), reverse=True):  # from the back: indices hold
        repeat = [{**messages[i], "loss": False}] + [dict(m) for m in messages[i + 1 : j]]
        out[j:j] = repeat * rng.choice((1, 2, 3))
    return out


def _repeat_sentence(messages: list[dict], rng: random.Random) -> list[dict]:
    from palingenesis.validate_data import is_trained_message

    points = {}  # message index -> [(sentence start, end)]: sentences of 20-300 characters with text after them
    for i, m in enumerate(messages):
        text = m.get("reasoning_content") or m.get("reasoning")
        if m.get("role") != "assistant" or not isinstance(text, str) or not is_trained_message(m):
            continue
        start = len(text) - len(text.lstrip())  # the template trims the reasoning: a sentence never starts in blanks
        for end in (x.end() for x in _SENTENCE_END.finditer(text)):
            if 20 <= end - start <= 300:
                points.setdefault(i, []).append((start, end))
            start = end + len(text[end:]) - len(text[end:].lstrip())
    if not points:
        return messages
    out = list(messages)
    for i in rng.sample(sorted(points), max(1, len(points) // 3)):
        start, end = rng.choice(points[i])
        text = messages[i].get("reasoning_content") or messages[i].get("reasoning")
        sep = text[end:][: len(text[end:]) - len(text[end:].lstrip())]  # the original break (" ", "\n\n", ...)
        copies = (sep + text[start:end]) * rng.choice((1, 2, 3, 4))
        # every reasoning key the turn has (normalize_messages fills both; templates read one or the other)
        turn = {**messages[i], **{k: text[:end] + copies + text[end:] for k in REASONING_KEYS if messages[i].get(k)}}
        turn[UNTRAINED_REASONING] = [(start, end, end + len(copies))]  # the original sentence, then its copies
        out[i] = turn
    return out


class ChatDataset(_Epochs, IterableDataset):
    """SFT dataset: chat template masking, only assistant tokens get loss.

    include_observations=True: the text of tool / observation messages (roles tool, observation, ipython,
    function, and tool-output blocks such as <tool_response> inside other turns) also gets loss, so the model is
    trained to predict what the environment returns (after ECHO, arXiv:2605.24517). Only the environment's text is
    a target, never the template's wrapper (role headers, tags, the whitespace around the content). The
    observation tokens are marked in `observation_mask` and weighted by `loss_weights`: with
    observation_normalization "conversation", λ x n_assistant / n_observation each (λ = observation_weight), so a
    conversation's loss over the assistant-only denominator is its assistant loss + λ x its mean observation NLL;
    with "token", λ each (and counted in the denominator, no mask).
    """

    def __init__(
        self,
        dataset,
        tokenizer: PreTrainedTokenizerBase,
        max_seq_length: int,
        messages_field: str = "messages",
        rank: int = 0,
        world_size: int = 1,
        include_observations: bool = False,
        observation_weight: float = 0.05,
        observation_normalization: str = "conversation",
        turn_scaling: str = "uniform",
        train_on_reasoning: bool = True,
        last_turn_only: bool = False,
        shuffle_buffer: int = 0,
        shuffle_seed: int = 0,
        tools_field: str = "tools",
        shuffle: bool = False,
        think_tags: tuple[str, str] | list[str] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        loop_recovery: float = 0.0,
        reasoning_loop_recovery: float = 0.0,
        repeat_targets: bool = False,
        teacher_views: list | None = None,
        vision=None,
    ):
        self.dataset = dataset
        # Images (palingenesis.multimodal): the model's VisionProcessor, by default the one attached to
        # the tokenizer. None: text only, image parts are not rendered into pixels.
        self.vision = vision if vision is not None else vision_of(tokenizer)
        self._row_images: list = []  # the current row's images (ImageInput), in rendering order
        if self.vision is not None and teacher_views:
            raise MultimodalError(
                "teacher views (a distill teacher with its own rendering: system_prompt, privileged_field, "
                "prefix_messages, ...) are not supported with multimodal training: the row is rendered again "
                "for the teacher, without the images"
            )
        # Off-policy distillation with a teacher view (palingenesis.distill.views): [(view, teacher
        # ChatDataset)]; each kept row also gets the teacher's rendering and the position alignment.
        self.teacher_views = list(teacher_views or [])
        self.loop_recovery = loop_recovery  # see inject_loop
        self.reasoning_loop_recovery = reasoning_loop_recovery
        # Yield `repeat_targets` (see _repeat_targets) for data.repeat_unlikelihood; needs the offset masker.
        self.repeat_targets = repeat_targets
        self._row_complete = True
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.messages_field = messages_field
        # Per-row tool definitions, passed to the chat template as `tools=` so the
        # rendered system prompt declares them exactly as at inference time.
        self.tools_field = tools_field
        self.rank = rank
        self.world_size = world_size
        self.include_observations = include_observations
        if observation_normalization not in ("conversation", "token"):
            raise ValueError(
                f"observation_normalization must be conversation or token, got {observation_normalization!r}"
            )
        self.observation_weight = float(observation_weight)
        self.observation_normalization = observation_normalization
        self.turn_scaling = turn_scaling
        self.train_on_reasoning = train_on_reasoning
        # Delimiters of reasoning baked into the data's assistant content. None: the chat
        # template's own (detect_think_tags), else <think></think>. The masking always uses
        # the template's, so data baked with one model's tags trains another model's format.
        self.think_tags = tuple(think_tags) if think_tags else None
        # Template kwargs for every row (e.g. {"enable_thinking": true}); a row's own
        # `chat_template_kwargs` field overrides them key by key, so thinking and
        # non-thinking rows can be mixed in one dataset.
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        # A new order every epoch (see _shard_then_shuffle): `shuffle` permutes a map-style
        # dataset globally, `shuffle_buffer` shuffles a stream per worker after sharding.
        self.shuffle_buffer = shuffle_buffer
        self.shuffle_seed = shuffle_seed
        self.shuffle = shuffle
        # last_turn_only: mask every assistant turn except the final one. Selects which
        # turns get loss (training) / are scored (eval). Use for eval-format SFT where
        # earlier assistant turns are a FIXED few-shot prefix (e.g. n-shot MCQA
        # exemplars) that must not receive loss.
        self.last_turn_only = last_turn_only
        # Per-row chat-template kwargs (e.g. {"enable_thinking": false}), read from the
        # example's `chat_template_kwargs` field and applied to EVERY render of that row,
        # including the fallback paths. Rows without the field render with none.
        self._template_kwargs: dict[str, Any] = {}
        # Turn markers of the chat template, derived once per set of template kwargs
        # (see _turn_markers).
        self._markers_cache: dict[str, TurnMarkers | None] = {}
        self._has_generation_span: bool | None = None
        # Per-iteration counts (kept, truncated, dropped_too_long, dropped_no_target),
        # logged when the stream ends so silently skipped rows are visible.
        self.stats: Counter = Counter()

    def _renders_reasoning(self) -> bool:
        """Whether the chat template (with this row's kwargs) renders a turn's reasoning field;
        cached per kwargs."""
        cache = self.__dict__.setdefault("_reasoning_cache", {})
        key = json.dumps({k: v for k, v in self._template_kwargs.items() if k != "tools"}, sort_keys=True, default=str)
        if key not in cache:
            cache[key] = renders_reasoning(lambda m, **kw: self._render_chat(m, tokenize=False, **kw))
        return cache[key]

    def _render_tags(self) -> tuple[str, str]:
        """Reasoning delimiters in the rendered text: the template's, else the configured ones."""
        cache = self.__dict__.setdefault("_tags_cache", {})
        key = json.dumps({k: v for k, v in self._template_kwargs.items() if k != "tools"}, sort_keys=True, default=str)
        if key not in cache:
            detected = detect_think_tags(lambda m, **kw: self._render_chat(m, tokenize=False, **kw))
            cache[key] = detected or self.think_tags or THINK_TAGS
        return cache[key]

    def _data_tags(self) -> tuple[str, str]:
        """Reasoning delimiters baked into the data's content."""
        return self.think_tags or self._render_tags()

    def _render_chat(self, messages: list[dict], **kwargs):
        """apply_chat_template with the current row's template kwargs. Explicit keyword
        arguments win, so a call site can still force e.g. add_generation_prompt. A row with
        images renders to text with every image placeholder expanded to its image's tokens,
        so token counts, truncation and the offset masker all see the real sequence."""
        merged = {**self._template_kwargs, **kwargs}
        if not self._row_images:
            return self.tokenizer.apply_chat_template(messages, **merged)
        if merged.get("tokenize", True):
            raise TypeError("rows with images are tokenized from their expanded render")
        text = self.tokenizer.apply_chat_template(messages, **merged)
        rendered = text.count(self.vision.image_token)  # a prefix of the row renders its first images
        return self.vision.expand_text(text, [im.tokens for im in self._row_images[:rendered]])

    def __iter__(self):
        dataset = _shard_then_shuffle(
            self.dataset, self.rank, self.world_size, self.shuffle_buffer, self.shuffle_seed, self.shuffle, self.epoch
        )
        self.stats.clear()
        for example in dataset:
            dropped = self.stats["dropped_too_long"], self.stats["dropped_no_target"]
            result = self._process(example)
            if result is not None and self.teacher_views:
                result = self._with_teacher_views(example, result)
                if result is None:
                    self.stats["kd_view_mismatch"] += 1
                    continue
            if result is not None:
                self.stats["kept"] += 1
                yield result
            elif (self.stats["dropped_too_long"], self.stats["dropped_no_target"]) == dropped:  # not counted yet
                self.stats["dropped_no_target"] += 1
        self._log_stats()

    def _with_teacher_views(self, example: dict[str, Any], result: dict) -> dict | None:
        """Add each teacher view's rendering of `example` (distill.views) to the student's sample, or None
        when a teacher's trained tokens are not the student's."""
        from palingenesis.distill.views import input_field, positions_field
        from palingenesis.validate_data import normalize_messages

        messages = normalize_messages(example, self.messages_field, think_tags=self._data_tags())
        if not messages:
            messages = example.get(self.messages_field) or []
        row_kwargs = example.get("chat_template_kwargs") or {}
        if isinstance(row_kwargs, str):
            row_kwargs = json.loads(row_kwargs) if row_kwargs.strip() else {}
        for view, teacher_ds in self.teacher_views:
            teacher_messages = view.messages(example, messages)
            if not teacher_messages:
                return None
            teacher_row = {
                **example,
                teacher_ds.messages_field: teacher_messages,
                "chat_template_kwargs": {**row_kwargs, **view.spec.chat_template_kwargs},
            }
            # the view's tool list (tools: drop, tools_field); the row's own otherwise
            teacher_row[teacher_ds.tools_field] = view.tools(example, example.get(teacher_ds.tools_field))
            rendered = teacher_ds._process(teacher_row)
            if rendered is None:
                return None
            positions = view.align(result, rendered)
            if positions is None:
                return None
            result[input_field(view.name)] = rendered["input_ids"]
            result[positions_field(view.name)] = positions
        return result

    def _log_stats(self) -> None:
        if self.stats["offset_masker_failed"] and (self.repeat_targets or self.reasoning_loop_recovery):
            logger.warning(
                f"Offset masker failed on {self.stats['offset_masker_failed']} rows (rank {self.rank}): they have no "
                "repeat / stop targets and no reasoning loop recovery"
            )
        if self.stats["loop_recovery_skipped"] or self.stats["loop_recovery_untrained_turn"]:
            logger.info(
                f"Loop recovery (rank {self.rank}): {self.stats['loop_recovery_skipped']} rows left unaugmented (the "
                f"pasted context would not fit), {self.stats['loop_recovery_untrained_turn']} turns without loss (copies "
                "not found in the render)"
            )
        if self.stats["kd_view_mismatch"]:
            logger.warning(
                f"Teacher views (rank {self.rank}): {self.stats['kd_view_mismatch']} rows dropped because a teacher's "
                "rendering did not train the same answer tokens as the student's (or did not fit its length limit)"
            )
        dropped = self.stats["dropped_too_long"] + self.stats["dropped_no_target"]
        if not dropped and not self.stats["truncated"]:
            return
        worker = torch.utils.data.get_worker_info()
        where = f" (rank {self.rank}, worker {worker.id})" if worker is not None else f" (rank {self.rank})"
        logger.info(
            f"Chat data{where}: {self.stats['kept']} conversations kept, {self.stats['truncated']} cut to "
            f"fit max_seq_length={self.max_seq_length}, {self.stats['dropped_too_long']} dropped (no trained "
            f"assistant turn fits), {self.stats['dropped_no_target']} dropped (nothing to train on)"
        )

    @staticmethod
    def _keep_last_segment(mask: torch.Tensor) -> torch.Tensor:
        """Zero all True runs except the last contiguous one.

        The template marks EVERY assistant turn's content as True; for last-turn-only
        training we keep just the final contiguous run (the real answer) and mask the
        earlier runs (e.g. fixed few-shot exemplar answers)."""
        idx = torch.nonzero(mask, as_tuple=False).flatten()
        if idx.numel() == 0:
            return mask
        # Gaps > 1 between consecutive True indices separate turns.
        breaks = (idx[1:] - idx[:-1] > 1).nonzero(as_tuple=False).flatten()
        if breaks.numel() == 0:
            return mask  # single assistant span already
        last_run_start = int(idx[int(breaks[-1]) + 1].item())
        new_mask = torch.zeros_like(mask)
        new_mask[last_run_start:] = mask[last_run_start:]
        return new_mask

    def _template_has_generation_span(self) -> bool:
        """Whether the chat template marks assistant output with {% generation %}, the
        only case in which transformers can return an assistant mask."""
        if self._has_generation_span is None:
            template = getattr(self.tokenizer, "chat_template", None)
            if isinstance(template, dict):
                template = template.get("default") or next(iter(template.values()), "")
            self._has_generation_span = bool(
                isinstance(template, str) and re.search(r"\{%-?\s*generation\s*-?%\}", template)
            )
        return self._has_generation_span

    def _process(self, example: dict[str, Any]) -> dict[str, torch.Tensor] | None:
        """One row tokenized and masked; with images, also their pixels and positions."""
        self._row_images = []
        self._encodings = {}
        result = self._process_row(example)
        if result is not None and self.vision is not None:
            result = self._attach_images(result)
        if result is not None and OBSERVATION_FIELD in result:
            result = self._weigh_observations(result)
        return result

    def _weigh_observations(self, result: dict[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
        """The observation loss's per-token weights (see the class doc) from the masker's observation tokens. A
        conversation that trains no assistant token is dropped under "conversation" (its term has no scale)."""
        observed = result.pop(OBSERVATION_FIELD) & (result["labels"] != IGNORE_INDEX)  # images are never targets
        if not observed.any():
            return result
        labels, weight = result["labels"], self.observation_weight
        assistant = (labels != IGNORE_INDEX) & ~observed
        if weight == 0 or (self.observation_normalization == "conversation" and not assistant.any()):
            labels[observed] = IGNORE_INDEX
            if "loss_weights" in result:
                result["loss_weights"][observed] = 0.0
            return result if assistant.any() else None
        if self.observation_normalization == "token":
            if weight != 1.0:  # 1.0: the plain token loss, as before observation_weight existed
                weights = result.get("loss_weights")
                weights = (labels != IGNORE_INDEX).float() if weights is None else weights
                weights[observed] = weight
                result["loss_weights"] = weights
            return result
        weights = result.get("loss_weights")
        if weights is None:
            weights = assistant.float()
        else:  # turn scaling: the assistant's weights keep their mean of 1 without the observation tokens
            weights = torch.where(assistant, weights, torch.zeros_like(weights))
            weights[assistant] /= weights[assistant].mean()
        weights[observed] = weight * float(assistant.sum()) / float(observed.sum())
        result["loss_weights"] = weights
        result[OBSERVATION_FIELD] = observed
        return result

    def _attach_images(self, result: dict[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
        """The row's multimodal fields (palingenesis.multimodal.image_fields). Truncation keeps whole
        turns, so the kept tokens hold the first images whole; a row cut inside an image is dropped."""
        input_ids = result["input_ids"]
        kept = int((input_ids == self.vision.image_token_id).sum())
        images, total = [], 0
        for image in self._row_images:
            if total >= kept:
                break
            images.append(image)
            total += image.tokens
        if total != kept:
            self.stats["dropped_image_cut"] += 1
            return None
        mask_image_labels(result["labels"], input_ids, self.vision)
        if (result["labels"] != IGNORE_INDEX).sum() == 0:
            return None
        result.update(image_fields(input_ids, images, self.vision))
        self.stats["images"] += len(images)
        return result

    def _split_images(self, messages: list[dict]) -> list[dict]:
        """Image parts out of the messages (the template renders one placeholder each) and
        processed into `_row_images`. The template must render every image: a count mismatch is a
        configuration error (e.g. images in tool messages under a template that drops them)."""
        if self.vision is None:
            if has_image_parts(messages) and not self.__dict__.get("_warned_images"):
                self._warned_images = True
                logger.warning(
                    "the data has image parts but multimodal training is off (multimodal.enabled: false): "
                    "the images are ignored and only the text is trained on"
                )
            return messages
        messages, refs = split_images(messages)
        if refs:
            images = [self.vision.encode(ref) for ref in refs]
            text = self.tokenizer.apply_chat_template(
                messages, **{**self._template_kwargs, "tokenize": False, "add_generation_prompt": False}
            )
            self.vision.expand_text(text, [im.tokens for im in images])  # raises on a count mismatch
            self._row_images = images
        return messages

    def _process_row(self, example: dict[str, Any]) -> dict[str, torch.Tensor] | None:
        from palingenesis.validate_data import (
            is_trained_message,
            normalize_messages,
            normalize_tools,
            restore_baked_think,
        )

        kwargs = example.get("chat_template_kwargs") or {}
        if isinstance(kwargs, str):  # JSON-encoded in some dataset exports
            kwargs = json.loads(kwargs) if kwargs.strip() else {}
        self._template_kwargs = {**self.chat_template_kwargs, **kwargs}
        tools = normalize_tools(example.get(self.tools_field))
        if tools is not None and "tools" not in self._template_kwargs:
            self._template_kwargs["tools"] = tools
        messages = example.get(self.messages_field)
        if not messages:
            # Try alternative field names (conversations, chat, dialogue, etc.)
            for alt in ("conversations", "conversation", "chat", "dialogue", "turns"):
                messages = example.get(alt)
                if messages:
                    break
        if not messages:
            return None

        # Role normalization: handle non-standard formats (ShareGPT, Alpaca, OpenAI
        # tool calls with JSON-string arguments, conversations stored as JSON strings)
        normalized = normalize_messages(example, self.messages_field, think_tags=self._data_tags())
        if normalized:
            messages = normalized
            if not self._renders_reasoning():  # baked <think> blocks stay in the content
                messages = restore_baked_think(messages)
        elif not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            return None  # unparseable: dropped (counted), not a crash
        # If normalization returns None, use raw messages (may still work with some templates)
        messages = self._split_images(messages)

        # Masking part of a turn needs the offset masker (fast tokenizers); without it the copies would be trained.
        fast = getattr(self.tokenizer, "is_fast", False)
        augmented = inject_loop(
            messages, self.loop_recovery, self.shuffle_seed, self.reasoning_loop_recovery if fast else 0.0
        )
        fitted = None
        if augmented is not messages:
            counts = self.stats.copy()
            kept = self._smart_truncate(augmented)
            self.stats = counts  # a trial: only the row actually used is counted
            if kept is not None and len(kept) == len(augmented):
                messages = fitted = kept
            else:  # the pasted context would cut trained turns: this row stays as it was
                self.stats["loop_recovery_skipped"] += 1

        # Smart truncation: if conversation exceeds max_seq_length, truncate at
        # the last complete turn boundary that fits AND contains an assistant turn.
        # This preserves training signal (partial conversations with no assistant = useless).
        n_messages = len(messages)
        messages = fitted if fitted is not None else self._smart_truncate(messages)
        # stop targets only where the row really ends on the reply: uncut, and its last message is the assistant's
        self._row_complete = bool(messages) and len(messages) == n_messages and messages[-1].get("role") == "assistant"
        if not messages:
            return None

        # The template's {% generation %} mask cannot tell turns apart, so per-message
        # training flags (`"loss": false`) need the turn-aware masker.
        per_turn_flags = any(
            m.get("role") == "assistant" and (not is_trained_message(m) or UNTRAINED_REASONING in m) for m in messages
        )
        if (
            per_turn_flags
            or self._row_images  # tokenized from the render with expanded image placeholders
            or self.repeat_targets
            or self.turn_scaling != "uniform"
            or self.include_observations  # observation tokens are located by the turn-aware masker
            or not self._template_has_generation_span()
        ):
            return self._fallback(messages)

        try:
            templated = self._render_chat(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                return_assistant_tokens_mask=True,
                return_dict=True,
                truncation=True,
                max_length=self.max_seq_length,
            )
            input_ids = torch.tensor(templated["input_ids"], dtype=torch.long)
            attn_mask = torch.tensor(
                templated.get("attention_mask", [1] * len(templated["input_ids"])), dtype=torch.long
            )
            mask_key = "assistant_masks" if "assistant_masks" in templated else "assistant_tokens_mask"
            assistant_mask = torch.tensor(templated[mask_key], dtype=torch.bool)
        except (TypeError, KeyError, ValueError):
            return self._fallback(messages)

        # Check if the mask is all zeros (Qwen3.5 doesn't support return_assistant_tokens_mask)
        if assistant_mask.sum() == 0:
            return self._fallback(messages)

        # Last-turn-only: drop every assistant span but the final contiguous one.
        if self.last_turn_only:
            assistant_mask = self._keep_last_segment(assistant_mask)
            if assistant_mask.sum() == 0:
                return self._fallback(messages)

        labels = input_ids.clone()
        labels[~assistant_mask] = IGNORE_INDEX
        labels[attn_mask == 0] = IGNORE_INDEX

        # train_on_reasoning=False: the template's generation span includes any <think>
        # block, so the mask above trains it. Strip those spans back out to match the
        # documented behavior (loss only on the post-</think> answer) — same semantics
        # the fallback path applies. Only affects already-trained tokens, so it respects
        # last_turn_only and never touches user/system regions.
        if not self.train_on_reasoning:
            full_text = self._render_chat(messages, tokenize=False, add_generation_prompt=False)
            labels = self._strip_reasoning_labels(input_ids, labels, full_text)

        if (labels != IGNORE_INDEX).sum() == 0:
            return None
        return {"input_ids": input_ids, "attention_mask": attn_mask, "labels": labels}

    def _split_reasoning(self, msg: dict) -> tuple[str | None, str]:
        """Return (reasoning_raw, answer_raw): strings expected to appear verbatim in the
        rendered text. reasoning_raw is None when the turn carries no reasoning. Handles
        the `reasoning` field (current convention), `reasoning_content` (older), and
        `<think>...</think>` embedded in content."""
        content = msg.get("content") or ""
        if not isinstance(content, str):
            content = str(content)
        for key in ("reasoning", "reasoning_content"):
            rc = msg.get(key)
            if isinstance(rc, str) and rc.strip():
                return rc.strip(), content.strip()
        from palingenesis.validate_data import split_leading_think

        baked, rest = split_leading_think(content, self._data_tags())  # only a LEADING block is reasoning
        if baked is not None:
            return (baked.strip() or None), rest.strip()
        return None, content.strip()

    def _strip_reasoning_labels(self, input_ids: torch.Tensor, labels: torch.Tensor, full_text: str) -> torch.Tensor:
        """Set labels to IGNORE across every `<think>...</think>` span (+ trailing
        whitespace) in the render. Used on the fast path when train_on_reasoning=False so
        reasoning doesn't receive loss even though the template's generation span encloses
        it. Only flips tokens that are currently trained, so it respects last_turn_only and
        leaves user/system regions untouched.

        Needs a fast tokenizer (offset mapping) and offsets that align with input_ids; on
        any mismatch it returns labels unchanged (reasoning stays trained — safe no-op).
        """
        tags = self._render_tags()
        if not getattr(self.tokenizer, "is_fast", False) or tags[1] not in full_text:
            return labels
        try:
            enc = self.tokenizer(
                full_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=True,
                max_length=self.max_seq_length,
            )
        except Exception:
            return labels
        offsets = enc.get("offset_mapping")
        if not offsets or enc["input_ids"] != input_ids.tolist():
            return labels
        for m in re.finditer(rf"{re.escape(tags[0])}.*?{re.escape(tags[1])}", full_text, flags=re.DOTALL):
            c0, c1 = m.start(), m.end()
            # Reasoning opens a turn: the token before it is the untrained header. A block
            # preceded by trained text is part of an answer (literal tags), and stays trained.
            first = next((i for i, (a, b) in enumerate(offsets) if b > c0), None)
            if first is not None and first > 0 and labels[first - 1] != IGNORE_INDEX:
                continue
            while c1 < len(full_text) and full_text[c1] in " \t\r\n":
                c1 += 1
            for ti, (o0, o1) in enumerate(offsets):
                if o1 > o0 and o0 < c1 and o1 > c0 and int(labels[ti]) != IGNORE_INDEX:
                    labels[ti] = IGNORE_INDEX
        return labels

    def _fallback(self, messages: list[dict]) -> dict[str, torch.Tensor] | None:
        """Mask assistant tokens when the template has no `{% generation %}` span.

        Fast tokenizers use the robust offset-based masker (`_fallback_offsets`), which
        makes NO prefix-consistency assumption and therefore handles templates that
        rewrite history -- e.g. Qwen3.x dropping <think> from past assistant turns, or
        MiniMax-M2 interleaved thinking. Slow tokenizers (no offset mapping) use the
        legacy progressive-tokenization masker, which is correct for the prefix-consistent
        templates they ship.
        """
        if getattr(self.tokenizer, "is_fast", False):
            try:
                # None here means "nothing to train on" (e.g. every turn flagged
                # loss: false), a verdict the progressive masker must not overturn.
                return self._fallback_offsets(messages)
            except Exception as e:
                logger.debug(f"offset masker failed ({e!r}); using the progressive masker")
                self.stats["offset_masker_failed"] += 1
        if any(UNTRAINED_REASONING in m for m in messages):
            return None  # the progressive masker cannot leave part of a turn untrained
        return self._fallback_progressive(messages)

    @staticmethod
    def _repeat_targets(
        full: str,
        turns: list,
        spans: "_TokenSpans",
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        tags: tuple[str, str] = THINK_TAGS,
        call: "CallOpener | None" = None,
        complete: bool = True,
        encode=None,
        specials: frozenset = frozenset(),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Two [S] tensors of token ids (IGNORE_INDEX elsewhere) for data.repeat_unlikelihood / stop_unlikelihood.

        repeat: at the trained position where the gold stops repeating, the token that would have continued it:
        - a tool-call turn after a tool-call turn; outside a loop only when the divergence falls inside one of the
          previous call's argument values (located in the render from the message's own arguments: the template's
          call syntax never counts) after >= 4 tokens and >= half of that value agree (an early divergence, `ls` ->
          `cat a`, or another tool, is ordinary variety);
        - a reasoning sentence that agrees with the previous one on >= 3 tokens and >= half of it;
        - inside a loop (the previous action or sentence already repeats the one before it, e.g. data.loop_recovery's
          pasted copies) the first divergence, wherever it is: the escape. Identical turns get none.

        stop: on the final reply of an agent trace (the row's last message, plain text after tool calls; not on a
        row cut by truncation), the ways a call could start instead, as the template writes them (`call`, from
        derive_call_opener): the call opener at the reply's first token and after each occurrence of the template's
        text-to-call separator (e.g. a blank line), and that separator's first token at the end-of-turn position (the
        path "reply, then call anyway"). Summed, -log P(no
        call where the gold stopped): the decision CE trains on ~1% of a trace's tokens."""
        ids = input_ids.tolist()
        repeat = torch.full_like(input_ids, IGNORE_INDEX)
        stop = torch.full_like(input_ids, IGNORE_INDEX)
        offsets = spans.offsets

        def piece(t):
            return full[offsets[t][0] : offsets[t][1]]

        # first non-blank character of each token (byte-level BPE merges the leading space): once, it is monotonic
        keys = [a + len(full[a:b]) - len(full[a:b].lstrip()) for a, b in offsets]
        key = keys.__getitem__

        def same(x: int, y: int) -> bool:  # tokens equal up to merged blanks (" The" vs "\n\nThe")
            return ids[x] == ids[y] or (piece(x).strip() != "" and piece(x).strip() == piece(y).strip())

        def text(tokens: list[int]) -> str:
            return full[offsets[tokens[0]][0] : offsets[tokens[-1]][1]].strip() if tokens else ""

        def value_span(prev: list[int], prev_msg: dict, d: int) -> tuple[int, int] | None:
            """(index in prev where the argument value holding token d starts, its length in tokens), or None when d
            is not inside an argument value."""
            lo, hi, at = offsets[prev[0]][0], offsets[prev[-1]][1], key(prev[d])
            for value in _argument_texts(prev_msg):
                a = full.find(value, lo, hi)
                while a >= 0:  # every occurrence: the text before the call may quote the same command
                    if a <= at < a + len(value):
                        inside = [k for k, t in enumerate(prev) if a <= key(t) < a + len(value)]
                        return (inside[0], len(inside)) if inside else None
                    a = full.find(value, a + 1, hi)
            return None

        def diverge(prev: list[int], cur: list[int], in_loop: bool, prev_msg: dict | None = None):
            d = next((k for k, (x, y) in enumerate(zip(prev, cur)) if not same(x, y)), None)
            if d is None or labels[cur[d]] == IGNORE_INDEX:
                return
            if prev_msg is None:  # sentences
                c, n, need = 0, len(prev), 3
            else:
                span = value_span(prev, prev_msg, d)
                c, n, need = span + (4,) if span else (0, 0, None)
            if in_loop or (need is not None and d - c >= need and d - c >= n / 2):
                repeat[cur[d]] = ids[prev[d]]

        open_tag, close_tag = tags
        previous = before = previous_msg = None
        last = turns[-1][1] if turns else None
        agent = any(m.get("tool_calls") for _, m in turns)
        for tset, msg in turns:
            if not tset:
                continue
            c_lo, c_hi = offsets[tset[0]][0], offsets[tset[-1]][1]
            close = full.find(close_tag, c_lo, c_hi)
            action_start = close + len(close_tag) if close >= 0 else c_lo
            action = [t for t in tset[:-1] if key(t) >= action_start and full[slice(*offsets[t])].strip()]
            calls = action  # for call vs call comparison: after the turn's own text (found from the message data)
            said = msg.get("content") if isinstance(msg.get("content"), str) else ""
            at = full.find(said.strip(), action_start, c_hi) if msg.get("tool_calls") and said.strip() else -1
            if at >= 0:
                calls = [t for t in action if key(t) >= at + len(said.strip())]
            if msg.get("tool_calls") and previous is not None:
                diverge(previous, calls, before is not None and text(before) == text(previous), previous_msg)
            if msg.get("tool_calls"):
                before, previous, previous_msg = previous, calls, msg
            else:
                before = previous = previous_msg = None
            if msg is last and complete and agent and not msg.get("tool_calls") and action and call is not None:
                sep = call.separator_text  # where the template would put a call after text
                points = [action[0]] + [t for t in action[1:] if sep and piece(t - 1).endswith(sep)]
                for t in points[:_MAX_STOP_POINTS]:
                    if labels[t] != IGNORE_INDEX and ids[t] != call.opener:
                        stop[t] = call.opener
                # the end-of-turn marker's first token: there the template would write the separator instead
                end = next((t for t in tset if key(t) >= action_start and ids[t] in specials), tset[-1])
                after = call.separator if call.separator is not None else call.opener
                if labels[end] != IGNORE_INDEX and ids[end] != after:
                    stop[end] = after
                # vocabularies that merge the separator into the text before it ("." + "\n\n" -> ".\n\n")
                merged = encode(piece(end - 1) + sep) if encode is not None and sep and end > 0 else []
                if len(merged) == 1 and merged[0] != ids[end - 1] and labels[end - 1] != IGNORE_INDEX:
                    stop[end - 1] = merged[0]
            if close < 0:
                continue
            open_ = full.find(open_tag, c_lo, close)
            r0 = open_ + len(open_tag) if open_ >= 0 else c_lo
            reasoning = [t for t in tset if r0 <= key(t) < close and piece(t).strip()]  # blank tokens never align
            rkeys = [key(t) for t in reasoning]
            starts = [r0] + [r0 + m.end() for m in _SENTENCE_END.finditer(full[r0:close])] + [close]
            cuts = [bisect.bisect_left(rkeys, c) for c in starts]
            sentences = [reasoning[a:b] for a, b in zip(cuts, cuts[1:])]
            for k in range(1, len(sentences)):
                prev, cur = sentences[k - 1], sentences[k]
                rest = reasoning[cuts[k] :] if cur else []
                diverge(prev, rest, k >= 2 and bool(prev) and text(sentences[k - 2]) == text(prev))
        return repeat, stop

    @staticmethod
    def _untrain_reasoning(full: str, msg: dict, tset: list[int], spans: "_TokenSpans", labels: torch.Tensor) -> bool:
        """No loss on the reasoning characters inject_loop marked (UNTRAINED_REASONING). The marked region (the
        sentence and its copies) is found in the turn's rendered text. When the template does not render this turn's
        reasoning there is nothing to mask; when only the sentence is found (the copies cut by truncation or altered by
        the template) the whole turn is left untrained and False is returned."""
        if UNTRAINED_REASONING not in msg or not tset:
            return True
        c_lo, c_hi = spans.offsets[tset[0]][0], spans.offsets[tset[-1]][1]
        text = msg.get("reasoning_content") or msg.get("reasoning")
        for start, end, stop in msg[UNTRAINED_REASONING]:
            pos = full.find(text[start:stop], c_lo, c_hi)
            if pos < 0:
                if full.find(text[start:end], c_lo, c_hi) >= 0:
                    labels[torch.tensor(tset, dtype=torch.long)] = IGNORE_INDEX  # cut or altered: train none of it
                    return False
                continue
            idx = spans.overlapping(pos + end - start, pos + stop - start)
            if idx:
                labels[torch.tensor(idx, dtype=torch.long)] = IGNORE_INDEX
        return True

    def _call_opener(self) -> "CallOpener | None":
        """How this row's template starts a tool call (derive_call_opener), cached per template kwargs."""
        cache = self.__dict__.setdefault("_call_cache", {})
        kwargs = {k: v for k, v in self._template_kwargs.items() if k != "tools"}
        key = json.dumps(kwargs, sort_keys=True, default=str)
        if key not in cache:
            cache[key] = derive_call_opener(
                lambda m, **kw: self.tokenizer.apply_chat_template(m, tokenize=False, **{**kwargs, **kw}),
                self.tokenizer,
            )
            if cache[key] is None:
                logger.warning(
                    "data.stop_unlikelihood: the chat template's tool-call opener could not be derived (no calls "
                    "rendered after text, or calls that start with ordinary text): no stop targets for these rows"
                )
        return cache[key]

    def _specials(self) -> frozenset:
        if "_specials_cache" not in self.__dict__:
            self._specials_cache = frozenset(special_token_ids(self.tokenizer))
        return self._specials_cache

    def _turn_markers(self) -> "TurnMarkers | None":
        """The template's assistant-turn markers for the current row's template kwargs
        (cached: they depend on the template and e.g. enable_thinking, not on the row)."""
        kwargs = {k: v for k, v in self._template_kwargs.items() if k != "tools"}
        key = json.dumps(kwargs, sort_keys=True, default=str)
        if key not in self._markers_cache:

            def render(messages, **kw):
                return self.tokenizer.apply_chat_template(messages, tokenize=False, **{**kwargs, **kw})

            self._markers_cache[key] = derive_turn_markers(render, self.tokenizer)
        return self._markers_cache[key]

    def _fallback_offsets(self, messages: list[dict]) -> dict[str, torch.Tensor] | None:
        """Template-agnostic masking on the final render, via offset mapping.

        Renders the conversation once and tokenizes it with offsets. Each assistant turn
        is located by the template's own assistant header (see `derive_turn_markers`):
        everything the template writes after the header, up to and including the
        end-of-turn marker, is what the model generates at inference, so all of it is
        trained -- text, tool calls, the closing `</think>` and the end-of-turn token. A
        `<think>` block is trained only when the turn carries reasoning and
        train_on_reasoning is set: an empty block that the template inserts for a turn
        without reasoning is scaffolding, not model output.

        Only the final render is used (never render(messages[:i]) as a prefix of
        render(messages)), so templates that rewrite history (Qwen3.x drop reasoning
        from earlier turns) are handled. Requires a fast tokenizer (raises otherwise).
        Returns None when nothing in the conversation is trained.
        """
        from palingenesis.validate_data import is_trained_message

        full = self._render_chat(messages, tokenize=False, add_generation_prompt=False)
        enc = self._encode(full)
        ids = enc["input_ids"][: self.max_seq_length]
        offsets = (enc.get("offset_mapping") or [])[: self.max_seq_length]
        if not ids:
            return None
        if not offsets:
            raise ValueError("tokenizer returned no offset mapping")
        input_ids = torch.tensor(ids, dtype=torch.long)
        attn_mask = torch.ones_like(input_ids)
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        spans = _TokenSpans(offsets)

        markers = self._turn_markers()
        # turns: [(token indices, message)] per assistant message, in order
        if markers is None:
            turns = self._locate_turns_by_content(full, messages, spans, input_ids)
        else:
            turns = self._locate_turns_by_markers(full, messages, spans, markers)

        def train(idx: list[int]) -> None:
            if idx:
                t = torch.tensor(idx, dtype=torch.long)
                labels[t] = input_ids[t]

        trained_turns = [(tset, i) for i, (tset, msg) in enumerate(turns) if is_trained_message(msg)]
        if self.last_turn_only and trained_turns:
            trained_turns = trained_turns[-1:]
        for tset, i in trained_turns:
            train(tset)
            if not self._untrain_reasoning(full, turns[i][1], tset, spans, labels):
                self.stats["loop_recovery_untrained_turn"] += 1

        labels[attn_mask == 0] = IGNORE_INDEX

        observed = None
        if self.include_observations:
            # tool / observation messages (never gated by last_turn_only), and tool-output blocks inside other
            # turns; never a token of an assistant turn
            observed = torch.zeros_like(input_ids, dtype=torch.bool)
            for c0, c1 in self._observation_spans(messages, full) + _echo_text_spans(full):
                observed[spans.within(full, c0, c1)] = True
            for tset, _ in turns:
                observed[tset] = False
            observed &= labels == IGNORE_INDEX
            labels[observed] = input_ids[observed]

        if (labels != IGNORE_INDEX).sum() == 0:
            return None

        result = {"input_ids": input_ids, "attention_mask": attn_mask, "labels": labels}
        if self.repeat_targets:
            result["repeat_targets"], result["stop_targets"] = self._repeat_targets(
                full,
                turns,
                spans,
                input_ids,
                labels,
                self._render_tags(),
                self._call_opener(),
                self._row_complete,
                lambda text: self.tokenizer.encode(text, add_special_tokens=False),
                self._specials(),
            )

        n_trained = len(trained_turns)
        if self.turn_scaling != "uniform" and n_trained > 1:
            loss_weights = torch.zeros_like(input_ids, dtype=torch.float32)
            loss_weights[labels != IGNORE_INDEX] = 1.0
            for rank, (tset, _) in enumerate(trained_turns):
                if self.turn_scaling == "progressive":
                    w = ((rank + 1) / n_trained) ** 0.5
                else:  # last_heavy
                    w = 2.0 if rank == n_trained - 1 else 1.0
                if tset:
                    loss_weights[torch.tensor(tset, dtype=torch.long)] = w
            loss_weights[labels == IGNORE_INDEX] = 0.0
            valid = loss_weights > 0
            if valid.any():
                loss_weights[valid] /= loss_weights[valid].mean()
            result["loss_weights"] = loss_weights

        if observed is not None:
            result[OBSERVATION_FIELD] = observed  # weighted in _process (_weigh_observations)
        return result

    def _locate_turns_by_markers(self, full: str, messages: list[dict], spans: "_TokenSpans", markers: "TurnMarkers"):
        """Token indices of every assistant turn (header excluded, end-of-turn included)."""
        turns: list[tuple[list[int], dict]] = []
        cursor = 0
        n = len(full)

        def next_turn(start: int) -> int:
            """Where the next turn opens (bounds an assistant turn and a content search)."""
            nxt = [
                p
                for p in (
                    full.find(markers.turn_open, start) if markers.turn_open else -1,
                    full.find(markers.header, start),
                )
                if p != -1
            ]
            return min(nxt) if nxt else n

        for msg in messages:
            role = msg.get("role")
            if role != "assistant":
                continue

            h = full.find(markers.header, cursor)
            if h == -1:
                break
            start = h + len(markers.header)
            limit = next_turn(start)
            reasoning, _ = self._split_reasoning(msg)
            e = full.find(markers.end, start, limit) if markers.end else -1
            end = e + len(markers.end) if e != -1 else limit
            cursor = end

            train_think = self.train_on_reasoning and reasoning is not None
            pieces = [(start, end)]
            if not train_think:
                # Only a block that OPENS the turn is reasoning; <think> tags later in the answer
                # are text the model writes, and trained as such.
                lead = _think_block(self._render_tags()).match(
                    full, start + (len(full[start:end]) - len(full[start:end].lstrip())), end
                )
                excluded = [lead.span()] if lead else []
                if reasoning and not self.train_on_reasoning:
                    # Reasoning rendered outside <think> tags (other templates' channels).
                    p = full.find(reasoning, start, end)
                    if p != -1:
                        excluded.append((p, p + len(reasoning)))
                pieces = _subtract_intervals((start, end), excluded)
            tset = sorted({ti for c0, c1 in pieces for ti in spans.overlapping(c0, c1)})
            turns.append((tset, msg))
        return turns

    def _locate_turns_by_content(self, full: str, messages: list[dict], spans: "_TokenSpans", input_ids: torch.Tensor):
        """Legacy locator for templates whose turn markers cannot be derived: finds each
        turn's reasoning/answer TEXT in the render, plus one end-of-turn special token.
        Text the template renders from other fields (tool calls) is not found."""
        special_ids = special_token_ids(self.tokenizer)
        n_tok = len(input_ids)
        turns: list[tuple[list[int], dict]] = []
        cursor = 0

        def is_ws(ti: int) -> bool:
            o0, o1 = spans.offsets[ti]
            return o1 > o0 and full[o0:o1].strip() == ""

        for msg in messages:
            role = msg.get("role")
            reasoning_raw, answer_raw = self._split_reasoning(msg)

            # Advance the cursor past this turn's reasoning + answer text, for EVERY role,
            # so later searches never match backwards into an earlier turn.
            r0 = r1 = -1
            if reasoning_raw:
                p = full.find(reasoning_raw, cursor)
                if p != -1:
                    r0, r1 = p, p + len(reasoning_raw)
                    cursor = r1
            a0 = a1 = -1
            if answer_raw:
                p = full.find(answer_raw, cursor)
                if p != -1:
                    a0, a1 = p, p + len(answer_raw)
                    cursor = a1

            if role != "assistant":
                continue

            tset: set[int] = set()
            if self.train_on_reasoning and reasoning_raw and r0 != -1:
                think_open = full.rfind(self._render_tags()[0], 0, r0)
                tset.update(spans.overlapping(think_open if think_open != -1 else r0, r1))
                if a0 != -1:
                    tset.update(spans.overlapping(r1, a0))
            if a0 != -1:
                tset.update(spans.overlapping(a0, a1))

            # Terminator: skip whitespace, include ONE end-of-turn special token.
            anchor = a1 if a1 != -1 else r1
            if anchor != -1:
                ti = spans.first_at(anchor)
                while ti < n_tok and is_ws(ti):
                    tset.add(ti)
                    ti += 1
                if ti < n_tok and int(input_ids[ti]) in special_ids:
                    tset.add(ti)

            turns.append((sorted(tset), msg))
        return turns

    def _observation_spans(self, messages: list[dict], full: str) -> list[tuple[int, int]]:
        """Character spans in the render `full` of the observation messages' text (roles tool, observation,
        ipython, function), without the whitespace around it. Located through a render with a placeholder in
        place of each text, so a text that also occurs in the template's glue ("user") is not mistaken for it.
        A text the template does not render verbatim (stripped at most) ends the search."""
        placeholders, probe = [], []
        for m in messages:
            content = m.get("content")
            if m.get("role") in OBSERVATION_ROLES and isinstance(content, str) and content.strip():
                placeholders.append((f"PgsObservation{len(placeholders)}End", content))
                m = {**m, "content": placeholders[-1][0]}
            probe.append(m)
        if not placeholders:
            return []
        try:
            probe_text = self._render_chat(probe, tokenize=False, add_generation_prompt=False)
        except Exception:
            return []
        out, shift, pos = [], 0, 0  # shift: characters the texts add over their placeholders, so far
        for mark, content in placeholders:
            q = probe_text.find(mark, pos)
            if q == -1:
                break
            pos, p = q + len(mark), q + shift
            if full.startswith(content, p):
                rendered = content
            elif full.startswith(content.strip(), p):  # a template that trims
                rendered = content.strip()
            else:
                break
            shift += len(rendered) - len(mark)
            out.append((p + len(rendered) - len(rendered.lstrip()), p + len(rendered.rstrip())))
        return out

    def _fallback_progressive(self, messages: list[dict]) -> dict[str, torch.Tensor] | None:
        """Legacy fallback masking: progressive tokenization to find exact turn boundaries.

        Used for slow tokenizers (no offset mapping). Assumes the template is
        prefix-consistent: render(messages[:i+1]) is a token-prefix of render(messages).
        This holds for the templates slow tokenizers ship, but NOT for history-rewriting
        templates (Qwen3.x) -- those require a fast tokenizer + `_fallback_offsets`.

        Strategy for precise boundaries:
        1. Tokenize full conversation to get input_ids
        2. For each turn i, tokenize messages[:i] and messages[:i+1]
        3. The tokens unique to messages[:i+1] belong to turn i
        4. For assistant turns: additionally exclude the header/role tokens
           by tokenizing the header prefix separately

        This eliminates the ~1-3 token boundary imprecision of the naive approach.
        """
        from palingenesis.validate_data import is_trained_message

        # Tokenize the full conversation
        full_text = self._render_chat(messages, tokenize=False, add_generation_prompt=False)
        # add_special_tokens=False here and for every prefix below: the render already holds the template's special
        # tokens, and a tokenizer that adds BOS on its own (Llama, Mistral) would write a second one
        tokens = self.tokenizer(
            full_text, truncation=True, max_length=self.max_seq_length, return_tensors="pt", add_special_tokens=False
        )
        input_ids = tokens["input_ids"].squeeze(0)
        attn_mask = tokens["attention_mask"].squeeze(0)
        seq_len = len(input_ids)
        labels = torch.full_like(input_ids, IGNORE_INDEX)

        # Roles that get loss (observation messages: their content only, see below)
        train_roles = {"assistant"}
        observed = torch.zeros_like(input_ids, dtype=torch.bool) if self.include_observations else None

        # Track turn boundaries for progressive scaling
        assistant_turn_idx = 0
        total_assistant_turns = sum(1 for m in messages if m.get("role") == "assistant")
        turn_boundaries: list[tuple[int, int, int]] = []  # (start, end, turn_idx)

        # Tokenize progressively: messages[:0], messages[:1], messages[:2], ...
        # The token count at each prefix gives us exact turn boundaries.
        prev_len = 0
        for i, msg in enumerate(messages):
            try:
                # Tokenize prefix including this turn
                prefix_text = self._render_chat(messages[: i + 1], tokenize=False, add_generation_prompt=False)
                prefix_ids = self.tokenizer(
                    prefix_text, truncation=True, max_length=self.max_seq_length, add_special_tokens=False
                )["input_ids"]
                curr_len = len(prefix_ids)
            except Exception:
                # Some prefixes (e.g. system-only prefixes) are not renderable
                # with all chat templates. Skip them and keep scanning.
                prev_len = max(prev_len, 0)
                continue

            if observed is not None and msg.get("role") in OBSERVATION_ROLES:
                span = self._observation_tokens(messages, i, prefix_ids)
                if span is not None:
                    observed[min(span[0], seq_len) : min(span[1], seq_len)] = True
            elif msg.get("role") in train_roles:
                curr_asst_idx = assistant_turn_idx if msg.get("role") == "assistant" else -1
                if msg.get("role") == "assistant":
                    assistant_turn_idx += 1
                if is_trained_message(msg):
                    # This turn gets loss. But we want to exclude the header/role tokens
                    # (e.g., "<|start_header_id|>assistant<|end_header_id|>\n\n")
                    # Strategy: tokenize messages[:i] + a stub that produces the header
                    # then everything after that header is the actual content.

                    # Find where the content starts by tokenizing the prefix WITHOUT
                    # this turn's content (just the header/role marker).
                    # The header is: everything between prev_len and the start of content.
                    content = msg.get("content", "") or ""
                    has_reasoning = bool(msg.get("reasoning_content"))
                    if (content or has_reasoning) and msg.get("role") == "assistant":
                        # Tokenize a stub version of this turn to find where trained
                        # content starts. What the stub strips decides what gets loss:
                        #   train_on_reasoning=True  → strip content AND reasoning, so
                        #     the boundary lands BEFORE the <think> block and reasoning
                        #     tokens are trained (required for reasoning distillation).
                        #   train_on_reasoning=False → keep reasoning in the stub, so
                        #     the boundary lands AFTER </think> and only the final
                        #     response is trained.
                        stub_msg = {**msg, "content": ""}
                        if self.train_on_reasoning:
                            stub_msg.pop("reasoning_content", None)
                        stub_messages = messages[:i] + [stub_msg]
                        try:
                            stub_text = self._render_chat(stub_messages, tokenize=False, add_generation_prompt=False)
                            stub_ids = self.tokenizer(
                                stub_text, truncation=True, max_length=self.max_seq_length, add_special_tokens=False
                            )["input_ids"]
                            # The stub renders the turn-CLOSING tokens (e.g. <|im_end|>)
                            # right after the header, so len(stub_ids) overshoots the
                            # content start by the closing-tag length. The exact
                            # boundary is where the stub and the real render diverge:
                            # their longest common token prefix.
                            limit = min(len(stub_ids), len(prefix_ids))
                            content_start = 0
                            while content_start < limit and stub_ids[content_start] == prefix_ids[content_start]:
                                content_start += 1
                        except Exception:
                            # If stub fails (some templates need non-empty content), use prev_len
                            content_start = prev_len
                    else:
                        # An assistant turn without content or reasoning (tool calls only): the whole turn
                        content_start = prev_len

                    # Clamp to sequence length
                    s = min(content_start, seq_len)
                    e = min(curr_len, seq_len)

                    if s < e:
                        labels[s:e] = input_ids[s:e]

                    if msg.get("role") == "assistant":
                        turn_boundaries.append((s, e, curr_asst_idx))

            prev_len = curr_len

        # Last-turn-only: re-mask every assistant span except the final one. Runs on
        # the assistant turn_boundaries, so ECHO tool/observation spans are untouched.
        if self.last_turn_only and total_assistant_turns > 1:
            last_idx = total_assistant_turns - 1
            for s, e, idx in turn_boundaries:
                if idx != last_idx:
                    labels[s:e] = IGNORE_INDEX

        # Observations: the tool messages' content, and tool-output blocks inside other turns (<tool_response>
        # in a user turn), never a trained assistant token
        if observed is not None:
            for s, e in self._echo_token_ranges(input_ids):
                observed[s:e] = True
            observed &= labels == IGNORE_INDEX
            labels[observed] = input_ids[observed]

        if (labels != IGNORE_INDEX).sum() == 0:
            return None

        result = {"input_ids": input_ids, "attention_mask": attn_mask, "labels": labels}

        # Apply per-turn loss scaling if configured
        if self.turn_scaling != "uniform" and total_assistant_turns > 1 and turn_boundaries:
            loss_weights = torch.ones_like(input_ids, dtype=torch.float32)
            loss_weights[labels == IGNORE_INDEX] = 0.0

            if self.turn_scaling == "progressive":
                for s, e, idx in turn_boundaries:
                    w = ((idx + 1) / total_assistant_turns) ** 0.5
                    loss_weights[s:e] = w
            elif self.turn_scaling == "last_heavy":
                for s, e, idx in turn_boundaries:
                    if idx == total_assistant_turns - 1:
                        loss_weights[s:e] = 2.0
                    else:
                        loss_weights[s:e] = 1.0

            valid_mask = loss_weights > 0
            if valid_mask.any():
                mean_w = loss_weights[valid_mask].mean()
                loss_weights[valid_mask] /= mean_w

            result["loss_weights"] = loss_weights

        if observed is not None:
            result[OBSERVATION_FIELD] = observed  # weighted in _process (_weigh_observations)
        return result

    def _observation_tokens(self, messages: list[dict], i: int, prefix_ids: list[int]) -> tuple[int, int] | None:
        """Token range of message i's content in the progressive render (prefix_ids: messages[: i + 1]), from a
        render of the same message with empty content: the tokens the two share in front are the turn's header,
        the stub's remaining tokens its closing; whitespace-only tokens at the edges (the template's) are left out.
        None when the template does not render the message that way."""
        try:
            stub_text = self._render_chat(
                messages[:i] + [{**messages[i], "content": ""}], tokenize=False, add_generation_prompt=False
            )
            stub_ids = self.tokenizer(
                stub_text, truncation=True, max_length=self.max_seq_length, add_special_tokens=False
            )["input_ids"]
        except Exception:
            return None
        start, limit = 0, min(len(stub_ids), len(prefix_ids))
        while start < limit and stub_ids[start] == prefix_ids[start]:
            start += 1
        end = len(prefix_ids) - (len(stub_ids) - start)

        def blank(t: int) -> bool:
            return not self.tokenizer.decode([prefix_ids[t]]).strip()

        while start < end and blank(start):
            start += 1
        while end > start and blank(end - 1):
            end -= 1
        return (start, end) if end > start else None

    def _echo_token_ranges(self, input_ids: torch.Tensor) -> list[tuple[int, int]]:
        """Token ranges of the tool-output blocks inside the render (<tool_response>...</tool_response> in a user
        turn, [Tool Output], ...; see _ECHO_MARKERS), for tokenizers without an offset mapping: the block's text
        without the markers and the surrounding whitespace, mapped to tokens by tokenizing the text before it."""
        full_text = self.tokenizer.decode(input_ids, skip_special_tokens=False)
        ranges = []
        for c0, c1 in _echo_text_spans(full_text):
            tok_start = len(self.tokenizer.encode(full_text[:c0], add_special_tokens=False))
            tok_end = len(self.tokenizer.encode(full_text[:c1], add_special_tokens=False))
            tok_start, tok_end = min(tok_start, len(input_ids)), min(tok_end, len(input_ids))
            if tok_start < tok_end:
                ranges.append((tok_start, tok_end))
        return ranges

    # Encodings kept per row: truncation tokenizes the candidate cuts with offsets, and the masker
    # reuses the chosen one (one of the last two tokenized).
    _ENCODINGS_KEPT = 4

    def _encode(self, text: str):
        """Tokenize a render with offsets, remembering the last few of the current row:
        truncation and masking both need the encoding of the conversation as it is trained."""
        cache = self.__dict__.setdefault("_encodings", {})
        enc = cache.get(text)
        if enc is None:
            enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            if len(cache) >= self._ENCODINGS_KEPT:
                del cache[next(iter(cache))]
            cache[text] = enc
        return enc

    def _renders_turns_as_prefixes(self) -> bool:
        """renders_turns_as_prefixes for the current row's template kwargs (cached per kwargs)."""
        cache = self.__dict__.setdefault("_prefix_cache", {})
        kwargs = {k: v for k, v in self._template_kwargs.items() if k != "tools"}
        key = json.dumps(kwargs, sort_keys=True, default=str)
        if key not in cache:
            cache[key] = renders_turns_as_prefixes(
                lambda m: self.tokenizer.apply_chat_template(
                    m, **{**kwargs, "tokenize": False, "add_generation_prompt": False}
                )
            )
        return cache[key]

    def _chars_per_token_over_limit(self, messages: list[dict], full: str) -> float | None:
        """Characters per token of a prefix of the render `full` that already exceeds
        max_seq_length, or None (then `full` is tokenized whole).

        The prefix is about 8 characters per allowed token, cut after a line break followed by
        text: pre-tokenizers split there, so its tokens are the first tokens of `full` (a margin
        covers tokenizers that may merge across it). Used only where the cut does not depend on
        the full render's exact count: rows with one user turn, under a template that renders
        their first turns as a prefix of the whole. Token counts then grow with the turns, and
        the cut is the last trained turn that fits whichever estimate starts the search."""
        limit = 8 * self.max_seq_length
        if (
            len(full) <= limit
            or not getattr(self.tokenizer, "is_fast", False)  # slow tokenizers keep the plain path
            or sum(m.get("role") == "user" for m in messages) > 1
        ):
            return None
        end = limit
        while True:
            end = full.rfind("\n", 0, end)
            if end < limit // 2:
                return None
            if not full[end + 1].isspace():
                break
        if not self._renders_turns_as_prefixes():
            return None
        try:
            n_prefix = len(self.tokenizer(full[: end + 1], add_special_tokens=False)["input_ids"])
        except Exception:
            return None
        if n_prefix <= self.max_seq_length + self.max_seq_length // 8 + 64:
            return None
        return (end + 1) / n_prefix

    def _smart_truncate(self, messages: list[dict]) -> list[dict] | None:
        """Cut an over-long conversation after the last trained assistant turn that fits.

        Keeps whole turns (a conversation cut mid-turn trains on a fragment and loses the
        end-of-turn token) and ends on an assistant turn (trailing user/tool turns would
        cost compute without loss). Returns None when not even the first trained
        assistant turn fits.

        Cheap for the common case: a token is at least one UTF-8 byte, so a conversation
        whose serialized messages and tools, plus a margin for template text, fit in
        max_seq_length bytes fits in max_seq_length tokens. Otherwise the full render is
        tokenized once, or only a prefix of it when that prefix is already too long (see
        _chars_per_token_over_limit); if it is too long, the cut is searched on renders alone (token
        counts estimated from characters per token) and only the candidates next to the
        limit are tokenized, with offsets, so the masker reuses the chosen one.
        """
        from palingenesis.validate_data import is_trained_message

        payload = len(json.dumps(messages, ensure_ascii=False, default=str).encode())
        tools = self._template_kwargs.get("tools")
        if tools:
            payload += len(json.dumps(tools, ensure_ascii=False, default=str).encode())
        payload += sum(image.tokens for image in self._row_images)
        if payload + 64 * len(messages) + 2048 <= self.max_seq_length:
            return messages

        def render(k: int) -> str:
            return self._render_chat(messages[:k], tokenize=False, add_generation_prompt=False)

        try:
            full = render(len(messages))
        except Exception:
            return messages  # the masker reports templates that cannot render this row
        chars_per_token = self._chars_per_token_over_limit(messages, full)
        if chars_per_token is None:
            try:
                n_full = len(self._encode(full)["input_ids"])
            except Exception:
                return messages
            if n_full <= self.max_seq_length:
                return messages
            chars_per_token = len(full) / max(n_full, 1)

        def fits(k: int) -> bool:
            try:
                return len(self._encode(render(k))["input_ids"]) <= self.max_seq_length
            except Exception:
                return False

        ends = [
            k
            for k in range(1, len(messages) + 1)
            if messages[k - 1].get("role") == "assistant" and is_trained_message(messages[k - 1])
        ]
        if not ends:  # nothing to train on, however it is cut
            self.stats["dropped_no_target"] += 1
            return None
        # Largest end whose ESTIMATED length fits (renders only; they grow with the turns).
        lo, hi, guess = 0, len(ends) - 1, -1
        while lo <= hi:
            mid = (lo + hi) // 2
            try:
                estimate = len(render(ends[mid])) / chars_per_token
            except Exception:
                estimate = float("inf")
            if estimate <= self.max_seq_length:
                guess, lo = mid, mid + 1
            else:
                hi = mid - 1
        # Settle the estimate with exact counts: step down while too long, up while the
        # next one still fits.
        i = max(guess, 0)
        while i >= 0 and not fits(ends[i]):
            i -= 1
        while 0 <= i < len(ends) - 1 and fits(ends[i + 1]):
            i += 1
        if i < 0:
            self.stats["dropped_too_long"] += 1
            return None
        self.stats["truncated"] += 1
        return messages[: ends[i]]


def document_end_id(tokenizer, append_eos: bool | str = True) -> int | None:
    """The token id a raw-text source appends to every document (a source's `append_eos`).

    True: the tokenizer's EOS token (None, with a warning, when it has none). A string: that
    token, which must be one token of the vocabulary (e.g. "<|endoftext|>" for a chat model whose
    EOS is its end-of-turn token). False: nothing is appended."""
    if append_eos is False or append_eos is None:
        return None
    if append_eos is True:
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is None:
            logger.warning(
                "append_eos: the tokenizer has no EOS token, so raw-text documents get no end-of-document "
                "token. Name one with the source's `append_eos: <token>`, or set `append_eos: false`."
            )
            return None
        _warn_end_of_turn_eos(tokenizer)
        return int(eos)
    if not isinstance(append_eos, str) or not append_eos:
        raise ValueError(f"append_eos must be true, false or a token string, got {append_eos!r}.")
    token_id = tokenizer.convert_tokens_to_ids(append_eos)
    unknown = getattr(tokenizer, "unk_token_id", None)
    if not isinstance(token_id, int) or token_id < 0 or (token_id == unknown and append_eos != tokenizer.unk_token):
        raise ValueError(
            f"append_eos: {append_eos!r} is not a token of this tokenizer's vocabulary (it must be exactly one "
            "token, e.g. the tokenizer's eos_token)."
        )
    return token_id


_END_OF_TURN_WARNED: set[str] = set()


def _warn_end_of_turn_eos(tokenizer) -> None:
    """Warn (once per token) when the tokenizer's EOS is exactly what its chat template ends an assistant
    turn with, and the vocabulary has another token for the end of text: raw documents closed with the
    end-of-turn token teach that documents end like turns."""
    token = getattr(tokenizer, "eos_token", None)
    if not isinstance(token, str) or not token or token in _END_OF_TURN_WARNED:
        return
    if _end_of_turn_token(tokenizer) != token:
        return
    end_of_text = _end_of_text_token(tokenizer)
    if end_of_text is None or end_of_text == token:
        return  # the EOS is the end of text too (</s> tokenizers): the right token to close a document with
    _END_OF_TURN_WARNED.add(token)
    logger.warning(
        f"append_eos: this tokenizer's EOS token {token!r} is its chat template's end-of-turn token, and every "
        "raw-text document (mode: pretrain) will end with it. Name the end-of-text token instead, "
        f'append_eos: "{end_of_text}", or set append_eos: false.'
    )


_END_OF_TEXT_TOKENS = ("<|endoftext|>", "<|end_of_text|>")


def _end_of_turn_token(tokenizer) -> str | None:
    """What the chat template writes right after an assistant turn's content (None without a template)."""
    if not isinstance(getattr(tokenizer, "chat_template", None), str):
        return None
    probe = "ASSISTANT-REPLY-PROBE"
    try:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": "q"}, {"role": "assistant", "content": probe}], tokenize=False
        )
    except Exception:  # noqa: BLE001 - a template that cannot render this conversation: nothing to compare
        return None
    if not isinstance(text, str) or probe not in text:
        return None
    return text.rsplit(probe, 1)[1].strip() or None


def _end_of_text_token(tokenizer) -> str | None:
    """The vocabulary's end-of-text token, when it has one under a usual name."""
    try:
        vocab = tokenizer.get_vocab()
    except Exception:  # noqa: BLE001
        return None
    return next((t for t in _END_OF_TEXT_TOKENS if t in vocab), None)


def _marked(stage):
    """(sample, ends_row) pairs of a data stage: `ends_row` is true on the last training sequence
    a row of the data gives. Stages that split a row into several sequences (PretrainDataset)
    say so through `iter_marked`; for every other stage a sequence is a row."""
    marked = getattr(stage, "iter_marked", None)
    if marked is not None:
        return marked()
    return ((sample, True) for sample in stage)


class PretrainDataset(_Epochs, IterableDataset):
    """Pretraining/CPT dataset: loss on ALL tokens (no masking). A document longer than
    max_seq_length becomes consecutive max_seq_length-token chunks (truncating it would drop
    the rest of the text: a quarter of a typical CPT corpus at 4k tokens).

    append_eos (see document_end_id): the end-of-document token appended to every document,
    unless its text already ends with it. It is the last token of the document's last chunk and
    a training target like any other, so the model learns where documents end; in a packed
    block it is what separates one document's text from the next (the loss never asks a
    document's last token to predict the next document: loss.shift_labels).

    A trailing chunk shorter than MIN_CHUNK tokens: with an end-of-document token it reaches
    back into the previous chunk to MIN_CHUNK tokens (those few tokens are trained twice), so
    the document's end and its token are always trained, also when the text is an exact
    multiple of max_seq_length; without one (append_eos false) it is dropped."""

    MIN_CHUNK = 16

    def __init__(
        self,
        dataset,
        tokenizer: PreTrainedTokenizerBase,
        max_seq_length: int,
        text_field: str = "text",
        rank: int = 0,
        world_size: int = 1,
        shuffle_buffer: int = 0,
        shuffle_seed: int = 0,
        shuffle: bool = False,
        append_eos: bool | str = True,
    ):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.text_field = text_field
        self.eos_id = document_end_id(tokenizer, append_eos)
        self.rank = rank
        self.world_size = world_size
        self.shuffle_buffer = shuffle_buffer
        self.shuffle_seed = shuffle_seed
        self.shuffle = shuffle

    def __iter__(self):
        dataset = _shard_then_shuffle(
            self.dataset, self.rank, self.world_size, self.shuffle_buffer, self.shuffle_seed, self.shuffle, self.epoch
        )
        for example in dataset:
            yield from self._process(example)

    def iter_marked(self):
        """(chunk, ends_row): the flag is true on a document's last chunk (see _marked)."""
        dataset = _shard_then_shuffle(
            self.dataset, self.rank, self.world_size, self.shuffle_buffer, self.shuffle_seed, self.shuffle, self.epoch
        )
        for example in dataset:
            chunks = self._process(example)
            for i, chunk in enumerate(chunks):
                yield chunk, i == len(chunks) - 1

    def _process(self, example: dict[str, Any]) -> list[dict[str, torch.Tensor]]:
        """The document's chunks (none for an empty one)."""
        text = example.get(self.text_field, "")
        if not text:
            return []
        ids = list(self.tokenizer(text, add_special_tokens=True)["input_ids"])
        if self.eos_id is not None and (not ids or ids[-1] != self.eos_id):
            ids.append(self.eos_id)
        ids = torch.tensor(ids, dtype=torch.long)
        chunks = []
        floor = min(self.MIN_CHUNK, self.max_seq_length)
        for start in range(0, ids.numel(), self.max_seq_length):
            chunk = ids[start : start + self.max_seq_length]
            if chunk.numel() < self.MIN_CHUNK and start > 0:
                if self.eos_id is None:
                    break
                if chunk.numel() < floor:  # keep the document's end: overlap the previous chunk
                    chunk = ids[ids.numel() - floor :]
            # Pretraining: loss on ALL tokens (standard causal LM)
            chunks.append({"input_ids": chunk, "attention_mask": torch.ones_like(chunk), "labels": chunk.clone()})
        return chunks


# ══════════════════════════════════════════════════════════════════════════════
# MULTI-DATASET MIXING
# ══════════════════════════════════════════════════════════════════════════════


WEIGHT_UNITS = ("sequences", "tokens", "rows")


def _source_active_workers(stage, workers: int) -> int:
    """How many DataLoader workers will actually receive rows from `stage`.

    HF streaming IterableDatasets assign shards to workers 0..min(workers, rank_shards)-1
    and stop surplus workers with 0 rows. Dividing MixedDataset's epoch_draws across all
    `workers` when a source has fewer shards than workers silently drops the idle workers'
    share of the epoch.
    """
    if workers <= 1:
        return 1
    cur = stage
    while cur is not None:
        if hasattr(cur, "dataset"):
            ds = cur.dataset
            if _is_streaming(ds):
                n_shards = getattr(ds, "num_shards", None) or getattr(ds, "n_shards", None)
                if n_shards is not None and n_shards > 0:
                    ws = getattr(cur, "world_size", 1) or 1
                    rank = getattr(cur, "rank", 0) or 0
                    if ws > 1:
                        rank_shards = max(1, n_shards // ws + (1 if rank < (n_shards % ws) else 0))
                    else:
                        rank_shards = n_shards
                    return max(1, min(workers, rank_shards))
            return workers
        cur = getattr(cur, "base", None)
    return workers


class MixedDataset(_Epochs, IterableDataset):
    """Weighted interleaving of multiple datasets: each training sequence comes from source i
    with a probability set by its weight.

    weight_unit says what the weights are shares of:
      * "sequences" (the default): of the training sequences. The probability of source i is its
        weight, whatever the length of its sequences.
      * "tokens": of the tokens. The probability of source i is its weight divided by the mean
        length of its sequences, measured on the sequences it has given so far in this epoch, so
        a source of short sequences is drawn more often and the token shares follow the weights.
      * "rows": of the rows of the data. The probability is the weight times the mean number of
        sequences a row of the source gives (a raw-text document split into chunks gives
        several): with weights equal to the sources' row counts the mix is one shuffled
        concatenation of the sources.
    Until a source has given a sequence (tokens) or finished a row (rows), its factor is the mean
    of the other sources' (1 when none is known).

    An epoch is `epoch_draws` rows per rank (split across DataLoader workers): as many as the
    sources hold together (data.mix_epoch "total"). A row counts when its last sequence is drawn,
    so every chunk of a raw-text document is part of the epoch: one source of 10 documents of 3
    chunks each gives 30 sequences, not 10. A source that runs out before the epoch ends starts
    a new pass in a new order (weighted above its share: upsampled); one weighted below its
    share contributes a fresh random subset every epoch. epoch_draws None (data.mix_epoch
    "first_exhausted", or sizes unknown): the epoch ends when a source runs out. `counted`
    (one flag per source, default all true): a source whose rows do not count towards
    epoch_draws is drawn alongside the others (pretraining replay next to the target data).

    A source that yields nothing at all is a misconfiguration and is dropped with a warning.
    Each source can be SFT (chat masking) or pretraining text (all-token loss).

    `rank` is the data-parallel rank the sources are sharded for. Every rank and every DataLoader
    worker draws its own sequence of sources (seed, epoch, rank, worker): with one shared sequence
    all of them would pick the same source at the same position, and a step's global batch would
    hold the source mix of a single micro-batch instead of averaging over ranks.
    """

    def __init__(
        self,
        sources: list[IterableDataset],
        weights: list[float],
        seed: int = 42,
        names: list[str] | None = None,
        epoch_draws: int | None = None,
        rank: int = 0,
        weight_unit: str = "sequences",
        counted: list[bool] | None = None,
    ):
        assert len(sources) == len(weights)
        assert all(w >= 0 for w in weights)
        if weight_unit not in WEIGHT_UNITS:
            raise ValueError(f"weight_unit must be one of {', '.join(WEIGHT_UNITS)}, got {weight_unit!r}.")
        total = sum(weights)
        self.sources = sources
        self.probs = [w / total for w in weights]
        self.seed = seed
        self.names = names or [f"source[{i}]" for i in range(len(sources))]
        self.epoch_draws = epoch_draws
        self.rank = rank
        self.weight_unit = weight_unit
        self.counted = list(counted) if counted is not None else [True] * len(sources)
        assert len(self.counted) == len(sources)

    def _restart(self, i: int, passes: int):
        """Source i's next pass, in its own order (a seed no epoch uses)."""
        stage = self.sources[i]
        if isinstance(stage, _Epochs):
            stage.set_epoch(self.epoch + 1_000_003 * passes)
        return _marked(stage)

    def __iter__(self):
        for sample, _ in self.iter_marked():
            yield sample

    def iter_marked(self):
        """(sample, ends_row) pairs (see _marked): a mix of mixes counts rows through both."""
        info = torch.utils.data.get_worker_info()
        workers, wid = (info.num_workers, info.id) if info is not None else (1, 0)
        # rank 0's first worker keeps seed + epoch (one process: the order it always had)
        stream = self.rank * workers + wid
        rng = random.Random(self.seed + self.epoch if stream == 0 else f"{self.seed}:{self.epoch}:{self.rank}:{wid}")
        n = len(self.sources)
        iterators = [_marked(s) for s in self.sources]
        active = list(range(n))
        yielded = [0] * n  # in the current pass
        passes = [0] * n
        # what the weight units are measured on (this epoch, this worker)
        sequences, tokens = [0] * n, [0] * n  # drawn from each source
        rows_done, row_sequences = [0] * n, [0] * n  # finished rows, and the sequences they gave
        if self.epoch_draws is None:
            draws = None
        else:
            counted_sources = [s for s, c in zip(self.sources, self.counted) if c] or self.sources
            # Use min across sources so every active worker receives rows from every source
            # (preserving both the total epoch row count and the configured mix weights).
            active_workers = min(_source_active_workers(s, workers) for s in counted_sources)
            if wid >= active_workers:
                draws = 0
            else:
                draws = self.epoch_draws // active_workers + (wid < self.epoch_draws % active_workers)

        def factor(i: int) -> float | None:
            if self.weight_unit == "tokens":
                return sequences[i] / tokens[i] if tokens[i] else None
            return row_sequences[i] / rows_done[i] if rows_done[i] else None

        def probabilities() -> list[float]:
            if self.weight_unit == "sequences":
                return [self.probs[i] for i in active]
            factors = [factor(i) for i in active]
            known = [f for f in factors if f is not None]
            default = sum(known) / len(known) if known else 1.0
            return [self.probs[i] * (default if f is None else f) for i, f in zip(active, factors)]

        try:
            while active and (draws is None or draws > 0):
                idx = rng.choices(active, weights=probabilities(), k=1)[0]
                try:
                    item, ends_row = next(iterators[idx])
                except StopIteration:
                    if yielded[idx] == 0:
                        # A source that produced NOTHING is a misconfiguration (wrong
                        # field/format/split, empty file), not an epoch boundary. Drop it
                        # loudly and keep training on the rest.
                        logger.warning(
                            "Data source '%s' yielded 0 usable examples — dropping it from the "
                            "mix. Check its messages/text field, format and split.",
                            self.names[idx],
                        )
                        active.remove(idx)
                        if draws is not None and not any(self.counted[i] for i in active):
                            # nothing left whose rows count towards the epoch: it would never end
                            logger.warning(
                                "No data source that counts towards the epoch is left in the mix (the target "
                                "data yielded nothing): ending the epoch."
                            )
                            break
                        continue
                    if draws is None:
                        break  # first_exhausted: a non-empty source ran out → epoch boundary
                    passes[idx] += 1
                    yielded[idx] = 0
                    iterators[idx] = self._restart(idx, passes[idx])
                    continue
                yielded[idx] += 1
                sequences[idx] += 1
                if self.weight_unit == "tokens":
                    tokens[idx] += int(item["input_ids"].numel())
                if ends_row:
                    rows_done[idx] += 1
                    row_sequences[idx] = sequences[idx]
                    if draws is not None and self.counted[idx]:
                        draws -= 1
                yield item, ends_row
        finally:
            for i, stage in enumerate(self.sources):  # the next epoch starts from set_epoch's order
                if passes[i] and isinstance(stage, _Epochs):
                    stage.set_epoch(self.epoch)


# ══════════════════════════════════════════════════════════════════════════════
# PACKING
# ══════════════════════════════════════════════════════════════════════════════


class PackedDataset(_Epochs, IterableDataset):
    """Packs whole conversations into blocks of at most max_len tokens.

    Documents are never split: a conversation cut across two blocks would train its
    tail without the prompt it answers. Blocks carry `position_ids` that restart at 0
    for every document, which is what keeps documents apart in the forward pass (see
    palingenesis.packing).

    sort_buffer > 0: first-fit-decreasing bin packing over a buffer of that many
    documents (longest first, each into the first open block with room). Blocks that
    are not full stay open across buffers, so the fill rate stays high without a
    large buffer; at most `max_open` blocks are kept, the fullest emitted first.
    sort_buffer == 0: next-fit in arrival order (a block is emitted when the next
    document does not fit).

    Output per block (trailing blocks may be shorter than max_len; the collator pads):
      - input_ids, labels (and loss_weights, observation_mask, when present): the documents concatenated
      - attention_mask: all ones
      - position_ids: restart at 0 at each document
    """

    def __init__(
        self, base: IterableDataset, max_len: int, eos_id: int = 0, sort_buffer: int = 256, max_open: int = 64
    ):
        self.base = base
        self.max_len = max_len
        self.eos_id = eos_id  # unused; kept for call-site compatibility
        self.sort_buffer = sort_buffer
        self.max_open = max(1, max_open)

    def __iter__(self):
        if self.sort_buffer > 0:
            yield from self._bin_packing()
        else:
            yield from self._next_fit()

    def _doc(self, ex: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Oversized documents are cut to max_len (the chat pipeline already keeps whole
        # turns within max_seq_length; this only guards other sources).
        keys = ["input_ids", "labels"] + [
            k
            for k in ("loss_weights", OBSERVATION_FIELD, "source_ids", "repeat_targets", "stop_targets", POSITION_FIELD)
            if k in ex
        ]
        doc = {k: ex[k][: self.max_len] for k in keys}
        pixels = {k: ex[k] for k in PIXEL_FIELDS if k in ex}
        if pixels and ex["input_ids"].numel() > self.max_len:
            raise MultimodalError(
                f"a document with images has {ex['input_ids'].numel()} tokens, more than the packed block "
                f"({self.max_len}): it cannot be cut without cutting an image"
            )
        return {**doc, **pixels}

    @staticmethod
    def _block(docs: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        if any("loss_weights" in d for d in docs):
            # only conversations with several trained turns carry weights (data.turn_scaling): the others weigh 1
            # per trained token, as in the collator
            docs = [
                d if "loss_weights" in d else {**d, "loss_weights": (d["labels"] != IGNORE_INDEX).float()} for d in docs
            ]
        if any(OBSERVATION_FIELD in d for d in docs):  # data.include_observations: none in the other documents
            docs = [
                d
                if OBSERVATION_FIELD in d
                else {**d, OBSERVATION_FIELD: torch.zeros_like(d["labels"], dtype=torch.bool)}
                for d in docs
            ]
        for k in ("repeat_targets", "stop_targets"):  # unlikelihood targets: none in the documents without them
            if any(k in d for d in docs):
                docs = [d if k in d else {**d, k: torch.full_like(d["labels"], IGNORE_INDEX)} for d in docs]
        multimodal = any(POSITION_FIELD in d for d in docs)
        block = {k: torch.cat([d[k] for d in docs]) for k in docs[0] if k not in PIXEL_FIELDS and k != POSITION_FIELD}
        if multimodal:
            # Every document keeps the positions it has on its own (text documents: 0, 1, 2, ... on the
            # three axes) and its images follow in document order, the order of their placeholders.
            block[POSITION_FIELD] = torch.cat(
                [
                    d[POSITION_FIELD]
                    if POSITION_FIELD in d
                    else torch.arange(d["input_ids"].numel())[:, None].expand(-1, 3)
                    for d in docs
                ]
            )
            for k in PIXEL_FIELDS:
                parts = [d[k] for d in docs if k in d]
                if parts:
                    block[k] = torch.cat(parts)
        n = block["input_ids"].numel()
        block["attention_mask"] = torch.ones(n, dtype=torch.long)
        block["position_ids"] = torch.cat([torch.arange(d["input_ids"].numel()) for d in docs])
        return block

    def _next_fit(self):
        docs: list[dict[str, torch.Tensor]] = []
        used = 0
        for ex in self.base:
            doc = self._doc(ex)
            n = doc["input_ids"].numel()
            if docs and used + n > self.max_len:
                yield self._block(docs)
                docs, used = [], 0
            docs.append(doc)
            used += n
        if docs:
            yield self._block(docs)

    def _bin_packing(self):
        open_bins: list[tuple[int, list[dict[str, torch.Tensor]]]] = []  # (tokens used, docs)
        buffer: list[dict[str, torch.Tensor]] = []

        def flush():
            buffer.sort(key=lambda d: d["input_ids"].numel(), reverse=True)
            for doc in buffer:
                n = doc["input_ids"].numel()
                for i, (used, docs) in enumerate(open_bins):
                    if used + n <= self.max_len:
                        docs.append(doc)
                        open_bins[i] = (used + n, docs)
                        break
                else:
                    open_bins.append((n, [doc]))
            buffer.clear()
            full = [docs for used, docs in open_bins if used == self.max_len]
            open_bins[:] = [(used, docs) for used, docs in open_bins if used < self.max_len]
            open_bins.sort(key=lambda b: b[0], reverse=True)
            while len(open_bins) > self.max_open:
                full.append(open_bins.pop(0)[1])
            return full

        for ex in self.base:
            buffer.append(self._doc(ex))
            if len(buffer) >= self.sort_buffer:
                for docs in flush():
                    yield self._block(docs)
        for docs in flush():
            yield self._block(docs)
        for _, docs in open_bins:
            yield self._block(docs)


# ══════════════════════════════════════════════════════════════════════════════
# COLLATION + BUILDER
# ══════════════════════════════════════════════════════════════════════════════


class LengthGroupedDataset(_Epochs, IterableDataset):
    """Reorder a sample stream so samples in the same batch have similar lengths.

    Without packing, `_collate_fn` pads every batch to its longest sample. With
    randomly-shuffled chat data (a few 4K-token samples among many short ones),
    that means MOST of the forward/backward FLOPs are spent on pad tokens.

    This buffers `buffer_size` samples, sorts them by length, cuts the sorted
    buffer into consecutive groups of `batch_size`, shuffles the group ORDER
    (so short/long batches interleave randomly), and yields group by group.
    The downstream DataLoader (same batch_size, aligned stream) reassembles
    exactly those groups, so per-batch padding drops to the within-group
    length spread — typically near zero after sorting.

    Sample-level randomness comes from the upstream shuffle; within a buffer
    only ORDER is affected, never which samples are seen.
    """

    def __init__(self, dataset: IterableDataset, batch_size: int, buffer_size: int = 512, seed: int = 42):
        self.dataset = dataset
        self.batch_size = batch_size
        # Align buffer to batch_size so group boundaries match DataLoader batches
        self.buffer_size = max(buffer_size - buffer_size % batch_size, batch_size)
        self.seed = seed

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        buf: list[dict[str, torch.Tensor]] = []
        for sample in self.dataset:
            buf.append(sample)
            if len(buf) >= self.buffer_size:
                yield from self._drain(buf, rng)
                buf = []
        if buf:
            yield from self._drain(buf, rng)

    def _drain(self, buf: list[dict[str, torch.Tensor]], rng: random.Random):
        buf.sort(key=lambda s: s["input_ids"].size(0))
        groups = [buf[i : i + self.batch_size] for i in range(0, len(buf), self.batch_size)]
        # A partial group only exists in the final buffer; keep it LAST so it
        # can't shift the batch alignment of full groups (drop_last eats it).
        full = [g for g in groups if len(g) == self.batch_size]
        partial = [g for g in groups if len(g) < self.batch_size]
        rng.shuffle(full)
        for g in full + partial:
            yield from g


def _collate_fn(batch: list[dict[str, torch.Tensor]], pad_id: int, pad_to_multiple: int = 1) -> dict[str, torch.Tensor]:
    """Pad to longest in batch (rounded up to pad_to_multiple).

    pad_to_multiple > 1 keeps shapes tensor-core aligned and drastically cuts
    the number of distinct shapes torch.compile sees (fewer recompiles).

    Packed rows (with position_ids): the padding gets positions 0, 1, 2, ..., i.e. it
    is one more document, attending only to itself, instead of one document per pad
    token. loss_weights (per-turn scaling, the observation loss) are padded with 0, observation_mask with False.
    """
    max_len = max(x["input_ids"].size(0) for x in batch)
    if pad_to_multiple > 1:
        max_len = ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
    has_positions = "position_ids" in batch[0]
    has_weights = any("loss_weights" in x for x in batch)
    has_observations = any(OBSERVATION_FIELD in x for x in batch)
    extra = [k for k in ("repeat_targets", "stop_targets") if any(k in x for x in batch)]
    # Off-policy distillation: source tags and teacher views, per token (-1 = none); a teacher's own
    # rendering is padded to its own length.
    per_token = [k for k in ("source_ids",) if any(k in x for x in batch)]
    per_token += sorted({k for x in batch for k in x if k.startswith("teacher_positions.")})
    teacher_inputs = sorted({k for x in batch for k in x if k.startswith("teacher_input_ids.")})
    out: dict[str, list[torch.Tensor]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for k in extra:
        out[k] = []
    if has_positions:
        out["position_ids"] = []
    if has_weights:
        out["loss_weights"] = []
    if has_observations:
        out[OBSERVATION_FIELD] = []

    for item in batch:
        n = item["input_ids"].size(0)
        pad_len = max_len - n
        out["input_ids"].append(torch.cat([item["input_ids"], torch.full((pad_len,), pad_id, dtype=torch.long)]))
        out["attention_mask"].append(torch.cat([item["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]))
        out["labels"].append(torch.cat([item["labels"], torch.full((pad_len,), IGNORE_INDEX, dtype=torch.long)]))
        if has_positions:
            out["position_ids"].append(torch.cat([item["position_ids"], torch.arange(pad_len, dtype=torch.long)]))
        if has_weights:
            weights = item.get("loss_weights")
            if weights is None:
                weights = (item["labels"] != IGNORE_INDEX).float()
            out["loss_weights"].append(torch.cat([weights.float(), torch.zeros(pad_len)]))
        if has_observations:
            observed = item.get(OBSERVATION_FIELD)
            observed = torch.zeros(n, dtype=torch.bool) if observed is None else observed.bool()
            out[OBSERVATION_FIELD].append(torch.cat([observed, torch.zeros(pad_len, dtype=torch.bool)]))
        for k in extra:  # unlikelihood targets (data.repeat_unlikelihood / stop_unlikelihood)
            t = item.get(k)
            if t is None:
                t = torch.full_like(item["labels"], IGNORE_INDEX)
            out[k].append(torch.cat([t, torch.full((pad_len,), IGNORE_INDEX, dtype=torch.long)]))

    result = {k: torch.stack(v) for k, v in out.items()}
    result.update(collate_images(batch, max_len))  # images: positions per token, pixels in row order
    for k in per_token:
        rows = [x[k] if k in x else torch.full_like(x["input_ids"], -1) for x in batch]
        result[k] = torch.stack([torch.cat([r, torch.full((max_len - r.size(0),), -1, dtype=r.dtype)]) for r in rows])
    for k in teacher_inputs:  # a row without a rendering of its own is scored on the student's tokens
        positions = "teacher_positions." + k[len("teacher_input_ids.") :]
        if positions not in result:
            raise ValueError(f"collate: {k} without {positions}")
        rows = [x[k] if k in x else x["input_ids"] for x in batch]
        width = max(r.size(0) for r in rows)
        if pad_to_multiple > 1:
            width = ((width + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
        result[k] = torch.stack([torch.cat([r, torch.full((width - r.size(0),), pad_id, dtype=r.dtype)]) for r in rows])
    return result


# Keep backward-compatible name
collate_fn = _collate_fn


def mixture_plan(config: DataConfig, world_size: int, dataset=None) -> tuple[list[float], list, int | None]:
    """(weights, rows per source, rows per rank per epoch or None) of data.sources, or
    of the single dataset when there are none (one weight 1.0).

    A source without a weight gets its share of all rows; explicit weights are relative on
    the same scale (mix_weight_unit says what they are shares of). The epoch (data.mix_epoch
    "total") is as many rows as the sources hold together, a raw-text document counting once
    with all its chunks; None when that is first_exhausted, or a size is unknown."""
    from palingenesis import data_size

    if not config.sources:
        rows = [data_size.count_rows(str(config.dataset), config.dataset_split, dataset)]
        return [1.0], rows, None
    rows = [data_size.count_rows(src["dataset"], src.get("split", "train")) for src in config.sources]
    known = sum(r for r in rows if r)
    weights = []
    for src, n in zip(config.sources, rows):
        if src.get("weight") is not None:
            weights.append(float(src["weight"]))
        elif n is None:
            raise ValueError(f"data source {src['dataset']} has no weight and its size is unknown: give it a weight")
        else:
            weights.append(n / known)
    if config.mix_epoch == "first_exhausted" or any(n is None for n in rows):
        return weights, rows, None
    return weights, rows, math.ceil(sum(rows) / world_size)


def mix_weight_unit(config: DataConfig) -> str:
    """What the weights of data.sources are shares of (MixedDataset.weight_unit).

    No source has a weight: "rows". Every source then weighs its share of the rows, and the mix
    is one shuffled concatenation of the sources, the chunks of long raw-text documents
    included. Otherwise data.mix_weights: "sequences" (the default) or "tokens"."""
    if not any(src.get("weight") is not None for src in config.sources):
        return "rows"
    return getattr(config, "mix_weights", "sequences")


def _log_mixture(
    names: list[str], weights: list[float], rows: list, draws: int | None, world_size: int, unit: str = "sequences"
) -> None:
    total = sum(weights)
    for name, w, n in zip(names, weights, rows):
        share = w / total
        if draws is not None and n and unit != "tokens":
            # exact for rows; for sequences, when every row gives one sequence (chat data)
            passes = share * draws * world_size / n
            note = "upsampled" if passes > 1.05 else "subsampled" if passes < 0.95 else "one pass"
            logger.info(f"  mix {name}: {share:.1%} of {unit}, {n:,} rows, {passes:.2f} passes/epoch ({note})")
        else:
            logger.info(f"  mix {name}: {share:.1%} of {unit}, {n if n is not None else 'unknown'} rows")
    if draws is None:
        logger.info("  mix epoch: ends when a source runs out (data.mix_epoch first_exhausted, or sizes unknown)")
    else:
        logger.info(
            f"  mix epoch: {draws * world_size:,} rows (the sources' rows together; a raw-text document counts "
            "once, with all its chunks)"
        )


def source_name(src: dict, index: int) -> str:
    return str(src.get("name", src.get("dataset", f"source[{index}]")))


def source_stage(
    raw,
    tokenizer: PreTrainedTokenizerBase,
    config: DataConfig,
    src: dict | None,
    rank: int,
    world_size: int,
    shuffle_buffer: int = 0,
    shuffle: bool = False,
    teacher_views: list | None = None,
) -> "ChatDataset | PretrainDataset":
    """The per-row stage of one data source: `src` is a data.sources entry (its options
    override the config's), None for the single data.dataset. The training pipeline and the
    size estimate (data_size) both build their stages here.

    teacher_views: [(distill.views.TeacherView, teacher tokenizer, teacher max length)]: chat rows
    also get each teacher's rendering (off-policy context distillation); pretraining text has none."""
    src = src or {}
    mode = src.get("mode", "sft")
    if mode == "pretrain":
        return PretrainDataset(
            raw,
            tokenizer,
            config.max_seq_length,
            text_field=src.get("text_field", "text"),
            rank=rank,
            world_size=world_size,
            shuffle_buffer=shuffle_buffer,
            shuffle_seed=config.seed,
            shuffle=shuffle,
            append_eos=src.get("append_eos", True),
        )
    if mode != "sft":
        raise ValueError(f"Unknown data mode: {mode}. Use 'sft' or 'pretrain'.")
    # masking rules shared by the student's rendering and any teacher view's
    masking = dict(
        messages_field=src.get("messages_field", config.messages_field if not src else "messages"),
        include_observations=config.include_observations,
        observation_weight=getattr(config, "observation_weight", 0.05),
        observation_normalization=getattr(config, "observation_normalization", "conversation"),
        train_on_reasoning=getattr(config, "train_on_reasoning", True),
        last_turn_only=src.get("last_turn_only", getattr(config, "last_turn_only", False)),
        tools_field=src.get("tools_field", config.tools_field),
        think_tags=src.get("think_tags", getattr(config, "think_tags", None)),
        chat_template_kwargs={
            **(getattr(config, "chat_template_kwargs", None) or {}),
            **(src.get("chat_template_kwargs") or {}),
        },
    )
    views = [
        (view, ChatDataset(None, teacher_tok, teacher_max_len, **masking))
        for view, teacher_tok, teacher_max_len in teacher_views or []
    ]
    return ChatDataset(
        raw,
        tokenizer,
        config.max_seq_length,
        rank=rank,
        world_size=world_size,
        turn_scaling=config.turn_scaling,
        loop_recovery=getattr(config, "loop_recovery", 0.0),
        reasoning_loop_recovery=getattr(config, "reasoning_loop_recovery", 0.0),
        repeat_targets=getattr(config, "repeat_unlikelihood", 0.0) > 0 or getattr(config, "stop_unlikelihood", 0.0) > 0,
        shuffle_buffer=shuffle_buffer,
        shuffle_seed=config.seed,
        shuffle=shuffle,
        teacher_views=views,
        **masking,
    )


class SourceTagged(_Epochs, IterableDataset):
    """Adds `source_ids` (the data source's index, per token) to a source's samples, so that a teacher
    can be routed to the sources it supervises (off-policy distillation). Packing keeps the tags per
    document."""

    def __init__(self, base: IterableDataset, index: int):
        self.base = base
        self.index = index

    def __iter__(self):
        for sample, _ in self.iter_marked():
            yield sample

    def iter_marked(self):
        """The base stage's (sample, ends_row) pairs (see _marked), tagged."""
        for sample, ends_row in _marked(self.base):
            sample["source_ids"] = torch.full_like(sample["input_ids"], self.index)
            yield sample, ends_row


def estimate_pretokenized(cache_dir, world_size: int, batch_size: int):
    """A pre-tokenized cache holds the final training sequences: its parquet row count is exact."""
    import pyarrow.parquet as pq

    from palingenesis import data_size

    rows = pq.ParquetFile(Path(cache_dir) / PRETOK_DATA).metadata.num_rows
    per_rank = rows / world_size
    source = data_size.SourceEstimate("pre-tokenized cache", rows, 1.0, 1.0)
    return data_size.StepEstimate(int(per_rank // batch_size), per_rank, per_rank, 0.0, [source])


def estimate_run(
    config: DataConfig,
    tokenizer: PreTrainedTokenizerBase,
    world_size: int,
    batch_size: int,
    dataset=None,
    dataset_id: str | None = None,
):
    """The data_size estimate of this run's per-rank micro-batches per epoch, from row
    counts and a sample of rows through the real per-row stages (no pass over the data).
    `dataset` / `dataset_id`: what the single-dataset path trains on (a prepared dataset,
    say) instead of config.dataset."""
    from palingenesis import data_size

    k = data_size.sample_size()
    entries: list[tuple[str, str, str, dict | None, float, object]] = []  # name, id, split, src, weight, loaded
    loaded = dataset if dataset is not None and not data_size._is_streaming_obj(dataset) else None
    weights, _, draws = mixture_plan(config, world_size, loaded)
    if config.sources:
        for i, (src, weight) in enumerate(zip(config.sources, weights)):
            entries.append((source_name(src, i), src["dataset"], src.get("split", "train"), src, weight, None))
    else:
        dataset_id = str(dataset_id or config.dataset)
        entries.append((dataset_id, dataset_id, config.dataset_split, None, 1.0, loaded))
    sources = []
    for i, (name, dataset_id, split, src, weight, loaded) in enumerate(entries):
        rows = data_size.count_rows(dataset_id, split, loaded)
        population = data_size.census(dataset_id, split, loaded)
        per_row: list[list[int]] = []
        deadline = time.monotonic() + data_size.time_budget()

        def draw(r, dataset_id=dataset_id, split=split, i=i, loaded=loaded):
            return data_size.sample_rows(dataset_id, split, k, config.seed + i + 7919 * r, loaded)

        def evaluate(
            sample,
            name=name,
            rows=rows,
            weight=weight,
            population=population,
            src=src,
            per_row=per_row,
            deadline=deadline,
        ):
            est = data_size.measure_source(
                name,
                rows,
                weight,
                sample,
                population,
                lambda raw: source_stage(raw, tokenizer, config, src, 0, 1),
                per_row,
                deadline,
            )
            if est.examples_per_row == 0:  # nothing to measure (reported below): no more rounds
                return est, 0.0
            if config.packing:  # packed sequences follow the tokens a row yields
                return est, est.tokens_error / max(est.tokens_per_row, 1e-9)
            return est, est.examples_error / max(est.examples_per_row, 1e-9)

        # rounds of rows until this source's yield is known to data_size.target_error()
        _, (estimate, _) = data_size.sequential(draw, evaluate, population=rows, deadline=deadline)
        sources.append(estimate)
    if config.sources:  # the weights as shares of the training sequences (what the mix draws)
        unit = mix_weight_unit(config)
        for source in sources:
            source.weight = data_size.sequence_weight(source, unit)
    for source in sources:
        if source.examples_per_row == 0 and source.rows:
            logger.warning(
                "Data source %s: none of %d sampled rows gives a training example. Check its "
                "messages_field / text_field, format and split; it will be dropped from the mix.",
                source.name,
                min(k, source.rows),
            )
    epoch_rows = draws if config.sources else None  # None: one source, sized by its own rows
    if config.pretrain_replay_dataset:
        # replay mixes (1 - w) of the target with w of replay text: an epoch is one pass over
        # the target's rows plus the replay drawn alongside (data.mix_epoch "total")
        w = config.pretrain_replay_weight
        target = sum(t.weight for t in sources)
        for t in sources:
            t.weight *= (1.0 - w) / target
        target_rows = _target_rows(config, loaded)
        if config.mix_epoch == "total" and target_rows is not None and w < 1:
            epoch_rows = math.ceil(target_rows / world_size)
        replay_src = {"mode": "pretrain", "text_field": "text", "append_eos": False}
        sample = data_size.sample_rows(config.pretrain_replay_dataset, "train", k, config.seed + 97)
        replay = data_size.measure_source(
            f"replay:{config.pretrain_replay_dataset}",
            data_size.count_rows(config.pretrain_replay_dataset, "train"),
            w,
            sample,
            data_size.census(config.pretrain_replay_dataset, "train"),
            lambda raw: source_stage(raw, tokenizer, config, replay_src, 0, 1),
        )
        replay.counted = False  # drawn alongside: the epoch is counted on the target's rows
        sources.append(replay)
    return data_size.estimate_steps(
        sources,
        world_size,
        batch_size,
        config.packing,
        config.max_seq_length,
        seed=config.seed,
        epoch_rows=epoch_rows,
    )


def _target_rows(config: DataConfig, dataset=None) -> int | None:
    """Rows of the data replay is mixed into (data.sources together, or the one dataset)."""
    from palingenesis import data_size

    if config.sources:
        rows = [data_size.count_rows(src["dataset"], src.get("split", "train")) for src in config.sources]
        return None if any(n is None for n in rows) else sum(rows)
    loaded = dataset if dataset is not None and not isinstance(dataset, DataConfig) else None
    return data_size.count_rows(str(config.dataset), config.dataset_split, loaded)


def build_dataset(
    dataset_or_config,
    tokenizer: PreTrainedTokenizerBase,
    config: DataConfig,
    rank: int,
    world_size: int,
    batch_size: int,
    streaming_shuffle_buffer: int = 0,
    shuffle: bool = False,
    teacher_views: list | None = None,
    tag_sources: bool = False,
) -> IterableDataset:
    """Assemble the final training IterableDataset (everything the DataLoader wraps).
    `shuffle`: a pre-loaded map-style dataset gets a new random order every epoch.
    `teacher_views` (off-policy distillation, see source_stage) and `tag_sources` (samples carry
    `source_ids`, the index of their data.sources entry) are for the distillation trainer.

    Handles three cases:
    1. Pre-built dataset object (backward compat)
    2. Single dataset from config (config.dataset)
    3. Multiple datasets from config (config.sources)

    Also handles:
    4. Pretraining replay: auto-mixes generic data to prevent forgetting AND improve target task
       (arxiv:2603.04964, Stanford/Liang 2026)

    The returned stream yields per-sequence dicts (input_ids/attention_mask/labels,
    plus position_ids when packed) — i.e. tokenization, masking, mixing and packing
    are already applied.
    """
    # Determine the final IterableDataset
    if config.sources:
        # Multi-dataset mode: build each source and mix
        source_datasets = []
        names = []
        weights, rows, draws = mixture_plan(config, world_size)
        for src in config.sources:
            raw = _load_dataset_source(src["dataset"], src.get("split", "train"), streaming=config.streaming)
            # A new order every epoch, inside the dataset (see _shard_then_shuffle)
            stage = source_stage(
                raw,
                tokenizer,
                config,
                src,
                rank,
                world_size,
                shuffle_buffer=10_000 if config.streaming else 0,
                shuffle=not config.streaming,
                teacher_views=teacher_views,
            )
            source_datasets.append(SourceTagged(stage, len(names)) if tag_sources else stage)
            names.append(source_name(src, len(names)))
        unit = mix_weight_unit(config)
        if rank == 0:
            _log_mixture(names, weights, rows, draws, world_size, unit)
        final_ds: IterableDataset = MixedDataset(
            source_datasets, weights, seed=config.seed, names=names, epoch_draws=draws, rank=rank, weight_unit=unit
        )
    elif hasattr(dataset_or_config, "__iter__") and not isinstance(dataset_or_config, DataConfig):
        # Pre-loaded HF dataset object passed directly. The caller decides whether to
        # shuffle: curriculum-ordered prepared data must NOT be.
        final_ds = source_stage(
            dataset_or_config,
            tokenizer,
            config,
            None,
            rank,
            world_size,
            shuffle_buffer=streaming_shuffle_buffer,
            shuffle=shuffle,
            teacher_views=teacher_views,
        )
    else:
        # Single dataset from config
        raw = _load_dataset_source(config.dataset, config.dataset_split, config.streaming)
        final_ds = source_stage(
            raw,
            tokenizer,
            config,
            None,
            rank,
            world_size,
            shuffle_buffer=10_000 if config.streaming else 0,
            shuffle=not config.streaming,
            teacher_views=teacher_views,
        )

    # ── Pretraining Replay (arxiv:2603.04964) ─────────────────────────────────
    # Surprising finding: mixing generic pretraining data during SFT improves
    # the TARGET task (not just prevents forgetting). The replay data acts as
    # implicit regularization that keeps the model in a good optimization basin.
    if config.pretrain_replay_dataset:
        replay_raw = _load_dataset_source(config.pretrain_replay_dataset, "train", streaming=True)
        replay_ds = PretrainDataset(
            replay_raw,
            tokenizer,
            config.max_seq_length,
            text_field="text",
            rank=rank,
            world_size=world_size,
            shuffle_buffer=10_000,
            shuffle_seed=config.seed,
            append_eos=False,  # replay text is trained as it was before append_eos existed
        )
        # Mix: (1-w) * target_data + w * replay_data, per training sequence. An epoch is one pass
        # over the target (its rows; a raw-text document counts when its last chunk is drawn) plus
        # the replay sequences drawn alongside: about target sequences * w / (1 - w) of them.
        w = config.pretrain_replay_weight
        if tag_sources:  # replay text belongs to no data.sources entry
            replay_ds = SourceTagged(replay_ds, -1)
        target_rows = _target_rows(config, dataset_or_config)
        draws = None
        if config.mix_epoch == "total" and target_rows is not None and w < 1:
            draws = math.ceil(target_rows / world_size)
        final_ds = MixedDataset(
            [final_ds, replay_ds],
            [1.0 - w, w],
            seed=config.seed,
            names=["target_mix", f"replay:{config.pretrain_replay_dataset} (text_field='text')"],
            epoch_draws=draws,
            rank=rank,
            counted=[True, False],
        )

    # Optional packing
    if config.packing:
        final_ds = PackedDataset(final_ds, config.max_seq_length, tokenizer.eos_token_id or 0, sort_buffer=256)
    elif batch_size > 1 and getattr(config, "length_group_buffer", 512) > 0:
        # No packing → pad-to-longest batches. Group similar lengths so the
        # padding (= wasted FLOPs) collapses to the within-group spread.
        final_ds = LengthGroupedDataset(final_ds, batch_size, buffer_size=config.length_group_buffer, seed=config.seed)
        logger.info(
            f"Length-grouped batching: buffer={config.length_group_buffer} "
            f"(cuts pad-token compute; set data.length_group_buffer: 0 to disable)"
        )

    return final_ds


class _Collate:
    """collate_fn, then an optional transform of the collated batch (run in the DataLoader workers:
    e.g. distill.cache.CacheLookup reading a teacher's cached targets)."""

    def __init__(self, pad_id: int, transform=None):
        self.pad_id = pad_id
        self.transform = transform

    def __call__(self, batch):
        out = collate_fn(batch, self.pad_id, pad_to_multiple=64)
        return self.transform(out) if self.transform is not None else out


def _dataloader_from_dataset(
    final_ds: IterableDataset,
    tokenizer: PreTrainedTokenizerBase,
    num_workers: int,
    batch_size: int,
    batch_transform=None,
) -> DataLoader:
    from palingenesis.accelerator import should_pin_memory

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    return DataLoader(
        final_ds,
        batch_size=batch_size,
        collate_fn=_Collate(pad_id, batch_transform),
        num_workers=num_workers,
        pin_memory=should_pin_memory(),
        drop_last=True,
        prefetch_factor=2 if num_workers > 0 else None,
    )


def build_dataloader(
    dataset_or_config,
    tokenizer: PreTrainedTokenizerBase,
    config: DataConfig,
    rank: int,
    world_size: int,
    batch_size: int,
    streaming_shuffle_buffer: int = 0,
    shuffle: bool = False,
    teacher_views: list | None = None,
    tag_sources: bool = False,
    batch_transform=None,
) -> DataLoader:
    """Build the complete data pipeline (assemble the dataset, then wrap in a DataLoader).
    `batch_transform` runs on every collated batch, in the workers."""
    final_ds = build_dataset(
        dataset_or_config,
        tokenizer,
        config,
        rank,
        world_size,
        batch_size,
        streaming_shuffle_buffer=streaming_shuffle_buffer,
        shuffle=shuffle,
        teacher_views=teacher_views,
        tag_sources=tag_sources,
    )
    return _dataloader_from_dataset(final_ds, tokenizer, config.num_workers, batch_size, batch_transform)


# ══════════════════════════════════════════════════════════════════════════════
# PRE-TOKENIZED CACHE
# ══════════════════════════════════════════════════════════════════════════════
# Materialize the fully-assembled (tokenized → masked → mixed → packed) training
# stream to disk once, then on later runs load the tensors directly — skipping all
# per-step tokenization AND making the exact step count a cheap read. A fingerprint
# over every input that affects the tokens invalidates a stale cache automatically.
# Incompatible with dynamic-weight training (MSFT) and seq-len curriculum, which
# can't be baked into a static stream — those are rejected in Config.validate().

PRETOK_DATA = "train.parquet"
PRETOK_META = "pretokenized_meta.json"


def _fingerprint_payload(config, tokenizer) -> dict:
    """Everything that changes the materialized token stream (hashed by pretokenize_fingerprint)."""
    d = config.data

    def _src_sig(src: dict) -> dict:
        p = Path(src.get("dataset", ""))
        stat = None
        try:
            if p.is_dir():
                stat = [
                    [str(f.relative_to(p)), f.stat().st_size, f.stat().st_mtime_ns]
                    for f in sorted(p.rglob("*"))
                    if f.is_file()
                ]
            elif p.exists():
                st = p.stat()
                stat = [st.st_size, st.st_mtime_ns]
        except OSError:
            stat = None
        sig = {
            "dataset": src.get("dataset", ""),
            "split": src.get("split", "train"),
            "weight": src.get("weight"),
            "mode": src.get("mode", "sft"),
            "messages_field": src.get("messages_field", "messages"),
            "text_field": src.get("text_field", "text"),
            "last_turn_only": src.get("last_turn_only", getattr(d, "last_turn_only", False)),
            "think_tags": src.get("think_tags"),
            "chat_template_kwargs": src.get("chat_template_kwargs"),
            "stat": stat,
        }
        if src.get("tools_field") is not None:  # only when set: existing caches stay valid
            sig["tools_field"] = src["tools_field"]
        if sig["mode"] == "pretrain":
            sig["append_eos"] = src.get("append_eos", True)
        return sig

    if d.sources:
        sources_sig = [_src_sig(s) for s in d.sources]
    else:
        sources_sig = [_src_sig({"dataset": d.dataset, "split": d.dataset_split, "messages_field": d.messages_field})]

    payload = {
        "version": 1,
        "tokenizer": getattr(tokenizer, "name_or_path", ""),
        "chat_template": getattr(tokenizer, "chat_template", None),
        "vocab_size": getattr(tokenizer, "vocab_size", None),
        "eos_token_id": tokenizer.eos_token_id,
        "max_seq_length": d.max_seq_length,
        "packing": d.packing,
        "length_group_buffer": getattr(d, "length_group_buffer", 0),
        "train_on_reasoning": getattr(d, "train_on_reasoning", True),
        "think_tags": getattr(d, "think_tags", None),
        "chat_template_kwargs": getattr(d, "chat_template_kwargs", None),
        "turn_scaling": getattr(d, "turn_scaling", "uniform"),
        "include_observations": getattr(d, "include_observations", False),
        "seed": d.seed,
        "replay": [d.pretrain_replay_dataset, d.pretrain_replay_weight],
        "sources": sources_sig,
    }
    for knob in ("loop_recovery", "reasoning_loop_recovery"):  # only when set: existing caches stay valid
        if getattr(d, knob, 0.0):
            payload[knob] = getattr(d, knob)
    if getattr(d, "repeat_unlikelihood", 0.0) or getattr(d, "stop_unlikelihood", 0.0):
        payload["unlikelihood_targets"] = True
    if getattr(d, "tools_field", "tools") != "tools":  # the tools a row declares are rendered into its prompt
        payload["tools_field"] = d.tools_field
    if getattr(d, "mix_epoch", "total") != "total":  # how many examples an epoch of the mix draws
        payload["mix_epoch"] = d.mix_epoch
    if getattr(d, "mix_weights", "sequences") != "sequences":  # what the sources' weights are shares of
        payload["mix_weights"] = d.mix_weights
    if d.pretrain_replay_dataset or any(sig["mode"] == "pretrain" for sig in sources_sig):
        # raw text in the stream: how documents end, how they are cut into chunks and what an epoch of them is
        # (config.DATA_STREAM_VERSION). A cache written under another version holds another stream and is
        # rebuilt; caches of chat-only data are untouched.
        payload["data_stream"] = DATA_STREAM_VERSION
    if getattr(d, "turn_scaling", "uniform") != "uniform":
        # the cache stores the per-token loss weights: one written without them must be rebuilt, not read as uniform
        payload["loss_weights"] = True
    if getattr(d, "include_observations", False):  # the observation tokens' weights and mask are in the cache
        payload["observation_weight"] = getattr(d, "observation_weight", 0.05)
        payload["observation_normalization"] = getattr(d, "observation_normalization", "conversation")
    return payload


def _cached_fields(d) -> tuple[bool, bool]:
    """(loss_weights, observation_mask): the optional per-token columns a pre-tokenized cache of `d` holds."""
    observations = getattr(d, "include_observations", False)
    normalization = getattr(d, "observation_normalization", "conversation")
    weighted = observations and (normalization == "conversation" or getattr(d, "observation_weight", 0.05) != 1.0)
    turn_weights = getattr(d, "turn_scaling", "uniform") != "uniform"
    return turn_weights or weighted, observations and normalization == "conversation"


def pretokenize_fingerprint(config, tokenizer) -> str:
    """Stable SHA-256 over everything that changes the materialized token stream."""
    import hashlib
    import json as _json

    blob = _json.dumps(_fingerprint_payload(config, tokenizer), sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def pretokenized_cache_valid(cache_dir, fingerprint: str) -> tuple[bool, str]:
    """(is_valid, reason). Valid iff the cache files exist and the fingerprint matches."""
    import json as _json

    meta = Path(cache_dir) / PRETOK_META
    data = Path(cache_dir) / PRETOK_DATA
    if not meta.exists() or not data.exists():
        return False, "no cache found"
    try:
        m = _json.loads(meta.read_text())
    except Exception:
        return False, "unreadable cache metadata"
    if m.get("fingerprint") != fingerprint:
        return False, "config/data/tokenizer changed since cache was built"
    return True, "valid"


def materialize_pretokenized(final_ds_factory, cache_dir, fingerprint: str, config, tokenizer) -> int:
    """Iterate the assembled (masked/mixed/packed) stream once and write tensors to parquet.

    Writes ``{cache_dir}/train.parquet`` (columns: input_ids, attention_mask, labels,
    position_ids when packed, loss_weights under data.turn_scaling or the observation loss, and observation_mask
    under data.include_observations: null for a sequence without them) plus ``pretokenized_meta.json`` with the
    fingerprint and exact sequence count. Returns the number of sequences written.
    """
    import json as _json

    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (PRETOK_DATA + ".tmp")
    meta_path = out / PRETOK_META

    final_ds = final_ds_factory()
    writer: "pq.ParquetWriter | None" = None
    count = 0
    has_pos: bool | None = None
    has_weights, has_observations = _cached_fields(config.data)
    buf: dict[str, list] = {
        "input_ids": [],
        "attention_mask": [],
        "labels": [],
        "position_ids": [],
        "loss_weights": [],
        OBSERVATION_FIELD: [],
    }

    def _flush():
        nonlocal writer
        if not buf["input_ids"]:
            return
        cols = {
            "input_ids": buf["input_ids"],
            "attention_mask": buf["attention_mask"],
            "labels": buf["labels"],
        }
        if has_pos:
            cols["position_ids"] = buf["position_ids"]
        if has_weights:  # typed: a first chunk of rows without weights would otherwise fix the column as null
            cols["loss_weights"] = pa.array(buf["loss_weights"], type=pa.list_(pa.float32()))
        if has_observations:
            cols[OBSERVATION_FIELD] = pa.array(buf[OBSERVATION_FIELD], type=pa.list_(pa.bool_()))
        table = pa.table(cols)
        if writer is None:
            writer = pq.ParquetWriter(str(tmp), table.schema)
        writer.write_table(table)
        for v in buf.values():
            v.clear()

    start = shown = time.monotonic()
    try:
        for ex in final_ds:
            if time.monotonic() - shown >= 30:
                shown = time.monotonic()
                logger.info(f"startup: pre-tokenizing, {count:,} sequence(s) in {duration(shown - start)}")
            if has_pos is None:
                has_pos = "position_ids" in ex
            buf["input_ids"].append(ex["input_ids"].tolist())
            buf["attention_mask"].append(ex["attention_mask"].tolist())
            buf["labels"].append(ex["labels"].tolist())
            if has_pos:
                buf["position_ids"].append(ex["position_ids"].tolist())
            if has_weights:
                weights = ex.get("loss_weights")
                buf["loss_weights"].append(None if weights is None else weights.tolist())
            if has_observations:
                observed = ex.get(OBSERVATION_FIELD)
                buf[OBSERVATION_FIELD].append(None if observed is None else observed.tolist())
            count += 1
            if len(buf["input_ids"]) >= 1000:
                _flush()
        _flush()
    finally:
        if writer is not None:
            writer.close()

    if count == 0:
        raise ValueError(
            "Pre-tokenization produced 0 sequences — the data pipeline yielded nothing. "
            "Check the source paths/fields and masking settings."
        )

    tmp.replace(out / PRETOK_DATA)
    meta = {
        "fingerprint": fingerprint,
        "num_sequences": count,
        "max_seq_length": config.data.max_seq_length,
        "packing": config.data.packing,
        "has_position_ids": bool(has_pos),
        "has_loss_weights": has_weights,
        "has_observation_mask": has_observations,
    }
    meta_path.write_text(_json.dumps(meta, indent=2))
    return count


class PretokenizedDataset(_Epochs, IterableDataset):
    """Yields already-tokenized/packed tensors from a cached parquet, sharded by rank/worker:
    the cached order in the first epoch, a new one every later epoch (`shuffle`, seed + epoch).

    No tokenization, masking, mixing or packing — the cached rows are the final
    training sequences produced by an earlier ``materialize_pretokenized`` pass.
    """

    def __init__(self, dataset, rank: int = 0, world_size: int = 1, shuffle: bool = True, seed: int = 0):
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self):
        # epoch 0 is the cached order (already the materialized stream's); later epochs permute it
        shuffle = self.shuffle and self.epoch > 0
        dataset = _shard_then_shuffle(self.dataset, self.rank, self.world_size, 0, self.seed, shuffle, self.epoch)
        # Arrow -> tensors directly: decoding a row into Python lists first costs milliseconds per 4k-token sequence
        for ex in dataset.with_format("torch"):
            out = {k: ex[k].long() for k in ("input_ids", "attention_mask", "labels")}
            pos = ex.get("position_ids")
            if pos is not None:
                out["position_ids"] = pos.long()
            weights = ex.get("loss_weights")  # data.turn_scaling; null for a sequence without per-turn weights
            if weights is not None:
                out["loss_weights"] = weights.float()
            observed = ex.get(OBSERVATION_FIELD)  # data.include_observations; null without observation tokens
            if observed is not None:
                out[OBSERVATION_FIELD] = observed.bool()
            yield out


def build_pretokenized_dataloader(
    cache_dir, tokenizer, config: DataConfig, rank, world_size, batch_size, batch_transform=None
) -> DataLoader:
    """Load the cached pre-tokenized parquet and wrap it in a DataLoader (no re-tokenization).

    Packed caches are all-max-length (no padding), so length grouping is a no-op there.
    For non-packed caches we re-apply length-grouped batching (honoring
    ``length_group_buffer``) so the cache doesn't lose the pad-token throughput win.
    """
    from datasets import load_dataset

    data_file = Path(cache_dir) / PRETOK_DATA
    ds = load_dataset("parquet", data_files=str(data_file), split="train", streaming=False)
    final_ds: IterableDataset = PretokenizedDataset(ds, rank=rank, world_size=world_size, seed=config.seed)

    if not config.packing and batch_size > 1 and getattr(config, "length_group_buffer", 512) > 0:
        final_ds = LengthGroupedDataset(final_ds, batch_size, buffer_size=config.length_group_buffer, seed=config.seed)

    return _dataloader_from_dataset(final_ds, tokenizer, config.num_workers, batch_size, batch_transform)
