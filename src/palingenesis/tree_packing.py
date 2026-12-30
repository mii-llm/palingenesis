"""Padding-free packing of many sequences into one forward row: end to end (varlen) or as a prefix tree.

A micro-batch of right-padded rows spends compute on padding, and every rollout of a group computes the
group's prompt again. Packing lays the sequences out in one row [1, N] instead:

  varlen  the sequences end to end, each attending only to itself: N = sum of their lengths, no padding.
  tree    the sequences folded into a prefix trie: a token that several sequences share with the same
          prefix (a group's prompt, a common system prompt, a conversation before its turns branch) is
          forwarded once. N = the trie's unique tokens.

Layout. The trie is compressed into segments: maximal runs of tokens with one predecessor and one
successor in the trie, ending where sequences branch or end. A segment's context is the path from the root
to it. Segments are laid out level by level (all roots, then their children, ...): every level is one
contiguous stretch of the row, which is what the recurrent layers need. Each token keeps its position in its
sequences (its depth in the trie) as position id, so rotary embeddings see what an unpacked forward sees.
varlen is the tree whose segments are all roots.

Layers.
  * softmax attention (palingenesis.seco's attention route, models configured for sdpa): each segment's
    queries attend to the K/V of its root-to-segment path, gathered by index, in one variable-length flash
    call; the causal mask is aligned bottom-right, so a query sees every ancestor and its own causal past.
    Without a flash kernel (CPU, fp32) an explicit [N, N] ancestor mask gives the same result (a reference
    path: memory grows with N^2). On a GPU in half precision there is no fallback: head dims the kernel does
    not take (above 256, not a multiple of 8, or query / key dims other than the value's) are refused.
    The gathered K/V (sum of the paths' lengths, about sequences x shared prefix) are transient per layer and
    bounded per micro-batch by plan's gather_budget.
  * Gated DeltaNet (Qwen3.5, Qwen3-Next): the short causal convolution reads each segment's last
    kernel-1 inputs from its ancestors; the chunked delta rule runs once per level over the level's segments
    (the layer's own kernel, variable-length), each segment starting from its parent's final state. The
    state's gradient flows back to the parent through autograd, so the gradients are exact.

Gradients reach every shared token from all the sequences that read it, as in the unpacked forward:
per-token log-probs and gradients equal the padded path's up to floating-point reordering.

The trie and the attention over gathered paths follow TRL's AsyncGRPOTrainer (TreeRow, tree_attention,
patch_tree_recurrent; Apache-2.0, https://github.com/huggingface/trl). The recurrent layers here reuse the
layer's own chunked kernel per tree level instead of TRL's dedicated Triton tree kernels.
"""

from __future__ import annotations

import collections
import logging
import threading
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

PACKED_KWARG = "pgs_packed"  # the forward keyword argument carrying a PackedRow down to the layers
PACKING_MODES = ("padded", "varlen", "tree")
_ATTENTION_LAYER_TYPES = {"full_attention", "attention"}
_RECURRENT_NAMES = ("linear_attn", "mamba", "ssm", "delta_net", "deltanet", "recurrent", "short_conv")
# Explicit-mask attention (no flash kernel) builds an [N, N] mask per layer: past this many tokens, warn once.
MATH_ATTENTION_WARN_TOKENS = 8192
# Forwarded tokens a shared run must save to become a segment of its own in the trainer's trees (PackedRow.build's
# min_saved). A tree level costs each Gated DeltaNet layer one more kernel call, forward and backward, and the
# attention a gathered path per segment, whatever the segments' sizes: on an A100, Qwen3.5-0.8B at 16k packed
# tokens, about 0.08 s per level and micro-batch, the time of ~1500 forwarded tokens. Runs that save less than a
# level costs are copied into their branches: a micro-batch that shares little then packs as a flat row (varlen).
TREE_MIN_SAVED = 2048


class PackingError(ValueError):
    """The model or the batch cannot be packed exactly."""


# ── the trie ───────────────────────────────────────────────────────────────────


class _Node:
    """A segment: the tokens sequences[seq][lo:hi], at positions lo..hi-1 of every sequence through it."""

    __slots__ = ("seq", "lo", "hi", "children", "parent", "index", "start", "copies")

    def __init__(self, seq: int, lo: int, hi: int, parent: _Node | None):
        self.seq, self.lo, self.hi, self.parent = seq, lo, hi, parent
        self.children: dict[int, _Node] = {}
        self.index = -1  # segment index in the layout
        self.start = -1  # first packed position
        self.copies = 1  # segments its tokens would be copied into if it were not a segment itself (layout)


def _common(a: np.ndarray, b: np.ndarray) -> int:
    """Length of the common prefix of two int arrays."""
    m = min(len(a), len(b))
    diff = np.flatnonzero(a[:m] != b[:m])
    return int(diff[0]) if diff.size else m


class _Trie:
    """A radix trie over token sequences (numpy int64 arrays), built incrementally."""

    def __init__(self, sequences: list[np.ndarray], share: bool = True, groups: list | None = None):
        self.sequences = sequences
        self.share = share
        # sharing only inside a group (a preference pair's two answers): each group is a trie of its own
        self.groups = groups if share else None
        # first token -> root (share; with groups: (group, first token) -> root); sequence index -> root (no sharing)
        self.roots: dict = {}
        self.unique = 0  # tokens in the trie
        # K/V rows the tree attention gathers: every segment's root-to-segment path, i.e. the sum of the segments'
        # end depths (PackedRow.gathered_tokens of the trie's layout)
        self.gathered = 0
        self.two_level = True  # True while every root-to-leaf path has at most 2 segments (Cascade-eligible)

    def match(self, seq: np.ndarray) -> int:
        """How many leading tokens of `seq` the trie already holds."""
        return self.probe(seq)[0]

    def _key(self, s: int | None, token: int):
        """A root's key: its first token, within the sequence's group when sharing stays inside groups."""
        return token if self.groups is None else (self.groups[s], token)

    def _probe_impl(self, seq: np.ndarray, s: int | None = None) -> tuple[int, int, bool]:
        """What inserting `seq` would cost: (match, added_gathered_rows, stays_two_level)."""
        if not self.share:
            return 0, len(seq), True
        pos, children, depth = 0, self.roots, 0
        while pos < len(seq):
            node = children.get(self._key(s, int(seq[pos])) if pos == 0 else int(seq[pos]))
            if node is None:
                return pos, len(seq), self.two_level and depth < 2
            tokens = self.sequences[node.seq][node.lo : node.hi]
            common = _common(tokens, seq[pos:])
            pos += common
            if common < len(tokens):
                if pos == len(seq):
                    return pos, 0, self.two_level
                stays_two = self.two_level and depth == 0 and not node.children
                return pos, len(seq) + pos, stays_two
            children = node.children
            depth += 1
        return pos, 0, self.two_level

    def probe(self, seq: np.ndarray, s: int | None = None) -> tuple[int, int]:
        """What inserting `seq` would cost: (the leading tokens the trie already holds, the K/V rows the insertion
        adds to `gathered`). The new tokens are len(seq) - match. A new segment gathers its whole path (len(seq)
        rows); when it leaves an existing segment midway, that segment is split and its upper part gathers its own
        path as well. `s` (tries with groups): the sequence's index, which names its group."""
        match, gathered, _ = self._probe_impl(seq, s)
        return match, gathered

    def insert(self, s: int) -> None:
        seq = self.sequences[s]
        if not self.share:
            self.roots[s] = _Node(s, 0, len(seq), None)
            self.unique += len(seq)
            self.gathered += len(seq)
            return
        pos, children, parent, depth = 0, self.roots, None, 0
        while pos < len(seq):
            key = self._key(s, int(seq[pos])) if pos == 0 else int(seq[pos])
            node = children.get(key)
            if node is None:
                children[key] = _Node(s, pos, len(seq), parent)
                self.unique += len(seq) - pos
                self.gathered += len(seq)
                if depth >= 2:
                    self.two_level = False
                return
            tokens = self.sequences[node.seq][node.lo : node.hi]
            common = _common(tokens, seq[pos:])
            if common == len(tokens):
                pos, children, parent, depth = pos + common, node.children, node, depth + 1
                continue
            if pos + common == len(seq):  # the sequence ends inside the segment: nothing new
                return
            # the sequence leaves the segment after `common` tokens: split it there
            if depth >= 1 or node.children:
                self.two_level = False
            upper = _Node(node.seq, node.lo, node.lo + common, parent)
            children[key] = upper
            node.lo += common
            node.parent = upper
            upper.children[int(self.sequences[node.seq][node.lo])] = node
            upper.children[int(seq[pos + common])] = _Node(s, pos + common, len(seq), upper)
            self.unique += len(seq) - pos - common
            self.gathered += upper.hi + len(seq)
            return

    def path(self, s: int) -> list[tuple[_Node, int]]:
        """The segments sequence s runs through, with how many of each segment's tokens it takes."""
        seq = self.sequences[s]
        if not self.share:
            node = self.roots[s]
            return [(node, len(seq))]
        out, pos, children = [], 0, self.roots
        while pos < len(seq):
            node = children[self._key(s, int(seq[pos])) if pos == 0 else int(seq[pos])]
            take = min(node.hi - node.lo, len(seq) - pos)
            out.append((node, take))
            pos += take
            children = node.children
        return out


# ── the packed row ─────────────────────────────────────────────────────────────


@dataclass
class _Level:
    lo: int  # packed token range of the level
    hi: int
    lengths: list[int]  # its segments' lengths, in order
    parent_slot: np.ndarray | None  # per segment: its parent's index within the previous level (None: roots)


class PackedRow:
    """Sequences packed into one row: what the forward needs, and where each sequence's tokens went.

    Build with PackedRow.build(sequences, share); `positions(i)` maps sequence i's token indices to packed
    positions (the hidden state at packed position p is the unpacked forward's at that token).

    A plain class on purpose: the row travels down the forward as a keyword argument, and FSDP2 rebuilds the
    dataclasses, lists and sets it finds in a forward's arguments (casting their tensors); the layers must see
    this very object."""

    def __init__(
        self,
        tokens: np.ndarray,
        position_ids: np.ndarray,
        seg_starts: np.ndarray,
        seg_parents: np.ndarray,
        paths: list[np.ndarray],
        levels: list[_Level],
        sequence_positions: list[np.ndarray],
    ):
        self.tokens = tokens  # [N] token ids
        self.position_ids = position_ids  # [N] each token's position in its sequences
        self.seg_starts = seg_starts  # [S + 1] segment boundaries in the row (level-major)
        self.seg_parents = seg_parents  # [S] parent segment, -1 for a root
        self.paths = paths  # per segment: packed positions of its root-to-segment path (its own last)
        self.levels = levels
        self.sequence_positions = sequence_positions  # per input sequence: packed position of each of its tokens
        self._device_cache: dict = {}
        self._cascade_meta = self._build_cascade_meta()
        # layers that served this row in the current forward (checked by the caller: packing must not be ignored)
        self.attention_layers: set = set()
        self.linear_layers: set = set()

    def _build_cascade_meta(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int, int] | None:
        """Precompute 2-level Cascade FlashAttention metadata when level-0 parent roots occupy contiguous
        [0 : n_parent_root_tokens] and level-1 leaves occupy [n_root_tokens : N] ordered by parent root."""
        if len(self.levels) != 2:
            return None
        s0 = len(self.levels[0].lengths)
        lvl1_parents = self.seg_parents[s0:]
        if len(lvl1_parents) == 0:
            return None
        if int(lvl1_parents[0]) != 0 or bool(np.any(np.diff(lvl1_parents) < 0)):
            return None
        r_parent = int(lvl1_parents[-1]) + 1
        if r_parent > s0:
            return None
        lvl1_lengths = np.diff(self.seg_starts[s0:])
        q_cross_lens = np.bincount(lvl1_parents, weights=lvl1_lengths, minlength=r_parent).astype(np.int64)
        if bool(np.any(q_cross_lens == 0)):
            return None
        cu_q_cross = np.concatenate([[0], np.cumsum(q_cross_lens)])
        cu_k_cross = self.seg_starts[: r_parent + 1]
        n_root_tokens = int(self.levels[0].hi)
        n_parent_root_tokens = int(self.seg_starts[r_parent])
        if n_parent_root_tokens <= 0 or n_root_tokens >= self.num_tokens:
            return None
        max_seg = int(np.diff(self.seg_starts).max())
        max_q_cross = int(q_cross_lens.max())
        max_k_cross = int(np.diff(cu_k_cross).max())
        return (
            self.seg_starts,
            cu_q_cross,
            cu_k_cross,
            max_seg,
            max_q_cross,
            max_k_cross,
            n_root_tokens,
            n_parent_root_tokens,
        )

    def __repr__(self) -> str:
        return f"PackedRow(tokens={self.num_tokens}, segments={self.num_segments}, levels={len(self.levels)})"

    @classmethod
    def build(
        cls,
        sequences: list[list[int]] | list[np.ndarray],
        share: bool,
        min_saved: int = 0,
        groups: list | None = None,
    ) -> PackedRow:
        """`groups` (share): one key per sequence; sequences share a prefix only with those of their own group (each
        group a trie of its own, the tries side by side: a row of preference pairs has two levels, the pairs'
        shared prefixes and the answers below them). None: every sequence shares with every other.

        `min_saved` (share): a shared run of tokens becomes a segment of its own only when that saves at least
        this many forwarded tokens (its length x (the segments below that would each hold a copy - 1)); a run that
        saves less is copied into each branch instead. 0: the exact trie, every shared token forwarded once. Every segment boundary is a tree
        level for the recurrent layers and a gathered path for the attention, and their cost per level does not
        shrink with the segments: short shared runs (the first tokens rollouts happen to agree on, a chat template's
        opening tokens) cost more as levels than they save as tokens (TREE_MIN_SAVED)."""
        arrays = [np.asarray(s, dtype=np.int64) for s in sequences]
        if not arrays or any(len(a) == 0 for a in arrays):
            raise PackingError("packing needs at least one sequence, each of at least one token")
        if groups is not None and len(groups) != len(arrays):
            raise PackingError(f"packing: {len(groups)} group keys for {len(arrays)} sequences")
        trie = _Trie(arrays, share, groups)
        for i in range(len(arrays)):
            trie.insert(i)
        return cls._layout(trie, min_saved)

    @classmethod
    def _layout(cls, trie: _Trie, min_saved: int = 0) -> PackedRow:
        arrays = trie.sequences
        tokens, positions, starts, parents, paths, levels = [], [], [0], [], [], []
        cursor, index = 0, 0
        seg_lo: list[int] = []  # per segment: the depth of its first token (above its node's when runs were copied)
        # (node, depth its segment starts at or None for the node's own, parent segment), level by level
        frontier: list[tuple[_Node, int | None, int]] = [(root, None, -1) for root in trie.roots.values()]
        if min_saved > 0:  # bottom-up: how many segments a node's tokens are copied into when it is not one
            order, stack = [], list(trie.roots.values())
            while stack:
                node = stack.pop()
                order.append(node)
                stack.extend(node.children.values())
            for node in reversed(order):
                node.copies = sum(
                    1 if not c.children or (c.hi - c.lo) * (c.copies - 1) >= min_saved else c.copies
                    for c in node.children.values()
                )
        slot_of: dict[int, int] = {}
        while frontier:
            lo_level, lengths, slots, following, slot_next = cursor, [], [], [], {}
            level_nodes: list[tuple[_Node, int, int]] = []
            queue = collections.deque(frontier)
            while queue:
                node, start, parent = queue.popleft()
                lo = node.lo if start is None else start
                if node.children and min_saved > 0 and (node.hi - lo) * (node.copies - 1) < min_saved:
                    # not worth a segment: its tokens go into each branch's (same level, in place)
                    node.index = -1
                    queue.extendleft(reversed([(child, lo, parent) for child in node.children.values()]))
                    continue
                level_nodes.append((node, lo, parent))
            if not levels:
                # Level 0: place roots with children before childless roots so parent-roots occupy contiguous
                # [0 : N_0_parent] and level-1 leaves occupy [N_0 : N] grouped and ordered by parent 0..R_parent-1.
                level_nodes.sort(key=lambda item: 0 if item[0].children else 1)
            for node, lo, parent in level_nodes:
                node.index, node.start = index, cursor
                n = node.hi - lo
                tokens.append(arrays[node.seq][lo : node.hi])  # (the node's sequence runs through its ancestors)
                positions.append(np.arange(lo, node.hi, dtype=np.int64))
                own = np.arange(cursor, cursor + n, dtype=np.int64)
                parents.append(parent)
                if parent < 0:
                    paths.append(own)
                else:
                    paths.append(np.concatenate([paths[parent], own]))
                    slots.append(slot_of[parent])
                slot_next[index] = len(lengths)
                seg_lo.append(lo)
                following += [(child, None, index) for child in node.children.values()]
                cursor += n
                starts.append(cursor)
                lengths.append(n)
                index += 1
            levels.append(_Level(lo_level, cursor, lengths, np.asarray(slots, dtype=np.int64) if levels else None))
            frontier, slot_of = following, slot_next
        sequence_positions = []
        for s in range(len(arrays)):
            node = trie.path(s)[-1][0]
            while node.index < 0:  # the sequence ends in a run that was copied into the branches: read any copy
                node = next(iter(node.children.values()))
            chain, segment = [], node.index
            while segment >= 0:
                chain.append(segment)
                segment = parents[segment]
            end = len(arrays[s])
            parts = [
                np.arange(starts[g], starts[g] + min(end, seg_lo[g] + starts[g + 1] - starts[g]) - seg_lo[g])
                for g in reversed(chain)
            ]
            sequence_positions.append(np.concatenate(parts).astype(np.int64, copy=False))
        return cls(
            tokens=np.concatenate(tokens),
            position_ids=np.concatenate(positions),
            seg_starts=np.asarray(starts, dtype=np.int64),
            seg_parents=np.asarray(parents, dtype=np.int64),
            paths=paths,
            levels=levels,
            sequence_positions=sequence_positions,
        )

    # ---------------------------------------------------------------- sizes

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def num_segments(self) -> int:
        return len(self.seg_parents)

    @property
    def flat(self) -> bool:
        """Every segment a root (varlen, or a tree that shares nothing): no ancestors to read."""
        return len(self.levels) == 1

    @property
    def cascade_eligible(self) -> bool:
        """True when this row is a 2-level tree eligible for zero-gather Cascade FlashAttention."""
        return self._cascade_meta is not None

    def cascade_tensors(
        self, device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int, int]:
        """Device tensors for 2-level Cascade FlashAttention:
        (cu_seg, cu_q_cross, cu_k_cross, max_seg, max_q_cross, max_k_cross, n_root_tokens, n_parent_root_tokens)."""
        if self._cascade_meta is None:
            raise PackingError("cascade_tensors requires a 2-level cascade-eligible PackedRow")

        def make():
            _, cu_q_cross, cu_k_cross, max_seg, max_q_cross, max_k_cross, n_root, n_parent_root = self._cascade_meta
            return (
                self.cu_seqlens_q(device),
                torch.from_numpy(np.ascontiguousarray(cu_q_cross)).to(device, torch.int32),
                torch.from_numpy(np.ascontiguousarray(cu_k_cross)).to(device, torch.int32),
                max_seg,
                max_q_cross,
                max_k_cross,
                n_root,
                n_parent_root,
            )

        return self._cached("cascade", device, make)

    @property
    def gathered_tokens(self) -> int:
        """K/V rows the attention reads: every segment's whole path."""
        return int(sum(len(p) for p in self.paths))

    def positions(self, sequence: int) -> np.ndarray:
        return self.sequence_positions[sequence]

    def multiplicity(self) -> np.ndarray:
        """[N] how many of the input sequences hold each packed token (1 everywhere on a flat row): what a token
        counts for in statistics over the sequences' tokens (the MoE balancer's expert loads)."""
        return np.bincount(np.concatenate(self.sequence_positions), minlength=self.num_tokens)

    # ---------------------------------------------------------------- device tensors

    def _cached(self, key, device, make):
        full = (key, str(device))
        value = self._device_cache.get(full)
        if value is None:
            value = make()
            self._device_cache[full] = value
        return value

    def _tensor(self, key: str, array: np.ndarray, device, dtype=torch.long) -> torch.Tensor:
        return self._cached(key, device, lambda: torch.from_numpy(np.ascontiguousarray(array)).to(device, dtype))

    def forward_kwargs(self, device) -> dict:
        """input_ids [1, N], position_ids [1, N] and this row (PACKED_KWARG) for the model's forward (no
        cache: the row's tokens are not one sequence)."""
        return {
            "input_ids": self._tensor("tokens", self.tokens, device)[None],
            "position_ids": self._tensor("position_ids", self.position_ids, device)[None],
            "use_cache": False,
            PACKED_KWARG: self,
        }

    def cu_seqlens_q(self, device) -> torch.Tensor:
        return self._tensor("cu_q", self.seg_starts, device, torch.int32)

    def kv_index(self, device) -> torch.Tensor:
        return self._cached(
            "kv_index",
            device,
            lambda: torch.from_numpy(np.concatenate(self.paths)).to(device),
        )

    def cu_seqlens_k(self, device) -> torch.Tensor:
        lengths = np.asarray([len(p) for p in self.paths], dtype=np.int64)
        return self._tensor("cu_k", np.concatenate([[0], np.cumsum(lengths)]), device, torch.int32)

    def _chains(self) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, int, int]:
        """Decompose tree segments into edge-disjoint heavy root/branch-to-leaf chains for attention.

        Only recurrent layers need per-segment boundaries; FlashAttention can process each chain as a single
        varlen sequence (reading each chain's root-to-leaf K/V path ONCE instead of once per segment).
        On deep multi-turn agent trees where every turn forks, this halves gathered K/V rows, attention time,
        and peak memory while producing mathematically identical outputs and gradients (TRL #9230).
        """
        cached = getattr(self, "_chains_cache", None)
        if cached is not None:
            return cached
        n_seg = self.num_segments
        starts = self.seg_starts
        parents = self.seg_parents
        children: list[list[int]] = [[] for _ in range(n_seg)]
        roots: list[int] = []
        for s, p in enumerate(parents):
            pi = int(p)
            if pi < 0:
                roots.append(s)
            else:
                children[pi].append(s)
        # Heavy-path decomposition (parents[s] < s in BFS order, so reverse iteration is exact bottom-up)
        sub_depth = [0] * n_seg
        heavy = [-1] * n_seg
        for s in range(n_seg - 1, -1, -1):
            seg_len = int(starts[s + 1] - starts[s])
            best_c, best_d = -1, -1
            for c in children[s]:
                if sub_depth[c] > best_d:
                    best_d, best_c = sub_depth[c], c
            heavy[s] = best_c
            sub_depth[s] = seg_len + (best_d if best_c >= 0 else 0)

        heads = list(roots)
        for p in range(n_seg):
            h = heavy[p]
            for c in children[p]:
                if c != h:
                    heads.append(c)

        q_parts: list[np.ndarray] = []
        kv_parts: list[np.ndarray] = []
        q_lens: list[int] = []
        k_lens: list[int] = []
        for head in heads:
            cur = head
            last = head
            seg_tokens: list[np.ndarray] = []
            while cur >= 0:
                seg_tokens.append(np.arange(int(starts[cur]), int(starts[cur + 1]), dtype=np.int64))
                last = cur
                cur = heavy[cur]
            q_chain = seg_tokens[0] if len(seg_tokens) == 1 else np.concatenate(seg_tokens)
            kv_chain = self.paths[last]
            q_parts.append(q_chain)
            kv_parts.append(kv_chain)
            q_lens.append(len(q_chain))
            k_lens.append(len(kv_chain))

        q_idx_arr = np.concatenate(q_parts)
        is_identity = bool(np.array_equal(q_idx_arr, np.arange(self.num_tokens, dtype=np.int64)))
        kv_idx_arr = np.concatenate(kv_parts)
        cu_q = np.concatenate([[0], np.cumsum(q_lens, dtype=np.int64)])
        cu_k = np.concatenate([[0], np.cumsum(k_lens, dtype=np.int64)])
        result = (
            None if is_identity else q_idx_arr,
            kv_idx_arr,
            cu_q,
            cu_k,
            max(q_lens),
            max(k_lens),
        )
        self._chains_cache = result
        return result

    @property
    def chain_gathered_tokens(self) -> int:
        """K/V rows gathered by chain-decomposed tree attention (<= gathered_tokens; ~2x smaller on deep trees)."""
        return int(len(self._chains()[1]))

    def attention_chains(
        self, device
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Device tensors for chain-decomposed `TreeFlashAttention`: (q_index, kv_index, cu_q, cu_k, max_q, max_k)."""

        def make():
            q_idx, kv_idx, cu_q, cu_k, max_q, max_k = self._chains()
            return (
                None if q_idx is None else torch.from_numpy(q_idx).to(device),
                torch.from_numpy(kv_idx).to(device),
                torch.from_numpy(cu_q).to(device, torch.int32),
                torch.from_numpy(cu_k).to(device, torch.int32),
                max_q,
                max_k,
            )

        return self._cached("attn_chains", device, make)

    def max_seqlen_q(self) -> int:
        return int(np.diff(self.seg_starts).max())

    def max_seqlen_k(self) -> int:
        return max(len(p) for p in self.paths)

    def seq_idx(self, device) -> torch.Tensor:
        """[1, N] int32: the segment of each token (causal-conv1d's document index; flat rows)."""
        lengths = np.diff(self.seg_starts)
        return self._tensor("seq_idx", np.repeat(np.arange(len(lengths)), lengths)[None], device, torch.int32)

    def attention_mask(self, device) -> torch.Tensor:
        """[N, N] bool: token i may attend to token j (the reference path; N^2 memory)."""

        def make():
            n = self.num_tokens
            segment = np.repeat(np.arange(self.num_segments), np.diff(self.seg_starts))
            ancestor = np.zeros((self.num_segments, self.num_segments), dtype=bool)  # [s, a]: a strictly above s
            for s, parent in enumerate(self.seg_parents):
                if parent >= 0:
                    ancestor[s] = ancestor[parent]
                    ancestor[s, parent] = True
            idx = np.arange(n)
            same = (segment[:, None] == segment[None, :]) & (idx[None, :] <= idx[:, None])
            allowed = same | ancestor[segment[:, None], segment[None, :]]
            return torch.from_numpy(allowed).to(device)

        return self._cached("mask", device, make)

    def conv_index(self, width: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """For a causal convolution of `width` taps: indices into [x ; 0] (N + 1 columns) that put each
        segment's last width-1 ancestor inputs (zeros at the root) before its own tokens, and where the
        segments' own tokens land in that extended sequence."""

        def make():
            halo = width - 1
            n = self.num_tokens
            src, real = [], []
            cursor = 0
            for s in range(self.num_segments):
                lo, hi = int(self.seg_starts[s]), int(self.seg_starts[s + 1])
                parent = int(self.seg_parents[s])
                before = self.paths[parent][-halo:] if parent >= 0 and halo else np.empty(0, dtype=np.int64)
                if halo:
                    src.append(np.full(halo - len(before), n, dtype=np.int64))
                    src.append(before)
                src.append(np.arange(lo, hi, dtype=np.int64))
                real.append(np.arange(cursor + halo, cursor + halo + hi - lo, dtype=np.int64))
                cursor += halo + hi - lo
            return (
                torch.from_numpy(np.concatenate(src)).to(device),
                torch.from_numpy(np.concatenate(real)).to(device),
            )

        return self._cached(("conv", width), device, make)

    def level_tensors(self, device) -> list[tuple[int, int, torch.Tensor, torch.Tensor | None, list[int]]]:
        """Per level: token range, cu_seqlens of its segments (int32, level-relative), parent slots, lengths."""

        def make():
            out = []
            for level in self.levels:
                cu = np.concatenate([[0], np.cumsum(level.lengths)])
                slots = None if level.parent_slot is None else torch.from_numpy(level.parent_slot).to(device)
                out.append((level.lo, level.hi, torch.from_numpy(cu).to(device, torch.int32), slots, level.lengths))
            return out

        return self._cached("levels", device, make)

    def padded_level_index(self, level: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """For kernels without variable-length support: [S, L] indices into the level's tokens (+ one zero row
        at the end for padding) and the flat positions of the real tokens in the [S, L] layout."""

        def make():
            lengths = self.levels[level].lengths
            width = max(lengths)
            total = sum(lengths)
            index = np.full((len(lengths), width), total, dtype=np.int64)
            real = []
            cursor = 0
            for r, n in enumerate(lengths):
                index[r, :n] = np.arange(cursor, cursor + n)
                real.append(np.arange(r * width, r * width + n))
                cursor += n
            return torch.from_numpy(index).to(device), torch.from_numpy(np.concatenate(real)).to(device)

        return self._cached(("padded", level), device, make)

    def routing(self, recorded: list, shape) -> torch.Tensor:
        """MoE routing replay: [1, N, *shape] expert indices from each sequence's recorded routing, -1 where
        none. A token is forwarded once, so it can replay one routing only: sequences that share a position must
        have recorded the same experts for it, or PackingError (the engine routes every request by itself, and two
        requests with the same prefix need not agree; flat rows share nothing)."""
        out = np.full((self.num_tokens, *shape), -1, dtype=np.int64)
        filled = np.zeros(self.num_tokens, dtype=bool)
        for s, r in enumerate(recorded):
            if r is None or not len(r) or tuple(r.shape[1:]) != tuple(shape):
                continue
            pos = self.sequence_positions[s][: len(r)]
            values = np.asarray(r[: len(pos)]).astype(np.int64)
            seen = filled[pos]
            if seen.any() and not np.array_equal(out[pos[seen]], values[seen]):
                raise PackingError(
                    "routing replay on a prefix tree: sequences that share a prefix recorded different experts for "
                    "it, and the tree forwards a shared token once. Use train.packing varlen or padded with "
                    "rollout.routing_replay."
                )
            out[pos[~seen]] = values[~seen]
            filled[pos] = True
        return torch.from_numpy(out)[None]

    def begin_forward(self) -> None:
        self.attention_layers.clear()
        self.linear_layers.clear()


def pack(sequences: list[list[int]] | list[np.ndarray], share: bool, min_saved: int | None = None) -> PackedRow:
    """The packed row the trainer forwards: end to end (share False), or the prefix tree of the runs worth sharing
    (default TREE_MIN_SAVED, or a model-aware `min_saved` from PackingSupport)."""
    threshold = TREE_MIN_SAVED if min_saved is None else min_saved
    return PackedRow.build(sequences, share, min_saved=threshold if share else 0)


def group_cost(sequences: list[list[int]] | list[np.ndarray]) -> tuple[int, int]:
    """What one group costs a row whose groups share nothing with each other (pack_groups): (the tokens of its
    trie, the K/V rows its attention gathers). Both add up over a row's groups, so a micro-batch can be filled
    against a budget one group at a time."""
    trie = _Trie([np.asarray(s, dtype=np.int64) for s in sequences], share=True)
    for i in range(len(sequences)):
        trie.insert(i)
    return trie.unique, trie.gathered


def pack_groups(
    sequences: list[list[int]] | list[np.ndarray],
    groups: list,
    share: bool = True,
    min_saved: int | None = None,
) -> PackedRow:
    """The packed row of sequences that share prefixes only inside their group (preference pairs: the prompt of a
    pair's chosen and rejected answers, and whatever their answers start with in common, forwarded once). The exact
    trie of every group: the levels are those of one group's trie (two for pairs), whatever the number of groups,
    so the decision is taken for the row: when all its groups together save less than a tree level costs
    (`min_saved` or TREE_MIN_SAVED forwarded tokens per level below the roots), the row is laid out flat (varlen)."""
    threshold = TREE_MIN_SAVED if min_saved is None else min_saved
    if share:
        row = PackedRow.build(sequences, True, groups=groups)
        saved = sum(len(s) for s in sequences) - row.num_tokens
        if saved >= threshold * (len(row.levels) - 1):  # (one level: nothing below the roots to pay for)
            return row
    return PackedRow.build(sequences, False)


def pack_amortized(
    sequences: list[list[int]] | list[np.ndarray],
    share: bool = True,
    min_saved: int | None = None,
) -> PackedRow:
    """The packed row of sequences whose shared runs are short one by one and many together (GRPO / on-policy
    distillation: the prompts of a micro-batch's groups under their k completions). `pack` asks every shared run
    to save a tree level's cost by itself; here the levels are paid for by the row: the layout is the one with the
    lowest cost (forwarded tokens + `level_cost` per level below the roots) among the tries that keep the runs
    saving at least `level_cost`, a quarter of it, a sixteenth, ... forwarded tokens (shorter runs copied into
    their branches: the first tokens completions happen to agree on would each add a level). A row that no tree
    makes cheaper is laid out flat (varlen)."""
    level_cost = TREE_MIN_SAVED if min_saved is None else min_saved
    if share:
        arrays = [np.asarray(s, dtype=np.int64) for s in sequences]
        if not arrays or any(len(a) == 0 for a in arrays):
            raise PackingError("packing needs at least one sequence, each of at least one token")
        trie = _Trie(arrays, share=True)
        for i in range(len(arrays)):
            trie.insert(i)
        if level_cost <= 0:
            return PackedRow._layout(trie, 0)
        total = sum(len(a) for a in arrays)
        best, best_cost, threshold = None, total, level_cost
        while threshold >= 1:
            row = PackedRow._layout(trie, threshold)
            cost = row.num_tokens + level_cost * (len(row.levels) - 1)
            if cost < best_cost:
                best, best_cost = row, cost
            threshold //= 4
        if best is not None:
            return best
    return PackedRow.build(sequences, False)


def forward_packed(model: nn.Module, support: PackingSupport, row: PackedRow, device) -> torch.Tensor:
    """The final hidden states [1, N, H] of a packed row (FSDP-safe: palingenesis.logits.final_hidden_states).
    transformers builds no attention mask for it (seco.PACKED_VARLEN): the layers read the row's layout from the
    forward's keyword arguments, and every attention and Gated DeltaNet layer must have followed it (checked: one
    that did not would have mixed the sequences)."""
    from palingenesis.logits import final_hidden_states
    from palingenesis.seco import PACKED_VARLEN

    kwargs = row.forward_kwargs(device)
    row.begin_forward()
    token = PACKED_VARLEN.set(True)
    try:
        states = final_hidden_states(model, kwargs.pop("input_ids"), None, **kwargs)
    finally:
        PACKED_VARLEN.reset(token)
    support.check(row)
    return states


# ── planning micro-batches ─────────────────────────────────────────────────────


def _enforce_packed_budget(
    bin_indices: list[int],
    arrays: list[np.ndarray],
    groups: list,
    budget: int,
    min_saved: int,
) -> list[list[int]]:
    """Split `bin_indices` if un-sharing under `min_saved` pushes `pack_amortized(...).num_tokens` above `budget`.
    Guarantees every returned multi-sequence bin satisfies `row.num_tokens <= budget`."""
    if len(bin_indices) <= 1:
        return [bin_indices]
    row = pack_amortized([arrays[i] for i in bin_indices], share=True, min_saved=min_saved)
    if row.num_tokens <= budget:
        return [bin_indices]
    # Keep groups / shared-prefix families contiguous when splitting so prefix sharing is preserved where possible.
    clusters: dict[tuple, list[int]] = {}
    for idx in bin_indices:
        key = (groups[idx], int(arrays[idx][0]))
        clusters.setdefault(key, []).append(idx)
    cluster_list = list(clusters.values())
    if len(cluster_list) > 1:
        target = len(bin_indices) / 2
        best_k, best_diff, acc = 1, float("inf"), 0
        for k in range(1, len(cluster_list)):
            acc += len(cluster_list[k - 1])
            diff = abs(acc - target)
            if diff < best_diff:
                best_k, best_diff = k, diff
        left = [i for c in cluster_list[:best_k] for i in c]
        right = [i for c in cluster_list[best_k:] for i in c]
    else:
        mid = len(bin_indices) // 2
        left, right = bin_indices[:mid], bin_indices[mid:]
    return _enforce_packed_budget(left, arrays, groups, budget, min_saved) + _enforce_packed_budget(
        right, arrays, groups, budget, min_saved
    )


def plan(
    sequences: list[list[int]] | list[np.ndarray],
    groups: list,
    trained: list[int],
    budget: int,
    share: bool,
    gather_budget: int | None = None,
    min_saved: int = 0,
    cascade: bool = False,
) -> list[list[int]]:
    """Micro-batches (lists of sequence indices) of at most `budget` packed tokens and `budget` loss terms.

    varlen (share False): first-fit decreasing on the sequences' lengths.
    tree (share True): a group at a time, longest groups first; each sequence goes to the micro-batch whose trie
    already holds the longest prefix of it, among those it fits (its new tokens counted, not its length).
    A sequence longer than the budget gets a micro-batch of its own. When `min_saved > 0`, a post-layout check
    splits any bin whose `pack_amortized(..., min_saved=min_saved)` row exceeds `budget` due to un-shared nodes.

    `gather_budget` (tree): at most this many gathered K/V rows per micro-batch (None: no bound). When
    `cascade=True`, 2-level tries (served by zero-gather Cascade FlashAttention) are exempt from `gather_budget`
    so large-G groups are not unnecessarily split; 3+ level tries still honor `gather_budget`."""
    arrays = [np.asarray(s, dtype=np.int64) for s in sequences]
    if not share:
        order = sorted(range(len(arrays)), key=lambda i: len(arrays[i]), reverse=True)
        bins: list[list[int]] = []
        loads: list[int] = []
        for i in order:
            n = len(arrays[i])
            for b, load in enumerate(loads):
                if load + n <= budget:
                    bins[b].append(i)
                    loads[b] += n
                    break
            else:
                bins.append([i])
                loads.append(n)
        return bins
    by_group: dict = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    ordered = sorted(by_group.values(), key=lambda members: max(len(arrays[i]) for i in members), reverse=True)
    tries: list[_Trie] = []
    terms: list[int] = []
    bins = []
    for members in ordered:
        for i in sorted(members, key=lambda i: len(arrays[i]), reverse=True):
            best, best_match = -1, -1
            for b, trie in enumerate(tries):
                match, gathered, stays_two_level = trie._probe_impl(arrays[i])
                gather_ok = (
                    gather_budget is None
                    or (cascade and stays_two_level)
                    or trie.gathered + gathered <= gather_budget
                )
                if (
                    trie.unique + len(arrays[i]) - match <= budget
                    and terms[b] + trained[i] <= budget
                    and gather_ok
                    and match > best_match
                ):
                    best, best_match = b, match
            if best < 0:
                tries.append(_Trie(arrays, share=True))
                terms.append(0)
                bins.append([])
                best = len(tries) - 1
            tries[best].insert(i)
            terms[best] += trained[i]
            bins[best].append(i)
    if min_saved > 0:
        checked: list[list[int]] = []
        for b in bins:
            checked.extend(_enforce_packed_budget(b, arrays, groups, budget, min_saved))
        return checked
    return bins


# ── attention ──────────────────────────────────────────────────────────────────


FLASH_MAX_HEAD_DIM = 256  # FlashAttention-2's kernels are built for head dims up to 256, multiples of 8
BACKWARD_GATHER_ROWS = 65536  # gathered K/V gradient rows summed into the shared tokens per slice (fp32)


def _flash_shape_error(q_dim: int, k_dim: int, v_dim: int) -> str | None:
    """Why the variable-length flash kernel cannot take these head dims (None: it can)."""
    if not (q_dim == k_dim == v_dim):
        return (
            f"query / key / value head dims {q_dim} / {k_dim} / {v_dim} differ (the kernel takes one head dim, "
            "which rules out e.g. multi-head latent attention)"
        )
    if q_dim % 8 or q_dim > FLASH_MAX_HEAD_DIM:
        return f"head dim {q_dim} (the kernel takes multiples of 8 up to {FLASH_MAX_HEAD_DIM})"
    return None


def _flash_capable(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Whether the variable-length flash kernel runs these tensors: CUDA, half precision, head dims it takes. On
    CUDA in half precision (training under bf16 autocast) head dims it cannot take are refused (PackingError): the
    explicit [N, N] mask is a reference path for CPU and fp32, not something to fall back to silently at training
    sizes."""
    if not (q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)):
        return False
    error = _flash_shape_error(q.shape[-1], k.shape[-1], v.shape[-1])
    if error is not None:
        raise PackingError(
            f"packed attention needs the variable-length flash kernel on a GPU, which does not take {error}. "
            "Use train.packing padded."
        )
    return True


class TreeFlashAttention(torch.autograd.Function):
    """Variable-length flash attention of each tree chain's queries over its root-to-leaf K/V path, causal
    bottom-right. q [N, H, D], k / v [N, Hkv, D]. Saves the ungathered K/V (N rows, not the gathered paths)
    and gathers again in backward; K/V gradients of shared tokens are summed in fp32."""

    @staticmethod
    def forward(ctx, q, k, v, kv_index, cu_q, cu_k, max_q: int, max_k: int, scale: float, q_index=None):
        qg = q if q_index is None else q.index_select(0, q_index)
        kg, vg = k.index_select(0, kv_index), v.index_select(0, kv_index)
        out_g, lse, rng, unused, _ = torch.ops.aten._flash_attention_forward(
            qg, kg, vg, cu_q, cu_k, max_q, max_k, 0.0, True, False, scale=scale
        )
        del qg, kg, vg
        if q_index is None:
            out = out_g
        else:
            out = torch.empty_like(q)
            out.index_copy_(0, q_index, out_g)
        ctx.save_for_backward(q, k, v, out_g, lse, rng, unused, kv_index, cu_q, cu_k, q_index)
        ctx.max_q, ctx.max_k, ctx.scale = max_q, max_k, scale
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out_g, lse, rng, unused, kv_index, cu_q, cu_k, q_index = ctx.saved_tensors
        qg = q if q_index is None else q.index_select(0, q_index)
        dout_g = dout.contiguous() if q_index is None else dout.index_select(0, q_index).contiguous()
        kg, vg = k.index_select(0, kv_index), v.index_select(0, kv_index)
        dq_g, dkg, dvg = torch.ops.aten._flash_attention_backward(
            dout_g,
            qg,
            kg,
            vg,
            out_g,
            lse,
            cu_q,
            cu_k,
            ctx.max_q,
            ctx.max_k,
            0.0,
            True,
            rng,
            unused,
            scale=ctx.scale,
        )
        del qg, dout_g, kg, vg
        if q_index is None:
            dq = dq_g
        else:
            dq = torch.empty_like(q)
            dq.index_copy_(0, q_index, dq_g)
            del dq_g
        # shared tokens: the gradients of every chain through them, summed in fp32 a slice of gathered rows at a
        # time (an fp32 copy of all the gathered rows would double the backward's peak)
        dk = torch.zeros(k.shape, dtype=torch.float32, device=k.device)
        dv = torch.zeros(v.shape, dtype=torch.float32, device=v.device)
        for a in range(0, kv_index.shape[0], BACKWARD_GATHER_ROWS):
            index = kv_index[a : a + BACKWARD_GATHER_ROWS]
            dk.index_add_(0, index, dkg[a : a + BACKWARD_GATHER_ROWS].float())
            dv.index_add_(0, index, dvg[a : a + BACKWARD_GATHER_ROWS].float())
        return dq, dk.to(k.dtype), dv.to(v.dtype), None, None, None, None, None, None, None


def _cascade_flash_capable(row: PackedRow) -> bool:
    """Whether 2-level Cascade FlashAttention can run `row`: requires a 2-level cascade-eligible row and NVIDIA
    FlashAttention varlen LSE layout [H, total_q] (ROCm uses 3D [B, H, max_q] and falls back to TreeFlashAttention)."""
    return not torch.version.hip and row.cascade_eligible


class _CascadeTreeFlashAttention(torch.autograd.Function):
    """Split-prefix (Cascade) variable-length FlashAttention for 2-level prefix trees: ZERO K/V gather and ZERO
    atomic `index_add_` in backward.

    Layout invariant (guaranteed by `PackedRow._layout` + `cascade_tensors`):
      * Parent roots occupy contiguous `[0 : n_parent_root]` (childless roots in `[n_parent_root : n_root]`).
      * Leaves occupy contiguous `[n_root : N]`, grouped and ordered by parent root `0 .. R_parent - 1`.

    Forward:
      1. Causal self-attention on all segments `[0 : N]` (`cu_seg`). Roots `[0 : n_root]` are final.
      2. Non-causal cross-attention of leaves `q[n_root:]` against parent roots `k[:n_parent_root], v[:n_parent_root]`
         (`cu_q_cross`, `cu_k_cross`).
      3. Exact online LSE merge on `[n_root : N]` (without mutating `out_self`/`lse_self` in-place so selective
         activation checkpointing caches remain untouched).

    Backward:
      1. Causal self-attention backward on `[0 : N]` with `(out_merged, lse_merged)` -> `(dq, dk, dv)`.
      2. Non-causal cross-attention backward on leaves vs parent roots with `(dout[n_root:], out_merged[n_root:],
         lse_merged[:, n_root:].contiguous())` -> `(dq_c, dk_c, dv_c)` already reduced across all sibling leaves.
      3. Three contiguous in-place adds: `dq[n_root:] += dq_c`, `dk[:n_parent_root] += dk_c`, `dv[:n_parent_root] += dv_c`."""

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_seg,
        cu_q_cross,
        cu_k_cross,
        max_seg: int,
        max_q_cross: int,
        max_k_cross: int,
        n_root: int,
        n_parent_root: int,
        scale: float,
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        out_s, lse_s, rng_s, unused_s, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seg, cu_seg, max_seg, max_seg, 0.0, True, False, scale=scale
        )
        out_c, lse_c, rng_c, unused_c, _ = torch.ops.aten._flash_attention_forward(
            q[n_root:],
            k[:n_parent_root],
            v[:n_parent_root],
            cu_q_cross,
            cu_k_cross,
            max_q_cross,
            max_k_cross,
            0.0,
            False,
            False,
            scale=scale,
        )
        lse_s_leaf = lse_s[:, n_root:]  # [H, N_leaf] float32
        lse_leaf = torch.logaddexp(lse_s_leaf, lse_c)  # [H, N_leaf] float32
        w_s = torch.exp(lse_s_leaf - lse_leaf).transpose(0, 1).unsqueeze(-1)  # [N_leaf, H, 1]
        w_c = torch.exp(lse_c - lse_leaf).transpose(0, 1).unsqueeze(-1)  # [N_leaf, H, 1]
        out_leaf = (out_s[n_root:].float() * w_s + out_c.float() * w_c).to(q.dtype)
        out = torch.cat([out_s[:n_root], out_leaf], dim=0)
        lse = torch.cat([lse_s[:, :n_root], lse_leaf], dim=1)
        ctx.save_for_backward(
            q, k, v, out, lse, rng_s, unused_s, rng_c, unused_c, cu_seg, cu_q_cross, cu_k_cross
        )
        ctx.max_seg = max_seg
        ctx.max_q_cross = max_q_cross
        ctx.max_k_cross = max_k_cross
        ctx.n_root = n_root
        ctx.n_parent_root = n_parent_root
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, rng_s, unused_s, rng_c, unused_c, cu_seg, cu_q_cross, cu_k_cross = ctx.saved_tensors
        n_root = ctx.n_root
        n_parent_root = ctx.n_parent_root
        dout = dout.contiguous()
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            dout,
            q,
            k,
            v,
            out,
            lse,
            cu_seg,
            cu_seg,
            ctx.max_seg,
            ctx.max_seg,
            0.0,
            True,
            rng_s,
            unused_s,
            scale=ctx.scale,
        )
        dq_c, dk_c, dv_c = torch.ops.aten._flash_attention_backward(
            dout[n_root:],
            q[n_root:],
            k[:n_parent_root],
            v[:n_parent_root],
            out[n_root:],
            lse[:, n_root:].contiguous(),
            cu_q_cross,
            cu_k_cross,
            ctx.max_q_cross,
            ctx.max_k_cross,
            0.0,
            False,
            rng_c,
            unused_c,
            scale=ctx.scale,
        )
        dq[n_root:].add_(dq_c)
        dk[:n_parent_root].add_(dk_c)
        dv[:n_parent_root].add_(dv_c)
        return dq, dk, dv, None, None, None, None, None, None, None, None, None


def _varlen_math_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    causal: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact varlen attention forward in fp32/fp64 returning (out [N_q, H, D], lse [H, N_q])."""
    dtype = torch.promote_types(q.dtype, torch.float32)
    h, h_kv = q.shape[1], k.shape[1]
    groups = h // h_kv
    out = torch.empty_like(q)
    lse = torch.empty((h, q.shape[0]), dtype=dtype, device=q.device)
    cu_q_list = cu_q.tolist()
    cu_k_list = cu_k.tolist()
    for b in range(len(cu_q_list) - 1):
        q_lo, q_hi = cu_q_list[b], cu_q_list[b + 1]
        k_lo, k_hi = cu_k_list[b], cu_k_list[b + 1]
        qb = q[q_lo:q_hi].transpose(0, 1).to(dtype)
        kb = k[k_lo:k_hi].repeat_interleave(groups, 1).transpose(0, 1).to(dtype)
        vb = v[k_lo:k_hi].repeat_interleave(groups, 1).transpose(0, 1).to(dtype)
        s = (qb @ kb.transpose(-1, -2)) * scale
        if causal:
            s = s.masked_fill(torch.ones_like(s, dtype=torch.bool).triu(1), float("-inf"))
        lse_b = torch.logsumexp(s, dim=-1)
        p_b = torch.exp(s - lse_b.unsqueeze(-1))
        out[q_lo:q_hi] = (p_b @ vb).transpose(0, 1).to(q.dtype)
        lse[:, q_lo:q_hi] = lse_b
    return out, lse


def _varlen_math_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    causal: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact varlen attention backward using merged `(out, lse)` (mirrors `_flash_attention_backward`)."""
    dtype = torch.promote_types(q.dtype, torch.float32)
    h, h_kv = q.shape[1], k.shape[1]
    groups = h // h_kv
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    cu_q_list = cu_q.tolist()
    cu_k_list = cu_k.tolist()
    for b in range(len(cu_q_list) - 1):
        q_lo, q_hi = cu_q_list[b], cu_q_list[b + 1]
        k_lo, k_hi = cu_k_list[b], cu_k_list[b + 1]
        qb = q[q_lo:q_hi].transpose(0, 1).to(dtype)
        kb = k[k_lo:k_hi].repeat_interleave(groups, 1).transpose(0, 1).to(dtype)
        vb = v[k_lo:k_hi].repeat_interleave(groups, 1).transpose(0, 1).to(dtype)
        ob = out[q_lo:q_hi].transpose(0, 1).to(dtype)
        dob = dout[q_lo:q_hi].transpose(0, 1).to(dtype)
        lse_b = lse[:, q_lo:q_hi].to(dtype)
        s = (qb @ kb.transpose(-1, -2)) * scale
        if causal:
            s = s.masked_fill(torch.ones_like(s, dtype=torch.bool).triu(1), float("-inf"))
        p = torch.exp(s - lse_b.unsqueeze(-1))
        dv_b = p.transpose(-1, -2) @ dob
        dp = dob @ vb.transpose(-1, -2)
        ds = p * (dp - (dob * ob).sum(-1, keepdim=True))
        dq_b = (ds @ kb) * scale
        dk_b = (ds.transpose(-1, -2) @ qb) * scale
        if groups > 1:
            dk_b = dk_b.view(h_kv, groups, k_hi - k_lo, -1).sum(1)
            dv_b = dv_b.view(h_kv, groups, k_hi - k_lo, -1).sum(1)
        dq[q_lo:q_hi] = dq_b.transpose(0, 1).to(q.dtype)
        dk[k_lo:k_hi] = dk_b.transpose(0, 1).to(k.dtype)
        dv[k_lo:k_hi] = dv_b.transpose(0, 1).to(v.dtype)
    return dq, dk, dv


class _CascadeTreeMathAttention(torch.autograd.Function):
    """CPU/math exact mirror of `_CascadeTreeFlashAttention` using identical Cascade metadata, LSE merge,
    and 2-pass backward accumulation."""

    @staticmethod
    def forward(ctx, q, k, v, cu_seg, cu_q_cross, cu_k_cross, n_root: int, n_parent_root: int, scale: float):
        dtype = torch.promote_types(q.dtype, torch.float32)
        out_s, lse_s = _varlen_math_forward(q, k, v, cu_seg, cu_seg, True, scale)
        out_c, lse_c = _varlen_math_forward(
            q[n_root:], k[:n_parent_root], v[:n_parent_root], cu_q_cross, cu_k_cross, False, scale
        )
        lse_s_leaf = lse_s[:, n_root:]
        lse_leaf = torch.logaddexp(lse_s_leaf, lse_c)
        w_s = torch.exp(lse_s_leaf - lse_leaf).transpose(0, 1).unsqueeze(-1)
        w_c = torch.exp(lse_c - lse_leaf).transpose(0, 1).unsqueeze(-1)
        out_leaf = (out_s[n_root:].to(dtype) * w_s + out_c.to(dtype) * w_c).to(q.dtype)
        out = torch.cat([out_s[:n_root], out_leaf], dim=0)
        lse = torch.cat([lse_s[:, :n_root], lse_leaf], dim=1)
        ctx.save_for_backward(q, k, v, out, lse, cu_seg, cu_q_cross, cu_k_cross)
        ctx.n_root = n_root
        ctx.n_parent_root = n_parent_root
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, cu_seg, cu_q_cross, cu_k_cross = ctx.saved_tensors
        n_root, n_parent_root = ctx.n_root, ctx.n_parent_root
        dout = dout.contiguous()
        dq, dk, dv = _varlen_math_backward(dout, q, k, v, out, lse, cu_seg, cu_seg, True, ctx.scale)
        dq_c, dk_c, dv_c = _varlen_math_backward(
            dout[n_root:],
            q[n_root:],
            k[:n_parent_root],
            v[:n_parent_root],
            out[n_root:],
            lse[:, n_root:].contiguous(),
            cu_q_cross,
            cu_k_cross,
            False,
            ctx.scale,
        )
        dq[n_root:].add_(dq_c)
        dk[:n_parent_root].add_(dk_c)
        dv[:n_parent_root].add_(dv_c)
        return dq, dk, dv, None, None, None, None, None, None


def _cascade_math_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, row: PackedRow, scale: float
) -> torch.Tensor:
    """Exact CPU-testable Cascade attention over a 2-level `PackedRow` using the same metadata and LSE merge
    as `_CascadeTreeFlashAttention`."""
    cu_seg, cu_q_c, cu_k_c, _, _, _, n_root, n_parent_root = row.cascade_tensors(q.device)
    return _CascadeTreeMathAttention.apply(q, k, v, cu_seg, cu_q_c, cu_k_c, n_root, n_parent_root, scale)


def _math_attention(q, k, v, mask, scale):
    """q [N, H, D], k / v [N, Hkv, D], mask [N, N] -> [N, H, D] (at least fp32 inside)."""
    groups = q.shape[1] // k.shape[1]
    if groups > 1:
        k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
    dtype = torch.promote_types(q.dtype, torch.float32)
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1).to(dtype),
        k.transpose(0, 1).to(dtype),
        v.transpose(0, 1).to(dtype),
        attn_mask=mask,
        scale=scale,
    )
    return out.transpose(0, 1).to(q.dtype)


_VERIFIED: dict = {}  # (device, dtype) -> the self-check's max errors
_WARNED = threading.Event()


def _device_key(device) -> str:
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return str(d)


def verify_flash_tree(device, dtype=torch.bfloat16) -> None:
    """The flash tree paths (3-level general TreeFlashAttention and 2-level Cascade _CascadeTreeFlashAttention)
    against the math path on small random trees, forward and backward; once per device and dtype, outside any
    model forward. The causal alignment of the variable-length kernel (bottom-right) is what makes a segment see
    its ancestors: a kernel that aligned it top-left would silently compute something else."""
    key = (_device_key(device), dtype)
    if key in _VERIFIED:
        return

    def _check_against_math(row: PackedRow, seed: int, use_cascade: bool) -> list[float]:
        gen = torch.Generator().manual_seed(seed)
        n = row.num_tokens
        with torch.enable_grad(), torch.autocast("cuda", enabled=False):
            q = torch.randn(n, 4, 64, generator=gen).to(device, dtype).requires_grad_(True)
            k = torch.randn(n, 2, 64, generator=gen).to(device, dtype).requires_grad_(True)
            v = torch.randn(n, 2, 64, generator=gen).to(device, dtype).requires_grad_(True)
            grad = torch.randn(n, 4, 64, generator=gen).to(device, dtype)
            scale = 0.125
            if use_cascade:
                cu_seg, cu_q_c, cu_k_c, max_seg, max_q_c, max_k_c, n_root, n_parent_root = row.cascade_tensors(device)
                out = _CascadeTreeFlashAttention.apply(
                    q, k, v, cu_seg, cu_q_c, cu_k_c, max_seg, max_q_c, max_k_c, n_root, n_parent_root, scale
                )
            else:
                q_idx, kv_idx, cu_q, cu_k, max_q, max_k = row.attention_chains(device)
                out = TreeFlashAttention.apply(q, k, v, kv_idx, cu_q, cu_k, max_q, max_k, scale, q_idx)
            got = torch.autograd.grad(out, (q, k, v), grad)
            qf, kf, vf = (t.detach().double().requires_grad_(True) for t in (q, k, v))
            ref = _math_attention(qf, kf, vf, row.attention_mask(device), scale)
            want = torch.autograd.grad(ref, (qf, kf, vf), grad.double())
        errs = [(out.double() - ref).abs().max().item()]
        errs += [(a.double() - b).abs().max().item() for a, b in zip(got, want)]
        return errs

    # 1. 3-level general tree (GQA, childless root, branching grandchildren)
    row_3 = PackedRow.build(
        [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 10, 11, 12], [1, 2, 3, 4, 10, 13], [20, 21, 22]],
        share=True,
    )
    errors = _check_against_math(row_3, seed=0, use_cascade=False)
    if max(errors) > 5e-2:
        raise PackingError(
            f"the flash tree attention disagrees with the reference on {device} ({dtype}): max errors {errors}. "
            "The variable-length flash kernel behind torch must align its causal mask bottom-right (FlashAttention "
            ">= 2.1). Use train.packing padded or varlen."
        )
    # 2. 2-level Cascade tree (GQA, multiple parent roots, childless roots interleaved, 1-token leaves)
    if not torch.version.hip:
        row_2 = PackedRow.build(
            [
                [30, 31, 32],  # childless root before parent roots
                [1, 2, 3, 4, 5, 6],
                [1, 2, 3, 4, 7],  # 1-token leaf
                [1, 2, 3, 4, 8, 9, 10],
                [40],  # 1-token childless root between parent roots
                [50, 51, 52, 60, 61],
                [50, 51, 52, 70],  # 1-token leaf on second parent root
            ],
            share=True,
        )
        cascade_errors = _check_against_math(row_2, seed=1, use_cascade=True)
        if max(cascade_errors) > 5e-2:
            raise PackingError(
                f"the cascade flash tree attention disagrees with the reference on {device} ({dtype}): "
                f"max errors {cascade_errors}. Use train.packing padded or varlen."
            )
        errors = [max(a, b) for a, b in zip(errors, cascade_errors)]
    _VERIFIED[key] = errors


def packed_attention(module, query, key, value, row: PackedRow, scaling, dropout, kwargs) -> torch.Tensor:
    """Attention over a packed row: query [1, H, N, D], key / value [1, Hkv, N, D] -> [1, N, H, D]."""
    if dropout:
        raise PackingError("packed attention does not apply attention dropout (RL trains without it)")
    for name in ("sliding_window", "softcap", "s_aux", "sinks", "position_bias"):
        if kwargs.get(name) is not None:
            raise PackingError(f"packed attention does not support {name} (layer {type(module).__name__})")
    if query.shape[0] != 1:
        raise PackingError(f"a packed row is one row, got a batch of {query.shape[0]}")
    row.attention_layers.add(id(module))
    if query.is_cuda and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
    q, k, v = (t[0].transpose(0, 1).contiguous() for t in (query, key, value))  # [N, heads, D]
    scale = scaling if scaling is not None else q.shape[-1] ** -0.5
    device = q.device
    if _flash_capable(q, k, v):
        if row.flat:  # every segment a root: plain variable-length attention, nothing gathered
            cu = row.cu_seqlens_q(device)
            m = row.max_seqlen_q()
            out = torch.ops.aten._flash_attention_forward(q, k, v, cu, cu, m, m, 0.0, True, False, scale=scale)[0]
        else:
            if (_device_key(device), q.dtype) not in _VERIFIED:
                raise PackingError(
                    "the flash tree attention runs after its self-check: call prepare_model(model, device) first"
                )
            if _cascade_flash_capable(row):
                cu_seg, cu_q_c, cu_k_c, max_seg, max_q_c, max_k_c, n_root, n_parent_root = row.cascade_tensors(device)
                out = _CascadeTreeFlashAttention.apply(
                    q, k, v, cu_seg, cu_q_c, cu_k_c, max_seg, max_q_c, max_k_c, n_root, n_parent_root, scale
                )
            else:
                q_idx, kv_idx, cu_q, cu_k, max_q, max_k = row.attention_chains(device)
                out = TreeFlashAttention.apply(q, k, v, kv_idx, cu_q, cu_k, max_q, max_k, scale, q_idx)
        return out.unsqueeze(0)
    if row.num_tokens > MATH_ATTENTION_WARN_TOKENS and not _WARNED.is_set():
        _WARNED.set()
        logger.warning(
            "packed attention without a flash kernel (%s, %s, head dim %d): an explicit [N, N] mask over %d tokens. "
            "This is the reference path; on a GPU use bf16 autocast.",
            device,
            q.dtype,
            q.shape[-1],
            row.num_tokens,
        )
    return _math_attention(q, k, v, row.attention_mask(device), scale).unsqueeze(0)


# ── Gated DeltaNet ─────────────────────────────────────────────────────────────

_LOCAL = threading.local()  # the row the current linear-attention forward runs on (set by the layer's wrapper)


def _current() -> PackedRow | None:
    return getattr(_LOCAL, "row", None)


def is_gated_delta_net(module: nn.Module) -> bool:
    from palingenesis.context_parallel import is_gated_delta_net as check

    return check(module)


def supports_varlen(kernel) -> bool:
    """Whether a chunked gated-delta-rule kernel takes `cu_seqlens` with one initial state per sequence:
    flash-linear-attention's does; transformers' torch fallback ignores `cu_seqlens` (its levels then run as
    right-padded rows)."""
    module = getattr(kernel, "__module__", "") or ""
    name = getattr(kernel, "__name__", "") or ""
    return module.startswith("fla") or (name == "chunk_gated_delta_rule" and not module.startswith("transformers"))


class _PackedLinearAttention:
    """The kernels of one Gated DeltaNet layer, following a packed row when the forward carries one and the
    layer's own otherwise. transformers calls them through instance attributes (`chunk_gated_delta_rule`,
    `causal_conv1d_fn`), which are replaced by this route's methods; the layer's forward is wrapped to tell
    them the row (forward keyword arguments reach the layer, not its kernels), recomputations under
    activation checkpointing included."""

    def __init__(self, module: nn.Module):
        self.layer = id(module)
        self.delta_rule = module.chunk_gated_delta_rule
        self.conv = module.causal_conv1d_fn
        self.forward = module.forward
        self.varlen_kernel = supports_varlen(self.delta_rule)
        module.chunk_gated_delta_rule = self.chunk_gated_delta_rule
        module.causal_conv1d_fn = self.causal_conv1d_fn
        module.forward = self.wrapped_forward
        module._pgs_packed_route = self

    @classmethod
    def of(cls, module: nn.Module) -> _PackedLinearAttention:
        route = module.__dict__.get("_pgs_packed_route")
        return route if isinstance(route, cls) else cls(module)

    def wrapped_forward(self, *args, **kwargs):
        row = kwargs.get(PACKED_KWARG)
        previous = _current()
        _LOCAL.row = row
        try:
            if row is not None and kwargs.get("cache_params") is not None:
                raise PackingError("a packed forward runs without a cache (training)")
            return self.forward(*args, **kwargs)
        finally:
            _LOCAL.row = previous

    def _local_conv(self, x, weight, bias, activation, **kwargs):
        if self.conv is not None:
            return self.conv(x=x, weight=weight, bias=bias, activation=activation, **kwargs)
        # transformers' own fallback without causal-conv1d: a depthwise causal conv1d and SiLU
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=weight.shape[-1] - 1, groups=x.shape[1])
        return F.silu(out[..., : x.shape[-1]])

    def causal_conv1d_fn(self, x, weight, bias=None, activation=None, seq_idx=None, **kwargs):
        row = _current()
        if row is None:
            return self._local_conv(x, weight, bias, activation, seq_idx=seq_idx, **kwargs)
        row.linear_layers.add(self.layer)
        if x.shape[0] != 1 or kwargs.get("initial_states") is not None:
            raise PackingError("a packed linear-attention convolution takes one row and no cached state")
        if row.flat and self.conv is not None:  # causal-conv1d resets at document boundaries itself
            return self.conv(x=x, weight=weight, bias=bias, activation=activation, seq_idx=row.seq_idx(x.device))
        src, real = row.conv_index(weight.shape[-1], x.device)
        extended = torch.cat([x, x.new_zeros(x.shape[0], x.shape[1], 1)], dim=-1).index_select(-1, src)
        return self._local_conv(extended.contiguous(), weight, bias, activation).index_select(-1, real)

    def chunk_gated_delta_rule(self, *args, **kwargs):
        row = _current()
        if row is None:
            return self.delta_rule(*args, **kwargs)
        return self._packed(row, *args, **kwargs)

    def _packed(
        self,
        row: PackedRow,
        query,
        key,
        value,
        g=None,
        beta=None,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=None,
        **kwargs,
    ):
        if initial_state is not None or query.shape[0] != 1:
            raise PackingError("a packed delta rule takes one row and no initial state")
        row.linear_layers.add(self.layer)
        device = query.device
        outs, finals = [], None
        for level, (lo, hi, cu, slots, lengths) in enumerate(row.level_tensors(device)):
            start = None if slots is None else finals.index_select(0, slots)
            part = [t[:, lo:hi] for t in (query, key, value, g, beta)]
            if self.varlen_kernel:
                out, finals = self.delta_rule(
                    *part[:3],
                    g=part[3],
                    beta=part[4],
                    initial_state=start,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    cu_seqlens=cu,
                    **kwargs,
                )
            else:
                out, finals = self._padded_level(row, level, part, start, use_qk_l2norm_in_kernel, kwargs)
            outs.append(out)
        return torch.cat(outs, dim=1), None

    def _padded_level(self, row, level, part, start, l2norm, kwargs):
        """One level through a kernel without variable-length support: its segments as right-padded rows. A
        padded step has zero key, value, gate and beta, which leaves the state unchanged, so each row's final
        state is its segment's."""
        index, real = row.padded_level_index(level, part[0].device)

        def rows(t):
            flat = t[0]
            flat = torch.cat([flat, flat.new_zeros(1, *flat.shape[1:])])
            return flat[index]  # [S, L, ...]

        q, k, v, g, beta = (rows(t) for t in part)
        out, final = self.delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=start,
            output_final_state=True,
            use_qk_l2norm_in_kernel=l2norm,
            **kwargs,
        )
        out = out.reshape(-1, *out.shape[2:]).index_select(0, real)
        return out[None], final


# ── preparing a model ──────────────────────────────────────────────────────────


@dataclass
class PackingSupport:
    """What a prepared model's packed forward must touch: checked after every packed forward."""

    attention: set  # ids of the softmax-attention modules
    linear: set  # ids of the Gated DeltaNet modules
    min_saved: int = TREE_MIN_SAVED  # model-aware level threshold for pack / pack_groups / pack_amortized
    cascade: bool = False  # True on NVIDIA CUDA where 2-level Cascade FlashAttention avoids K/V gather

    def check(self, row: PackedRow) -> None:
        missing_attention = self.attention - row.attention_layers
        missing_linear = self.linear - row.linear_layers
        if missing_attention or missing_linear:
            raise PackingError(
                f"packed forward: {len(missing_attention)} attention and {len(missing_linear)} linear-attention "
                "layers ran without the packed layout (they would mix the packed sequences). The model's attention "
                "must be configured for sdpa (rerouted by palingenesis), and its recurrent layers must be "
                "transformers' Gated DeltaNet."
            )


def _active_params(model: nn.Module) -> float:
    """Estimated active parameters per token (accounts for MoE routed-expert sparsity when configured)."""
    cfg = getattr(model, "config", None)
    text = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
    num_experts = (
        getattr(text, "num_experts", None)
        or getattr(text, "num_local_experts", None)
        or getattr(text, "n_routed_experts", None)
        or 0
    )
    top_k = getattr(text, "num_experts_per_tok", None) or 0
    expert_scale = (top_k / num_experts) if (num_experts > 1 and 0 < top_k < num_experts) else 1.0
    total = 0.0
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = p.numel()
        if expert_scale < 1.0 and "experts" in name and "shared_expert" not in name:
            total += n * expert_scale
        else:
            total += n
    return total


def _compute_min_saved(model: nn.Module, n_linear: int) -> int:
    """Model-aware tree level threshold (forwarded tokens saved to justify a tree level).
    Pure-attention models pay no DeltaNet level overhead (64 tokens); hybrid DeltaNet models scale
    proportionally to `n_linear` and inversely with active parameter count (clamped to [64, 2048],
    capped by `TREE_MIN_SAVED`)."""
    cap = TREE_MIN_SAVED
    floor = min(64, cap)
    if n_linear == 0:
        return floor
    active = _active_params(model)
    raw = round(cap * (n_linear / 18) / max(active / 0.8e9, 0.25))
    return max(floor, min(cap, raw))


def _attention_modules(model: nn.Module, linear: set) -> set:
    return {
        id(m)
        for m in model.modules()
        if id(m) not in linear
        and hasattr(m, "layer_idx")
        and hasattr(m, "is_causal")
        and type(m).__name__.endswith("Attention")
    }


def _config_head_dims(config) -> tuple[int, int, int] | None:
    """(query, key, value) head dims of a model config's softmax attention, or None when it does not say."""
    qk, v = getattr(config, "qk_head_dim", None), getattr(config, "v_head_dim", None)
    if isinstance(qk, int) and isinstance(v, int):  # multi-head latent attention (DeepSeek-V3 family)
        return qk, qk, v
    dim = getattr(config, "head_dim", None)
    if not isinstance(dim, int):
        hidden, heads = getattr(config, "hidden_size", None), getattr(config, "num_attention_heads", None)
        if not (isinstance(hidden, int) and isinstance(heads, int) and heads > 0):
            return None
        dim = hidden // heads
    return dim, dim, dim


def prepare_model(model: nn.Module, device=None) -> PackingSupport:
    """Check that `model` can run packed rows exactly and route its layers; raise PackingError otherwise.
    Softmax attention runs through palingenesis.seco's attention route (sdpa models are rerouted here). On a
    CUDA `device`, the model's head dims must be ones the variable-length flash kernel takes (no fallback to the
    explicit [N, N] mask there), and the flash tree attention is checked against the reference once
    (verify_flash_tree)."""
    from transformers import PretrainedConfig

    from palingenesis.seco import _ATTN, use_chunk_attention

    use_chunk_attention(model)
    on_cuda = device is not None and torch.device(device).type == "cuda"
    seen = set()
    for m in model.modules():
        cfg = getattr(m, "config", None)
        if not isinstance(cfg, PretrainedConfig) or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        types = set(getattr(text, "layer_types", None) or [])
        other = sorted(types - _ATTENTION_LAYER_TYPES - {"linear_attention"})
        if other:
            raise PackingError(
                f"packing: the model has {other} layers; packed rows support full softmax attention and Gated "
                "DeltaNet layers only (sliding windows and other recurrent layers are not implemented)."
            )
        # a sliding window applies when the config has one and does not turn it off (Qwen2 / Qwen3:
        # use_sliding_window false; Mistral has no switch)
        if getattr(text, "sliding_window", None) and getattr(text, "use_sliding_window", True):
            raise PackingError("packing: the model uses sliding-window attention, which packed rows do not implement.")
        for name in ("attention_chunk_size", "attn_logit_softcapping"):
            if getattr(text, name, None):
                raise PackingError(f"packing: the model sets {name}, which packed attention does not implement.")
        implementation = cfg._attn_implementation
        if implementation not in (_ATTN, None) and (types & _ATTENTION_LAYER_TYPES or not types):
            raise PackingError(
                f"packing needs the model's attention configured for sdpa (palingenesis routes it), got "
                f"{implementation!r}."
            )
        dims = _config_head_dims(text) if on_cuda and (types & _ATTENTION_LAYER_TYPES or not types) else None
        error = _flash_shape_error(*dims) if dims else None
        if error is not None:
            raise PackingError(f"packing needs the variable-length flash kernel on a GPU, which does not take {error}.")
    linear = {id(m) for m in model.modules() if is_gated_delta_net(m)}
    recurrent = sorted(
        name
        for name, m in model.named_modules()
        if id(m) not in linear and name.rsplit(".", 1)[-1].lower() in _RECURRENT_NAMES
    )
    if recurrent:
        raise PackingError(
            f"packing: {recurrent[0]} is a recurrent layer other than transformers' Gated DeltaNet; its state would "
            "carry from one packed sequence into the next."
        )
    for m in model.modules():
        if id(m) in linear:
            _PackedLinearAttention.of(m)
    if on_cuda:
        for dtype in (torch.bfloat16, torch.float16):
            verify_flash_tree(device, dtype)
    return PackingSupport(
        attention=_attention_modules(model, linear),
        linear=linear,
        min_saved=_compute_min_saved(model, len(linear)),
        cascade=on_cuda and not torch.version.hip,
    )
