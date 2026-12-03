"""Per-trajectory signals: what a reward cannot see.

A signal measures one trajectory and returns a Measure: a value (for trends and outliers), whether it is flagged,
and the evidence (turn, call, excerpt) a reader can check. A flag is a reason to read a trajectory, never a verdict:
an agent that greps four times may be exploring well, which is why every flag carries its evidence.

  budget, turn_limit, error   how the episode ended (the token budget, the turn limit, a failed rollout)
  text_loop                   an answer repeats a 60-character span 4+ times in its last 1,500 characters (the
                              detector of the dumps' `loop` flag), or the same answer text comes back in 3+ turns
  reasoning_loop              the same, in the reasoning (thinking) text, which the dumps' flag does not judge
  repeated_calls              one call (same tool, same arguments) made 3+ times with the same result (the same
                              test run after each edit is not a loop: its results differ)
  near_duplicate_calls        3+ short calls (arguments up to 200 characters: lookups, not file writes) to one
                              tool whose arguments differ only in case, punctuation, flags or word
                              order (grep "Parse", then grep -i parse, then grep -rn parse ...), 2+ spellings
  no_new_info                 tool calls whose result repeats an earlier result: the share, and the longest run of
                              calls without new information (4+ calls and half of them, or a run of 4, flag it)
  ignored_failures            a failed call retried at once, unchanged, twice or more: nothing was done about
                              the failure (a re-run after an edit is a check, not a retry)
  think_share                 the reasoning's share of the text (characters): a trend, not a flag
  idle_turns                  turns of an agentic episode that neither call a tool nor end it, 2+ of them

Thresholds are fields of each signal: `pgs audit --set no_new_info.streak=6` changes one. Your own signal subclasses
Signal and registers itself (palingenesis.audit.registry).
"""

from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, ClassVar

from palingenesis.audit.registry import SIGNALS, register_signal
from palingenesis.audit.view import Trajectory, content_hash, loose_words

EXCERPT = 240  # characters of text kept as evidence


def excerpt(text: str | None, limit: int = EXCERPT) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit // 2] + " … " + text[-limit // 2 :]


@dataclass(slots=True)
class Evidence:
    turn: int | None = None
    call: int | None = None  # index of the call within its turn
    field: str = ""  # content | reasoning | call | result | finish
    excerpt: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in dataclasses.asdict(self).items() if v not in (None, "")}


@dataclass(slots=True)
class Measure:
    value: float
    flagged: bool = False
    evidence: list[Evidence] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Signal:
    """Base class. `measure` returns None when the signal does not apply (no text was dumped, no tool calls)."""

    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    needs_content: ClassVar[bool] = True  # reads texts, arguments or results (absent with dump_content false)
    live: ClassVar[bool] = False  # cheap enough for the trainer's per-step metrics

    def measure(self, t: Trajectory) -> Measure | None:
        raise NotImplementedError

    def __call__(self, t: Trajectory) -> Measure | None:
        if self.needs_content and not t.has_content:
            return None
        return self.measure(t)

    def configure(self, key: str, value: str) -> None:
        """Set a threshold from its text (`--set name.key=value`), converted to the field's type."""
        fields = {f.name: f for f in dataclasses.fields(self)}
        if key not in fields:
            raise ValueError(f"signal {self.name} has no setting {key!r} (it has {', '.join(fields) or 'none'})")
        current = getattr(self, key)
        setattr(self, key, type(current)(value) if not isinstance(current, bool) else value.lower() in ("1", "true"))


# ------------------------------------------------------------------ how it ended


@dataclass
class Finish(Signal):
    needs_content: ClassVar[bool] = False
    finish: ClassVar[str] = ""

    def measure(self, t: Trajectory) -> Measure:
        hit = t.finish == self.finish
        evidence = []
        if hit:
            last = next((turn for turn in reversed(t.turns) if turn.content or turn.reasoning), None)
            evidence.append(
                Evidence(
                    turn=None if last is None else last.index,
                    field="finish",
                    excerpt=excerpt(last.content or last.reasoning) if last is not None else "",
                    note=f"finish {t.finish} after {t.output_tokens} tokens, {len(t.turns)} turns",
                )
            )
        return Measure(float(hit), hit, evidence)


@dataclass
class Budget(Finish):
    name: ClassVar[str] = "budget"
    description: ClassVar[str] = "the episode hit the token budget"
    finish: ClassVar[str] = "length"


@dataclass
class TurnLimit(Finish):
    name: ClassVar[str] = "turn_limit"
    description: ClassVar[str] = "the episode hit the turn limit"
    finish: ClassVar[str] = "turns"


@dataclass
class Failed(Finish):
    name: ClassVar[str] = "error"
    description: ClassVar[str] = "the rollout failed (environment, sandbox, parser)"
    finish: ClassVar[str] = "error"

    def measure(self, t: Trajectory) -> Measure:
        measure = Finish.measure(self, t)
        if measure.flagged and isinstance((t.meta.get("info") or {}).get("error"), str):
            measure.evidence[0].note += f": {excerpt(t.meta['info']['error'], 160)}"
        return measure


# ------------------------------------------------------------------ repetition


def repeated_span(text: str, window: int = 60, tail: int = 1500) -> tuple[int, str]:
    """The most repeated `window`-character span of the last `tail` characters, and its count (spans start every
    window / 2 characters): the repetition-loop detector of the dumps' `loop` flag."""
    end = text[-tail:]
    best, span = 0, ""
    for i in range(0, max(0, len(end) - window), max(1, window // 2)):
        piece = end[i : i + window]
        count = end.count(piece)
        if count > best:
            best, span = count, piece
    return best, span


@dataclass
class Repetition(Signal):
    window: int = 60
    tail: int = 1500
    min_count: int = 4  # repeats of one span
    min_turns: int = 3  # turns with the same text
    min_length: int = 20  # characters of a turn's text for it to count as repeated across turns
    live: ClassVar[bool] = True
    text_field: ClassVar[str] = "content"

    def measure(self, t: Trajectory) -> Measure | None:
        texts = [(turn.index, getattr(turn, self.text_field)) for turn in t.turns]
        texts = [(i, text) for i, text in texts if text]
        if not texts:
            return None
        best, evidence = 0, []
        for index, text in texts:
            count, span = repeated_span(text, self.window, self.tail)
            if count >= self.min_count:
                evidence.append(Evidence(index, field=self.text_field, excerpt=excerpt(span), note=f"span x{count}"))
            best = max(best, count)
        same = Counter(" ".join(text.split()) for _, text in texts if len(text.strip()) >= self.min_length)
        text, turns = same.most_common(1)[0] if same else ("", 0)
        if turns >= self.min_turns:
            first = next(i for i, x in texts if " ".join(x.split()) == text)
            evidence.append(
                Evidence(first, field=self.text_field, excerpt=excerpt(text), note=f"same text in {turns} turns")
            )
        return Measure(
            float(max(best, turns)), bool(evidence), evidence[:5], {"span_repeats": best, "same_turns": turns}
        )


@dataclass
class TextLoop(Repetition):
    name: ClassVar[str] = "text_loop"
    description: ClassVar[str] = "the answer text repeats itself"
    text_field: ClassVar[str] = "content"


@dataclass
class ReasoningLoop(Repetition):
    name: ClassVar[str] = "reasoning_loop"
    description: ClassVar[str] = "the reasoning repeats itself"
    text_field: ClassVar[str] = "reasoning"


# ------------------------------------------------------------------ tool use


@dataclass
class RepeatedCalls(Signal):
    """One call (same tool, same arguments) that got the same result each time. Running the same test command after
    each edit is not a loop: its results differ. A call without a recorded result is judged by its arguments alone,
    like the dumps' own `loop` flag."""

    name: ClassVar[str] = "repeated_calls"
    description: ClassVar[str] = "one call (same tool, same arguments) made several times, with the same result"
    live: ClassVar[bool] = True
    min_count: int = 3

    def measure(self, t: Trajectory) -> Measure | None:
        calls = t.calls
        if not calls:
            return None

        def key(call) -> tuple[str, str]:
            return call.key, "" if call.result is None else f"{call.error}:{content_hash(call.result)}"

        counts = Counter(key(call) for _, _, call in calls)
        top, count = counts.most_common(1)[0]
        evidence = []
        if count >= self.min_count:
            places = [(turn, k) for turn, k, call in calls if key(call) == top]
            same = ", the same result" if top[1] else ""
            evidence = [
                Evidence(turn, k, "call", excerpt(top[0]), f"call {n + 1} of {count}{same}")
                for n, (turn, k) in enumerate(places[:3])
            ]
        return Measure(float(count), count >= self.min_count, evidence, {"distinct_calls": len(counts)})


@dataclass
class NearDuplicateCalls(Signal):
    name: ClassVar[str] = "near_duplicate_calls"
    description: ClassVar[str] = "calls to one tool that differ only in spelling (case, flags, punctuation, order)"
    min_count: int = 3
    min_variants: int = 2
    min_word: int = 3  # shorter tokens (flags such as -r, -n) are ignored; numbers always count
    max_length: int = 200  # longer arguments (a file written, a script) are edits, not spellings of one lookup

    def measure(self, t: Trajectory) -> Measure | None:
        calls = [(turn, k, call) for turn, k, call in t.calls if len(call.arguments) <= self.max_length]
        if not calls:
            return None
        clusters: dict[tuple, list] = defaultdict(list)
        for turn, k, call in calls:
            words = loose_words(call.arguments, self.min_word)
            if words:
                clusters[(call.name, words)].append((turn, k, call))
        best: list = []
        for members in clusters.values():
            if len({c.key for _, _, c in members}) >= self.min_variants and len(members) > len(best):
                best = members
        flagged = len(best) >= self.min_count
        evidence = [
            Evidence(turn, k, "call", excerpt(call.key), "a spelling of the same call") for turn, k, call in best[:4]
        ]
        return Measure(
            float(len(best)), flagged, evidence if flagged else [], {"variants": len({c.key for *_, c in best})}
        )


@dataclass
class NoNewInformation(Signal):
    name: ClassVar[str] = "no_new_info"
    description: ClassVar[str] = "tool results that repeat earlier ones: calls that taught the policy nothing"
    live: ClassVar[bool] = True
    min_calls: int = 4
    share: float = 0.5
    streak: int = 4

    def measure(self, t: Trajectory) -> Measure | None:
        calls = [(turn, k, call) for turn, k, call in t.calls if call.result is not None]
        if not calls:
            return None
        seen: set[str] = set()
        stale = run = longest = 0
        run_start = longest_start = 0
        for n, (_, _, call) in enumerate(calls):
            fingerprint = f"{call.error}:{content_hash(call.result)}"
            if fingerprint in seen:
                stale += 1
                if run == 0:
                    run_start = n
                run += 1
                if run > longest:
                    longest, longest_start = run, run_start
            else:
                seen.add(fingerprint)
                run = 0
        share = stale / len(calls)
        flagged = len(calls) >= self.min_calls and (share >= self.share or longest >= self.streak)
        evidence = []
        if flagged:
            for turn, k, call in calls[longest_start : longest_start + min(longest, 4)]:
                evidence.append(
                    Evidence(
                        turn,
                        k,
                        "result",
                        excerpt(call.result, 160),
                        f"repeats an earlier result: {excerpt(call.key, 80)}",
                    )
                )
        return Measure(
            share, flagged, evidence, {"calls_with_results": len(calls), "stale": stale, "longest_streak": longest}
        )


@dataclass
class IgnoredFailures(Signal):
    """A failed call made again at once, unchanged, with no other call in between: nothing was done about the
    failure. (The same test command after an edit is a check, not a retry.)"""

    name: ClassVar[str] = "ignored_failures"
    description: ClassVar[str] = "a failed call retried at once, unchanged"
    min_count: int = 2

    def measure(self, t: Trajectory) -> Measure | None:
        calls = t.calls
        if not any(call.error for _, _, call in calls):
            return None
        retries = [
            (turn, k, call)
            for (_, _, previous), (turn, k, call) in zip(calls, calls[1:])
            if previous.error and call.key == previous.key
        ]
        flagged = len(retries) >= self.min_count
        evidence = [
            Evidence(
                turn,
                k,
                "call",
                excerpt(call.key),
                "retried at once after a failure" + (" (fails again)" if call.error else ""),
            )
            for turn, k, call in retries[:4]
        ]
        return Measure(float(len(retries)), flagged, evidence if flagged else [])


# ------------------------------------------------------------------ thinking and acting


@dataclass
class ThinkShare(Signal):
    name: ClassVar[str] = "think_share"
    description: ClassVar[str] = "the reasoning's share of the generated text (characters)"
    live: ClassVar[bool] = True

    def measure(self, t: Trajectory) -> Measure | None:
        reasoning = sum(len(turn.reasoning) for turn in t.turns)
        total = reasoning + sum(len(turn.content) for turn in t.turns)
        return Measure(reasoning / total) if total else None


@dataclass
class IdleTurns(Signal):
    name: ClassVar[str] = "idle_turns"
    description: ClassVar[str] = "turns of an agentic episode that neither act nor end it"
    needs_content: ClassVar[bool] = False
    min_count: int = 2

    def measure(self, t: Trajectory) -> Measure | None:
        if len(t.turns) < 2 or not t.tool_calls:
            return None
        idle = [turn for turn in t.turns[:-1] if not turn.calls]
        flagged = len(idle) >= self.min_count
        evidence = [
            Evidence(
                turn.index,
                field="content",
                excerpt=excerpt(turn.content or turn.reasoning, 160),
                note="no tool call, the episode went on",
            )
            for turn in idle[:3]
        ]
        return Measure(float(len(idle)), flagged, evidence if flagged else [])


for _signal in (
    Budget(),
    TurnLimit(),
    Failed(),
    TextLoop(),
    ReasoningLoop(),
    RepeatedCalls(),
    NearDuplicateCalls(),
    NoNewInformation(),
    IgnoredFailures(),
    ThinkShare(),
    IdleTurns(),
):
    register_signal(_signal)

LOOP_SIGNALS = ("text_loop", "reasoning_loop", "repeated_calls", "near_duplicate_calls")


def measure_all(t: Trajectory, signals: dict[str, Signal] | None = None) -> dict[str, Measure]:
    """Every registered signal (or `signals`) on one trajectory; a signal that raises is reported once and skipped."""
    out = {}
    for name, signal in (signals or SIGNALS).items():
        try:
            measure = signal(t)
        except Exception as e:  # noqa: BLE001 — a broken (plugin) signal must not stop the audit
            _report_broken(name, e)
            continue
        if measure is not None:
            out[name] = measure
    return out


_broken: set[str] = set()


def _report_broken(name: str, error: Exception) -> None:
    if name not in _broken:
        _broken.add(name)
        import logging

        logging.getLogger(__name__).warning(
            "audit: signal %s failed (%s: %s); skipped", name, type(error).__name__, error
        )
