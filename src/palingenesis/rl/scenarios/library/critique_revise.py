"""Multi-effort, full-distribution CritiqueRevise RL scenario (proposer -> critic -> reviser).

Routes across arbitrary verifiable task families (``reasoning``, ``if_vtask``, ``tool_dec``, ``grounded``, or custom)
with:
  - Per-row ``reasoning_effort`` (none | low | medium | auto | high) and effort-matched token budgets.
  - Family-specific bilingual (EN / IT) critic checklists.
  - Asymmetric anti-sycophancy critic reward (+2.0 rescue, +1.0 keep, +0.4 fix-still-wrong, -1.0 false alarm,
    -2.0 rubber-stamp) and reviser rescue/break shaping (+0.25 / -0.25).
  - Tool-aware proposer/reviser support (raw OpenAI tool dicts wrapped as schema-bearing single-turn tools,
    handling ``session.finish == "turns"`` and rendering structured ``tool_calls`` cleanly).
  - Deterministic n-gram loop penalty (-0.5) that exempts exact-passing ``repeat_exact`` responses.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from palingenesis.rl.scenarios.base import tagged_word, user
from palingenesis.rl.scenarios.library.patterns import Pattern
from palingenesis.rl.scenarios.runtime import EndSession, Episode

EFFORT_TOKENS_REASONING: dict[str, int] = {
    "none": 2048,
    "low": 4096,
    "medium": 8192,
    "auto": 12288,
    "high": 16384,
}

EFFORT_TOKENS_FAST: dict[str, int] = {
    "none": 1024,
    "low": 2048,
    "medium": 3072,
    "auto": 4096,
    "high": 4096,
}

CRITIC_RUBRIC: dict[str, dict[str, str]] = {
    "reasoning": {
        "en": "Check every logical and mathematical step and verify the final answer format.",
        "it": "Verifica ogni passaggio logico e matematico e controlla il formato della risposta finale.",
    },
    "if_vtask": {
        "en": (
            "Check EVERY explicit constraint in the prompt: word/sentence/paragraph/bullet counts, "
            "required or forbidden words, casing, language, JSON/structure, and completeness."
        ),
        "it": (
            "Verifica OGNI vincolo esplicito della richiesta: numero di parole/frasi/punti, "
            "parole obbligatorie o vietate, maiuscole, lingua, formato/JSON e completezza."
        ),
    },
    "tool_dec": {
        "en": (
            "Check whether ANY available tool is actually needed and relevant to the user's request. "
            "If a tool is needed, verify the exact function name and that every argument comes from the prompt (no fabricated args). "
            "If no tool is relevant or needed, verify that NO tool call was made and a direct reply was given."
        ),
        "it": (
            "Verifica se uno degli strumenti disponibili è davvero necessario e pertinente alla richiesta. "
            "Se serve uno strumento, controlla nome esatto e parametri (nessun argomento inventato). "
            "Se nessuno strumento è pertinente, verifica che NON ci sia alcuna chiamata a tool e che ci sia una risposta diretta."
        ),
    },
    "grounded": {
        "en": (
            "Check whether the prompt asks about a real fact or a fictional/invented/false premise. "
            "If the premise is fictional or unknowable, the draft MUST clearly abstain without guessing or listing candidates. "
            "If it is a real fact, the draft should answer concisely and accurately."
        ),
        "it": (
            "Verifica se la richiesta riguarda un fatto reale o una premessa fittizia/inesistente. "
            "Se la premessa è fittizia o inconoscibile, la bozza DEVE astenersi chiaramente senza tirare a indovinare. "
            "Se è un fatto reale, deve rispondere in modo conciso e accurato."
        ),
    },
}

CRITIC_TEMPLATE: dict[str, str] = {
    "en": (
        "Review a colleague's proposed solution to the task below. {rubric}\n"
        "- If the proposed solution is right, reply with `VERDICT: KEEP` and a brief (1-2 sentence) confirmation.\n"
        "- If there is any error or violation, reply with `VERDICT: FIX` and concisely state the exact mistake.\n\n"
        "{tools_block}"
        "Task:\n{task}\n\n"
        "Proposed solution:\n{draft}"
    ),
    "it": (
        "Controlla la soluzione proposta da un collega per il compito qui sotto. {rubric}\n"
        "- Se la soluzione proposta è corretta, rispondi con `VERDICT: KEEP` e una breve conferma (1-2 frasi).\n"
        "- Se c'è un errore o una violazione, rispondi con `VERDICT: FIX` e spiega sinteticamente l'errore esatto.\n\n"
        "{tools_block}"
        "Compito:\n{task}\n\n"
        "Soluzione proposta:\n{draft}"
    ),
}

REVISER_TEMPLATE: dict[str, str] = {
    "en": (
        "Revise the proposed solution below using the reviewer's feedback. Keep the original answer if the "
        "feedback is mistaken; fix it if the feedback found a real error. Output ONLY the final response.\n\n"
        "Task:\n{task}\n\n"
        "Proposed solution:\n{draft}\n\n"
        "Reviewer feedback:\n{critique}"
    ),
    "it": (
        "Rivedi la soluzione proposta qui sotto tenendo conto del feedback del revisore. Mantieni la risposta "
        "originale se il feedback è sbagliato; correggila se ha individuato un errore reale. Restituisci SOLO la risposta finale.\n\n"
        "Compito:\n{task}\n\n"
        "Soluzione proposta:\n{draft}\n\n"
        "Feedback del revisore:\n{critique}"
    ),
}


def _strip_think(text: str, max_chars: int = 1800) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = text.strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "..."
    return text or "(empty)"


def schema_tools(tools: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """Wrap raw OpenAI tool dicts into ``{name: callable_with_schema}`` for ``Episode.run(tools=...)``."""
    if not tools:
        return None
    out: dict[str, Any] = {}
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn_obj = t.get("function", t)
        name = str(fn_obj.get("name") or "").strip()
        if not name:
            continue

        def _stub(**kwargs: Any) -> None:
            raise EndSession()

        _stub.schema = t if t.get("type") == "function" else {"type": "function", "function": fn_obj}  # type: ignore[attr-defined]
        out[name] = _stub
    return out or None


def format_tools_brief(tools: list[dict[str, Any]] | None) -> str:
    if not tools:
        return ""
    lines = ["Available tools:"]
    for t in tools[:12]:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        name = fn.get("name", "?")
        desc = str(fn.get("description", ""))[:120].replace("\n", " ")
        params = (fn.get("parameters") or {}).get("properties") or {}
        req = (fn.get("parameters") or {}).get("required") or []
        p_str = ", ".join(f"{k}{'*' if k in req else ''}" for k in list(params.keys())[:8])
        lines.append(f"- {name}({p_str}): {desc}")
    return "\n".join(lines) + "\n\n"


def has_repetition_loop(text: str) -> bool:
    if not text or len(text) < 400:
        return False
    words = re.findall(r"\S+", text)
    if len(words) >= 80:
        grams = [" ".join(words[i : i + 12]) for i in range(0, len(words) - 11, 3)]
        if grams and Counter(grams).most_common(1)[0][1] >= 5:
            return True
    chunks = [text[i : i + 60] for i in range(0, len(text) - 59, 30)]
    if chunks and Counter(chunks).most_common(1)[0][1] >= 5:
        return True
    return False


def session_output(session: Any) -> str:
    """Return full assistant visible output, including any structured ``tool_calls`` rendered as XML."""
    parts: list[str] = []
    for m in reversed(session.messages):
        if m.get("role") == "assistant":
            txt = (m.get("content") or "").strip()
            if txt:
                parts.append(txt)
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                name = fn.get("name", "")
                if name:
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    p = "".join(
                        f"<parameter={k}>{json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v}</parameter>"
                        for k, v in (args or {}).items()
                    )
                    parts.append(f"<tool_call><function={name}>{p}</function></tool_call>")
            break
    return "\n".join(parts).strip()


class CritiqueRevise(Pattern):
    """Multi-effort, full-distribution ``proposer -> critic -> reviser`` pattern."""

    name = "critique_revise"
    roles = ("proposer", "critic", "reviser")
    outcome = "reviser"
    weights = {
        "proposer": {"correct": 1.0, "loop": -0.5},
        "critic": {"review": 1.0, "loop": -0.5},
        "reviser": {"revise": 1.0, "correct": 0.0, "loop": -0.5},
    }

    def __init__(
        self,
        weights=None,
        threshold: float = 0.5,
        max_draft_chars: int = 1800,
        effort_field: str = "reasoning_effort",
        family_field: str = "family",
        answer_tag: str = "",
        **options,
    ):
        super().__init__(weights, answer_tag=answer_tag, **options)
        self.threshold = threshold
        self.max_draft_chars = max_draft_chars
        self.effort_field = effort_field
        self.family_field = family_field

    def answer_of(self, session: Any) -> str | None:
        if session.finish in ("stop", "env_done", "turns", "max_turns"):
            out = session_output(session)
            return out or None
        return None

    def partners(self):
        def oracle_answer(messages, row):
            if row.get(self.family_field) == "tool_dec" and row.get("gold_calls"):
                c = row["gold_calls"][0]
                fn = c.get("function", c)
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                p = "".join(f"<parameter={k}>{v}</parameter>" for k, v in (args or {}).items())
                return f"<tool_call><function={fn['name']}>{p}</function></tool_call>"
            return self.say(self.gold(row) or "OK")

        return {
            "proposer": {"oracle": oracle_answer, "silent": lambda messages: ""},
            "critic": {"oracle": lambda messages, row: "VERDICT: KEEP\nCorrect.", "silent": lambda messages: ""},
            "reviser": {"oracle": oracle_answer, "silent": lambda messages: ""},
        }

    async def run(self, episode: Episode, row: dict[str, Any]) -> None:
        self.required(row)
        lang = self.language(row)
        family = str(row.get(self.family_field) or "reasoning")
        task_text = self.task(row)
        tools = row.get("tools") or None

        effort = str(row.get(self.effort_field) or "auto").strip().lower()
        tok_map = EFFORT_TOKENS_REASONING if family == "reasoning" else EFFORT_TOKENS_FAST
        if effort not in tok_map:
            effort = "auto"
        p_tokens = tok_map[effort]
        c_effort = "none" if effort == "none" else ("low" if effort in ("low", "medium") else "medium")
        if family == "reasoning":
            c_tokens = 2048 if c_effort == "none" else (4096 if c_effort == "low" else 8192)
        else:
            c_tokens = 1024 if c_effort == "none" else 2048

        p_kwargs: dict[str, Any] = {"chat_template_kwargs": {"reasoning_effort": effort}}
        wrapped_tools = schema_tools(tools)
        if wrapped_tools:
            p_kwargs["tools"] = wrapped_tools
            p_kwargs["max_turns"] = 1

        proposer = await episode.run(
            "proposer",
            self.solver_messages(row),
            max_new_tokens=p_tokens,
            max_completion_tokens=p_tokens,
            **p_kwargs,
        )
        init_score = (await self.pay(proposer, row)).score
        proposer_full = session_output(proposer)
        is_repeat = row.get("source") == "edge_if:repeat_exact"
        p_loop = (
            0.0
            if (is_repeat and (init_score or 0.0) >= self.threshold)
            else (1.0 if has_repetition_loop(proposer_full) else 0.0)
        )
        proposer.reward("loop", p_loop)
        draft = _strip_think(proposer_full, self.max_draft_chars)

        rubric = CRITIC_RUBRIC.get(family, CRITIC_RUBRIC["reasoning"]).get(lang, CRITIC_RUBRIC["reasoning"]["en"])
        tools_block = format_tools_brief(tools) if tools else ""
        c_prompt = CRITIC_TEMPLATE[lang].format(rubric=rubric, tools_block=tools_block, task=task_text, draft=draft)
        critic = await episode.run(
            "critic",
            [user(c_prompt)],
            max_new_tokens=c_tokens,
            max_completion_tokens=c_tokens,
            chat_template_kwargs={"reasoning_effort": c_effort},
        )
        critique_raw = _strip_think(critic.text if critic.ok else "", self.max_draft_chars)
        c_loop = 1.0 if has_repetition_loop(critic.text if critic.ok else "") else 0.0
        verdict_word = tagged_word(critique_raw, "VERDICT", ("keep", "fix"))

        r_prompt = REVISER_TEMPLATE[lang].format(task=task_text, draft=draft, critique=critique_raw)
        reviser = await episode.run(
            "reviser",
            [user(r_prompt)],
            max_new_tokens=p_tokens,
            max_completion_tokens=p_tokens,
            **p_kwargs,
        )
        final_score = (await self.pay(reviser, row)).score
        reviser_full = session_output(reviser)
        r_loop = (
            0.0
            if (is_repeat and (final_score or 0.0) >= self.threshold)
            else (1.0 if has_repetition_loop(reviser_full) else 0.0)
        )
        reviser.reward("loop", r_loop)

        init_right = init_score is not None and init_score >= self.threshold
        final_right = final_score is not None and final_score >= self.threshold
        if verdict_word is None:
            review: float | None = -1.0
        elif init_score is None or final_score is None:
            review = None  # verifier outage: do not punish the critic
        elif init_right:
            if verdict_word == "keep" and final_right:
                review = 1.0 - (0.15 if len(critique_raw) > 400 else 0.0)
            else:
                review = -1.0
        else:
            if verdict_word == "fix":
                review = 2.0 if final_right else 0.4
            else:
                review = -2.0

        lift = None if final_score is None or init_score is None else final_score - init_score
        delta = 0.0
        if not init_right and final_right:
            delta = 1.0
        elif init_right and not final_right:
            delta = -1.0

        critic.reward("review", review)
        critic.reward("loop", c_loop)
        critic.reward("metric/lift", lift)
        critic.reward("metric/init_score", init_score)
        critic.reward("metric/final_score", final_score)
        critic.reward("metric/verdict_fix", 1.0 if verdict_word == "fix" else 0.0)
        reviser.reward("revise", None if final_score is None else final_score + 0.25 * delta)
        reviser.reward("metric/delta", delta)
        reviser.reward("metric/revision_lift", lift)
        proposer.reward(f"metric/fam_{family}", init_score)
        reviser.reward(f"metric/fam_{family}", final_score)
