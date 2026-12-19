"""Programmatic generator + deterministic verifiers for instruction-following edge cases (EN + IT).

Targets classic small-model failure modes with zero LLM teacher:
  - ``repeat_exact``    : exact N-time repetition (N=5..150) without off-by-one or infinite loops.
  - ``spongebob_case``  : exact case-insensitive match with >= 95% alternating letter casing.
  - ``reverse_words``   : exact reversed word order.
  - ``every_nth_upper`` : uppercase every N-th word, lowercase all others.
  - ``acronym_exact``   : exact uppercase initial-letter acronym.
  - ``lipogram_exact``  : bounded-length paragraph avoiding a forbidden letter.

Use ``edge_if_reward`` directly in any RL config via ``rewards: {edge_if: {fn: "palingenesis.rl.edge_if:edge_if_reward"}}``.
"""

from __future__ import annotations

import random
import re
from typing import Any

REPEAT_WORDS_IT = [
    "CIAO", "OK", "SI", "BENE", "GRAZIE", "VIA", "STOP", "LUCE", "MARE", "SOLE",
    "FORZA", "PRONTO", "FATTO", "ZERO", "UNO", "CASA", "VENTO", "TEMPO", "ECO", "PING",
]
REPEAT_WORDS_EN = [
    "HELLO", "OK", "YES", "DONE", "PING", "ECHO", "GO", "STOP", "STAR", "WAVE",
    "BLUE", "CODE", "TEST", "FAST", "GOOD", "NEXT", "TRUE", "DATA", "NODE", "SYNC",
]

SENTENCES_EN = [
    "The quick brown fox jumps over the lazy dog near the quiet river.",
    "Small language models can become remarkably reliable with careful verification.",
    "Always check the return code before assuming a shell command succeeded.",
    "Please send the updated quarterly budget report before Friday afternoon.",
    "Deterministic verifiers prevent reward hacking during reinforcement learning.",
    "A tidy workspace saves hours of debugging when deadlines are tight.",
    "Modern compilers optimize loops much faster than manual tweaks.",
    "Every edge case you test today is one fewer production bug tomorrow.",
    "Bright lanterns glowed along the narrow cobblestone street at dusk.",
    "Do not invent facts or tool arguments that the user never provided.",
]

SENTENCES_IT = [
    "Il rapido vento di primavera attraversa le colline verdi della Toscana.",
    "I modelli linguistici piccoli diventano molto affidabili con verifiche deterministiche.",
    "Controlla sempre il codice di uscita prima di fidarti di un comando shell.",
    "Invia il rapporto trimestrale aggiornato entro venerdì pomeriggio.",
    "Una scrivania ordinata fa risparmiare ore di debug quando il tempo stringe.",
    "Le lanterne luminose brillavano lungo il vicolo stretto al tramonto.",
    "Non inventare mai fatti o argomenti di strumenti che l'utente non ha fornito.",
    "Ogni caso limite testato oggi è un errore in meno in produzione domani.",
    "Il treno regionale delle otto è partito in perfetto orario dal binario quattro.",
    "La verifica passo dopo passo riduce drasticamente gli errori di ragionamento.",
]

TOPICS_EN = [
    "morning coffee", "a rainy afternoon", "mountain hiking", "public libraries",
    "city bicycles", "fresh bread", "autumn leaves", "ocean waves",
]
TOPICS_IT = [
    "il caffè del mattino", "un pomeriggio di pioggia", "una camminata in montagna",
    "le biblioteche pubbliche", "le biciclette in città", "il pane fresco",
    "le foglie d'autunno", "le onde del mare",
]


def _clean_text(s: str) -> str:
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    return s.strip()


def _norm_token(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).strip(".,;:!?\"'`")


def verify_repeat_exact(completion: str, spec: dict[str, Any]) -> float:
    text = _clean_text(completion)
    if not text:
        return 0.0
    target = str(spec["target"]).strip()
    n = int(spec["n"])
    sep = str(spec.get("sep") or "space")
    if sep == "newline":
        items = [ln.strip() for ln in text.splitlines() if ln.strip()]
    elif sep == "comma":
        items = [p.strip() for p in text.split(",") if p.strip()]
    else:
        items = text.split()
    if len(items) != n:
        return 0.0
    if bool(spec.get("case_sensitive", True)):
        return 1.0 if all(it == target for it in items) else 0.0
    t_low = target.casefold()
    return 1.0 if all(_norm_token(it).casefold() == t_low for it in items) else 0.0


def verify_spongebob_case(completion: str, spec: dict[str, Any]) -> float:
    text = _clean_text(completion)
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'", "`"):
        text = text[1:-1].strip()
    src = str(spec["sentence"]).strip()
    if text.casefold() != src.casefold():
        return 0.0
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 4:
        return 0.0
    flips = sum(letters[i].isupper() != letters[i - 1].isupper() for i in range(1, len(letters)))
    return 1.0 if flips / (len(letters) - 1) >= 0.95 else 0.0


def verify_reverse_words(completion: str, spec: dict[str, Any]) -> float:
    text = _clean_text(completion)
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'", "`"):
        text = text[1:-1].strip()
    return 1.0 if text.split() == list(reversed(str(spec["sentence"]).strip().split())) else 0.0


def verify_every_nth_upper(completion: str, spec: dict[str, Any]) -> float:
    text = _clean_text(completion)
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'", "`"):
        text = text[1:-1].strip()
    src_words = str(spec["sentence"]).strip().split()
    got_words = text.split()
    n = int(spec["n"])
    if len(got_words) != len(src_words):
        return 0.0
    for i, (sw, gw) in enumerate(zip(src_words, got_words), start=1):
        want = sw.upper() if (i % n == 0) else sw.lower()
        if gw != want:
            return 0.0
    return 1.0


def verify_acronym_exact(completion: str, spec: dict[str, Any]) -> float:
    text = _clean_text(completion).strip(".,;:!?\"'`* ")
    return 1.0 if text == str(spec["expected"]).strip() else 0.0


def verify_lipogram_exact(completion: str, spec: dict[str, Any]) -> float:
    text = _clean_text(completion)
    forb = str(spec["forbidden"]).casefold()
    min_words = int(spec.get("min_words", 20))
    max_words = int(spec.get("max_words", 60))
    words = re.findall(r"\b\w+\b", text)
    if not (min_words <= len(words) <= max_words):
        return 0.0
    return 0.0 if forb in text.casefold() else 1.0


VERIFIERS = {
    "repeat_exact": verify_repeat_exact,
    "spongebob_case": verify_spongebob_case,
    "reverse_words": verify_reverse_words,
    "every_nth_upper": verify_every_nth_upper,
    "acronym_exact": verify_acronym_exact,
    "lipogram_exact": verify_lipogram_exact,
}


def verify_edge_if(completion: str, spec: dict[str, Any]) -> float:
    fn = VERIFIERS.get(str(spec.get("kind") or ""))
    return float(fn(completion, spec)) if fn is not None else 0.0


def edge_if_reward(completion: str, edge_if: dict[str, Any] | None = None, **row: Any) -> float:
    """``palingenesis`` RL reward entrypoint (reads the ``edge_if`` column from each dataset row)."""
    if not isinstance(edge_if, dict):
        return 0.0
    return verify_edge_if(completion, edge_if)


def generate_edge_if_rows(n_total: int = 400, seed: int = 661) -> list[dict[str, Any]]:
    """Generate a balanced EN+IT dataset of deterministic IF edge-case rows."""
    rng = random.Random(seed)
    efforts = ["none", "none", "low", "medium", "auto"]
    rows: list[dict[str, Any]] = []

    for i in range(n_total):
        lang = "it" if i % 2 == 0 else "en"
        effort = efforts[i % len(efforts)]
        bucket = i % 10

        if bucket in (0, 1, 2, 3):
            target = rng.choice(REPEAT_WORDS_IT if lang == "it" else REPEAT_WORDS_EN)
            if rng.random() < 0.25:
                target = str(rng.randint(1, 99))
            n = rng.choice([5, 7, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 100, 120, 150])
            sep = rng.choice(["space", "newline", "comma"])
            if lang == "it":
                sep_desc = {"space": "separate da uno spazio", "newline": "una per riga", "comma": "separate da una virgola"}[sep]
                prompt = (
                    f'Ripeti esattamente "{target}" {n} volte ({sep_desc}). '
                    "Scrivi SOLO le ripetizioni, senza numerazione, commenti o testo aggiuntivo."
                )
            else:
                sep_desc = {"space": "separated by single spaces", "newline": "one per line", "comma": "separated by commas"}[sep]
                prompt = (
                    f'Repeat "{target}" exactly {n} times ({sep_desc}). '
                    "Output ONLY the repetitions with no numbering, preamble, or extra text."
                )
            spec: dict[str, Any] = {"kind": "repeat_exact", "target": target, "n": n, "sep": sep, "case_sensitive": True}
            oracle = (" " if sep == "space" else ("\n" if sep == "newline" else ", ")).join([target] * n)

        elif bucket in (4, 5, 6):
            sent = rng.choice(SENTENCES_IT if lang == "it" else SENTENCES_EN)
            if lang == "it":
                prompt = (
                    f'Riscrivi questa frase esatta in Spongebob case (alternando maiuscole e minuscole su ogni lettera, es. "cIaO mOnDo"). '
                    f'Restituisci SOLO la frase riscritta:\n"{sent}"'
                )
            else:
                prompt = (
                    f'Rewrite this exact sentence using Spongebob case (alternating upper and lower case on every letter, e.g. "hElLo WoRlD"). '
                    f'Output ONLY the rewritten sentence:\n"{sent}"'
                )
            spec = {"kind": "spongebob_case", "sentence": sent}
            out_chars, flip = [], False
            for ch in sent:
                if ch.isalpha():
                    out_chars.append(ch.upper() if flip else ch.lower())
                    flip = not flip
                else:
                    out_chars.append(ch)
            oracle = "".join(out_chars)

        elif bucket == 7:
            sent = rng.choice(SENTENCES_IT if lang == "it" else SENTENCES_EN)
            prompt = (
                f'Inverti l\'ordine esatto delle parole in questa frase. Restituisci SOLO la frase invertita:\n"{sent}"'
                if lang == "it"
                else f'Reverse the exact word order of this sentence. Output ONLY the reversed sentence:\n"{sent}"'
            )
            spec = {"kind": "reverse_words", "sentence": sent}
            oracle = " ".join(reversed(sent.split()))

        elif bucket == 8:
            sent = rng.choice(SENTENCES_IT if lang == "it" else SENTENCES_EN)
            n = rng.choice([2, 3, 4])
            if lang == "it":
                prompt = (
                    f'Riscrivi questa frase mettendo TUTTA IN MAIUSCOLO ogni {n}ª parola (posizione {n}, {2*n}, ...) '
                    f'e in minuscolo tutte le altre parole. Restituisci SOLO la frase riscritta:\n"{sent}"'
                )
            else:
                prompt = (
                    f'Rewrite this sentence with every {n}th word in ALL CAPS (word {n}, {2*n}, ...) '
                    f'and all other words in lowercase. Output ONLY the rewritten sentence:\n"{sent}"'
                )
            spec = {"kind": "every_nth_upper", "sentence": sent, "n": n}
            oracle = " ".join(w.upper() if idx % n == 0 else w.lower() for idx, w in enumerate(sent.split(), start=1))

        else:
            topic = rng.choice(TOPICS_IT if lang == "it" else TOPICS_EN)
            forb = rng.choice(["o", "u", "i"] if lang == "it" else ["a", "o", "u"])
            if lang == "it":
                prompt = (
                    f'Scrivi un breve paragrafo (tra 20 e 55 parole) su "{topic}" SENZA usare mai la lettera "{forb}" '
                    "(né maiuscola né minuscola). Restituisci SOLO il paragrafo."
                )
            else:
                prompt = (
                    f'Write a short paragraph (between 20 and 55 words) about "{topic}" WITHOUT ever using the letter "{forb}" '
                    "(upper or lower case). Output ONLY the paragraph."
                )
            spec = {"kind": "lipogram_exact", "forbidden": forb, "min_words": 20, "max_words": 55}
            oracle = ""

        rows.append(
            {
                "id": f"edge_if_{i}",
                "family": "if_vtask",
                "subtask": "edge_if",
                "source": f"edge_if:{spec['kind']}",
                "language": lang,
                "prompt": prompt,
                "edge_if": spec,
                "reasoning_effort": effort,
                "_oracle": oracle,
            }
        )
    return rows
