"""Test on-policy distillation: token bridge, prompt pool, formatting, sources, config."""

import collections
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, "src")

CONFIGS = Path(__file__).parent.parent / "configs"

# ---------------------------------------------------------------------------
# Token bridge
# ---------------------------------------------------------------------------

SHARED = 128256
IM_END = 128256  # student-only ChatML terminator
EOT_ID = 128009  # teacher end-of-turn
END_OF_TEXT = 128001  # shared end-of-text


class FakeTokenizer:
    """Just enough tokenizer surface for TokenBridge/check_compatible."""

    def __init__(self, vocab_size, eos_token, tokens, byte_offset=0):
        self._vocab_size = vocab_size
        self._tokens = tokens  # name -> id
        self.eos_token = eos_token
        self.eos_token_id = tokens.get(eos_token)
        self.pad_token_id = None
        self._byte_offset = byte_offset  # shift ids to simulate a diverging tokenizer

    def __len__(self):
        return self._vocab_size

    def convert_tokens_to_ids(self, name):
        return self._tokens.get(name)

    def encode(self, text, add_special_tokens=False):
        return [(b + self._byte_offset) % 256 for b in text.encode()]


def make_pair(**student_kwargs):
    student = FakeTokenizer(
        vocab_size=SHARED + 6,
        eos_token="<|im_end|>",
        tokens={"<|im_end|>": IM_END, "<|end_of_text|>": END_OF_TEXT, "<|eot_id|>": EOT_ID},
        **student_kwargs,
    )
    teacher = FakeTokenizer(
        vocab_size=SHARED,
        eos_token="<|eot_id|>",
        tokens={"<|eot_id|>": EOT_ID, "<|end_of_text|>": END_OF_TEXT},
    )
    return student, teacher


def test_bridge_from_tokenizers_explicit_map():
    from palingenesis.opd.token_bridge import TokenBridge

    student, teacher = make_pair()
    bridge = TokenBridge.from_tokenizers(student, teacher, eos_map={"<|im_end|>": "<|eot_id|>"})
    assert bridge.shared_vocab_size == SHARED
    assert bridge.swap == {IM_END: EOT_ID}


def test_bridge_auto_eos_map():
    """Empty eos_map: student eos (outside shared vocab) maps to teacher eos."""
    from palingenesis.opd.token_bridge import TokenBridge

    student, teacher = make_pair()
    bridge = TokenBridge.from_tokenizers(student, teacher)
    assert bridge.swap == {IM_END: EOT_ID}


def test_bridge_clean_completion():
    from palingenesis.opd.token_bridge import TokenBridge

    bridge = TokenBridge(shared_vocab_size=SHARED, swap={IM_END: EOT_ID})
    stops = (IM_END, END_OF_TEXT)
    # cut at first stop token, inclusive (stopping is supervised too)
    assert bridge.clean_completion([1, 2, IM_END, 3, 4], stops) == [1, 2, IM_END]
    assert bridge.clean_completion([1, 2, END_OF_TEXT], stops) == [1, 2, END_OF_TEXT]
    # unmapped out-of-shared-vocab token truncates BEFORE it (teacher can't score it)
    assert bridge.clean_completion([1, 2, SHARED + 3, 4], stops) == [1, 2]
    assert bridge.clean_completion([5, 6, 7], stops) == [5, 6, 7]
    # a stop token the teacher cannot embed ends the completion without being scored
    assert bridge.clean_completion([1, SHARED + 4], stops + (SHARED + 4,)) == [1]


def test_bridge_to_teacher():
    from palingenesis.opd.token_bridge import TokenBridge

    bridge = TokenBridge(shared_vocab_size=SHARED, swap={IM_END: EOT_ID})
    assert bridge.to_teacher([1, 2, IM_END]) == [1, 2, EOT_ID]
    assert bridge.to_teacher([1, 2, END_OF_TEXT]) == [1, 2, END_OF_TEXT]


def test_check_compatible_passes_and_rejects_divergence():
    from palingenesis.opd.token_bridge import TokenBridge, TokenBridgeError, check_compatible

    student, teacher = make_pair()
    bridge = TokenBridge.from_tokenizers(student, teacher, eos_map={"<|im_end|>": "<|eot_id|>"})
    check_compatible(student, teacher, bridge)  # must not raise

    diverging, teacher = make_pair(byte_offset=1)
    with pytest.raises(TokenBridgeError, match="diverge"):
        check_compatible(diverging, teacher, bridge)


def test_check_compatible_rejects_bad_swap():
    from palingenesis.opd.token_bridge import TokenBridge, TokenBridgeError, check_compatible

    student, teacher = make_pair()
    inside_shared = TokenBridge(shared_vocab_size=SHARED, swap={100: EOT_ID})
    with pytest.raises(TokenBridgeError, match="inside the shared vocab"):
        check_compatible(student, teacher, inside_shared)
    outside_teacher = TokenBridge(shared_vocab_size=SHARED, swap={IM_END: SHARED + 1})
    with pytest.raises(TokenBridgeError, match="outside the teacher vocab"):
        check_compatible(student, teacher, outside_teacher)


def test_bridge_rejects_student_smaller_than_teacher():
    from palingenesis.opd.token_bridge import TokenBridge, TokenBridgeError

    student, teacher = make_pair()
    with pytest.raises(TokenBridgeError, match="smaller"):
        TokenBridge.from_tokenizers(teacher, student)  # teacher eos (IM_END) lies past student vocab


def test_bridge_allows_teacher_with_extra_reserved_tail_tokens():
    """Same-family teacher extending the shared vocab with extra tail tokens (e.g. Qwen3.5 <- Qwen4)
    shares 0..len(student)-1 when the teacher's EOS lies inside the shared base vocabulary."""
    from palingenesis.opd.token_bridge import TokenBridge, check_compatible

    student = FakeTokenizer(vocab_size=SHARED, eos_token="<|im_end|>", tokens={"<|im_end|>": EOT_ID})
    teacher = FakeTokenizer(vocab_size=SHARED + 243, eos_token="<|im_end|>", tokens={"<|im_end|>": EOT_ID})
    bridge = TokenBridge.from_tokenizers(student, teacher)
    assert bridge.shared_vocab_size == SHARED and bridge.swap == {}
    check_compatible(student, teacher, bridge)


# ---------------------------------------------------------------------------
# Prompt pool
# ---------------------------------------------------------------------------


def test_question_hash_normalizes_accents_case_punctuation():
    from palingenesis.opd.pool import question_hash

    assert question_hash("Perché l'uovo?") == question_hash("perche luovo")
    assert question_hash("A") != question_hash("B")


def test_split_pool_deterministic_and_disjoint():
    from palingenesis.opd.pool import question_hash, split_pool

    rows = [{"question": f"q{i}", "options": [("A", "x"), ("B", "y")], "answer": "A"} for i in range(50)]
    train1, dev1 = split_pool(rows, dev_size=10, seed=0)
    train2, dev2 = split_pool(list(reversed(rows)), dev_size=10, seed=0)

    assert len(dev1) == 10 and len(train1) == 40
    # hash-ranked: same dev set regardless of input order or seed
    assert {r["question"] for r in dev1} == {r["question"] for r in dev2}
    dev_hashes = {question_hash(r["question"]) for r in dev1}
    assert all(question_hash(r["question"]) not in dev_hashes for r in train1)


def test_split_pool_with_duplicated_rows():
    """Upweighted (duplicated) pools: dev stays unique, no dev question leaks into train."""
    from palingenesis.opd.pool import question_hash, split_pool

    rows = [{"question": f"q{i}", "options": [("A", "x"), ("B", "y")], "answer": "A"} for i in range(30)]
    duplicated = rows + rows[:15] * 3  # upweight the first 15 questions x4
    train, dev = split_pool(duplicated, dev_size=10)

    dev_questions = [r["question"] for r in dev]
    assert len(dev_questions) == len(set(dev_questions)) == 10
    dev_hashes = {question_hash(q) for q in dev_questions}
    assert all(question_hash(r["question"]) not in dev_hashes for r in train)
    # train keeps the duplicates of non-dev questions (that's the upweighting)
    assert len(train) > 30 - 10


def test_pool_roundtrip(tmp_path):
    from palingenesis.opd.pool import load_pool, write_pool

    rows = [
        {"question": "q", "options": [["A", "sì"], ["B", "no"]], "answer": "A", "category": "storia", "source": "test"}
    ]
    path = tmp_path / "pool.jsonl"
    assert write_pool(rows, str(path)) == 1
    loaded = load_pool(str(path))
    assert loaded[0]["options"] == [("A", "sì"), ("B", "no")]


def test_valid_row_rejects_malformed():
    from palingenesis.opd.pool import valid_row

    opts = [("A", "x"), ("B", "y")]
    assert valid_row("q", opts, "A")
    assert not valid_row("", opts, "A")  # no question
    assert not valid_row("q", opts, "C")  # answer not among options
    assert not valid_row("q", [("A", "x")], "A")  # single option
    assert not valid_row("q", [("A", " "), ("B", "y")], "A")  # blank option text


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

ROW = {
    "question": "Chi scrisse la Divina Commedia?",
    "options": [("A", "Dante"), ("B", "Petrarca")],
    "answer": "A",
    "category": "letteratura",
}


def test_default_templates_are_neutral_english():
    from palingenesis.opd.formatting import build_user_query

    q = build_user_query(ROW, fast=True)
    assert q.startswith("Answer the following multiple-choice question about 'letteratura'.")
    assert "A) Dante\nB) Petrarca" in q
    assert "one of AB" in q
    assert q.endswith("Answer:")

    cot = build_user_query(ROW, fast=False)
    assert "'Answer: LETTER'" in cot
    assert not cot.endswith("Answer:")


def test_italic_config_templates_render_verbatim():
    """The example config carries ITALIC's exact prompt bytes — the benchmark
    policy lives in the config, and this locks the reproduction path."""
    from palingenesis.opd.config import OPDConfig
    from palingenesis.opd.formatting import build_user_query

    config = OPDConfig.from_yaml(CONFIGS / "distill_opd.yaml")
    assert config.validate() == []
    source = config.sources["italic"]
    assert source.system_message == "Sei un assistente utile."

    assert build_user_query(ROW, fast=True, template=source.fast_template) == (
        "Rispondi alla seguente domanda a scelta multipla sull'argomento 'letteratura'. "
        "La tua risposta deve essere nel seguente formato: 'LETTERA' (senza virgolette) "
        "dove LETTERA è una tra AB. Scrivi solo la lettera corrispondente alla tua "
        "risposta senza spiegazioni.\n\nChi scrisse la Divina Commedia?\n\n"
        "A) Dante\nB) Petrarca\n\nRisposta:"
    )
    assert build_user_query(ROW, fast=False, template=source.cot_template) == (
        "Rispondi alla seguente domanda a scelta multipla sull'argomento 'letteratura'. "
        "L'ultima riga della tua risposta deve essere nel seguente formato: "
        "'Risposta: LETTERA' (senza virgolette) dove LETTERA è una tra AB. "
        "Ragiona brevemente prima di rispondere.\n\nChi scrisse la Divina Commedia?\n\n"
        "A) Dante\nB) Petrarca"
    )


def test_template_placeholder_validation():
    from palingenesis.opd.config import OPDConfigError

    config = _valid_base_config()
    source = config.sources["pool"]
    source.format = "mcqa"
    source.shots_path = "shots.jsonl"
    source.fast_template = "{question}\n{options}\n{merged_letters}"
    assert config.validate() == []

    source.fast_template = "{question}\n{options}\n{answer_key}"  # unknown field
    with pytest.raises(OPDConfigError, match="unknown placeholders"):
        config.validate()

    source.fast_template = "{question} only"  # missing {options}
    with pytest.raises(OPDConfigError, match="missing required"):
        config.validate()


def test_build_messages_structure():
    from palingenesis.opd.formatting import DEFAULT_SYSTEM_MESSAGE, build_messages

    shot = dict(ROW, question="Altro quesito?")
    messages = build_messages(ROW, few_shots=[shot], fast=True)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[0]["content"] == DEFAULT_SYSTEM_MESSAGE
    assert messages[2]["content"] == "A"  # shots answer with the bare letter

    custom = build_messages(ROW, system_message="Sei un esperto.")
    assert custom[0]["content"] == "Sei un esperto."


def test_renderer_regimes():
    from palingenesis.opd.formatting import PromptRenderer

    pool = [dict(ROW, question=f"q{i}") for i in range(30)]
    shots = [dict(ROW, question="shot")]
    renderer = PromptRenderer(pool, shots, p_reference_shots=1.0, p_pool_shots=0.0, rng=random.Random(0))
    messages, row, fast = renderer.sample()
    assert fast is True  # cot_fraction=0
    assert messages[1]["content"].count("shot") == 1  # the reference shot turn

    zero = PromptRenderer(pool, [], p_reference_shots=0.0, p_pool_shots=0.0, rng=random.Random(0))
    messages, _, _ = zero.sample()
    assert [m["role"] for m in messages] == ["system", "user"]

    pooled = PromptRenderer(pool, [], p_reference_shots=0.0, p_pool_shots=1.0, pool_shots_max_k=3, rng=random.Random(0))
    messages, row, _ = pooled.sample()
    n_shots = sum(1 for m in messages if m["role"] == "assistant")
    assert 1 <= n_shots <= 3
    # the target row is never one of its own shots
    assert all(row["question"] not in m["content"] for m in messages[1:-1])


def test_extract_letter():
    from palingenesis.opd.formatting import extract_letter

    assert extract_letter("Risposta: B") == "B"
    assert extract_letter("A") == "A"
    assert extract_letter("nessuna lettera") is None
    # CoT: incidental capitals early, answer at the end
    cot = "A causa della regola X, la risposta corretta è B"
    assert extract_letter(cot) == "A"  # first (wrong for CoT)
    assert extract_letter(cot, last=True) == "B"


def test_extract_number():
    from palingenesis.opd.formatting import extract_number

    assert extract_number("3 apples + 4 = 7\nAnswer: 7") == "7"
    assert extract_number("Answer: $1,250.50 total, 3 items") == "1250.50"  # after "Answer:", not the last
    assert extract_number("so it is -12") == "-12"  # no "Answer:": the last number
    assert extract_number("no digits") is None


def test_letter_token_ids():
    from palingenesis.opd.formatting import letter_token_ids

    class SingleTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(text)]

    ids = letter_token_ids(SingleTokenizer(), letters="ABC")
    assert ids == {"A": 65, "B": 66, "C": 67}

    class MultiTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [1, 2]

    with pytest.raises(ValueError, match="single-token"):
        letter_token_ids(MultiTokenizer(), letters="A")


def test_load_reference_shots_both_layouts(tmp_path):
    from palingenesis.opd.formatting import load_reference_shots

    path = tmp_path / "shots.jsonl"
    path.write_text(
        json.dumps({"question": "q1", "options": [{"A": "x"}, {"B": "y"}], "answer": "A", "category": "c"})
        + "\n"
        + json.dumps({"question": "q2", "options": [["A", "x"], ["B", "y"]], "answer": "B", "category": "c"})
        + "\n"
    )
    shots = load_reference_shots(str(path))
    assert shots[0]["options"] == [("A", "x"), ("B", "y")]
    assert shots[1]["options"] == [("A", "x"), ("B", "y")]


# ---------------------------------------------------------------------------
# Prompt sources
# ---------------------------------------------------------------------------


class FakeEngine:
    """Engine stub: greedy answers 'A' (or "Answer: 7") to everything; dev_kl returns a constant."""

    def __init__(self, answer="A"):
        self.calls = []
        self.answer = answer

    def greedy_generate(self, messages_list, max_new_tokens, metas=None):
        self.calls.append(("greedy", len(messages_list), max_new_tokens))
        return [self.answer] * len(messages_list)

    def dev_kl(self, messages_list, max_new_tokens, metas=None):
        self.calls.append(("dev_kl", len(messages_list), max_new_tokens))
        return {"dev_kl": 0.5, "dev_len": 3.0}


def write_mcqa_pool(tmp_path, n=20):
    rows = [
        {
            "question": f"Domanda {i}?",
            "options": [["A", "sì"], ["B", "no"]],
            "answer": "A" if i % 2 == 0 else "B",
            "category": "storia",
            "source": "t",
        }
        for i in range(n)
    ]
    path = tmp_path / "pool.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return path


def test_mcqa_source(tmp_path):
    from palingenesis.opd.config import SourceConfig
    from palingenesis.opd.sources import McqaPoolSource

    source = McqaPoolSource(
        SourceConfig(format="mcqa", path=str(write_mcqa_pool(tmp_path)), dev_size=4, max_new_tokens=16),
        eval_samples=4,
        seed=0,
        rng=random.Random(0),
    )
    messages, mnt, meta = source.sample()
    assert messages[-1]["role"] == "user"
    assert mnt == 16  # cot_fraction=0 -> always fast
    assert "row" in meta and meta["fast"] is True

    engine = FakeEngine()
    metrics = source.evaluate(engine)
    # FakeEngine answers 'A'; half the dev rows have answer 'A'
    assert engine.calls == [("greedy", 4, 8)]
    assert 0.0 <= metrics["dev_acc"] <= 1.0
    assert "dev_acc_cot" not in metrics  # cot_fraction=0: fast eval only

    stats = source.batch_stats([(meta, "A"), (meta, "boh niente lettera")])
    assert stats["format_ok"] == 0.5


def test_mcqa_source_cot_eval(tmp_path):
    """With cot_fraction > 0 the dev metric covers both modes."""
    from palingenesis.opd.config import SourceConfig
    from palingenesis.opd.sources import McqaPoolSource

    config = SourceConfig(
        format="mcqa", path=str(write_mcqa_pool(tmp_path)), dev_size=4, cot_fraction=0.3, cot_max_new_tokens=300
    )
    source = McqaPoolSource(config, eval_samples=4, seed=0, rng=random.Random(0))
    engine = FakeEngine()
    metrics = source.evaluate(engine)
    assert engine.calls == [("greedy", 4, 8), ("greedy", 4, 300)]
    assert {k for k in metrics if not k.endswith("_se")} == {"dev_acc", "dev_acc_cot", "dev_n"}


def write_chat(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def test_messages_source(tmp_path):
    from palingenesis.opd.config import SourceConfig
    from palingenesis.opd.sources import ChatMessagesSource

    rows = [{"messages": [{"role": "user", "content": f"Ciao {i}"}]} for i in range(12)]
    rows.append(
        {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "ends wrong"}]}
    )  # skipped
    config = SourceConfig(path=write_chat(tmp_path / "chat.jsonl", rows), dev_size=3, max_new_tokens=64)
    source = ChatMessagesSource(config, eval_samples=3, seed=0, rng=random.Random(0))
    assert len(source.dev_rows) == 3 and len(source.train_rows) == 9  # 12 usable - 3 dev

    messages, mnt, meta = source.sample()
    assert messages[-1]["role"] == "user" and mnt == 64 and meta == {}

    engine = FakeEngine()
    assert source.evaluate(engine) == {"dev_kl": 0.5, "dev_len": 3.0}  # no answers: no accuracy
    assert engine.calls == [("dev_kl", 3, 64)]
    assert source.batch_stats([({}, "whatever")]) == {}


def test_messages_source_carries_tool_schemas(tmp_path):
    """Rows with "tools": the schemas reach the rollout (meta) and the dev metrics; without tools, nothing changes."""
    from palingenesis.opd.config import SourceConfig
    from palingenesis.opd.formatting import encode_prompt
    from palingenesis.opd.sources import ChatMessagesSource

    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather in a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
    rows = [{"messages": [{"role": "user", "content": f"Meteo {i}?"}], "tools": [tool]} for i in range(6)]
    config = SourceConfig(path=write_chat(tmp_path / "fc.jsonl", rows), dev_size=2, max_new_tokens=16)
    source = ChatMessagesSource(config, eval_samples=2, seed=0, rng=random.Random(0))
    _, _, meta = source.sample()
    assert meta == {"tools": [tool]}

    class ToolsEngine(FakeEngine):
        def dev_kl(self, messages_list, max_new_tokens, metas=None):
            self.calls.append(("dev_kl", [m.get("tools") for m in metas]))
            return {"dev_kl": 0.5, "dev_len": 3.0}

    engine = ToolsEngine()
    source.evaluate(engine)
    assert engine.calls == [("dev_kl", [[tool], [tool]])]

    class Tok:  # records what the chat template receives
        bos_token_id = None

        def apply_chat_template(self, messages, tools=None, **kw):
            self.tools = tools
            return "x"

        def encode(self, text, add_special_tokens=False):
            return [1]

    tok = Tok()
    encode_prompt(tok, rows[0]["messages"], {}, [tool])
    assert tok.tools == [tool]
    encode_prompt(tok, rows[0]["messages"], {})
    assert tok.tools is None


def test_messages_source_dev_path_and_answers(tmp_path):
    """dev_path: the held-out set is another file (a test split); rows with answers get dev_acc."""
    from palingenesis.opd.config import SourceConfig
    from palingenesis.opd.sources import ChatMessagesSource

    train = [{"messages": [{"role": "user", "content": f"q{i}"}], "answer": "1"} for i in range(5)]
    dev = [{"messages": [{"role": "user", "content": f"t{i}"}], "answer": a} for i, a in enumerate(["7", "8", "7.0"])]
    config = SourceConfig(
        path=write_chat(tmp_path / "train.jsonl", train),
        dev_path=write_chat(tmp_path / "dev.jsonl", dev),
        max_new_tokens=32,
    )
    source = ChatMessagesSource(config, eval_samples=10, seed=0, rng=random.Random(0))
    assert len(source.train_rows) == 5 and len(source.dev_rows) == 3
    engine = FakeEngine(answer="so 3 + 4\nAnswer: 7")
    metrics = source.evaluate(engine)
    assert metrics["dev_acc"] == pytest.approx(2 / 3)
    assert engine.calls == [("dev_kl", 3, 32), ("greedy", 3, 32)]


def test_build_source_mixes_the_configured_sources(tmp_path):
    from palingenesis.opd.config import OPDConfig
    from palingenesis.opd.sources import ChatMessagesSource, McqaPoolSource, MixedSource, build_source

    config = OPDConfig()
    config.set("sources.pool.format", "mcqa", "test")
    config.set("sources.pool.path", str(write_mcqa_pool(tmp_path)), "test")
    config.set("sources.pool.dev_size", 4, "test")
    config.set(
        "sources.chat.path",
        write_chat(tmp_path / "chat.jsonl", [{"messages": [{"role": "user", "content": f"c{i}"}]} for i in range(8)]),
        "test",
    )
    config.set("sources.chat.dev_size", 2, "test")
    source = build_source(config, rng=random.Random(0))
    assert isinstance(source, MixedSource)
    assert isinstance(source.subs["pool"], McqaPoolSource) and isinstance(source.subs["chat"], ChatMessagesSource)
    assert {source.sample()[2]["_src"] for _ in range(50)} == {"pool", "chat"}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_opd_config_from_yaml_and_cli(tmp_path):
    from palingenesis.opd.config import OPDConfig

    path = tmp_path / "opd.yaml"
    path.write_text(
        "model:\n  student: my/student\n  chat_template_kwargs: {enable_thinking: false}\n"
        "teachers:\n  big:\n    model: my/teacher\n    eos_map:\n      '<|im_end|>': '<|eot_id|>'\n"
        "sources:\n  chat:\n    path: chat.jsonl\n    teacher: big\n"
        "train:\n  learning_rate: 5.0e-6\n  steps: 100\n"
    )
    config = OPDConfig.from_cli(
        [
            "--config",
            str(path),
            "--train.steps",
            "250",
            "--teachers.big.backend",
            "vllm",
            "--teachers.small.model",
            "my/small",
            "--sources.chat.max_new_tokens",
            "128",
            "--model.stop_tokens",
            "['<|end_of_text|>']",
            "--model.gradient_checkpointing",
            "true",
        ]
    )
    assert config.model.student == "my/student"
    assert config.model.chat_template_kwargs == {"enable_thinking": False}
    assert config.model.stop_tokens == ["<|end_of_text|>"]
    assert config.teachers["big"].eos_map == {"<|im_end|>": "<|eot_id|>"}
    assert config.teachers["big"].backend == "vllm"
    assert config.teachers["small"].model == "my/small"  # a new teacher from the command line
    assert config.sources["chat"].max_new_tokens == 128
    assert config.train.learning_rate == 5.0e-6
    assert config.train.steps == 250  # CLI wins over YAML
    assert config.model.gradient_checkpointing is True
    assert config.teacher_of("chat") == "big"


def test_opd_config_rejects_unknown_and_moved_options(tmp_path):
    from palingenesis.config import ConfigError
    from palingenesis.opd.config import OPDConfig

    def load(text):
        path = tmp_path / "c.yaml"
        path.write_text(text)
        return OPDConfig.from_yaml(path)

    with pytest.raises(ConfigError, match="did you mean teachers.t.model"):
        load("teachers:\n  t:\n    modle: x\n")
    with pytest.raises(ConfigError, match="rollout.batch_prompts"):
        OPDConfig.from_cli(["--rollout.batch_prompt", "3"])
    # the first OPD format's options say where they went
    with pytest.raises(ConfigError, match="moved to `teachers:"):
        load("model:\n  student: s\n  teacher: t\n")
    with pytest.raises(ConfigError, match="replaced by `sources:"):
        load("data:\n  format: messages\n")
    with pytest.raises(ConfigError, match="full_kl is now full_rkl"):
        load("train:\n  loss_fn: full_kl\n")
    with pytest.raises(ConfigError, match="cannot contain dots"):
        load("teachers:\n  qwen3.5:\n    model: x\n")


def _valid_base_config():
    from palingenesis.opd.config import OPDConfig

    config = OPDConfig()
    config.set("model.student", "org/student", "test")
    config.set("teachers.big.model", "org/teacher", "test")
    config.set("sources.pool.path", "pool.jsonl", "test")
    return config


def test_opd_config_validate():
    from palingenesis.opd.config import OPDConfig, OPDConfigError

    assert _valid_base_config().validate() == []

    # student, teacher and source have no defaults — the pair is the experiment's decision
    with pytest.raises(OPDConfigError, match="model.student") as e:
        OPDConfig().validate()
    assert "teacher is required" in str(e.value) and "source is required" in str(e.value)

    def invalid(match, **changes):
        config = _valid_base_config()
        for key, value in changes.items():
            config.set(key.replace("__", "."), value, "test")
        with pytest.raises(OPDConfigError, match=match):
            config.validate()

    invalid(
        "full_rkl needs the teacher's full distribution", teachers__big__backend="vllm", teachers__big__loss="full_rkl"
    )
    invalid("loss must be one of", teachers__big__loss="full_kl")
    invalid("hf backend cannot", rollout__max_staleness=1)
    invalid("not one of the teachers", sources__pool__teacher="nobody")
    invalid("rollout.backend", rollout__backend="tgi")
    invalid("device and offload apply to hf teachers", teachers__big__backend="vllm", teachers__big__offload=True)
    invalid("xtok_spread", loss__xtok_spread="evenly")
    invalid("rs_kd needs the teacher's full distribution", teachers__big__backend="vllm", teachers__big__loss="rs_kd")
    invalid("rs_rounds", loss__rs_rounds=0)
    invalid("rs_temperature", loss__rs_temperature=0.0)
    invalid("token_weighting must be one of", loss__token_weighting="forking")
    invalid("entropy_keep", loss__entropy_keep=0.0)
    invalid("sure_alpha", loss__sure_alpha=-1.0)
    invalid("p_reference_shots", sources__pool__p_reference_shots=0.8, sources__pool__p_pool_shots=0.5)

    config = _valid_base_config()
    config.set("rollout.backend", "vllm", "test")
    config.set("rollout.max_staleness", 1, "test")
    config.set("teachers.big.backend", "vllm", "test")  # auto loss: topk_kl
    assert config.validate() == []

    config.set("sources.pool.cot_fraction", 0.2, "test")  # legal but meaningless for messages
    warnings = config.validate()
    assert len(warnings) == 1 and "cot_fraction" in warnings[0]


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("distill_*.yaml")), ids=lambda p: p.name)
def test_example_configs_load_and_validate(path):
    from palingenesis.opd.config import OPDConfig

    config = OPDConfig.from_yaml(path)
    assert config.validate() == []
    for source in config.sources:
        assert config.teacher_of(source) in config.teachers


# ---------------------------------------------------------------------------
# MixedSource (compose sub-sources into one OPD run)
# ---------------------------------------------------------------------------


class _FakeSub:
    """Minimal PromptSource: samples a fixed mnt, reports a per-source metric."""

    def __init__(self, name, mnt, dev):
        self.name, self.mnt, self.dev = name, mnt, dev

    def sample(self):
        return [{"role": "user", "content": self.name}], self.mnt, {"tag": self.name}

    def evaluate(self, engine):
        return {"dev": self.dev if engine is None else engine}

    def batch_stats(self, rollouts):
        return {"n": float(len(rollouts))}


def test_mixed_source_routes_samples_and_merges_metrics():
    from palingenesis.opd.sources import MixedSource

    a, b = _FakeSub("mcqa", 8, 0.4), _FakeSub("chat", 1024, 0.8)
    m = MixedSource([("mcqa", 1.0, a), ("chat", 1.0, b)], random.Random(0))

    # sample() tags meta with _src and preserves each sub's max_new_tokens
    seen = {}
    for _ in range(300):
        _, mnt, meta = m.sample()
        seen[meta["_src"]] = mnt
    assert seen == {"mcqa": 8, "chat": 1024}

    # evaluate() merges under metric/<name>; a function of the name gives per-source engines
    assert m.evaluate(engine=None) == {"dev/mcqa": 0.4, "dev/chat": 0.8}
    assert m.evaluate(engine=lambda name: len(name)) == {"dev/mcqa": 4, "dev/chat": 4}

    # batch_stats() routes rollouts back to the right sub by _src
    rolls = [({"_src": "mcqa"}, "x"), ({"_src": "mcqa"}, "y"), ({"_src": "chat"}, "z")]
    assert m.batch_stats(rolls) == {"n/mcqa": 2.0, "n/chat": 1.0}


def test_mixed_source_respects_weights():
    from palingenesis.opd.sources import MixedSource

    a, b = _FakeSub("rare", 8, 0.0), _FakeSub("common", 8, 0.0)
    m = MixedSource([("rare", 1.0, a), ("common", 9.0, b)], random.Random(0))
    counts = collections.Counter(m.sample()[2]["_src"] for _ in range(2000))
    assert counts["common"] > counts["rare"] * 4  # ~9:1, generous margin


def test_mixed_source_rejects_bad_construction():
    from palingenesis.opd.sources import MixedSource

    a = _FakeSub("a", 8, 0.0)
    with pytest.raises(ValueError, match="at least one"):
        MixedSource([], random.Random(0))
    with pytest.raises(ValueError, match="duplicate"):
        MixedSource([("a", 1.0, a), ("a", 1.0, a)], random.Random(0))
    with pytest.raises(ValueError, match="weights"):
        MixedSource([("a", 0.0, a)], random.Random(0))


def test_rollout_max_num_seqs():
    """vLLM decodes every sequence of a step at once: prompts x group x regenerated turns
    (x steps in flight), at least vLLM's 256, at most 2048; an explicit setting wins."""
    from palingenesis.opd.config import OPDConfig, SourceConfig, rollout_max_num_seqs

    config = OPDConfig()
    config.rollout.batch_prompts, config.rollout.group_size = 64, 4
    assert rollout_max_num_seqs(config) == 256
    config.rollout.batch_prompts = 128
    assert rollout_max_num_seqs(config) == 512
    config.rollout.max_staleness = 1
    assert rollout_max_num_seqs(config) == 1024
    config.rollout.batch_prompts, config.rollout.group_size, config.rollout.max_staleness = 4, 1, 0
    config.sources = {"agent": SourceConfig(format="agent_traces", branches_per_trace=8)}
    assert rollout_max_num_seqs(config) == 256
    config.rollout.batch_prompts = 1000
    assert rollout_max_num_seqs(config) == 2048
    config.rollout.max_num_seqs = 300
    assert rollout_max_num_seqs(config) == 300


def test_messages_source_rows_carry_template_kwargs_and_may_end_on_tool_results(tmp_path):
    """A row's chat_template_kwargs reach the prompt encoding over the model's (one mix of thinking and non-thinking
    prompts), and a prompt may end on a tool result (a mid-episode agent state the student continues)."""
    from palingenesis.opd.config import SourceConfig
    from palingenesis.opd.orchestrator import Pipeline
    from palingenesis.opd.sources import ChatMessagesSource

    state = [
        {"role": "user", "content": "Luci?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "get_lights", "arguments": {}}}],
        },
        {"role": "tool", "name": "get_lights", "content": '{"status": "ok"}'},
    ]
    rows = [{"messages": state, "chat_template_kwargs": {"enable_thinking": True}} for _ in range(3)]
    rows += [{"messages": [{"role": "user", "content": f"Ciao {i}"}]} for i in range(3)]
    rows += [{"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}]  # skipped
    config = SourceConfig(path=write_chat(tmp_path / "mix.jsonl", rows), dev_size=1, max_new_tokens=16)
    source = ChatMessagesSource(config, eval_samples=1, seed=0, rng=random.Random(0))
    assert len(source.train_rows) + len(source.dev_rows) == 6
    metas = [source.sample()[2] for _ in range(40)]
    assert {"chat_template_kwargs": {"enable_thinking": True}} in metas and {} in metas

    seen = []

    class Tok:
        bos_token_id = None

        def apply_chat_template(self, messages, tools=None, **kw):
            seen.append(kw.get("enable_thinking"))
            return "x"

        def encode(self, text, add_special_tokens=False):
            return [1]

    class Route:
        tokenizer = Tok()

    pipe = Pipeline.__new__(Pipeline)
    pipe.student_tok, pipe.routes, pipe.chat_template_kwargs = Tok(), {"t": Route()}, {"enable_thinking": False}
    pipe.request(state, 16, {"chat_template_kwargs": {"enable_thinking": True}}, "s", "t")
    pipe.request(state, 16, {}, "s", "t")
    assert seen == [True, True, False, False]


def test_privileged_context_reaches_the_teacher_only(tmp_path):
    """sources.<name>.privileged_field: the teacher's prompt carries the row's privileged text on its last user turn
    (not on a trailing tool result); the student's prompt, and rows without the field, are unchanged; dev rows keep
    their privileged text and their template kwargs (dev KL in the row's own thinking mode)."""
    from palingenesis.opd.config import SourceConfig
    from palingenesis.opd.formatting import with_privileged
    from palingenesis.opd.orchestrator import Pipeline
    from palingenesis.opd.sources import ChatMessagesSource

    state = [
        {"role": "user", "content": "Luci?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "get_lights", "arguments": {}}}],
        },
        {"role": "tool", "name": "get_lights", "content": '{"status": "ok"}'},
    ]
    teacher_view = with_privileged(state, "Expected: lights are on.", "{content}\n[ref] {privileged}")
    assert teacher_view[0]["content"] == "Luci?\n[ref] Expected: lights are on." and teacher_view[2] == state[2]
    assert state[0]["content"] == "Luci?"  # the student's copy is untouched
    with pytest.raises(ValueError, match="user turn"):
        with_privileged([{"role": "system", "content": "s"}], "p", "{content}{privileged}")

    rows = [
        {
            "messages": [{"role": "user", "content": f"2+{i}?"}],
            "solution": f"= {2 + i}",
            "chat_template_kwargs": {"enable_thinking": True},
        }
        for i in range(4)
    ]
    rows += [{"messages": [{"role": "user", "content": "plain"}]}]
    config = SourceConfig(
        path=write_chat(tmp_path / "p.jsonl", rows), dev_size=2, max_new_tokens=16, privileged_field="solution"
    )
    source = ChatMessagesSource(config, eval_samples=2, seed=0, rng=random.Random(0))
    metas = {json.dumps(m, sort_keys=True) for m in (source.meta(r) for r in source.train_rows + source.dev_rows)}
    assert json.dumps({}, sort_keys=True) in metas  # the row without the field
    meta = source.meta(rows[1])
    assert meta["teacher_messages"] == [{"role": "user", "content": "2+1?\n\n= 3"}]
    assert meta["chat_template_kwargs"] == {"enable_thinking": True}

    class RecordingEngine(FakeEngine):
        def dev_kl(self, messages_list, max_new_tokens, metas=None):
            self.metas = metas
            return {"dev_kl": 0.5, "dev_len": 3.0}

    engine = RecordingEngine()
    source.evaluate(engine)
    assert engine.metas == [source.meta(r) for r in source.dev_rows[:2]]

    rendered = []

    class Tok:
        bos_token_id = None

        def apply_chat_template(self, messages, tools=None, **kw):
            rendered.append(messages[-1]["content"])
            return messages[-1]["content"]

        def encode(self, text, add_special_tokens=False):
            return [len(text)]

    class Route:
        tokenizer = Tok()

    pipe = Pipeline.__new__(Pipeline)
    pipe.student_tok, pipe.routes, pipe.chat_template_kwargs = Tok(), {"t": Route()}, {}
    request = pipe.request(rows[1]["messages"], 16, meta, "s", "t")
    assert rendered == ["2+1?", "2+1?\n\n= 3"]  # student, then teacher
    assert request.prompt_ids != request.teacher_prompt_ids


def test_privileged_options_are_validated():
    from palingenesis.opd.config import OPDConfig, OPDConfigError

    def errors(**source):
        config = OPDConfig()
        config.set("model.student", "s", "test")
        config.set("teachers.t.model", "t", "test")
        config.set("sources.a.path", "a.jsonl", "test")
        for key, value in source.items():
            config.set(f"sources.a.{key}", value, "test")
        try:
            config.validate()
        except OPDConfigError as exc:
            return str(exc)
        return ""

    assert "privileged" not in errors(privileged_field="solution")
    assert "privileged_template" in errors(privileged_field="solution", privileged_template="{content} only")
    assert "privileged_template" in errors(privileged_field="solution", privileged_template="{content}{privileged}{x}")
    assert "format 'messages' only" in errors(privileged_field="solution", format="mcqa")
    assert "privileged" not in errors(privileged_field="solution", privileged_role="system")
    assert "privileged_role" in errors(privileged_field="solution", privileged_role="assistant")


def test_privileged_context_in_the_system_turn():
    """privileged_role "system": the teacher's system turn carries the note (appended, or a new first turn); the
    user turns stay the user's words, so the teacher does not read the note as something the user said."""
    from palingenesis.opd.formatting import with_privileged

    msgs = [{"role": "user", "content": "Ciao!"}]
    out = with_privileged(msgs, "Nota: rispondi.", "{content}\n\n{privileged}", role="system")
    assert out == [{"role": "system", "content": "Nota: rispondi."}, {"role": "user", "content": "Ciao!"}]
    assert msgs == [{"role": "user", "content": "Ciao!"}]  # the student's copy is untouched
    sys_msgs = [{"role": "system", "content": "Sei utile."}, {"role": "user", "content": "Ciao!"}]
    out = with_privileged(sys_msgs, "Nota: rispondi.", "{content}\n\n{privileged}", role="system")
    assert out[0]["content"] == "Sei utile.\n\nNota: rispondi." and out[1] == sys_msgs[1] and len(out) == 2


def test_samplings_truncation_and_loop_detector():
    import torch

    from palingenesis.opd.formatting import looped
    from palingenesis.opd.rollout import Sampling, samplings, truncate_scores

    assert samplings(0.7, 2) == [Sampling(0.7), Sampling(0.7)]
    assert samplings(Sampling(0.7, 0.8, 20), 1) == [Sampling(0.7, 0.8, 20)]
    assert samplings([Sampling(1.0), 0.0], 2) == [Sampling(1.0), Sampling(0.0)]
    with pytest.raises(ValueError):
        samplings([Sampling()], 2)
    assert Sampling(0.7, top_k=20).truncated and not Sampling(0.7).truncated

    scores = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    kept = lambda s: torch.isfinite(s)[0].tolist()  # noqa: E731
    assert kept(truncate_scores(scores, 2, 1.0)) == [True, True, False, False]
    assert kept(truncate_scores(scores, 0, 0.8)) == [True, True, False, False]  # .5 + .3 reaches .8
    assert kept(truncate_scores(scores, 0, 0.81)) == [True, True, True, False]  # the token crossing top_p stays
    assert kept(truncate_scores(scores, 0, 1.0)) == [True] * 4

    # presence penalty: only tokens generated so far (after the prompt), once each however often they appeared
    from palingenesis.opd.rollout import _RecordLogprobs

    recorder = _RecordLogprobs(Sampling(1.0, presence_penalty=1.5), prompt_width=2)
    logits = torch.zeros(1, 5)
    penalised = recorder(torch.tensor([[0, 1, 3, 3]]), logits)  # prompt [0, 1], generated [3, 3]
    assert penalised.tolist() == [[0.0, 0.0, 0.0, -1.5, 0.0]]
    assert torch.equal(_RecordLogprobs(Sampling(1.0))(torch.tensor([[0, 1, 3, 3]]), logits), logits)

    assert looped("abc", "length")
    assert looped("Ciao! " + "Questa frase si ripete senza fine, ancora e ancora. " * 12, "stop")
    assert not looped("Una risposta normale, con frasi diverse. Poi un'altra idea. Fine.", "stop")
    assert not looped("<think>" + "loop " * 400 + "</think>Risposta breve.", "stop")  # thinking is not judged

    def call(device):
        return f"<tool_call>\n<function=set_device>\n<parameter=device_id>\n{device}\n</parameter>\n<parameter=state>\noff\n</parameter>\n</function>\n</tool_call>\n"

    # 15 parallel calls to one function with different arguments share their markup: not a loop
    assert not looped("".join(call(f"luce_{i}") for i in range(15)), "stop")
    assert looped("".join(call("luce_1") for _ in range(3)), "stop")  # the same call again and again
    assert looped(call("luce_1") + "Fatto. " + "Ho spento tutte le luci della casa adesso. " * 12, "stop")  # text loop


def test_sampling_mix_options_are_validated():
    from palingenesis.opd.config import OPDConfig, OPDConfigError

    def errors(teacher_loss="", eval_sampling=None, **source):
        config = OPDConfig()
        config.set("model.student", "s", "test")
        config.set("teachers.t.model", "t", "test")
        if teacher_loss:
            config.set("teachers.t.loss", teacher_loss, "test")
        config.set("sources.a.path", "a.jsonl", "test")
        if eval_sampling is not None:
            config.set("train.eval_sampling", eval_sampling, "test")
        for key, value in source.items():
            config.set(f"sources.a.{key}", value, "test")
        try:
            config.validate()
        except OPDConfigError as exc:
            return str(exc)
        return ""

    deploy = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
    assert errors(sampling_mix=[deploy, {"weight": 1}]) == ""
    assert "sampled_rkl" in errors("sampled_rkl", sampling_mix=[deploy])
    assert errors("sampled_rkl", sampling_mix=[{"temperature": 1.0}]) == ""  # the student's own sampling
    assert "sampling_mix entries" in errors(sampling_mix=[{"temp": 0.7}])
    assert "top_p" in errors(sampling_mix=[{"top_p": 1.5}])
    assert "positive total weight" in errors(sampling_mix=[{"weight": 0}])
    assert "train.eval_sampling" in errors(eval_sampling={"temperature": 0})
    assert errors(eval_sampling=deploy) == ""
    card = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}  # Qwen3.5 thinking
    assert errors(sampling_mix=[card]) == "" and errors(eval_sampling=card) == ""
    assert "presence_penalty" in errors(sampling_mix=[{"presence_penalty": -1.0}])
    assert "train.eval_sampling" in errors(eval_sampling={"presence_penalty": -1.0})
    # a penalised sampler is not the student's own distribution: importance-weighted losses refuse it
    assert "sampled_rkl" in errors("sampled_rkl", sampling_mix=[{"temperature": 1.0, "presence_penalty": 1.5}])


def test_vllm_greedy_duplicates_share_one_sample():
    """Identical greedy requests (e.g. the same trace trunk drawn twice for prefix caching) are sent as one n=1
    request and the sample is shared; vLLM refuses n > 1 without sampling."""
    from types import SimpleNamespace

    from palingenesis.opd.rollout import VLLMColocateRollout

    sent = []

    class FakeLLM:
        def generate(self, prompts, params, use_tqdm=False):
            sent.extend(params)
            outs = []
            for p, sp in zip(prompts, params):
                if sp.temperature <= 0:
                    assert sp.n == 1  # what vLLM enforces
                tok = p["prompt_token_ids"][-1]
                outs.append(
                    SimpleNamespace(
                        outputs=[
                            SimpleNamespace(token_ids=[tok, k], logprobs=None, finish_reason="stop")
                            for k in range(sp.n)
                        ]
                    )
                )
            return outs

    eng = object.__new__(VLLMColocateRollout)
    eng.llm, eng.version = FakeLLM(), 0
    eng.SamplingParams = lambda **kw: SimpleNamespace(**kw)
    eng.stop_ids = (0,)
    eng._params = lambda n, budget, sampling, final_only=False: SimpleNamespace(
        n=n, max_tokens=budget, temperature=getattr(sampling, "temperature", sampling)
    )
    out = eng.generate([[1, 2], [1, 2], [3]], [1, 1, 1], 0.0)
    assert [r.completion_ids for r in out] == [[2, 0], [2, 0], [3, 0]] and len(sent) == 2
    sent.clear()
    out = eng.generate([[1, 2], [1, 2]], [4, 4], 1.0)  # sampling: one request with n=2, two different samples
    assert len(sent) == 1 and sent[0].n == 2 and out[0].completion_ids != out[1].completion_ids


def test_split_pool_hashes_each_row_once(monkeypatch):
    from palingenesis.opd import pool

    rows = [{"question": f"Question number {i % 40}?"} for i in range(60)]  # 20 duplicated rows
    expected = pool.split_pool(rows, dev_size=10)
    calls = []
    hash_one = pool.question_hash
    monkeypatch.setattr(pool, "question_hash", lambda q: (calls.append(q), hash_one(q))[1])
    assert pool.split_pool(rows, dev_size=10) == expected and len(calls) == len(rows)
    train, dev = expected
    held = {r["question"] for r in dev}
    assert len(held) == 10 and train == [r for r in rows if r["question"] not in held]  # duplicates leave too


def test_vllm_server_close_closes_its_log(tmp_path):
    pytest.importorskip("torch")
    from palingenesis.opd.rollout import VLLMServer

    server = VLLMServer.__new__(VLLMServer)
    server.process, server._log = None, open(tmp_path / "vllm.log", "w")
    log = server._log
    server.close()
    server.close()  # idempotent (close() is also registered with atexit)
    assert log.closed
    remote = VLLMServer.__new__(VLLMServer)  # a server reached at a url opened no log
    remote.process = None
    remote.close()


def test_opd_trust_remote_code_config(tmp_path):
    from palingenesis.opd.config import OPDConfig

    p = tmp_path / "opd.yaml"
    p.write_text(
        "model:\n  student: org/student\n  trust_remote_code: true\n"
        "teachers:\n  q4:\n    model: org/q4\n    backend: vllm\n    url: http://127.0.0.1:8194\n"
        "    trust_remote_code: true\n"
        "sources:\n  s:\n    path: data.jsonl\n    teacher: q4\n"
    )
    cfg = OPDConfig.from_yaml(p)
    assert cfg.model.trust_remote_code is True
    assert cfg.teachers["q4"].trust_remote_code is True
