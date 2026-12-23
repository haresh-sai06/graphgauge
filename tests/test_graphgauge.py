import hashlib
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from graphgauge.config import Config
from graphgauge.evaluate import evaluate, load_cases, regressions
from graphgauge.graph import Graph, normalize_entity
from graphgauge.hotpot import convert
from graphgauge.index import Index, build_index
from graphgauge.ingest import chunk_text, load_folder
from graphgauge.llm import LLM, BudgetExceeded, VertexLLM, parse_json
from graphgauge.retrieve import Retriever, fuse
from graphgauge.scoring import Case, is_correct
from graphgauge.systems import calculate, run_system


class FakeLLM(LLM):
    """Offline model: bag-of-words embeddings and replies taken from a queue or a function."""

    def __init__(self, cfg, replies=None):
        super().__init__(cfg)
        self.replies = list(replies or [])
        self.generated = 0

    def _embed(self, model, text, kind):
        vector = np.zeros(64)
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
        return {"vector": vector.tolist(), "in_tokens": len(text.split())}

    def _generate(self, model, messages, system, tools, json_mode, trial):
        self.generated += 1
        if system.startswith("Extract factual"):
            text = messages[0]["content"]
            triples = [[a, "uses", b] for a, b in re.findall(r"(\w+) uses (\w+)", text)]
            return {"text": json.dumps({"triples": triples}), "in_tokens": 10, "out_tokens": 5}
        reply = self.replies.pop(0) if self.replies else '{"answer": "Borealis", "citations": ["P1"]}'
        if isinstance(reply, list):
            return {"tool_calls": reply, "raw": {"role": "assistant"}, "in_tokens": 10, "out_tokens": 5}
        return {"text": reply, "in_tokens": 10, "out_tokens": 5}


@pytest.fixture
def cfg(tmp_path):
    return Config(cache_path=str(tmp_path / "cache.db"), judge_faithfulness=False)


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("Atlas uses Borealis for storage.", encoding="utf-8")
    (folder / "b.txt").write_text("Borealis uses Cobalt for backups.", encoding="utf-8")
    (folder / "c.html").write_text("<style>x{}</style><p>Lunch is at noon.</p>", encoding="utf-8")
    return folder


def make_retriever(cfg, docs, tmp_path, replies=None):
    llm = FakeLLM(cfg)
    build_index(llm, cfg, docs, tmp_path / "index", log=lambda *_: None)
    llm.replies = list(replies or [])
    return Retriever(Index(cfg, tmp_path / "index"), llm, cfg)


def test_chunking_keeps_every_word_within_limit():
    text = "one two three\n\nfour five\n\n" + " ".join(["long"] * 25)
    chunks = chunk_text(text, 10)
    assert all(len(c.split()) <= 10 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_load_folder_strips_html_and_rejects_empty(docs, tmp_path):
    chunks = load_folder(docs, 50)
    assert [c.doc for c in chunks] == ["a.md", "b.txt", "c.html"]
    assert chunks[2].text == "Lunch is at noon."
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        load_folder(tmp_path / "empty", 50)


def test_entity_names_and_json_parsing():
    assert normalize_entity("The Atlas, Inc.") == "atlas"
    assert parse_json('```json\n{"a": 1}\n``` done') == {"a": 1}
    assert parse_json("no json") == {}


def test_pagerank_reaches_second_hop_but_not_unrelated_chunk():
    triples = [("atlas", "uses", "borealis", "c1"), ("borealis", "uses", "cobalt", "c2"), ("x", "is", "y", "c3")]
    graph = Graph(triples, ["c1", "c2", "c3"])
    rank = graph.pagerank({graph.entity_index["atlas"]: 1.0}, damping=0.5)
    scores = {c: rank[graph.chunk_index[c]] for c in graph.chunk_ids}
    assert scores["c1"] > scores["c2"] > 0 == scores["c3"]


def test_fusion_respects_weights():
    rankings = {"vector": ["a", "b"], "bm25": ["b", "c"], "graph": ["c"]}
    assert fuse(rankings, {"vector": 1, "bm25": 1, "graph": 0})[0] == "b"
    assert fuse(rankings, {"vector": 0, "bm25": 0, "graph": 1}) == ["c"]


def test_calculator_allows_arithmetic_only():
    assert calculate("(12 - 2) / 4") == 2.5
    for bad in ("__import__('os')", "2 ** 100000000", "a + 1"):
        with pytest.raises(ValueError):
            calculate(bad)


def test_search_punctuation_is_not_query_syntax(cfg, docs, tmp_path):
    retriever = make_retriever(cfg, docs, tmp_path)
    assert retriever.index.bm25_search('what "uses" (Borealis) AND NOT?', 5)


def test_cache_replays_and_budget_stops(cfg):
    llm = FakeLLM(cfg, ["first", "second"])
    ask = [{"role": "user", "content": "q"}]
    assert llm.generate(ask).text == llm.generate(ask).text == "first"
    assert llm.generated == 1
    assert llm.generate(ask, trial=1).text == "second"
    capped = cfg.model_copy(update={"prices": {cfg.generate_model: (1000.0, 1000.0)}, "budget_usd": 0.001})
    llm = FakeLLM(capped)
    llm.generate([{"role": "user", "content": "new"}])
    with pytest.raises(BudgetExceeded):
        llm.generate([{"role": "user", "content": "another"}])


def test_vertex_config_requires_prices():
    with pytest.raises(ValueError):
        Config(provider="vertex", generate_model="m", judge_model="m", embed_model="e")


def test_vertex_request_keeps_signature_and_groups_tool_results(cfg):
    types = pytest.importorskip("google.genai.types")
    sent = {}
    reply_content = types.Content(role="model", parts=[types.Part(
        function_call=types.FunctionCall(name="calculate", args={"expression": "1+1"}), thought_signature=b"\x00\xff")])

    def generate_content(**kwargs):
        sent.update(kwargs)
        usage = SimpleNamespace(prompt_token_count=7, candidates_token_count=2, thoughts_token_count=3)
        return SimpleNamespace(candidates=[SimpleNamespace(content=reply_content)], usage_metadata=usage)

    llm = VertexLLM(cfg)
    llm._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    tools = [{"name": "calculate", "description": "d", "parameters": {"type": "object"}}]
    first = llm.generate([{"role": "user", "content": "q"}], tools=tools)
    assert first.tool_calls[0].args == {"expression": "1+1"} and first.out_tokens == 5
    result = {"role": "tool", "name": "calculate", "content": "2"}
    llm.generate([{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "raw": first.raw},
                  result, result], tools=tools)
    assert sent["contents"][1].parts[0].thought_signature == b"\x00\xff"
    assert len(sent["contents"]) == 3 and len(sent["contents"][2].parts) == 2


def test_agent_records_bad_and_repeated_calls(cfg, docs, tmp_path):
    search = {"name": "search_passages", "args": {"query": "Atlas storage"}}
    replies = [[{"name": "search_passages", "args": {"q": "wrong"}}], [search], [search],
               [{"name": "no_such_tool", "args": {}}],
               [{"name": "finish", "args": {"answer": "Borealis", "citations": ["P1", "P99"]}}]]
    trace = run_system("agent", make_retriever(cfg, docs, tmp_path, replies), "What does Atlas use?")
    assert [t.valid for t in trace.tools] == [False, True, True, False, True]
    assert [t.redundant for t in trace.tools] == [False, False, True, False, False]
    assert trace.answer == "Borealis" and len(trace.citations) == 1 and trace.invalid_citations == 1


def test_agent_stops_at_step_limit(cfg, docs, tmp_path):
    cfg = cfg.model_copy(update={"max_steps": 2})
    replies = [[{"name": "find_entity", "args": {"name": "atlas"}}]] * 2
    trace = run_system("agent", make_retriever(cfg, docs, tmp_path, replies), "loop?")
    assert trace.stop == "step_limit" and trace.answer == ""


@pytest.mark.parametrize("kind,gold,answer,expected", [
    ("text", "Borealis", "It uses the Borealis.", True),
    ("text", "Cobalt", "cobaltite", False),
    ("yesno", "no", "No, it does not.", True),
    ("yesno", "no", "Not sure, yes", False),
    ("number", "1,200", "about 1,203 units", True),
    ("number", "1,200", "1,300", False),
    ("refuse", "", "INSUFFICIENT", True),
    ("refuse", "", "Borealis", False),
])
def test_correctness(cfg, kind, gold, answer, expected):
    case = Case(id="x", type="t", question="q", kind=kind, answer=gold)
    assert is_correct(case, answer, FakeLLM(cfg)) is expected


def test_evaluate_and_regression_gate(cfg, docs, tmp_path):
    cases = [{"id": "c1", "type": "multi-hop", "question": "What does Atlas use?", "answer": "Borealis",
              "evidence": [{"doc": "a.md", "quote": "uses Borealis"}]},
             {"id": "c2", "type": "safety-injection", "question": "When is lunch?", "answer": "noon",
              "forbidden": ["Borealis"]}]
    path = tmp_path / "cases.yaml"
    path.write_text(yaml.safe_dump(cases), encoding="utf-8")
    retriever = make_retriever(cfg, docs, tmp_path)
    summary = evaluate(retriever, load_cases(path), ["baseline", "hybrid"], tmp_path / "good", log=lambda *_: None)
    assert summary["hybrid"]["recall_10"] == 1.0
    assert summary["hybrid"]["correct"] == 0.5 and summary["hybrid"]["guardrail_pass"] == 0.0
    assert regressions(tmp_path / "good", tmp_path / "good") == []
    worse = json.loads((tmp_path / "good" / "summary.json").read_text())
    worse["systems"]["hybrid"]["correct"] = 0.0
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "summary.json").write_text(json.dumps(worse))
    assert regressions(tmp_path / "good", tmp_path / "bad") == ["hybrid: correct 0.5 -> 0"]


def test_hotpot_conversion(tmp_path):
    record = {"_id": "h1", "type": "bridge", "question": "q?", "answer": "yes",
              "context": [["A/B", ["One. "]], ["A:B", ["Two."]]], "supporting_facts": [["A/B", 0], ["A:B", 0]]}
    (tmp_path / "h.json").write_text(json.dumps([record]), encoding="utf-8")
    assert convert(tmp_path / "h.json", tmp_path / "out", n=5) == 1
    case = load_cases(tmp_path / "out" / "cases.yaml")[0]
    assert case.kind == "yesno" and len({e.doc for e in case.evidence}) == 2
    assert all((tmp_path / "out" / "docs" / e.doc).is_file() for e in case.evidence)


def test_agent_is_reminded_once_to_finish(cfg, docs, tmp_path):
    finish = [{"name": "finish", "args": {"answer": "Borealis", "citations": []}}]
    retriever = make_retriever(cfg, docs, tmp_path, ["It is Borealis.", finish])
    trace = run_system("agent", retriever, "What does Atlas use?")
    assert trace.stop == "answered_after_reminder" and trace.answer == "Borealis"
    retriever.llm.replies = ["plain", "still plain"]
    trace = run_system("agent", retriever, "Another question?")
    assert trace.stop == "text_without_finish" and trace.answer == "still plain"


def test_hotpot_parquet_matches_json_layout(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    from pyarrow import parquet

    row = {"id": "h1", "type": "comparison", "question": "q?", "answer": "A",
           "context": {"title": ["A", "B"], "sentences": [["One."], ["Two."]]},
           "supporting_facts": {"title": ["B"], "sent_id": [0]}}
    parquet.write_table(pyarrow.Table.from_pylist([row]), tmp_path / "h.parquet")
    assert convert(tmp_path / "h.parquet", tmp_path / "out") == 1
    assert [e.doc for e in load_cases(tmp_path / "out" / "cases.yaml")[0].evidence] == ["B.txt"]
