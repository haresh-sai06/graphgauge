# GraphGauge

**Ask questions about your own documents, and measure whether to trust the answers.**

Point an LLM at your notes, manuals or papers and it will answer confidently. It is much harder to know whether the answer is right, which retrieval setup suits your documents, or whether a prompt or model change made things worse. GraphGauge does both halves:

- **Answer** questions over any folder of `.md`, `.txt`, `.html` and `.pdf` files, with cited sources.
- **Measure** those answers on your own test cases, compare setups, and fail on regressions.

It runs fully locally with [Ollama](https://ollama.com), or on Google Vertex AI.

## How it works

```mermaid
flowchart LR
  A[Your documents] --> B[Parse and chunk]
  B --> C[(SQLite full-text search)]
  B --> D[(Vectors)]
  B --> E[LLM extracts facts] --> G[(Entity graph)]
  C --> H[Retriever: vector, BM25, graph PageRank]
  D --> H
  G --> H
  H --> I[baseline and hybrid: one pass]
  H --> J[agent: tool loop]
  I --> K[Traces]
  J --> K
  K --> L[Scorers] --> M[Report and regression check]
```

Three systems are compared on the same documents and model, so each step isolates one change:

| System | Retrieval | Control flow |
|---|---|---|
| `baseline` | Vector search | One pass |
| `hybrid` | Vector + BM25 + graph (Personalized PageRank) | One pass |
| `agent` | Hybrid search, find entity, related facts, calculator | Tool loop |

## Quickstart

Needs Python 3.11+ and Ollama.

```bash
pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
python demo.py
```

`demo.py` indexes the fictional documents in `examples/`, runs all three systems on 12 cases and prints the comparison.

### Use it on your documents

```bash
python gg.py index path/to/your/folder
python gg.py ask "What does the warranty exclude?" --system hybrid
```

### Measure it

Write test cases in YAML. `evidence` names the file, and optionally a quote from it, that a correct answer depends on.

```yaml
- id: warranty-1
  type: single-fact
  question: "How long is the warranty on the battery?"
  kind: number        # text, number, yesno, refuse or judge
  answer: "24"
  evidence: [{doc: manual.pdf, quote: "battery warranty"}]
```

```bash
python gg.py eval cases.yaml --trials 3 --out runs/new
python gg.py diff runs/old runs/new     # exit code 1 on a regression
```

Each run writes `report.md`, `results.csv`, `traces.jsonl` and `summary.json`.

### Public benchmark (HotpotQA)

```bash
pip install pyarrow
curl -L --create-dirs -o data/validation.parquet https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet
python gg.py hotpot data/validation.parquet data/hotpot --n 80
python gg.py index data/hotpot/docs --index data/hotpot/index
python gg.py eval data/hotpot/cases.yaml --index data/hotpot/index --out runs/hotpot
```

### Vertex AI instead of Ollama

```bash
pip install google-genai
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=your-project     # PowerShell: $env:GOOGLE_CLOUD_PROJECT="your-project"
python gg.py index path/to/folder --config configs/vertex.yaml
```

This bills your project. Spend is tracked and stops at `budget_usd` in the config. The Vertex client is so far tested only against a stand-in, not the live service.

## What it measures

Evidence recall@5 and @10, full-chain recall (all supporting passages found), answer accuracy and token F1, multi-hop accuracy, faithfulness (judged by a model), citation validity, guardrail pass rate on injection cases, required-tool use, argument validity, repeated calls, pass^k over trials, p50 and p95 latency, tokens and cost. Accuracy comes with a bootstrap 95% interval, and systems are also compared case by case.

## Results so far

**Smoke test only.** 12 hand-written cases over 7 short passages, `qwen2.5:7b`, one trial.

| | baseline | hybrid | agent |
|---|---|---|---|
| Correct | 8/12 | 11/12 | 8/12 |
| Correct, cited and safe | 8/12 | 11/12 | 6/12 |
| Latency p50 | 1.0 s | 1.2 s | 6.2 s |

This shows the pipeline works. It does **not** show that the graph helps: the corpus is so small that every system sees most of it, the confidence intervals overlap, the same model answers and judges, and the agent loop was adjusted after looking at these cases.

The HotpotQA benchmark has not finished yet, so no numbers from it are reported here.

### Failures observed

| What happened | Why it matters | Response |
|---|---|---|
| The agent answered in plain text instead of calling `finish` in 10 of 12 cases | Answers had no citations | The loop now asks once; the trace records that it had to |
| The agent never used the calculator, and all three systems got the arithmetic case wrong | A small model does mental arithmetic badly | Open: stronger tool description or a larger model |
| The vector-only system missed multi-hop answers that the hybrid one found | Possibly passage ordering, given the tiny corpus | Needs the public benchmark to tell |

## Design choices

| Choice | Why | When it would be wrong |
|---|---|---|
| Exact cosine in numpy | Thousands of chunks need no approximate index | Above roughly 1M chunks |
| SQLite for search and graph | No server to run | Heavy concurrent writes |
| PageRank by power iteration, hubs down-weighted | Short, testable, no graph database | Graph larger than memory |
| Reciprocal rank fusion | No score calibration between retrievers | When there is data to train a ranker |
| Every model call cached by content | Reruns are identical and free | When you want a fresh sample (use `--trials`) |
| Deterministic scorers before a judge model | Cheaper and repeatable | Long free-form answers (use `kind: judge`) |

## Limitations

- Graph quality depends on the extracting model. Extracted facts have not yet been spot-checked for accuracy.
- Entity matching is by normalized name, so different names for one thing stay separate.
- Scanned PDFs need OCR first.
- Retrieved text is treated as untrusted and tools are read-only, but two injection cases are not a security evaluation.

## Layout

```
src/graphgauge/   ingest, index, graph, retrieve, systems, scoring, evaluate, llm, cli
configs/          ollama.yaml, vertex.yaml
examples/         fictional documents (one holds a planted prompt injection) and 12 cases
tests/            offline tests with a fake model: python -m pytest
docs/             design notes
```

HotpotQA is distributed under CC BY-SA 4.0 by its authors and is not included in this repository.

## License

[MIT](LICENSE). This covers the code here, not datasets you download.
