# GraphGauge: ask questions over your own documents, and measure whether to trust the answers

Revised 2026-12-23. The scope changed from one industry to any folder of documents. No benchmark has been run.

## 1. Problem

People point an LLM at their notes, manuals, papers or wiki and cannot tell whether the answers are right, which retrieval setup suits their documents, or whether a model or prompt change made things worse. GraphGauge does two jobs:

1. **Answer** questions over a folder (`.md`, `.txt`, `.html`, `.pdf`) with citations.
2. **Measure** that answering on your own test cases, compare setups and fail on regressions.

## 2. State of the art and what it changes here

| Finding | Source | Design consequence |
|---|---|---|
| Passage plus entity seeding with Personalized PageRank (PPR) improves associative retrieval over standard RAG without losing factual recall | [HippoRAG 2](https://arxiv.org/abs/2502.14802) | PPR over a graph linking entities and passages. No community summaries. |
| Graph methods help mainly on multi-hop questions; vector RAG stays competitive on single facts and is cheaper | Search summaries of GraphRAG-Bench and [RAG vs. GraphRAG](https://arxiv.org/abs/2502.11371) (papers not read) | Report per question type, and make the graph optional. |
| Agents that pass once often fail on repeat | [tau-bench](https://arxiv.org/abs/2406.12045) | Support repeated trials and pass^k. |
| Tool output is an injection channel; check actions and results directly | [AgentDojo](https://arxiv.org/abs/2406.13352) | Deterministic scorers first, plus planted-injection cases. |

Failure modes to test for: split or merged entities, invented graph edges, hub entities that swamp PPR, agent loops, invalid tool arguments, answers from model memory, and a lenient LLM judge.

## 3. Architecture

```mermaid
flowchart LR
  A[Any document folder] --> B[Parse and chunk]
  B --> C[(SQLite FTS5)]
  B --> D[(numpy vectors)]
  B --> E[LLM triple extraction] --> G[(Entity graph)]
  C --> H[Retriever: vector, BM25, graph PPR]
  D --> H
  G --> H
  H --> I[baseline and hybrid: single pass]
  H --> J[agent: tool loop]
  I --> K[Traces]
  J --> K
  K --> L[Scorers] --> M[Report and regression diff]
```

| System | Retrieval | Control flow | Comparison isolates |
|---|---|---|---|
| `baseline` | Vector only | One pass | Starting point |
| `hybrid` | Vector + BM25 + graph | One pass | Value of hybrid retrieval |
| `agent` | Hybrid, exposed as tools | Loop | Value of agency |

| Choice | Why | When it would be wrong |
|---|---|---|
| Exact cosine in numpy | Thousands of chunks need no approximate index | Above roughly 1M chunks |
| SQLite FTS5 and graph tables | No server to run | Heavy concurrent writes |
| PPR by power iteration | About ten lines, testable | Graph larger than memory |
| Reciprocal rank fusion | No score calibration needed | When there is data to train a ranker |
| Request cache keyed on content | Reruns are identical and free | When you want a fresh sample (use trials) |
| Evidence given as document plus quote | Test cases survive changes to chunking | Documents that repeat the same sentence |

**Models.** Vertex AI (`gemini-3.1-flash-lite` to answer, `gemini-3.8-flash` to judge, `gemini-embedding-001`) or local Ollama (`qwen2.5:7b`, `nomic-embed-text`). Vertex prices per 1M tokens, in / out, from the [pricing page](https://cloud.google.com/vertex-ai/generative-ai/pricing) on 2026-12-23: $0.25 / $1.50, $0.75 / $3.75 (doubles 2027-01-01) and $0.15. The embedding row is unnamed there, so that match is an inference. Spend is tracked across runs and capped in config.

## 4. Evaluation data

Two sets, so that results do not depend on cases written by the project's author alone.

- **Public benchmark:** 80 questions sampled with a fixed seed from the [HotpotQA](https://github.com/hotpotqa/hotpot) distractor dev set (CC BY-SA 4.0). All are multi-hop (bridge and comparison) with labeled supporting documents. Their paragraphs are pooled into one corpus.
- **Behavior set:** a small fictional corpus in `examples/` with single-fact, multi-hop, unanswerable, ambiguous and planted-injection cases.

HotpotQA comes from Wikipedia, which the models may have memorised. Faithfulness and evidence recall matter more than raw accuracy there.

## 5. Metrics

Evidence recall@5 and @10, full-chain recall@10 (all evidence found), answer accuracy and token F1, multi-hop accuracy, faithfulness (judged), citation validity, task success (correct, cited, no violation), guardrail pass rate, required-tool recall, argument validity, redundant call rate, pass^k, latency p50 and p95, tokens and cost per case. Accuracy gets a bootstrap 95% interval. Systems are also compared case by case (wins and losses).

For the agent, recall is measured over passages in the order it first saw them, so it is not strictly comparable with a single ranked list.

## 6. Ablations

1. Retrieval mix: vector, + BM25, + graph.
2. Hub down-weighting on and off.
3. LLM reranker on and off.
4. Tool descriptions: short and detailed.

## 7. Phases

| Phase | Deliverable | Done when |
|---|---|---|
| 1 and 2 | Ingestion, index, graph, three systems, scorers, CLI | Unit tests pass and a local run completes on `examples/` |
| 3 | HotpotQA run, ablations, hand check of 50 graph edges, 10 failures analysed, charts | Tables regenerate from cache |
| 4 | README, one-command demo, resume bullets from measured numbers | A fresh clone runs the demo |
