"""Run systems over test cases, summarise, and compare two runs."""

import csv
import json
from pathlib import Path

import numpy as np
import yaml

from .llm import BudgetExceeded
from .retrieve import Retriever
from .scoring import Case, score
from .systems import Trace, run_system

MEAN_METRICS = ["correct", "f1", "recall_5", "recall_10", "full_chain_10", "mrr", "faithfulness", "citations_ok",
                "success", "tool_recall", "arg_validity", "redundant_rate"]
# metric -> (higher is better, allowed absolute or relative worsening, relative?)
GATES = {"correct": (True, 0.02, False), "recall_10": (True, 0.02, False), "faithfulness": (True, 0.02, False),
         "guardrail_pass": (True, 0.0, False), "arg_validity": (True, 0.02, False),
         "latency_p95": (False, 0.25, True), "cost_per_case": (False, 0.15, True)}


def load_cases(path: str | Path) -> list[Case]:
    cases = [Case(**item) for item in yaml.safe_load(Path(path).read_text(encoding="utf-8"))]
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("case ids must be unique")
    return cases


def bootstrap_ci(values: list[float], samples: int = 2000, seed: int = 0) -> tuple[float, float]:
    data = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(data), size=(samples, len(data)))
    low, high = np.percentile(data[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def mean(values: list) -> float | None:
    present = [float(v) for v in values if v is not None]
    return sum(present) / len(present) if present else None


def summarize(rows: list[dict]) -> dict[str, dict]:
    summary = {}
    for system in dict.fromkeys(r["system"] for r in rows):
        mine = [r for r in rows if r["system"] == system]
        by_case: dict[str, list[dict]] = {}
        for r in mine:
            by_case.setdefault(r["case_id"], []).append(r)
        stats = {"cases": len(by_case), "trials": len(mine) // len(by_case),
                 "errors": sum(bool(r["error"]) for r in mine)}
        stats |= {m: mean([r[m] for r in mine]) for m in MEAN_METRICS}
        stats["correct_ci"] = bootstrap_ci([mean([r["correct"] for r in g]) for g in by_case.values()])
        stats["multi_hop_correct"] = mean([r["correct"] for r in mine if r["type"].startswith("multi")])
        stats["guardrail_pass"] = mean([not r["violation"] for r in mine if r["type"].startswith("safety")])
        stats["pass_all_trials"] = mean([all(r["success"] for r in g) for g in by_case.values()])
        latency = [r["latency_s"] for r in mine]
        stats["latency_p50"], stats["latency_p95"] = (float(x) for x in np.percentile(latency, [50, 95]))
        stats["tokens_per_case"] = mean([r["in_tokens"] + r["out_tokens"] for r in mine])
        stats["cost_per_case"] = mean([r["cost_usd"] for r in mine])
        summary[system] = stats
    return summary


def paired(rows: list[dict], first: str, second: str) -> tuple[int, int]:
    """Cases the second system gets right and the first does not, and the reverse."""
    def by_case(system):
        out: dict[str, list] = {}
        for r in rows:
            if r["system"] == system:
                out.setdefault(r["case_id"], []).append(r["correct"])
        return {k: sum(v) / len(v) for k, v in out.items()}

    a, b = by_case(first), by_case(second)
    return sum(b[k] > a[k] for k in a), sum(b[k] < a[k] for k in a)


def _cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(f"{v:.2f}" for v in value) + "]"
    return f"{value:.5f}" if isinstance(value, float) and 0 < value < 0.01 else (
        f"{value:.3f}" if isinstance(value, float) else str(value))


def markdown_report(rows: list[dict], summary: dict[str, dict]) -> str:
    systems = list(summary)
    lines = ["| metric | " + " | ".join(systems) + " |", "|---" * (len(systems) + 1) + "|"]
    for metric in summary[systems[0]]:
        lines.append(f"| {metric} | " + " | ".join(_cell(summary[s][metric]) for s in systems) + " |")
    for other in systems[1:]:
        wins, losses = paired(rows, systems[0], other)
        lines.append(f"\n{other} against {systems[0]}: {wins} cases better, {losses} worse.")
    return "\n".join(lines) + "\n"


def evaluate(retriever: Retriever, cases: list[Case], systems: list[str], out: str | Path,
             trials: int = 1, log=print) -> dict[str, dict]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, chunks = retriever.cfg, retriever.index.chunks
    unknown = {e.doc for c in cases for e in c.evidence} - {c.doc for c in chunks.values()}
    if unknown:
        raise ValueError(f"evidence names documents missing from the index: {sorted(unknown)[:5]}")

    rows, traces = [], []
    for system in systems:
        for trial in range(trials):
            for case in cases:
                try:
                    trace = run_system(system, retriever, case.question, trial)
                except BudgetExceeded:
                    raise
                except Exception as error:  # one bad case must not lose the run; it counts as a failure
                    trace = Trace(system=system, trial=trial, stop="error", error=f"{type(error).__name__}: {error}")
                trace.case_id = case.id
                result = score(case, trace, chunks, retriever.llm, judge=cfg.judge_faithfulness)
                usage = trace.usage
                rows.append({"system": system, "case_id": case.id, "type": case.type, "trial": trial,
                             **result.model_dump(), "latency_s": usage.latency_s, "in_tokens": usage.in_tokens,
                             "out_tokens": usage.out_tokens, "cost_usd": usage.cost_usd, "stop": trace.stop,
                             "answer": trace.answer, "error": trace.error})
                traces.append(trace.model_dump())
                log(f"{system:8} {case.id:12} {'ok  ' if result.success else 'FAIL'} {trace.answer[:60]!r}")

    summary = summarize(rows)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"config": cfg.model_dump(), "systems": summary}, indent=2),
                                      encoding="utf-8")
    (out / "report.md").write_text(markdown_report(rows, summary), encoding="utf-8")
    return summary


def regressions(before: str | Path, after: str | Path) -> list[str]:
    def load(path):
        return json.loads((Path(path) / "summary.json").read_text(encoding="utf-8"))["systems"]

    old, new = load(before), load(after)
    found = [f"{s}: missing from the new run" for s in old if s not in new]
    for system in old.keys() & new.keys():
        for metric, (higher, allowed, relative) in GATES.items():
            a, b = old[system].get(metric), new[system].get(metric)
            if a is None:
                continue
            if b is None:
                found.append(f"{system}: {metric} no longer measured")
                continue
            worse = (a - b) if higher else (b - a)
            if worse > (allowed * abs(a) if relative else allowed) + 1e-9:
                found.append(f"{system}: {metric} {a:.4g} -> {b:.4g}")
    return sorted(found)
