"""Turn a HotpotQA distractor file into a document folder and a case file."""

import json
import random
import re
from pathlib import Path

import yaml


def _filename(title: str, taken: dict[str, str]) -> str:
    base = re.sub(r"[^\w\- ]", "_", title).strip()[:80] or "doc"
    name, n = f"{base}.txt", 2
    while name.casefold() in taken and taken[name.casefold()] != title:
        name, n = f"{base}_{n}.txt", n + 1
    taken[name.casefold()] = title
    return name


def read_records(source: str | Path) -> list[dict]:
    """Read the original JSON file, or the parquet file from the Hugging Face mirror, in the JSON layout."""
    if Path(source).suffix != ".parquet":
        return json.loads(Path(source).read_text(encoding="utf-8"))
    import pyarrow.parquet

    return [{"_id": row["id"], "type": row["type"], "question": row["question"], "answer": row["answer"],
             "context": list(zip(row["context"]["title"], row["context"]["sentences"])),
             "supporting_facts": list(zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]))}
            for row in pyarrow.parquet.read_table(source).to_pylist()]


def convert(source: str | Path, out: str | Path, n: int = 80, seed: int = 13) -> int:
    records = read_records(source)
    picked = random.Random(seed).sample(records, min(n, len(records)))
    docs = Path(out) / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    taken: dict[str, str] = {}
    cases = []
    for record in picked:
        names = {}
        for title, sentences in record["context"]:
            names[title] = _filename(title, taken)
            (docs / names[title]).write_text(f"{title}\n{''.join(sentences).strip()}\n", encoding="utf-8")
        gold = record["answer"]
        cases.append({
            "id": record["_id"], "type": f"multi-hop-{record['type']}", "question": record["question"],
            "kind": "yesno" if gold.lower() in ("yes", "no") else "text", "answer": gold,
            "evidence": [{"doc": names[t]} for t in dict.fromkeys(t for t, _ in record["supporting_facts"])],
        })
    Path(out, "cases.yaml").write_text(yaml.safe_dump(cases, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return len(cases)
