"""Model access. Nothing outside this file talks to a provider.

Every request is cached by content, so a rerun is identical and free. The latency and
token counts recorded at the time of the real call are replayed with it.
"""

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import requests
from pydantic import BaseModel

from .config import Config


class ToolCall(BaseModel):
    name: str
    args: dict
    id: str = ""


class Reply(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = []
    raw: dict | None = None  # provider's own message, needed to continue a tool loop
    in_tokens: int = 0
    out_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0


class Usage(BaseModel):
    """Running totals for one test case."""

    calls: int = 0
    in_tokens: int = 0
    out_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0

    def add(self, reply: Reply) -> None:
        self.calls += 1
        self.in_tokens += reply.in_tokens
        self.out_tokens += reply.out_tokens
        self.latency_s += reply.latency_s
        self.cost_usd += reply.cost_usd


class BudgetExceeded(RuntimeError):
    pass


def _transient(error: Exception) -> bool:
    if isinstance(error, (requests.ConnectionError, requests.Timeout)):
        return True
    status = getattr(error, "code", None) or getattr(getattr(error, "response", None), "status_code", None)
    return status in (429, 500, 502, 503, 504)


class LLM:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        Path(cfg.cache_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cfg.cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS spend (model TEXT, usd REAL)")

    @property
    def spent_usd(self) -> float:
        """Total across all runs that share this cache file."""
        return self.db.execute("SELECT COALESCE(SUM(usd), 0) FROM spend").fetchone()[0]

    def _cost(self, model: str, in_tokens: int, out_tokens: int) -> float:
        price_in, price_out = self.cfg.prices.get(model, (0.0, 0.0))
        return (in_tokens * price_in + out_tokens * price_out) / 1_000_000

    def _cached(self, model: str, request: dict, call) -> dict:
        blob = json.dumps({"provider": self.cfg.provider, "model": model, **request}, sort_keys=True)
        key = hashlib.sha256(blob.encode()).hexdigest()
        row = self.db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        if row:
            return json.loads(row[0])
        if self.cfg.prices and self.spent_usd >= self.cfg.budget_usd:
            raise BudgetExceeded(f"spent ${self.spent_usd:.2f} of ${self.cfg.budget_usd:.2f}")
        for attempt in range(5):
            try:
                start = time.perf_counter()
                value = call()
                value["latency_s"] = time.perf_counter() - start
                break
            except Exception as error:
                if attempt == 4 or not _transient(error):
                    raise
                time.sleep(2**attempt)
        value["cost_usd"] = self._cost(model, value.get("in_tokens", 0), value.get("out_tokens", 0))
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(value)))
            self.db.execute("INSERT INTO spend VALUES (?, ?)", (model, value["cost_usd"]))
        return value

    def generate(self, messages: list[dict], *, system: str = "", tools: list[dict] | None = None,
                 json_mode: bool = False, judge: bool = False, trial: int = 0) -> Reply:
        model = self.cfg.judge_model if judge else self.cfg.generate_model
        request = {"messages": messages, "system": system, "tools": tools, "json": json_mode,
                   "trial": trial, "temperature": self.cfg.temperature, "thinking": self.cfg.thinking_level}
        value = self._cached(model, request, lambda: self._generate(model, messages, system, tools, json_mode, trial))
        return Reply(**value)

    def embed(self, text: str, *, kind: str = "document") -> tuple[np.ndarray, Reply]:
        model = self.cfg.embed_model
        value = self._cached(model, {"embed": text, "kind": kind}, lambda: self._embed(model, text, kind))
        vector = np.asarray(value["vector"], dtype=np.float32)
        vector /= np.linalg.norm(vector) or 1.0
        return vector, Reply(**{k: v for k, v in value.items() if k != "vector"})

    def _generate(self, model, messages, system, tools, json_mode, trial) -> dict:
        raise NotImplementedError

    def _embed(self, model, text, kind) -> dict:
        raise NotImplementedError


class OllamaLLM(LLM):
    url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

    def _post(self, path: str, body: dict) -> dict:
        response = requests.post(self.url + path, json=body, timeout=600)
        response.raise_for_status()
        return response.json()

    def _generate(self, model, messages, system, tools, json_mode, trial) -> dict:
        chat = [{"role": "system", "content": system}] if system else []
        for m in messages:
            if m["role"] == "assistant":
                chat.append(m["raw"])
            elif m["role"] == "tool":
                chat.append({"role": "tool", "tool_name": m["name"], "content": m["content"]})
            else:
                chat.append({"role": "user", "content": m["content"]})
        options = {"seed": 42 + trial, "num_ctx": 8192}
        if self.cfg.temperature is not None:
            options["temperature"] = self.cfg.temperature
        body = {"model": model, "messages": chat, "stream": False, "options": options}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        if json_mode:
            body["format"] = "json"
        data = self._post("/api/chat", body)
        message = data["message"]
        calls = [{"name": c["function"]["name"], "args": c["function"].get("arguments") or {}}
                 for c in message.get("tool_calls") or []]
        return {"text": message.get("content", ""), "tool_calls": calls, "raw": message,
                "in_tokens": data.get("prompt_eval_count", 0), "out_tokens": data.get("eval_count", 0)}

    def _embed(self, model, text, kind) -> dict:
        prefix = ""
        if model.startswith("nomic-embed"):  # the model was trained with these task prefixes
            prefix = "search_query: " if kind == "query" else "search_document: "
        data = self._post("/api/embed", {"model": model, "input": prefix + text})
        return {"vector": data["embeddings"][0], "in_tokens": data.get("prompt_eval_count", 0)}


class VertexLLM(LLM):
    _client = None

    @property
    def client(self):
        # Created on first uncached request, so cached runs work without credentials.
        if self._client is None:
            from google import genai

            project = os.environ.get("GOOGLE_CLOUD_PROJECT")
            if not project:
                raise RuntimeError("set GOOGLE_CLOUD_PROJECT to the project that should be billed")
            self._client = genai.Client(vertexai=True, project=project, location=self.cfg.location)
        return self._client

    def _generate(self, model, messages, system, tools, json_mode, trial) -> dict:
        from google.genai import types

        contents, previous_role = [], None
        for m in messages:
            if m["role"] == "assistant":
                contents.append(types.Content.model_validate(m["raw"]))  # keeps thought signatures
            elif m["role"] == "tool":
                part = types.Part(function_response=types.FunctionResponse(
                    id=m.get("id") or None, name=m["name"], response={"result": m["content"]}))
                if previous_role == "tool":
                    contents[-1].parts.append(part)
                else:
                    contents.append(types.Content(role="user", parts=[part]))
            else:
                contents.append(types.Content(role="user", parts=[types.Part(text=m["content"])]))
            previous_role = m["role"]

        declarations = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                                  parameters_json_schema=t["parameters"]) for t in tools or []]
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            response_mime_type="application/json" if json_mode else None,
            temperature=self.cfg.temperature,
            thinking_config=types.ThinkingConfig(thinking_level=self.cfg.thinking_level)
            if self.cfg.thinking_level else None,
        )
        response = self.client.models.generate_content(model=model, contents=contents, config=config)
        content = response.candidates[0].content if response.candidates else None
        parts = (content.parts if content else None) or []
        usage = response.usage_metadata
        return {
            "text": "".join(p.text for p in parts if p.text and not p.thought),
            "tool_calls": [{"name": p.function_call.name, "args": dict(p.function_call.args or {}),
                            "id": p.function_call.id or ""} for p in parts if p.function_call],
            "raw": content.model_dump(mode="json", exclude_none=True) if parts
            else {"role": "model", "parts": [{"text": ""}]},
            "in_tokens": usage.prompt_token_count or 0,
            "out_tokens": (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
        }

    def _embed(self, model, text, kind) -> dict:
        from google.genai import types

        task = "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT"
        response = self.client.models.embed_content(
            model=model, contents=text, config=types.EmbedContentConfig(task_type=task))
        embedding = response.embeddings[0]
        tokens = embedding.statistics.token_count if embedding.statistics else len(text) / 4
        return {"vector": list(embedding.values), "in_tokens": int(tokens)}


def make_llm(cfg: Config) -> LLM:
    return {"ollama": OllamaLLM, "vertex": VertexLLM}[cfg.provider](cfg)


def parse_json(text: str) -> dict:
    """Read the first JSON object in a model reply; {} when there is none."""
    start = text.find("{")
    if start < 0:
        return {}
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}
