from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator


class Config(BaseModel):
    """One run's settings. Unknown keys are errors, so a typo cannot silently use a default."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["ollama", "vertex"] = "ollama"
    generate_model: str = "qwen2.5:7b"
    judge_model: str = "qwen2.5:7b"
    embed_model: str = "nomic-embed-text"
    prices: dict[str, tuple[float, float]] = {}  # USD per 1M tokens: (input, output)
    budget_usd: float = 15.0
    location: str = "global"
    thinking_level: str | None = None
    temperature: float | None = None
    cache_path: str = ".cache/llm.db"

    chunk_words: int = 180
    k_prompt: int = 5
    k_rank: int = 10
    weights: dict[str, float] = {"vector": 1.0, "bm25": 1.0, "graph": 1.0}
    rerank: bool = False
    damping: float = 0.5
    hub_penalty: bool = True

    max_steps: int = 8
    tool_descriptions: Literal["detailed", "short"] = "detailed"
    judge_faithfulness: bool = True

    @model_validator(mode="after")
    def vertex_models_need_prices(self):
        if self.provider == "vertex":
            models = {self.generate_model, self.judge_model, self.embed_model}
            missing = sorted(models - set(self.prices))
            if missing:
                raise ValueError(f"no price configured for {missing}; the budget cap needs one")
        return self

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls(**(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}))
