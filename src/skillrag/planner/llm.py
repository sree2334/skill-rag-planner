"""LLM backends behind one tiny interface: ``complete(system, user_turns) -> str``.

* ``OllamaLLM``: local open models (Qwen 2.5, Llama 3.x ...), JSON-schema constrained decoding.
* ``OpenAICompatLLM``: any OpenAI-compatible server (vLLM, llama.cpp server, LM Studio).
* ``ClaudeLLM``: Anthropic API through the official SDK, with structured outputs.
* ``OracleLLM``: plans with BFS over exactly the skills shown in the prompt. It
  isolates retrieval quality from LLM quality (the best any LLM could do with
  that context) and lets the whole pipeline run in CI without a model.
* ``CachedLLM``: on-disk response cache so eval runs are reproducible and cheap.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Protocol

Message = dict[str, str]


class LLM(Protocol):
    name: str

    def complete(self, system: str, messages: list[Message], schema: dict) -> str: ...


class OllamaLLM:
    def __init__(self, model: str = "qwen2.5:7b-instruct", host: str | None = None, timeout: float = 300):
        import httpx

        self.name = f"ollama:{model}"
        self.model = model
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.http = httpx.Client(timeout=timeout)

    def complete(self, system: str, messages: list[Message], schema: dict) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "format": schema,  # constrained decoding to the plan schema
            "stream": False,
            "options": {"temperature": 0, "seed": 0},
        }
        r = self.http.post(f"{self.host}/api/chat", json=body)
        r.raise_for_status()
        return r.json()["message"]["content"]


class OpenAICompatLLM:
    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY"):
        import httpx

        self.name = f"openai-compat:{model}"
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.key = os.environ.get(api_key_env, "none")
        self.http = httpx.Client(timeout=300)

    def complete(self, system: str, messages: list[Message], schema: dict) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "temperature": 0,
            "response_format": {"type": "json_schema", "json_schema": {"name": "plan", "schema": schema}},
        }
        r = self.http.post(f"{self.base_url}/chat/completions", json=body,
                           headers={"Authorization": f"Bearer {self.key}"})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class ClaudeLLM:
    """Claude via the ``anthropic`` SDK (``pip install anthropic``; reads ANTHROPIC_API_KEY)."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low"):
        import anthropic

        self.name = f"claude:{model}"
        self.model, self.effort = model, effort
        self.client = anthropic.Anthropic()

    def complete(self, system: str, messages: list[Message], schema: dict) -> str:
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=messages,
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("model declined the request")
        return next(b.text for b in resp.content if b.type == "text")


class OracleLLM:
    """Returns the shortest valid plan that uses only the skills listed in the prompt.

    The planner passes the hidden goal through ``set_task``; a real LLM never sees it.
    """

    name = "oracle-bfs"

    def __init__(self) -> None:
        self.task = None
        self.allowed: list[str] = []

    def set_task(self, task, allowed: list[str]) -> None:
        self.task, self.allowed = task, allowed

    def complete(self, system: str, messages: list[Message], schema: dict) -> str:
        from ..domain import SkillLibrary, bfs_plan

        lib: SkillLibrary = self.task._lib.subset(self.allowed)  # type: ignore[union-attr]
        plan = bfs_plan(self.task.world, lib, self.task.goal_obj) if len(lib) else None
        if plan is None:
            return json.dumps({"reasoning": "no plan exists with the available skills", "plan": []})
        return json.dumps({"reasoning": "bfs", "plan": [{"skill": s.skill, "args": list(s.args)} for s in plan]})


class CachedLLM:
    def __init__(self, inner: LLM, cache_dir: str | Path = ".cache/llm"):
        self.inner, self.name = inner, inner.name
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def complete(self, system: str, messages: list[Message], schema: dict) -> str:
        key = hashlib.sha256(json.dumps([self.name, system, messages, schema], sort_keys=True).encode()).hexdigest()
        path = self.dir / f"{key[:2]}/{key}.json"
        if path.exists():
            return json.loads(path.read_text())["out"]
        out = self.inner.complete(system, messages, schema)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"model": self.name, "out": out}))
        return out


def make_llm(spec: str) -> LLM:
    """``ollama:qwen2.5:7b-instruct`` | ``openai:<model>`` | ``claude:<model>`` | ``oracle``."""
    kind, _, model = spec.partition(":")
    if kind == "ollama":
        return OllamaLLM(model or "qwen2.5:7b-instruct")
    if kind == "openai":
        return OpenAICompatLLM(model)
    if kind == "claude":
        return ClaudeLLM(model or "claude-opus-5-5")
    if kind == "oracle":
        return OracleLLM()
    raise ValueError(f"unknown LLM spec '{spec}'")
