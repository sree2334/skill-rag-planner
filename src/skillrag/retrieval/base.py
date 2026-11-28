"""Retriever interface, sparse BM25, dense embeddings, fusion and reranking."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..domain import Skill, SkillLibrary

STOP = set("a an the and or of to in on into onto with from it its is are be by for at as then that this so up".split())


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z]+", text.lower())
    out = []
    for t in toks:
        if t in STOP:
            continue
        # Light stemmer: enough to match drawer/drawers, picks/pick, stacked/stack.
        for suf in ("ing", "ed", "es", "s"):
            if len(t) > 4 and t.endswith(suf):
                t = t[: -len(suf)]
                break
        out.append(t)
    return out


@dataclass(frozen=True)
class Hit:
    skill: str
    score: float


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[Hit]: ...


class BM25Retriever:
    """Okapi BM25, implemented from scratch over skill documents."""

    def __init__(self, lib: SkillLibrary, k1: float = 1.2, b: float = 0.75):
        self.name = "bm25"
        self.ids = lib.names()
        self.docs = [tokenize(lib[n].document()) for n in self.ids]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.ids))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs, strict=True)):
            norm = self.k1 * (1 - self.b + self.b * len(d) / self.avgdl)
            out[i] = sum(self.idf.get(t, 0.0) * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
        return out

    def search(self, query: str, k: int) -> list[Hit]:
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:k]
        return [Hit(self.ids[i], float(s[i])) for i in order]


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Dependency-free stand-in for a sentence encoder (character n-gram hashing).

    It is *not* semantic, which is exactly why it is useful as a lower bound and in
    CI. Use ``FastEmbedder`` or ``OllamaEmbedder`` for the real dense numbers.
    """

    def __init__(self, dim: int = 512, n: int = 4):
        self.name, self.dim, self.n = f"hash{n}gram", dim, n

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in tokenize(t):
                w = f"#{w}#"
                for j in range(max(1, len(w) - self.n + 1)):
                    h = int.from_bytes(hashlib.md5(w[j : j + self.n].encode()).digest()[:4], "little")
                    out[i, h % self.dim] += 1.0
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class FastEmbedder:
    """ONNX sentence encoder via fastembed (default BAAI/bge-small-en-v1.5, 33M params, CPU)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding  # optional dependency

        self.name = model.split("/")[-1]
        self.model = TextEmbedding(model_name=model)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        v = np.array(list(self.model.embed(list(texts))), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class OllamaEmbedder:
    """Embeddings from a local Ollama server, e.g. ``nomic-embed-text``."""

    def __init__(self, model: str = "nomic-embed-text", host: str = "http://localhost:11434"):
        import httpx

        self.name, self.model, self.host, self.http = model, model, host, httpx.Client(timeout=60)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        r = self.http.post(f"{self.host}/api/embed", json={"model": self.model, "input": list(texts)})
        r.raise_for_status()
        v = np.array(r.json()["embeddings"], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class DenseRetriever:
    def __init__(self, lib: SkillLibrary, embedder: Embedder, query_prefix: str = ""):
        self.name = f"dense:{embedder.name}"
        self.ids = lib.names()
        self.embedder, self.prefix = embedder, query_prefix
        self.matrix = embedder.embed([lib[n].document() for n in self.ids])

    def scores(self, query: str) -> np.ndarray:
        return self.matrix @ self.embedder.embed([self.prefix + query])[0]

    def search(self, query: str, k: int) -> list[Hit]:
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:k]
        return [Hit(self.ids[i], float(s[i])) for i in order]


class HybridRetriever:
    """Reciprocal Rank Fusion (Cormack et al. 2009) of several retrievers."""

    def __init__(self, retrievers: Sequence[Retriever], k_rrf: int = 60, depth: int = 32):
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"
        self.retrievers, self.k_rrf, self.depth = list(retrievers), k_rrf, depth

    def search(self, query: str, k: int) -> list[Hit]:
        fused: dict[str, float] = {}
        for r in self.retrievers:
            for rank, h in enumerate(r.search(query, self.depth)):
                fused[h.skill] = fused.get(h.skill, 0.0) + 1.0 / (self.k_rrf + rank + 1)
        best = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [Hit(s, v) for s, v in best]


class CrossEncoderReranker:
    """Second-stage reranking with a cross-encoder (fastembed), applied to top-N candidates."""

    def __init__(self, base: Retriever, lib: SkillLibrary, model: str = "Xenova/ms-marco-MiniLM-L-6-v2", n: int = 16):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = f"{base.name}>rerank"
        self.base, self.lib, self.n = base, lib, n
        self.model = TextCrossEncoder(model_name=model)

    def search(self, query: str, k: int) -> list[Hit]:
        cands = self.base.search(query, self.n)
        scores = list(self.model.rerank(query, [self.lib[h.skill].document() for h in cands]))
        ranked = sorted(zip(cands, scores, strict=True), key=lambda x: -x[1])[:k]
        return [Hit(h.skill, float(s)) for h, s in ranked]


def skills_for(hits: Sequence[Hit]) -> list[str]:
    return [h.skill for h in hits]


def skill_doc(skill: Skill) -> str:
    return skill.document()
