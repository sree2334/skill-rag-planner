"""Retrieval and end-to-end planning evaluations."""

from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from ..domain import SkillLibrary
from ..planner import Planner
from ..planner.llm import LLM
from ..retrieval import BM25Retriever, DenseRetriever, HashingEmbedder, HybridRetriever, Pipeline
from ..tasks import Task
from .metrics import bootstrap_ci, complete_at_k, mrr, ndcg_at_k, recall_at_k


def make_embedder(spec: str):
    from ..retrieval import FastEmbedder, OllamaEmbedder

    if spec == "hash":
        return HashingEmbedder()
    if spec.startswith("ollama:"):
        return OllamaEmbedder(spec.split(":", 1)[1])
    return FastEmbedder(spec if "/" in spec else "BAAI/bge-small-en-v1.5")


def build_pipelines(lib: SkillLibrary, embedder_spec: str = "hash", rerank: bool = False) -> dict[str, Pipeline]:
    bm25 = BM25Retriever(lib)
    dense = DenseRetriever(lib, make_embedder(embedder_spec),
                           query_prefix="Represent this sentence for searching relevant passages: "
                           if "bge" in embedder_spec else "")
    hybrid = HybridRetriever([bm25, dense])
    out = {}
    for base_name, r in [("bm25", bm25), ("dense", dense), ("hybrid", hybrid)]:
        for q in ("instruction", "state"):
            for expand in (False, True):
                name = base_name + ("+state" if q == "state" else "") + ("+expand" if expand else "")
                out[name] = Pipeline(r, lib, q, expand)
    if rerank:
        from ..retrieval import CrossEncoderReranker

        rr = CrossEncoderReranker(hybrid, lib)
        out["hybrid+rerank"] = Pipeline(rr, lib, "instruction", False)
        out["hybrid+rerank+expand"] = Pipeline(rr, lib, "instruction", True)
    return out


def retrieval_eval(lib: SkillLibrary, tasks: Sequence[Task], pipelines: dict[str, Pipeline],
                   ks: Sequence[int] = (3, 5, 8)) -> dict:
    """Ranking metrics on the raw ranking, plus set metrics on what the planner would actually see."""
    results = {}
    for name, p in pipelines.items():
        rows = defaultdict(list)
        for t in tasks:
            rel = set(t.relevant_skills)
            ranking = [h.skill for h in p.rank(t.instruction, t.world)]
            rows["mrr"].append(mrr(ranking, rel))
            for k in ks:
                ctx = p.retrieve(t.instruction, t.world, k)
                rows[f"recall@{k}"].append(recall_at_k(ctx, rel, len(ctx)))
                rows[f"complete@{k}"].append(complete_at_k(ctx, rel, len(ctx)))
                rows[f"ctx_size@{k}"].append(len(ctx))
                rows[f"ndcg@{k}"].append(ndcg_at_k(ranking, rel, k))
        results[name] = {m: statistics.fmean(v) for m, v in rows.items()}
        for k in ks:
            results[name][f"complete@{k}_ci"] = bootstrap_ci(rows[f"complete@{k}"])
    return results


def retrieval_table(results: dict, k: int = 5) -> str:
    head = f"| pipeline | MRR | nDCG@{k} | recall@{k} | complete@{k} (95% CI) | skills in prompt |\n|---|---|---|---|---|---|"
    lines = [head]
    for name, r in sorted(results.items(), key=lambda x: -x[1][f"complete@{k}"]):
        lo, hi = r[f"complete@{k}_ci"]
        lines.append(f"| {name} | {r['mrr']:.3f} | {r[f'ndcg@{k}']:.3f} | {r[f'recall@{k}']:.3f} | "
                     f"{r[f'complete@{k}']:.3f} ({lo:.2f}-{hi:.2f}) | {r[f'ctx_size@{k}']:.1f} |")
    return "\n".join(lines)


def context_for(config: str, lib: SkillLibrary, task: Task, pipelines: dict[str, Pipeline], rng: random.Random) -> list[str]:
    """``full`` | ``gold`` | ``random@k`` | ``<pipeline>@k``."""
    if config == "full":
        return lib.names()
    if config == "gold":
        return list(task.relevant_skills)
    name, _, k = config.partition("@")
    if name == "random":
        return rng.sample(lib.names(), int(k))
    return pipelines[name].retrieve(task.instruction, task.world, int(k))


def plan_eval(lib: SkillLibrary, tasks: Sequence[Task], llm: LLM, configs: Sequence[str],
              pipelines: dict[str, Pipeline], max_repairs: int = 2, out_dir: Path | None = None) -> dict:
    planner = Planner(lib, llm, max_repairs=max_repairs, check_goal=False)
    summary = {}
    for cfg in configs:
        rng = random.Random(0)
        records = []
        for t in tasks:
            ctx = context_for(cfg, lib, t, pipelines, rng)
            r = planner.plan(t.instruction, t.world, ctx, task=t)
            records.append({
                "task": t.id, "family": t.family, "success": r.success, "first_try": r.success and r.repairs == 0,
                "executable": r.executable, "repairs": r.repairs, "plan": r.final_plan,
                "reference": t.reference_plan, "context": ctx, "prompt_chars": r.prompt_chars,
                "seconds": r.seconds, "errors": [a.error for a in r.attempts],
            })
        succ = [float(x["success"]) for x in records]
        ok = [x for x in records if x["success"]]
        summary[cfg] = {
            "success": statistics.fmean(succ), "success_ci": bootstrap_ci(succ),
            "first_try": statistics.fmean(float(x["first_try"]) for x in records),
            "mean_repairs": statistics.fmean(x["repairs"] for x in records),
            "plan_len_ratio": statistics.fmean(len(x["plan"]) / len(x["reference"]) for x in ok) if ok else 0.0,
            "prompt_chars": statistics.fmean(x["prompt_chars"] for x in records),
            "seconds": statistics.fmean(x["seconds"] for x in records),
            "by_family": {f: statistics.fmean(float(x["success"]) for x in records if x["family"] == f)
                          for f in sorted({x["family"] for x in records})},
        }
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            safe = cfg.replace("@", "_at_").replace("+", "_")
            (out_dir / f"{llm.name.replace(':', '_').replace('/', '_')}__{safe}.jsonl").write_text(
                "\n".join(json.dumps(x) for x in records) + "\n")
    return summary


def plan_table(summary: dict) -> str:
    lines = ["| context | success (95% CI) | first try | repairs | plan length / optimal | prompt chars |",
             "|---|---|---|---|---|---|"]
    for cfg, s in summary.items():
        lo, hi = s["success_ci"]
        lines.append(f"| {cfg} | {s['success']:.3f} ({lo:.2f}-{hi:.2f}) | {s['first_try']:.3f} | "
                     f"{s['mean_repairs']:.2f} | {s['plan_len_ratio']:.2f} | {s['prompt_chars']:.0f} |")
    return "\n".join(lines)


def dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: asdict(o) if hasattr(o, "__dataclass_fields__") else str(o)))
