"""Command line: ``skillrag {retrieval-eval, plan-eval, plan, render}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .domain import SkillLibrary
from .eval.runner import build_pipelines, dump, plan_eval, plan_table, retrieval_eval, retrieval_table
from .planner import CachedLLM, Planner, make_llm
from .tasks import load

ROOT = Path(__file__).resolve().parents[2]


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--library", default="base", choices=["base", "large"],
                   help="base: 32 tabletop skills; large: 120 skills incl. other work cells")
    p.add_argument("--split", default="heldout", choices=["dev", "heldout"])
    p.add_argument("--embedder", default="hash", help="hash | BAAI/bge-small-en-v1.5 | ollama:nomic-embed-text")
    p.add_argument("--rerank", action="store_true", help="add a cross-encoder reranking stage (fastembed)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "results"))


def _tasks(args):
    tasks = load(ROOT / f"data/tasks_{args.split}.jsonl")
    if args.limit:
        tasks = tasks[:: max(1, len(tasks) // args.limit)][: args.limit]  # stratified-ish subsample
    return tasks


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="skillrag")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("retrieval-eval", help="recall/MRR/nDCG of every retrieval pipeline")
    _common(r)
    r.add_argument("-k", type=int, default=5)

    p = sub.add_parser("plan-eval", help="end-to-end planning success per context configuration")
    _common(p)
    p.add_argument("--llm", default="ollama:qwen2.5:7b-instruct")
    p.add_argument("--configs", default="full,gold,random@5,bm25@5,hybrid@5,hybrid+expand@5")
    p.add_argument("--max-repairs", type=int, default=2)

    q = sub.add_parser("plan", help="plan one task and print the result")
    _common(q)
    q.add_argument("task_id")
    q.add_argument("--llm", default="ollama:qwen2.5:7b-instruct")
    q.add_argument("--config", default="hybrid+expand@5")
    q.add_argument("--instruction", help="override the task's instruction")

    v = sub.add_parser("render", help="plan a task and play it back on the MuJoCo UR5e")
    _common(v)
    v.add_argument("task_id")
    v.add_argument("--llm", default="oracle")
    v.add_argument("--config", default="hybrid+expand@5")
    v.add_argument("--video", default=str(ROOT / "docs/img/demo.mp4"))
    v.add_argument("--gif", default="")

    args = ap.parse_args(argv)
    lib = SkillLibrary.from_yaml(ROOT / ("data/skills.yaml" if args.library == "base" else "data/skills_large.yaml"))
    pipelines = build_pipelines(lib, args.embedder, args.rerank)
    out = Path(args.out)

    if args.cmd == "retrieval-eval":
        tasks = _tasks(args)
        res = retrieval_eval(lib, tasks, pipelines)
        tag = f"retrieval_{args.library}_{args.split}_{args.embedder.replace('/', '_').replace(':', '_')}"
        dump(res, out / f"{tag}.json")
        table = retrieval_table(res, args.k)
        (out / f"{tag}.md").write_text(f"{len(tasks)} {args.split} tasks, {len(lib)} skills, embedder={args.embedder}\n\n{table}\n")
        print(table)
        return

    llm = make_llm(args.llm)
    if args.llm != "oracle":
        llm = CachedLLM(llm, ROOT / ".cache/llm")

    if args.cmd == "plan-eval":
        tasks = _tasks(args)
        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        tag = f"plan_{args.library}_{args.split}_{llm.name.replace(':', '_').replace('/', '_')}"
        summary = plan_eval(lib, tasks, llm, configs, pipelines, args.max_repairs, out / tag)
        dump(summary, out / f"{tag}.json")
        table = plan_table(summary)
        (out / f"{tag}.md").write_text(f"{len(tasks)} {args.split} tasks, {len(lib)} skills, llm={llm.name}, embedder={args.embedder}\n\n{table}\n")
        print(table)
        return

    task = next(t for t in load(ROOT / f"data/tasks_{args.split}.jsonl") if t.id == args.task_id)
    if getattr(args, "instruction", None):
        task.instruction = args.instruction
    import random

    from .eval.runner import context_for

    ctx = context_for(args.config, lib, task, pipelines, random.Random(0))
    res = Planner(lib, llm, check_goal=False).plan(task.instruction, task.world, ctx, task=task)
    print(json.dumps({"instruction": task.instruction, "retrieved": ctx, "plan": res.final_plan,
                      "success": res.success, "repairs": res.repairs,
                      "errors": [a.error for a in res.attempts]}, indent=2))
    if args.cmd == "render":
        from .sim.playback import render_plan

        render_plan(task, lib, res.final_plan, args.video, gif=args.gif or None, retrieved=ctx, planner=llm.name)
        print(f"wrote {args.video}")


if __name__ == "__main__":
    main()
