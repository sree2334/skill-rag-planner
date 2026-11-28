"""Render the README demo: retrieval -> plan -> MuJoCo playback for a few held-out tasks.

Usage: python scripts/render_demo.py [--llm oracle|ollama:qwen2.5:7b-instruct] [--config bm25+expand@5]
"""
import argparse
import random
from pathlib import Path

from skillrag.domain import SkillLibrary
from skillrag.eval.runner import build_pipelines, context_for
from skillrag.planner import CachedLLM, Planner, make_llm
from skillrag.sim.playback import render_plan, write_video
from skillrag.tasks import load

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="oracle")
ap.add_argument("--config", default="bm25+expand@5")
ap.add_argument("--tasks", default="heldout-drawer_store-001,heldout-clean-001,heldout-swap_peg-001")
ap.add_argument("--gif-task", default="heldout-drawer_store-001")
args = ap.parse_args()

lib = SkillLibrary.from_yaml(ROOT / "data/skills.yaml")
pipes = build_pipelines(lib)
llm = make_llm(args.llm)
if args.llm != "oracle":
    llm = CachedLLM(llm, ROOT / ".cache/llm")
by_id = {t.id: t for t in load(ROOT / "data/tasks_heldout.jsonl")}
reel = []
for tid in args.tasks.split(","):
    t = by_id[tid]
    ctx = context_for(args.config, lib, t, pipes, random.Random(0))
    res = Planner(lib, llm, check_goal=False).plan(t.instruction, t.world, ctx, task=t)
    print(tid, "success" if res.success else "FAILED", res.final_plan)
    if not res.executable:
        continue
    gif = ROOT / "docs/img/demo.gif" if tid == args.gif_task else None
    frames = render_plan(t, lib, res.final_plan, f"/tmp/{tid}.mp4", gif=gif, retrieved=ctx,
                         planner="BFS oracle" if args.llm == "oracle" else llm.name)
    reel += frames
write_video(reel, ROOT / "docs/img/demo.mp4")
print("wrote docs/img/demo.mp4 and docs/img/demo.gif")
