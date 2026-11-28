# skill-rag-planner

[![ci](https://github.com/sree2334/skill-rag-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/sree2334/skill-rag-planner/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-Apache--2.0-green)

**Retrieval-augmented LLM task planning for a UR5e arm.** A natural-language instruction is turned into a
sequence of robot skill calls. The planner only sees the few skills that a retriever pulls from the robot's
skill library. Every plan is checked against a symbolic world model before it runs. Failures are fed back
to the LLM in a repair loop, and the validated plan is played back on a UR5e in MuJoCo.

![demo](docs/img/demo.gif)

<sub>Retrieved context from BM25 + dependency expansion. In this clip the plan comes from the BFS oracle, so it renders without a GPU. `scripts/render_demo.py --llm ollama:qwen2.5:7b-instruct` renders the same clip with a real model. Full 3-task video: [docs/img/demo.mp4](docs/img/demo.mp4).</sub>

## Why retrieval?

A deployed robot accumulates skills for every cell it works in. Putting the whole library into every prompt
makes the prompt grow linearly with the library, costs tokens, and gives the model more ways to pick a wrong
skill. Retrieval keeps the prompt at about 5 skills whether the library has 32 or 120 entries.

The catch is that an instruction rarely names every skill it needs. *"Put the block in the drawer"* never
says *open the drawer*. So the question this repo measures is **how often does retrieval return a skill set
that is complete enough to plan with**, and what closes the gap.

## Pipeline

```mermaid
flowchart LR
    I[instruction + scene] --> R[retriever<br/>BM25 / dense / RRF hybrid]
    L[(skill library<br/>32 or 120 skills)] --> R
    R --> E[dependency expansion<br/>symbolic preconditions]
    E --> P[LLM planner<br/>JSON-schema output]
    P --> V{validate in<br/>world model}
    V -- unmet precondition --> P
    V -- ok --> S[MuJoCo UR5e playback]
```

| Stage | What it does | Code |
|---|---|---|
| Skill library | 32 typed STRIPS-style skills (preconditions and effects) for a tabletop cell, plus 88 skills from other cells (CNC tending, lab automation, packing ...) as hard negatives | `data/skills*.yaml` |
| Retrieval | BM25 written from scratch, dense retrieval (fastembed `bge-small`, Ollama embeddings, or a hashing stand-in), Reciprocal Rank Fusion, optional cross-encoder reranking | `retrieval/base.py` |
| Dependency expansion | If a retrieved skill needs a fact that is neither true now nor produced by another retrieved skill, add the library skill that best closes the gap (delete-relaxed reachability, the idea behind the FF planning heuristic) | `retrieval/augment.py` |
| Planner | Prompt with skill cards + scene facts, JSON-schema constrained output, validation in the world model, up to 2 repair rounds with the exact error | `planner/planner.py` |
| LLM backends | Ollama (local open models), any OpenAI-compatible server (vLLM, llama.cpp), Claude via the Anthropic SDK, and a BFS oracle, plus an on-disk response cache | `planner/llm.py` |
| Evaluation | 112 held-out tasks from 14 task families; ground truth from a BFS planner; recall@k, complete@k, MRR, nDCG, end-to-end success with bootstrap 95% CIs | `eval/` |
| Simulation | MuJoCo Menagerie UR5e with a parallel gripper; damped-least-squares IK; animated drawer, box lid, pouring, wiping, peg insertion, hand-over | `sim/` |

## Results so far

All numbers are on the **held-out split** (112 tasks, instruction templates never used during development).
These runs need no model download. The dense column uses the hashing stand-in embedder, which is not
semantic, so treat it as a lower bound. Re-run with `--embedder BAAI/bge-small-en-v1.5` for real dense numbers.

**Retrieval** (32-skill library, k = 5). *complete@5* = share of tasks whose retrieved context contains every
skill of the reference plan, which is what a planner actually needs.

| pipeline | MRR | recall@5 | complete@5 (95% CI) | skills in prompt |
|---|---|---|---|---|
| BM25 | 0.708 | 0.703 | 0.259 (0.19-0.34) | 5.0 |
| BM25 + state-aware query | 0.662 | 0.711 | 0.312 (0.23-0.40) | 5.0 |
| **BM25 + dependency expansion** | 0.708 | **0.888** | **0.661 (0.57-0.74)** | 5.7 |
| Hybrid (BM25 + hashing, RRF) + expansion | 0.694 | 0.875 | 0.643 (0.55-0.72) | 5.8 |

![retrieval vs k](docs/img/retrieval_vs_k.png)

**Planning upper bound.** With the BFS oracle as the "LLM", success measures only whether the retrieved
context makes the task solvable. That is the ceiling any real LLM can reach with that context.

| context given to the planner | 32 skills: success | 120 skills: success | prompt size (chars, 32 / 120 skills) |
|---|---|---|---|
| whole library | 1.00 | 1.00 | 6,845 / 19,853 |
| gold skills only | 1.00 | 1.00 | 1,560 / 1,560 |
| random 5 skills | 0.00 | | 1,854 |
| BM25 top-5 | 0.27 | 0.19 | 1,953 / 1,933 |
| BM25 top-5 + expansion | 0.68 | 0.63 | 2,102 / 2,118 |
| BM25 top-8 + expansion | 0.83 | 0.79 | 2,675 / 2,631 |

What this shows:

1. **Plain top-k retrieval is not enough for planning.** Recall@5 is 0.70, but only 26% of tasks get every skill
   they need, because instructions leave out the enabling steps (open, pick, unstack).
2. **Using the skills' own preconditions fixes most of that.** Dependency expansion lifts complete@5 from 0.26
   to 0.66 while adding fewer than one skill per prompt. No extra LLM call is needed.
3. **The remaining misses are paraphrase and goal-side gaps.** "Give it to me" never matches
   `handover_to_human` lexically, and expansion only follows preconditions, so a skill that is needed for the
   *goal* (like `place_in_drawer`) can still be missed. A semantic embedder and goal-aware expansion are the
   next experiments.
4. **A larger library barely hurts retrieval.** Going from 32 to 120 skills drops complete@5 by about 5 points
   with expansion, while the full-library prompt grows threefold.

### With a real LLM

`skillrag plan-eval --llm ollama:qwen2.5:7b-instruct` runs the end-to-end comparison: whole library vs.
retrieved context, success, first-try success, repair rounds and prompt size. Those numbers are not in this README
yet. They will be added once measured, with the model and hardware stated.

## Quick start

```bash
pip install -e ".[dev,sim,embed]"
bash scripts/fetch_assets.sh && export SKILLRAG_MENAGERIE=$PWD/.cache/mujoco_menagerie

skillrag retrieval-eval --library base                      # retrieval metrics, seconds
skillrag retrieval-eval --embedder BAAI/bge-small-en-v1.5   # with a real sentence encoder
skillrag plan-eval --llm oracle                             # retrieval-limited upper bound

ollama pull qwen2.5:7b-instruct
skillrag plan-eval --llm ollama:qwen2.5:7b-instruct --configs full,bm25+expand@5,hybrid+expand@5

skillrag render heldout-clean-001 --llm ollama:qwen2.5:7b-instruct --video clean.mp4   # plan + MuJoCo video
pytest -q
```

Rendering needs an OpenGL context. On a headless machine, set `MUJOCO_GL=egl`.

## Repository layout

```
data/            skill libraries (YAML) and generated task sets (JSONL)
src/skillrag/
  domain.py      skills, world state, execution with explained failures, BFS planner
  tasks.py       14 task families with separate dev and held-out instruction templates
  retrieval/     BM25, dense, RRF hybrid, reranker, query modes, dependency expansion
  planner/       prompt, JSON schema, repair loop, LLM backends
  eval/          metrics with bootstrap CIs, retrieval and planning runners
  sim/           MuJoCo scene, IK playback, video overlay
scripts/         regenerate data, plots and the demo video
docs/walkthrough step-by-step explanation of the design
```

## Limitations

* The world model is symbolic and the MuJoCo playback is kinematic. It shows what the plan does, not
  whether a grasp would hold. Contact-rich control lives in
  [ur5e-policy-deploy](https://github.com/sree2334/ur5e-policy-deploy).
* Tasks come from templates. The held-out templates are disjoint from the dev ones, but they are still
  templated, so a set of hand-written instructions is the next evaluation.
* Ground-truth relevant skills come from one shortest plan. Where several plans exist, a valid alternative
  skill counts as a retrieval miss. End-to-end success does not have this problem.

## License

Apache-2.0. The UR5e model is fetched from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
under its own BSD-3-Clause license and is not redistributed here.
