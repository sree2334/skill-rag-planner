# Walkthrough: RAG-grounded task planning

This document explains how the repo works, why each part is designed the way it is, and what to practise
so you can explain it confidently in an interview. Read it alongside the code.

## 1. The problem in one paragraph

An LLM is good at turning language into structure but does not know what your robot can do. RAG gives it
that knowledge at query time: you **retrieve** the relevant part of a knowledge base and **augment** the
prompt with it before **generation**. Here the knowledge base is the robot's skill library, and the output
is a plan. Because a plan can be executed and checked, you can measure the quality of the whole pipeline
objectively. That is harder to do with chatbot answers.

## 2. Code map (read in this order)

| File | What to understand |
|---|---|
| `data/skills.yaml` | A skill = name, description (indexed for retrieval), typed parameters, preconditions, effects. |
| `src/skillrag/domain.py` | `World.check` gives a *specific* reason for every failure. `bfs_plan` is the oracle and the labeller. |
| `src/skillrag/tasks.py` | How tasks and ground truth are generated; dev vs. held-out templates. |
| `src/skillrag/retrieval/base.py` | BM25 from scratch, dense retrieval, RRF fusion, cross-encoder reranking. |
| `src/skillrag/retrieval/augment.py` | State-aware queries and dependency expansion. This is the main idea of the project. |
| `src/skillrag/planner/planner.py` | Prompt layout, JSON schema, validation and the repair loop. |
| `src/skillrag/planner/llm.py` | Backends, constrained decoding, response cache. |
| `src/skillrag/eval/` | Metrics, bootstrap confidence intervals, runners. |
| `src/skillrag/sim/` | MuJoCo scene, IK, motion scripts per skill, video overlay. |

## 3. Retrieval, step by step

**BM25** scores a document by the query terms it contains, weighted by how rare each term is (IDF), with
diminishing returns for repeated terms (`k1`) and a penalty for long documents (`b`). It is strong on exact
vocabulary ("drawer", "button") and weak on paraphrase ("give it to me" vs. "hand over").

**Dense retrieval** embeds query and documents into vectors and ranks by cosine similarity. It handles
paraphrase but can blur specific terms. `bge` models expect a query instruction prefix, which is why
`build_pipelines` adds one.

**Reciprocal Rank Fusion** combines rankings rather than scores: `score(d) = sum_r 1 / (60 + rank_r(d))`.
It needs no score calibration between BM25 and cosine similarity, which is why it is the default hybrid
method in most RAG stacks.

**Reranking** runs a cross-encoder on (query, document) pairs for the top N candidates. It is more accurate
than a bi-encoder because it reads both texts together, but it is too slow to run on the whole corpus. That is
why it is a second stage.

**Dependency expansion** is specific to this domain. Retrieved `place_in_drawer` requires `open(drawer)` and
`holding(x)`. Neither is true in the scene and no retrieved skill produces them, so the expander adds
`open_drawer` and the best-ranked skill that produces `holding`. It ignores delete effects (the "relaxed"
problem), which keeps it cheap. That is the same simplification the FF planner uses for its heuristic.

## 4. Why the metrics are chosen this way

* **recall@k**: fraction of needed skills retrieved. Standard, but misleading for planning: 4 of 5 skills is
  still an unsolvable prompt.
* **complete@k**: 1 only if every needed skill is in context. It matches what the planner needs.
* **MRR / nDCG**: ranking quality, useful when tuning a reranker.
* **Oracle success**: replace the LLM with BFS restricted to the retrieved skills. This separates retrieval
  errors from LLM reasoning errors. Real LLM success is always at or below this line.
* **Bootstrap CIs**: with 112 tasks, a 5-point difference can be noise. Always report the interval.

## 5. Planner design decisions

* **Constrained decoding** (Ollama `format`, OpenAI `json_schema`, Claude structured outputs) removes
  parsing failures, so failures are about reasoning, not syntax.
* **Validation before execution**: a wrong plan is caught by the world model, never by the robot.
* **Repair loop**: the exact error ("step 2 place_in_drawer: unmet precondition open(drawer)") goes back to
  the model. In the main results, the loop does *not* reveal whether the goal was reached, because a real
  robot would not know the hidden goal either.
* **Skills outside the context are rejected**: this keeps the comparison between context strategies fair.

## 6. Interview questions to practise

1. Why does recall@5 = 0.70 still mean most plans fail? What metric would you report instead?
2. When would you choose BM25 over dense retrieval in production? When hybrid?
3. Explain RRF. Why not just add the BM25 and cosine scores?
4. What is the cost/latency trade-off of a cross-encoder reranker?
5. How does dependency expansion relate to classical planning heuristics?
6. How do you stop an LLM from hallucinating a skill the robot doesn't have?
7. Why is an oracle baseline useful when evaluating a RAG system?
8. How would you build the evaluation set if you could not generate ground truth with a planner?
9. Your retrieval works on templated instructions. How would you check it generalises to real users?
10. Where would you put this planner in a ROS 2 system, and what would happen if the LLM server is down?

## 7. Exercises (in order)

1. Run `skillrag retrieval-eval --embedder BAAI/bge-small-en-v1.5` and add the dense numbers to the README.
   Does the hybrid now beat BM25? Look at the `fetch_drawer` tasks ("give it to me").
2. Run the Ollama evaluation with `qwen2.5:7b-instruct` on `full,gold,bm25+expand@5,hybrid+expand@5`. Write
   down success, repairs and prompt size. Is full-library prompting better or worse than RAG for a 7B model?
3. Write 30 instructions by hand (your own words, no templates) for existing scenes, save them as
   `data/tasks_handwritten.jsonl`, and report the gap to the templated held-out set.
4. Implement goal-aware expansion: also add skills whose *effects* match nouns in the instruction (e.g.
   "in the drawer" -> skills that add `in(?, drawer)`). Measure complete@5.
5. Add `--rerank` results with the fastembed cross-encoder. Is it worth the latency?
6. Add a new skill (for example `pour_into_bin`) with its motion script in `sim/playback.py`.

## 8. Study resources

* Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009). The BM25 maths.
* Cormack, Clarke & Buettcher, *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning
  methods* (SIGIR 2009). Two pages, and the basis of hybrid search.
* Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020). The original RAG paper.
* Ahn et al., *Do As I Can, Not As I Say* (SayCan, 2022) and Huang et al., *Inner Monologue* (2022). LLM
  planning over robot skills, with feedback.
* Liu et al., *LLM+P* (2023). Using LLMs together with classical planners.
* Hoffmann & Nebel, *The FF Planning System* (JAIR 2001). Section on the relaxed planning graph.
* MuJoCo documentation: *Programming > Model editing (MjSpec)* and *Computation > Jacobians*.
