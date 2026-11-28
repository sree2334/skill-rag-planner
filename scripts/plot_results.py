"""docs/img/retrieval_vs_k.png: how often the retrieved context contains every skill the task needs."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from skillrag.domain import SkillLibrary  # noqa: E402
from skillrag.eval.runner import build_pipelines, retrieval_eval  # noqa: E402
from skillrag.tasks import load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
tasks = load(ROOT / "data/tasks_heldout.jsonl")
ks = [2, 3, 4, 5, 6, 8, 10, 12]
series = {"bm25": ("BM25", "#9aa5b1", "--"), "bm25+expand": ("BM25 + dependency expansion", "#2f6fdb", "-"),
          "hybrid": ("Hybrid (BM25 + hashing embedder, RRF)", "#e0a458", "--"), "hybrid+expand": ("Hybrid + dependency expansion", "#c2410c", "-")}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, lib_name in zip(axes, ["skills.yaml", "skills_large.yaml"], strict=True):
    lib = SkillLibrary.from_yaml(ROOT / "data" / lib_name)
    pipes = {k: v for k, v in build_pipelines(lib).items() if k in series}
    res = retrieval_eval(lib, tasks, pipes, ks)
    for name, (label, color, ls) in series.items():
        ax.plot(ks, [res[name][f"complete@{k}"] for k in ks], ls, color=color, marker="o", ms=4, lw=2, label=label)
    ax.set_title(f"{len(lib)}-skill library", fontsize=11)
    ax.set_xlabel("k (skills retrieved before expansion)")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("tasks with complete context")
axes[0].set_ylim(0, 1.02)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="lower center", ncol=4)
fig.suptitle("Held-out tasks (n=112): share whose retrieved skills cover the whole reference plan", fontsize=11)
fig.tight_layout(rect=(0, 0.08, 1, 1))
out = ROOT / "docs/img/retrieval_vs_k.png"
fig.savefig(out, dpi=160)
print("wrote", out)
