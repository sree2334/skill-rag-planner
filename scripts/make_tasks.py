"""Regenerate data/tasks_dev.jsonl and data/tasks_heldout.jsonl."""
from collections import Counter
from pathlib import Path

from skillrag.domain import SkillLibrary
from skillrag.tasks import generate, save

ROOT = Path(__file__).resolve().parents[1]
lib = SkillLibrary.from_yaml(ROOT / "data/skills.yaml")
for split, n, seed in [("dev", 6, 1), ("heldout", 8, 2)]:
    tasks = list(generate(lib, split, n, seed))
    save(tasks, ROOT / f"data/tasks_{split}.jsonl")
    lengths = Counter(len(t.reference_plan) for t in tasks)
    print(split, len(tasks), "tasks; plan lengths", dict(sorted(lengths.items())))
