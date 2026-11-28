"""Query construction and dependency-aware expansion of the retrieved skill set.

Instructions rarely name every skill they need: "put the block in the drawer"
never says *open the drawer*. Two fixes are implemented here:

* ``state_query`` appends a verbalised world state ("drawer closed") so the
  retriever can match skills that change it.
* ``expand_by_dependencies`` uses the skills' symbolic preconditions: if a
  retrieved skill needs a fact that is neither true now nor produced by any
  retrieved skill, it adds the library skill that best closes that gap. It is a
  delete-relaxed reachability check, the same idea as the FF planning heuristic.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..domain import Fact, SkillLibrary, World, format_fact
from .base import Hit, Retriever


def verbalise_state(world: World) -> str:
    parts = []
    for name, typ in world.objects.items():
        if typ in ("drawer", "box") and ("open", name) not in world.facts:
            parts.append(f"{name} closed")
    for f in sorted(world.facts):
        if f[0] in ("in", "on") and len(f) == 3:
            parts.append(f"{f[1]} {f[0]} {f[2]}")
        elif f[0] in ("with_human", "inserted", "filled", "occupied"):
            parts.append(format_fact(f).replace("_", " "))
    return "; ".join(parts).replace("_", " ")


def state_query(instruction: str, world: World) -> str:
    return f"{instruction} Current scene: {verbalise_state(world)}."


def _relaxed_reach(world: World, lib: SkillLibrary, names: Sequence[str]) -> set[Fact]:
    reach = set(world.facts)
    steps = world.grounded_steps(lib.subset(names))
    changed = True
    while changed:
        changed = False
        for st in steps:
            pre, add, _ = lib[st.skill].ground(st.args)
            if all(f in reach for p, f in pre if p) and not set(add) <= reach:
                reach |= set(add)
                changed = True
    return reach


def _missing(world: World, lib: SkillLibrary, names: Sequence[str]) -> int:
    """Sum over selected skills of the fewest unreachable preconditions of any grounding."""
    reach = _relaxed_reach(world, lib, names)
    total = 0
    sub = lib.subset(names)
    for name in names:
        best = None
        for st in world.grounded_steps(sub.subset([name])):
            pre, _, _ = lib[name].ground(st.args)
            miss = sum(1 for p, f in pre if p and f not in reach)
            best = miss if best is None else min(best, miss)
            if best == 0:
                break
        total += best if best is not None else 0
    return total


def expand_by_dependencies(selected: Sequence[str], lib: SkillLibrary, world: World,
                           ranking: Sequence[str], max_add: int = 4) -> list[str]:
    """Greedily add skills that unblock unreachable preconditions of ``selected``.

    ``ranking`` (a full retriever ranking) breaks ties, so the added skill is the
    most query-relevant one among those that help.
    """
    chosen = list(dict.fromkeys(selected))
    rank = {n: i for i, n in enumerate(ranking)}
    for _ in range(max_add):
        cur = _missing(world, lib, chosen)
        if cur == 0:
            break
        best, best_key = None, None
        for cand in lib.names():
            if cand in chosen:
                continue
            m = _missing(world, lib, chosen + [cand])
            key = (m, rank.get(cand, 10_000))
            if m < cur and (best_key is None or key < best_key):
                best, best_key = cand, key
        if best is None:
            break
        chosen.append(best)
    return chosen


class Pipeline:
    """A full retrieval configuration: query mode + retriever + optional expansion."""

    def __init__(self, retriever: Retriever, lib: SkillLibrary, query: str = "instruction",
                 expand: bool = False, max_add: int = 4):
        self.retriever, self.lib, self.query, self.expand, self.max_add = retriever, lib, query, expand, max_add
        self.name = f"{retriever.name}|q={query}" + ("|expand" if expand else "")

    def make_query(self, instruction: str, world: World) -> str:
        return state_query(instruction, world) if self.query == "state" else instruction

    def rank(self, instruction: str, world: World) -> list[Hit]:
        return self.retriever.search(self.make_query(instruction, world), len(self.lib))

    def retrieve(self, instruction: str, world: World, k: int) -> list[str]:
        ranking = [h.skill for h in self.rank(instruction, world)]
        top = ranking[:k]
        if self.expand:
            top = expand_by_dependencies(top, self.lib, world, ranking, self.max_add)
        return top
