"""Symbolic robot domain: typed STRIPS skills, world states and execution.

A *skill* is a parameterised robot capability (``pick_from_table(?o)``) with
preconditions and effects over ground facts such as ``("on", "red_block",
"table")``. The world simulator checks preconditions before applying a step, so
an LLM plan either executes or fails with a precise, explainable reason. That
reason is what the planner's repair loop feeds back to the model.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

Fact = tuple[str, ...]
State = frozenset[Fact]

# Every concrete type maps to the set of types it satisfies.
TYPE_PARENTS: dict[str, set[str]] = {
    "block": {"block", "graspable"},
    "cup": {"cup", "graspable"},
    "sponge": {"sponge", "graspable"},
    "peg": {"peg", "graspable"},
    "bin": {"bin", "container"},
    "drawer": {"drawer", "container"},
    "box": {"box", "container"},
    "surface": {"surface"},
    "hole": {"hole"},
    "button": {"button"},
}


def is_a(obj_type: str, required: str) -> bool:
    return required in TYPE_PARENTS.get(obj_type, {obj_type})


def parse_literal(text: str) -> tuple[bool, Fact]:
    """``"not open(?d)"`` -> ``(False, ("open", "?d"))``."""
    text = text.strip()
    positive = True
    if text.startswith("not "):
        positive, text = False, text[4:].strip()
    name, _, rest = text.partition("(")
    args = tuple(a.strip() for a in rest.rstrip(")").split(",") if a.strip())
    return positive, (name.strip(), *args)


def format_fact(fact: Fact) -> str:
    return f"{fact[0]}({', '.join(fact[1:])})"


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    params: tuple[tuple[str, str], ...]  # (("?o", "graspable"), ...)
    pre: tuple[tuple[bool, Fact], ...]
    add: tuple[Fact, ...]
    delete: tuple[Fact, ...]
    tags: tuple[str, ...] = ()

    @property
    def signature(self) -> str:
        ps = ", ".join(f"{p}: {t}" for p, t in self.params)
        return f"{self.name}({ps})"

    @property
    def predicates_required(self) -> set[str]:
        return {f[0] for pos, f in self.pre if pos}

    @property
    def predicates_added(self) -> set[str]:
        return {f[0] for f in self.add}

    def document(self) -> str:
        """Text indexed by the retrievers. Name tokens + description + types."""
        words = self.name.replace("_", " ")
        types = ", ".join(t for _, t in self.params) or "none"
        return f"{words}. {self.description} Arguments: {types}."

    def prompt_card(self) -> str:
        pre = "; ".join(("" if p else "not ") + format_fact(f) for p, f in self.pre)
        eff = "; ".join([format_fact(f) for f in self.add] + [f"not {format_fact(f)}" for f in self.delete])
        return f"- {self.signature}: {self.description}\n    requires: {pre or 'nothing'}\n    effects: {eff}"

    def ground(self, args: Sequence[str]) -> tuple[list[tuple[bool, Fact]], list[Fact], list[Fact]]:
        if len(args) != len(self.params):
            raise ValueError(f"{self.name} takes {len(self.params)} argument(s), got {len(args)}")
        sub = {p: a for (p, _), a in zip(self.params, args, strict=True)}

        def g(f: Fact) -> Fact:
            return tuple(sub.get(x, x) for x in f)

        return [(pos, g(f)) for pos, f in self.pre], [g(f) for f in self.add], [g(f) for f in self.delete]


@dataclass
class SkillLibrary:
    skills: dict[str, Skill]

    @classmethod
    def from_yaml(cls, path: str | Path) -> SkillLibrary:
        raw = yaml.safe_load(Path(path).read_text())
        skills = {}
        for s in raw["skills"]:
            params = tuple((p.split(":")[0].strip(), p.split(":")[1].strip()) for p in s.get("params", []))
            skills[s["name"]] = Skill(
                name=s["name"],
                description=" ".join(s["description"].split()),
                params=params,
                pre=tuple(parse_literal(x) for x in s.get("pre", [])),
                add=tuple(parse_literal(x)[1] for x in s.get("add", [])),
                delete=tuple(parse_literal(x)[1] for x in s.get("del", [])),
                tags=tuple(s.get("tags", [])),
            )
        return cls(skills)

    def __len__(self) -> int:
        return len(self.skills)

    def __getitem__(self, name: str) -> Skill:
        return self.skills[name]

    def __contains__(self, name: str) -> bool:
        return name in self.skills

    def subset(self, names: Iterable[str]) -> SkillLibrary:
        return SkillLibrary({n: self.skills[n] for n in names if n in self.skills})

    def names(self) -> list[str]:
        return list(self.skills)


@dataclass(frozen=True)
class Step:
    skill: str
    args: tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.skill}({', '.join(self.args)})"


class ExecutionError(Exception):
    """Raised when a step cannot run. ``str(err)`` is shown to the LLM."""

    def __init__(self, index: int, step: Step, reason: str):
        super().__init__(f"step {index + 1} {step}: {reason}")
        self.index, self.step, self.reason = index, step, reason


@dataclass
class World:
    """Objects (name -> type) plus a set of true facts."""

    objects: dict[str, str]
    facts: State = field(default_factory=frozenset)

    def describe(self) -> str:
        objs = ", ".join(f"{n} ({t})" for n, t in sorted(self.objects.items()))
        facts = "\n".join(f"  {format_fact(f)}" for f in sorted(self.facts))
        return f"Objects: {objs}\nTrue facts:\n{facts}"

    def check(self, lib: SkillLibrary, step: Step, state: State, index: int = 0) -> None:
        if step.skill not in lib:
            raise ExecutionError(index, step, f"unknown skill '{step.skill}'")
        skill = lib[step.skill]
        if len(step.args) != len(skill.params):
            raise ExecutionError(index, step, f"expected {len(skill.params)} argument(s) {skill.signature}")
        for (pname, ptype), arg in zip(skill.params, step.args, strict=True):
            if arg not in self.objects:
                raise ExecutionError(index, step, f"unknown object '{arg}'")
            if not is_a(self.objects[arg], ptype):
                raise ExecutionError(index, step, f"{pname} must be a {ptype}, '{arg}' is a {self.objects[arg]}")
        if len(set(step.args)) != len(step.args):
            raise ExecutionError(index, step, "the same object is used twice")
        pre, _, _ = skill.ground(step.args)
        unmet = [("" if pos else "not ") + format_fact(f) for pos, f in pre if (f in state) != pos]
        if unmet:
            raise ExecutionError(index, step, "unmet precondition(s): " + ", ".join(unmet))

    def apply(self, lib: SkillLibrary, step: Step, state: State, index: int = 0) -> State:
        self.check(lib, step, state, index)
        _, add, delete = lib[step.skill].ground(step.args)
        return frozenset((set(state) - set(delete)) | set(add))

    def execute(self, lib: SkillLibrary, plan: Sequence[Step]) -> list[State]:
        """Return the state trajectory, raising ExecutionError on the first bad step."""
        states = [self.facts]
        for i, step in enumerate(plan):
            states.append(self.apply(lib, step, states[-1], i))
        return states

    def grounded_steps(self, lib: SkillLibrary) -> list[Step]:
        steps = []
        for skill in lib.skills.values():
            pools = [[o for o, t in self.objects.items() if is_a(t, pt)] for _, pt in skill.params]
            for args in itertools.product(*pools):
                if len(set(args)) == len(args):
                    steps.append(Step(skill.name, tuple(args)))
        return steps


@dataclass(frozen=True)
class Goal:
    literals: tuple[tuple[bool, Fact], ...]

    @classmethod
    def parse(cls, items: Iterable[str]) -> Goal:
        return cls(tuple(parse_literal(x) for x in items))

    def satisfied(self, state: State) -> bool:
        return all((f in state) == pos for pos, f in self.literals)

    def unmet(self, state: State) -> list[str]:
        return [("" if p else "not ") + format_fact(f) for p, f in self.literals if (f in state) != p]

    def to_strings(self) -> list[str]:
        return [("" if p else "not ") + format_fact(f) for p, f in self.literals]


def facts_from_strings(items: Iterable[str]) -> State:
    return frozenset(parse_literal(x)[1] for x in items)


def bfs_plan(world: World, lib: SkillLibrary, goal: Goal, max_depth: int = 14,
             max_nodes: int = 400_000) -> list[Step] | None:
    """Breadth-first search for a shortest plan. Used as the oracle and to label data."""
    steps = world.grounded_steps(lib)
    compiled = []
    for st in steps:
        pre, add, delete = lib[st.skill].ground(st.args)
        pos = frozenset(f for p, f in pre if p)
        neg = frozenset(f for p, f in pre if not p)
        compiled.append((st, pos, neg, frozenset(add), frozenset(delete)))

    start = world.facts
    if goal.satisfied(start):
        return []
    parent: dict[State, tuple[State, Step] | None] = {start: None}
    frontier = [start]
    for _ in range(max_depth):
        nxt = []
        for s in frontier:
            for st, pos, neg, add, delete in compiled:
                if pos <= s and not (neg & s):
                    ns = (s - delete) | add
                    if ns in parent:
                        continue
                    parent[ns] = (s, st)
                    if goal.satisfied(ns):
                        plan = []
                        cur: State = ns
                        while parent[cur] is not None:
                            prev, step = parent[cur]  # type: ignore[misc]
                            plan.append(step)
                            cur = prev
                        return plan[::-1]
                    nxt.append(ns)
                    if len(parent) > max_nodes:
                        return None
        frontier = nxt
        if not frontier:
            return None
    return None


def as_mapping(world: World) -> Mapping[str, object]:
    return {"objects": world.objects, "facts": sorted(format_fact(f) for f in world.facts)}
