"""Task set: natural-language instructions paired with a scene and a hidden goal.

Tasks are generated from 14 task families. Each family has two disjoint pools of
instruction templates: ``dev`` (used while building the system) and ``heldout``
(only used for the final numbers), so the reported results are not tuned on the
same phrasing. Ground truth comes from a breadth-first planner over the full
library: its shortest plan gives the *relevant skills* for retrieval metrics and
the reference plan length.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from .domain import Goal, SkillLibrary, World, bfs_plan, facts_from_strings, format_fact

COLORS = ["red", "blue", "green", "yellow", "orange", "purple"]
CUP_COLORS = ["white", "black", "teal", "pink"]


@dataclass
class Task:
    id: str
    family: str
    split: str
    instruction: str
    objects: dict[str, str]
    init: list[str]
    goal: list[str]
    reference_plan: list[str]
    relevant_skills: list[str]

    @property
    def world(self) -> World:
        return World(dict(self.objects), facts_from_strings(self.init))

    @property
    def goal_obj(self) -> Goal:
        return Goal.parse(self.goal)


class Scene:
    """Small helper to build consistent initial states."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.objects: dict[str, str] = {"table": "surface", "shelf": "surface"}
        self.facts: set[str] = {"handempty()"}
        self.blocks = rng.sample(COLORS, len(COLORS))
        self.cups = rng.sample(CUP_COLORS, len(CUP_COLORS))

    def block(self, where: str = "table") -> str:
        name = f"{self.blocks.pop()}_block"
        self.objects[name] = "block"
        self._put(name, where)
        return name

    def cup(self, where: str = "table", filled: bool = False) -> str:
        name = f"{self.cups.pop()}_cup"
        self.objects[name] = "cup"
        self._put(name, where)
        if filled:
            self.facts.add(f"filled({name})")
        return name

    def thing(self, name: str, typ: str, where: str | None = None, **flags: bool) -> str:
        self.objects[name] = typ
        if where:
            self._put(name, where)
        for flag, value in flags.items():
            if value:
                self.facts.add(f"{flag}({name})")
        return name

    def _put(self, name: str, where: str) -> None:
        if where in ("table", "shelf"):
            self.facts |= {f"on({name}, {where})", f"clear({name})"}
        elif where == "human":
            self.facts.add(f"with_human({name})")
        elif self.objects.get(where) == "block":
            self.facts.discard(f"clear({where})")
            self.facts |= {f"on({name}, {where})", f"clear({name})"}
        else:
            self.facts.add(f"in({name}, {where})")

    def distractors(self, n: int) -> None:
        for _ in range(n):
            kind = self.rng.choice(["block", "cup", "bin"])
            if kind == "block" and self.blocks:
                self.block(self.rng.choice(["table", "shelf"]))
            elif kind == "cup" and self.cups:
                self.cup("table")
            elif "bin" not in self.objects:
                self.thing("bin", "bin")


Family = Callable[[random.Random, str], tuple[Scene, str, list[str]]]


def _pick(rng: random.Random, templates: dict[str, list[str]], split: str, **kw: str) -> str:
    return rng.choice(templates[split]).format(**kw).replace("_", " ")


def fam_drawer_store(rng, split):
    s = Scene(rng)
    d = s.thing("drawer", "drawer")
    under = s.block() if rng.random() < 0.4 else None
    b = s.block(under or "table")
    close = rng.random() < 0.5
    s.distractors(1)
    t = {
        "dev": ["Put the {b} in the drawer{c}.", "Store the {b} inside the drawer{c}.",
                "Place the {b} into the drawer{c}.", "I want the {b} kept in the drawer{c}."],
        "heldout": ["Could you tidy the {b} away into the drawer{c}?", "Stow the {b} in the drawer{c}.",
                    "The {b} belongs in the drawer, please move it there{c}."],
    }
    instr = _pick(rng, t, split, b=b, c=" and shut it afterwards" if close else "")
    goal = [f"in({b}, {d})"] + (["not open(drawer)"] if close else [])
    return s, instr, goal


def fam_stack(rng, split):
    s = Scene(rng)
    a, b = s.block(), s.block(rng.choice(["table", "shelf"]))
    if rng.random() < 0.3:
        s.block(a)  # something sits on top of a
    s.distractors(1)
    t = {"dev": ["Stack the {a} on the {b}.", "Put the {a} on top of the {b}.", "Place the {a} onto the {b}."],
         "heldout": ["I'd like the {a} sitting on the {b}.", "Make a two-block tower with the {b} at the bottom and the {a} above it."]}
    return s, _pick(rng, t, split, a=a, b=b), [f"on({a}, {b})"]


def fam_tower(rng, split):
    s = Scene(rng)
    a, b, c = s.block(), s.block(), s.block(rng.choice(["table", "shelf"]))
    t = {"dev": ["Build a tower with the {a} at the bottom, the {b} in the middle and the {c} on top.",
                 "Stack the {b} on the {a}, then the {c} on the {b}."],
         "heldout": ["Make a three-block tower: {a} first, {b} on it, {c} last.",
                     "Pile the blocks up so the {c} is on the {b} and the {b} is on the {a}."]}
    return s, _pick(rng, t, split, a=a, b=b, c=c), [f"on({b}, {a})", f"on({c}, {b})", f"on({a}, table)"]


def fam_bin(rng, split):
    s = Scene(rng)
    bin_ = s.thing("bin", "bin")
    a = s.block()
    b = s.block(rng.choice(["table", "shelf"]))
    s.distractors(1)
    t = {"dev": ["Put the {a} and the {b} into the bin.", "Drop both the {a} and the {b} in the bin."],
         "heldout": ["Clear away the {a} and the {b} by putting them in the bin.", "Collect the {a} and {b} in the bin."]}
    return s, _pick(rng, t, split, a=a, b=b), [f"in({a}, {bin_})", f"in({b}, {bin_})"]


def fam_serve(rng, split):
    s = Scene(rng)
    c = s.cup(rng.choice(["table", "shelf"]))
    s.distractors(1)
    t = {"dev": ["Fill the {c} with water and hand it to me.", "Get me a full {c} of water."],
         "heldout": ["I'm thirsty, bring me the {c} filled with water.", "Pour me some water into the {c} and pass it over."]}
    return s, _pick(rng, t, split, c=c), [f"filled({c})", f"with_human({c})"]


def fam_pour(rng, split):
    s = Scene(rng)
    a = s.cup("table", filled=True)
    b = s.cup("table")
    shelf = rng.random() < 0.5
    t = {"dev": ["Pour the water from the {a} into the {b}{x}.", "Transfer the water in the {a} to the {b}{x}."],
         "heldout": ["Move the water over from the {a} to the {b}{x}.", "Empty the {a} into the {b} by pouring{x}."]}
    instr = _pick(rng, t, split, a=a, b=b, x=", then put the empty cup on the shelf" if shelf else "")
    goal = [f"filled({b})", f"not filled({a})"] + ([f"on({a}, shelf)"] if shelf else [])
    return s, instr, goal


def fam_clean(rng, split):
    s = Scene(rng)
    box = s.thing("box", "box")
    sp = s.thing("sponge", "sponge", "box")
    which = rng.choice(["table", "shelf"])
    s.distractors(1)
    t = {"dev": ["Wipe the {w} with the sponge and put the sponge back in the box.",
                 "Clean the {w} using the sponge, then return the sponge to its box."],
         "heldout": ["The {w} is dirty. Clean it and put the sponge away in the box when you are done.",
                     "Scrub the {w} with the sponge from the box and return it afterwards."]}
    return s, _pick(rng, t, split, w=which), [f"clean({which})", f"in({sp}, {box})"]


def fam_peg(rng, split):
    s = Scene(rng)
    h = s.thing("hole", "hole")
    p = s.thing("peg", "peg", rng.choice(["table", "shelf"]))
    s.distractors(1)
    t = {"dev": ["Insert the peg into the hole.", "Put the peg in the hole of the fixture."],
         "heldout": ["Assemble the part by pushing the peg into the hole.", "Fit the peg into the fixture hole."]}
    return s, _pick(rng, t, split), [f"inserted({p}, {h})"]


def fam_swap_peg(rng, split):
    s = Scene(rng)
    h = s.thing("hole", "hole", occupied=True)
    s.objects["old_peg"] = "peg"
    s.facts.add(f"inserted(old_peg, {h})")
    p = s.thing("peg", "peg", "table")
    t = {"dev": ["Replace the old peg in the hole with the new peg, and throw the old peg away.",
                 "Pull the old peg out, discard it and put the new peg in the hole."],
         "heldout": ["Swap out the old peg: scrap it and insert the new peg into the hole instead.",
                     "The peg in the fixture is worn. Bin it as scrap and fit the new peg."]}
    return s, _pick(rng, t, split), [f"inserted({p}, {h})", "discarded(old_peg)"]


def fam_scan_box(rng, split):
    s = Scene(rng)
    box = s.thing("box", "box")
    b = s.block(rng.choice(["table", "shelf"]))
    close = rng.random() < 0.5
    s.distractors(1)
    t = {"dev": ["Scan the {b} and pack it into the box{c}.", "Read the barcode of the {b}, then put it in the box{c}."],
         "heldout": ["Log the {b} at the scanner and box it{c}.", "Register the {b} with the barcode reader and put it inside the box{c}."]}
    instr = _pick(rng, t, split, b=b, c=" and close the lid" if close else "")
    return s, instr, [f"scanned({b})", f"in({b}, {box})"] + (["not open(box)"] if close else [])


def fam_from_human(rng, split):
    s = Scene(rng)
    b = s.block("human")
    dest = rng.choice(["shelf", "table"])
    s.distractors(1)
    t = {"dev": ["Take the {b} from me and put it on the {d}.", "I'm holding the {b}; grab it and place it on the {d}."],
         "heldout": ["Here, take this {b} and set it down on the {d}.", "Accept the {b} I'm handing you and leave it on the {d}."]}
    return s, _pick(rng, t, split, b=b, d=dest), [f"on({b}, {dest})"]


def fam_fetch_drawer(rng, split):
    s = Scene(rng)
    d = s.thing("drawer", "drawer")
    b = s.block(d)
    dest = rng.choice(["shelf", "human"])
    s.distractors(1)
    t = {"dev": ["Get the {b} out of the drawer and {x}.", "Take the {b} from the drawer and {x}."],
         "heldout": ["The {b} is in the drawer, fetch it and {x}.", "Retrieve the {b} stored in the drawer and {x}."]}
    x = "put it on the shelf" if dest == "shelf" else "give it to me"
    goal = [f"on({b}, shelf)"] if dest == "shelf" else [f"with_human({b})"]
    return s, _pick(rng, t, split, b=b, x=x), goal


def fam_inspect(rng, split):
    s = Scene(rng)
    b = s.block(rng.choice(["table", "shelf"]))
    bad = rng.random() < 0.5
    s.thing("bin", "bin")
    t = {"dev": ["Inspect the {b} for defects and then {x}.", "Check the {b} with the camera, then {x}."],
         "heldout": ["Look the {b} over for damage and {x}.", "Do a quality check on the {b} and {x}."]}
    x = "scrap it" if bad else "put it in the bin"
    goal = [f"inspected({b})"] + ([f"discarded({b})"] if bad else [f"in({b}, bin)"])
    return s, _pick(rng, t, split, b=b, x=x), goal


def fam_button(rng, split):
    s = Scene(rng)
    btn = s.thing("conveyor_button", "button")
    b = s.block(rng.choice(["table", "shelf"]))
    s.thing("bin", "bin")
    t = {"dev": ["Put the {b} in the bin and then press the conveyor button.",
                 "Drop the {b} into the bin and start the conveyor with its button."],
         "heldout": ["Load the {b} into the bin, then hit the button to run the conveyor.",
                     "Once the {b} is in the bin, push the conveyor button."]}
    return s, _pick(rng, t, split, b=b), [f"in({b}, bin)", f"pressed({btn})"]


FAMILIES: dict[str, Family] = {
    "drawer_store": fam_drawer_store, "stack": fam_stack, "tower": fam_tower, "bin": fam_bin,
    "serve": fam_serve, "pour": fam_pour, "clean": fam_clean, "peg": fam_peg, "swap_peg": fam_swap_peg,
    "scan_box": fam_scan_box, "from_human": fam_from_human, "fetch_drawer": fam_fetch_drawer,
    "inspect": fam_inspect, "button": fam_button,
}


def generate(lib: SkillLibrary, split: str, per_family: int, seed: int) -> Iterator[Task]:
    rng = random.Random(seed)
    for fam, fn in FAMILIES.items():
        made, tries = 0, 0
        while made < per_family and tries < per_family * 20:
            tries += 1
            scene, instr, goal_s = fn(rng, split)
            # Boxes start closed half the time; drawers always start closed.
            if "box" in scene.objects and rng.random() < 0.5:
                scene.facts.add("open(box)")
            world = World(dict(scene.objects), facts_from_strings(scene.facts))
            goal = Goal.parse(goal_s)
            plan = bfs_plan(world, lib, goal)
            if not plan:
                continue
            made += 1
            yield Task(
                id=f"{split}-{fam}-{made:03d}", family=fam, split=split, instruction=instr,
                objects=scene.objects, init=sorted(format_fact(f) for f in world.facts),
                goal=goal_s, reference_plan=[str(s) for s in plan],
                relevant_skills=sorted({s.skill for s in plan}),
            )


def save(tasks: list[Task], path: str | Path) -> None:
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(asdict(t)) + "\n")


def load(path: str | Path) -> list[Task]:
    return [Task(**json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]
