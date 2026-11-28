"""Retrieve -> prompt -> constrained JSON plan -> validate in the world model -> repair."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, Field, ValidationError

from ..domain import ExecutionError, SkillLibrary, Step, World
from .llm import LLM, OracleLLM


class PlanStep(BaseModel):
    skill: str
    args: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    reasoning: str = ""
    plan: list[PlanStep]


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "plan": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"skill": {"type": "string"}, "args": {"type": "array", "items": {"type": "string"}}},
                "required": ["skill", "args"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["reasoning", "plan"],
    "additionalProperties": False,
}

SYSTEM = """You are the task planner of a UR5e robot arm with a parallel gripper working at a table.
Turn the user's instruction into a sequence of calls to the robot's skills.

Rules:
- Use only the skills listed under "Available skills", with exactly the listed arguments, in order.
- Arguments are object names from the scene.
- A skill can run only when all of its "requires" facts are true. Its "effects" say what becomes true or false.
- The gripper holds at most one object. Containers such as drawers and boxes must be opened before use.
- Return JSON: {"reasoning": "<one or two sentences>", "plan": [{"skill": "...", "args": ["..."]}, ...]}."""


def render_prompt(instruction: str, world: World, lib: SkillLibrary, skills: list[str]) -> str:
    cards = "\n".join(lib[s].prompt_card() for s in skills)
    return f"Available skills:\n{cards}\n\nScene:\n{world.describe()}\n\nInstruction: {instruction}"


@dataclass
class Attempt:
    raw: str
    plan: list[str]
    error: str | None


@dataclass
class PlanResult:
    instruction: str
    retrieved: list[str]
    attempts: list[Attempt] = field(default_factory=list)
    success: bool = False
    executable: bool = False
    final_plan: list[str] = field(default_factory=list)
    prompt_chars: int = 0
    seconds: float = 0.0

    @property
    def repairs(self) -> int:
        return max(0, len(self.attempts) - 1)


def parse_plan(raw: str) -> list[Step]:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[1] if "\n" in text else text
    start, end = text.find("{"), text.rfind("}")
    plan = Plan.model_validate(json.loads(text[start : end + 1]))
    return [Step(s.skill, tuple(s.args)) for s in plan.plan]


class Planner:
    def __init__(self, lib: SkillLibrary, llm: LLM, max_repairs: int = 2, check_goal: bool = True):
        self.lib, self.llm, self.max_repairs = lib, llm, max_repairs
        # With check_goal the repair loop may say "the goal is not reached" - that is
        # privileged information, so it is off for the main results.
        self.check_goal = check_goal

    def plan(self, instruction: str, world: World, skills: list[str], task=None) -> PlanResult:
        t0 = time.perf_counter()
        if isinstance(self.llm, OracleLLM):
            task._lib = self.lib  # noqa: SLF001
            self.llm.set_task(task, skills)
        prompt = render_prompt(instruction, world, self.lib, skills)
        res = PlanResult(instruction, skills, prompt_chars=len(SYSTEM) + len(prompt))
        messages = [{"role": "user", "content": prompt}]
        context = self.lib.subset(skills)
        for _ in range(self.max_repairs + 1):
            raw = self.llm.complete(SYSTEM, messages, PLAN_SCHEMA)
            error, steps = None, []
            res.executable = False
            try:
                steps = parse_plan(raw)
                if not steps:
                    raise ValueError("the plan is empty")
                for s in steps:  # a robot can only run skills it was told about
                    if s.skill not in context:
                        known = "exists in the robot library but was not offered" if s.skill in self.lib else "does not exist"
                        raise ExecutionError(0, s, f"skill '{s.skill}' {known}; use only the available skills")
                states = world.execute(self.lib, steps)
                res.executable = True
                if task is not None and self.check_goal and not task.goal_obj.satisfied(states[-1]):
                    error = "the plan runs but does not achieve the instruction: " + ", ".join(task.goal_obj.unmet(states[-1]))
            except (json.JSONDecodeError, ValidationError, ValueError) as e:
                error = f"invalid plan format: {e}"
            except ExecutionError as e:
                error = str(e)
            res.attempts.append(Attempt(raw, [str(s) for s in steps], error))
            if error is None:
                break
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"The plan failed validation: {error}. Return a complete corrected plan."},
            ]
        last = res.attempts[-1]
        res.final_plan = last.plan
        if task is not None and res.executable:
            states = world.execute(self.lib, [Step(*_split(s)) for s in last.plan])
            res.success = task.goal_obj.satisfied(states[-1])
        res.seconds = time.perf_counter() - t0
        return res


def _split(step: str) -> tuple[str, tuple[str, ...]]:
    name, _, rest = step.partition("(")
    return name, tuple(a.strip() for a in rest.rstrip(")").split(",") if a.strip())
