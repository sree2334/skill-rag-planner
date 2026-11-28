import json

from skillrag.planner import OracleLLM, Planner, parse_plan, render_prompt


class ScriptedLLM:
    """Returns canned responses in order, to test the repair loop."""

    name = "scripted"

    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), []

    def complete(self, system, messages, schema):
        self.calls.append(messages)
        return self.outputs.pop(0)


def plan_json(*steps):
    return json.dumps({"reasoning": "", "plan": [{"skill": s, "args": list(a)} for s, *a in steps]})


def drawer_task(tasks):
    return next(t for t in tasks if t.family == "drawer_store" and len(t.reference_plan) == 3)


def test_parse_plan_tolerates_code_fences():
    steps = parse_plan("```json\n" + plan_json(("open_drawer", "drawer")) + "\n```")
    assert steps[0].skill == "open_drawer"


def test_prompt_contains_cards_and_state(lib, tasks):
    t = drawer_task(tasks)
    p = render_prompt(t.instruction, t.world, lib, ["open_drawer"])
    assert "open_drawer(?d: drawer)" in p and "handempty()" in p and t.instruction in p


def test_repair_loop_fixes_missing_open(lib, tasks):
    t = drawer_task(tasks)
    block = next(o for o, ty in t.objects.items() if ty == "block" and f"in({o}, drawer)" in t.goal)
    pick = next(s for s in t.reference_plan if s.startswith(("pick", "unstack")))
    pick_skill, pick_args = pick.split("(")[0], [a.strip() for a in pick.split("(")[1].rstrip(")").split(",")]
    bad = plan_json((pick_skill, *pick_args), ("place_in_drawer", block, "drawer"))
    good = plan_json(("open_drawer", "drawer"), (pick_skill, *pick_args), ("place_in_drawer", block, "drawer"))
    llm = ScriptedLLM([bad, good])
    res = Planner(lib, llm, max_repairs=2).plan(t.instruction, t.world, lib.names(), task=t)
    assert res.success and res.repairs == 1
    assert "open(drawer)" in llm.calls[1][-1]["content"]  # the error was fed back


def test_skill_outside_context_is_rejected(lib, tasks):
    t = drawer_task(tasks)
    llm = ScriptedLLM([plan_json(("open_drawer", "drawer"))] * 3)
    res = Planner(lib, llm, max_repairs=2).plan(t.instruction, t.world, ["close_drawer"], task=t)
    assert not res.success and "not offered" in res.attempts[0].error


def test_oracle_with_gold_skills_always_succeeds(lib, tasks):
    planner = Planner(lib, OracleLLM())
    for t in tasks[::7]:
        assert planner.plan(t.instruction, t.world, t.relevant_skills, task=t).success, t.id
