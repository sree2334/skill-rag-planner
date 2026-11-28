import pytest

from skillrag.domain import ExecutionError, Goal, Step, World, bfs_plan, facts_from_strings, parse_literal


def world():
    return World(
        {"table": "surface", "shelf": "surface", "drawer": "drawer", "red_block": "block", "blue_block": "block"},
        facts_from_strings(["handempty()", "on(red_block, table)", "clear(red_block)", "on(blue_block, table)",
                            "clear(blue_block)"]),
    )


def test_parse_literal():
    assert parse_literal("not open(?d)") == (False, ("open", "?d"))
    assert parse_literal("handempty()") == (True, ("handempty",))


def test_library_loads(lib, large_lib):
    assert len(lib) == 32 and len(large_lib) == 120
    assert set(lib.names()) <= set(large_lib.names())


def test_execute_valid_plan(lib):
    w = world()
    plan = [Step("open_drawer", ("drawer",)), Step("pick_from_table", ("red_block",)),
            Step("place_in_drawer", ("red_block", "drawer"))]
    states = w.execute(lib, plan)
    assert ("in", "red_block", "drawer") in states[-1]
    assert ("handempty",) in states[-1]


def test_precondition_error_is_explained(lib):
    w = world()
    plan = [Step("pick_from_table", ("red_block",)), Step("place_in_drawer", ("red_block", "drawer"))]
    with pytest.raises(ExecutionError) as e:
        w.execute(lib, plan)
    assert e.value.index == 1 and "open(drawer)" in str(e.value)


@pytest.mark.parametrize("step,msg", [
    (Step("fly", ("red_block",)), "unknown skill"),
    (Step("pick_from_table", ("green_block",)), "unknown object"),
    (Step("open_drawer", ("red_block",)), "must be a drawer"),
    (Step("pick_from_table", ()), "expected 1 argument"),
    (Step("stack", ("red_block", "red_block")), "same object"),
])
def test_invalid_steps(lib, step, msg):
    with pytest.raises(ExecutionError, match=msg):
        world().execute(lib, [step])


def test_holding_block_cannot_be_stack_target(lib):
    w = world()
    s = w.apply(lib, Step("pick_from_table", ("red_block",)), w.facts)
    with pytest.raises(ExecutionError):
        w.apply(lib, Step("stack", ("blue_block", "red_block")), s)


def test_bfs_finds_shortest(lib):
    goal = Goal.parse(["on(red_block, blue_block)"])
    plan = bfs_plan(world(), lib, goal)
    assert [s.skill for s in plan] == ["pick_from_table", "stack"]


def test_every_task_reference_plan_is_valid(lib, tasks):
    for t in tasks:
        steps = [Step(s.split("(")[0], tuple(a.strip() for a in s.split("(")[1].rstrip(")").split(",") if a.strip()))
                 for s in t.reference_plan]
        states = t.world.execute(lib, steps)
        assert t.goal_obj.satisfied(states[-1]), t.id
        assert set(t.relevant_skills) == {s.skill for s in steps}
