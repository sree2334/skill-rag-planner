import os

import pytest

mujoco = pytest.importorskip("mujoco")


@pytest.mark.skipif(not os.environ.get("SKILLRAG_MENAGERIE"), reason="UR5e assets not fetched")
def test_ik_reaches_table_targets(tasks):
    import numpy as np

    from skillrag.domain import SkillLibrary
    from skillrag.sim.playback import R_DOWN, Player

    t = tasks[0]
    p = Player(t, SkillLibrary({}), 64, 48)
    for target in ([0.46, -0.08, 0.05], [0.18, 0.56, 0.3], [0.66, -0.2, 0.2]):
        start, _ = p.tcp()
        for a in np.linspace(0, 1, 30)[1:]:  # playback always moves in small Cartesian increments
            p.q = p.ik((1 - a) * start + a * np.array(target), R_DOWN)
        p.q = p.ik(np.array(target), R_DOWN, iters=100)
        pos, rot = p.tcp()
        assert np.linalg.norm(pos - target) < 5e-3
        assert np.allclose(rot[:, 2], [0, 0, -1], atol=0.05)
