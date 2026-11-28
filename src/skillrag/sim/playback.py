"""Play a symbolic plan back on the MuJoCo UR5e and render it to video.

Each skill maps to a short motion script (approach, descend, grasp, lift ...).
Joint angles come from damped-least-squares IK on the tool centre point; the
grasped object rides along with the gripper.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import mujoco
import numpy as np

from ..domain import SkillLibrary, Step, World, facts_from_strings
from . import scene as S

R_DOWN = np.diag([1.0, -1.0, -1.0])  # TCP frame with the tool z axis pointing down
FPS = 30


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def mat2quat(m: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, m.flatten())
    return q


class Player:
    def __init__(self, task, lib: SkillLibrary, width: int = 720, height: int = 540):
        self.task, self.lib = task, lib
        self.h = S.build_scene(task.objects)
        self.m, self.d = self.h.model, self.h.data
        self.size = (height, width)
        self.renderer: mujoco.Renderer | None = None  # created on first frame, needs an OpenGL context
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.32, 0.0, 0.08]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.45, 212, -36
        self.frames: list[np.ndarray] = []
        self.overlay: Callable[[np.ndarray], np.ndarray] = lambda f: f
        self.held: str | None = None
        self.grip_offset = np.zeros(3)
        self.obj_rot: dict[str, np.ndarray] = {}
        self.slot_of: dict[str, tuple[str, int]] = {}
        self.drawer_open = 0.0
        self.lid_angle = 0.0
        self.fingers = 0.04
        self.q = self.d.qpos[self.h.arm_qadr].copy()
        # Home: tool pointing down above the middle of the table.
        for _ in range(4):
            self.q = self.ik(np.array([0.36, 0.0, 0.38]), R_DOWN, iters=60)
        self.home = self.q.copy()

    # ---------- object placement from symbolic state ----------
    def size_z(self, name: str) -> float:
        t = self.task.objects[name]
        return {"block": S.BLOCK, "cup": S.CUP_H, "sponge": 0.015, "peg": 0.04}.get(t, 0.02)

    def _slot(self, name: str, area: str, n: int) -> int:
        if name in self.slot_of and self.slot_of[name][0] == area:
            return self.slot_of[name][1]
        used = {i for o, (a, i) in self.slot_of.items() if a == area and o != name}
        i = next(i for i in range(n) if i not in used)
        self.slot_of[name] = (area, i)
        return i

    def container_pos(self, name: str, c: str) -> np.ndarray:
        typ = self.task.objects[c]
        idx = self._slot(name, c, 4)
        off = np.array([[-0.04, -0.03], [0.04, 0.03], [0.04, -0.03], [-0.04, 0.03]][idx] + [0.0])
        if typ == "bin":
            return S.BIN + off * 0.9 + [0, 0, 0.006]
        if typ == "box":
            return S.BOX + off * 0.8 + [0, 0, 0.006]
        return S.CABINET + [0, -self.drawer_open, 0.016] + off * [1.2, 0.8, 0]

    def pose_from_state(self, facts) -> dict[str, np.ndarray]:
        pos: dict[str, np.ndarray] = {}
        on = {f[1]: f[2] for f in facts if f[0] == "on"}

        def resolve(o: str) -> np.ndarray:
            if o in pos:
                return pos[o]
            if o in on:
                sup = on[o]
                if sup == "table":
                    p = S.TABLE_SLOTS[self._slot(o, "table", len(S.TABLE_SLOTS))] + [0, 0, self.size_z(o)]
                elif sup == "shelf":
                    p = S.SHELF_SLOTS[self._slot(o, "shelf", len(S.SHELF_SLOTS))] + [0, 0, self.size_z(o)]
                else:
                    self.slot_of.pop(o, None)
                    p = resolve(sup) + [0, 0, self.size_z(sup) + self.size_z(o)]
            else:
                p = np.array([0, 0, -2.0])
                for f in facts:
                    if f[0] == "in" and f[1] == o:
                        p = self.container_pos(o, f[2]) + [0, 0, self.size_z(o)]
                    elif f[0] == "with_human" and f[1] == o:
                        p = S.HUMAN_PALM + [0, 0, self.size_z(o) - 0.02]
                    elif f[0] == "inserted" and f[1] == o:
                        p = S.HOLE + [0, 0, 0.042]
            pos[o] = np.asarray(p, dtype=float)
            return pos[o]

        for o, t in self.task.objects.items():
            if t in ("block", "cup", "sponge", "peg"):
                resolve(o)
        return pos

    # ---------- low level ----------
    def ik(self, target: np.ndarray, rot: np.ndarray, iters: int = 25) -> np.ndarray:
        m, d, site = self.m, self.d, self.h.tcp_site
        q = self.q.copy()
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        cols = self.h.arm_qadr  # hinge joints: qpos index == dof index here
        for _ in range(iters):
            d.qpos[self.h.arm_qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            cur_p = d.site_xpos[site]
            cur_r = d.site_xmat[site].reshape(3, 3)
            ep = target - cur_p
            er = 0.5 * sum(np.cross(cur_r[:, i], rot[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, site)
            J = np.vstack([jacp[:, cols], jacr[:, cols]])
            e = np.concatenate([ep, er * 0.6])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = q + np.clip(dq, -0.2, 0.2)
        return q

    def tcp(self) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.h.arm_qadr] = self.q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.h.tcp_site].copy(), self.d.site_xmat[self.h.tcp_site].reshape(3, 3).copy()

    def set_obj(self, name: str, p: np.ndarray, r: np.ndarray | None = None) -> None:
        i = self.h.mocap[name]
        self.d.mocap_pos[i] = p
        self.d.mocap_quat[i] = mat2quat(r if r is not None else self.obj_rot.get(name, np.eye(3)))

    def color(self, geom: str, alpha: float | None = None, rgb: Sequence[float] | None = None) -> None:
        if geom in self.h.geoms:
            g = self.h.geoms[geom]
            if rgb is not None:
                self.m.geom_rgba[g, :3] = rgb
            if alpha is not None:
                self.m.geom_rgba[g, 3] = alpha

    def frame(self) -> None:
        self.d.qpos[self.h.arm_qadr] = self.q
        self.d.qpos[self.h.finger_qadr] = 0.04 - self.fingers
        self.set_obj("drawer", S.CABINET + [0, -self.drawer_open, 0])
        hinge = S.BOX + [0, 0.07, 0.082]
        self.set_obj("lid", hinge, rot_x(self.lid_angle))
        if self.held:
            p, r = self.tcp()
            self.set_obj(self.held, p + r @ self.grip_offset, r @ R_DOWN.T @ self.obj_rot.get(self.held, np.eye(3)))
        mujoco.mj_forward(self.m, self.d)
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, *self.size)
        self.renderer.update_scene(self.d, self.cam)
        self.frames.append(self.overlay(self.renderer.render()))

    def move(self, target: np.ndarray, rot: np.ndarray = R_DOWN, secs: float = 0.9,
             during: Callable[[float], None] | None = None) -> None:
        q0 = self.q.copy()
        p0, r0 = self.tcp()
        n = max(2, int(secs * FPS))
        for i in range(1, n + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * i / n)  # smooth ease-in-out
            # Interpolate the Cartesian path so straight-line approaches stay straight.
            p = (1 - a) * p0 + a * target
            rr = _slerp(r0, rot, a)
            self.q = q0
            self.q = self.ik(p, rr)
            q0 = self.q.copy()
            if during:
                during(a)
            self.frame()

    def hold(self, secs: float, during: Callable[[float], None] | None = None) -> None:
        n = max(1, int(secs * FPS))
        for i in range(1, n + 1):
            if during:
                during(i / n)
            self.frame()

    def gripper(self, close: bool, secs: float = 0.3) -> None:
        start = self.fingers
        end = 0.0 if close else 0.04
        self.hold(secs, lambda a: setattr(self, "fingers", start + (end - start) * a))

    # ---------- motion scripts ----------
    def grasp(self, name: str) -> None:
        p = self.d.mocap_pos[self.h.mocap[name]].copy()
        top = p + [0, 0, self.size_z(name)]
        grasp_z = top[2] - min(0.02, self.size_z(name))
        self.gripper(False, 0.15)
        self.move(np.array([p[0], p[1], max(top[2] + 0.12, 0.16)]))
        self.move(np.array([p[0], p[1], grasp_z]), secs=0.6)
        self.gripper(True)
        _, r = self.tcp()
        self.held = name
        self.grip_offset = r.T @ (p - np.array([p[0], p[1], grasp_z]))
        self.obj_rot[name] = np.eye(3)
        self.move(np.array([p[0], p[1], max(top[2] + 0.12, 0.2)]), secs=0.6)

    def release_at(self, name: str, dest: np.ndarray, then_lift: bool = True) -> None:
        grasp_above = dest + [0, 0, self.size_z(name) - min(0.02, self.size_z(name))]
        self.move(grasp_above + [0, 0, 0.14])
        self.move(grasp_above + [0, 0, 0.004], secs=0.6)
        self.gripper(False)
        self.held = None
        self.set_obj(name, dest)
        if then_lift:
            self.move(grasp_above + [0, 0, 0.14], secs=0.5)

    def run_step(self, step: Step, before, after) -> None:
        sk, a = step.skill, step.args
        poses_after = self.pose_from_state(after)
        if sk.startswith("pick_from") or sk in ("unstack", "take_from_human", "extract_peg"):
            self.grasp(a[0])
        elif sk in ("place_on_table", "place_on_shelf", "stack", "place_in_bin", "place_in_drawer", "place_in_box"):
            self.release_at(a[0], poses_after[a[0]] - [0, 0, self.size_z(a[0])] + [0, 0, self.size_z(a[0])])
        elif sk in ("open_drawer", "close_drawer"):
            opening = sk == "open_drawer"
            y0 = S.CABINET[1] - 0.1 - self.drawer_open
            handle = np.array([S.CABINET[0], y0 - 0.02, 0.075])
            self.move(handle + [0, -0.06, 0.1])
            self.move(handle + [0, -0.01, 0], secs=0.6)
            self.gripper(True, 0.2)
            start = self.drawer_open
            end = S.DRAWER_TRAVEL if opening else 0.0
            self.move(handle + [0, -(end - start) - 0.01, 0], secs=1.0,
                      during=lambda t: setattr(self, "drawer_open", start + (end - start) * t))
            self._drag_contents()
            self.gripper(False, 0.2)
            p, _ = self.tcp()
            self.move(p + [0, -0.06, 0.1], secs=0.5)
        elif sk in ("open_box_lid", "close_box_lid"):
            opening = sk == "open_box_lid"
            hinge = S.BOX + [0, 0.07, 0.082]
            start, end = (0.0, 1.9) if opening else (1.9, 0.0)
            edge = lambda ang: hinge + rot_x(ang) @ np.array([0, -0.145, 0.01])  # noqa: E731
            self.move(edge(start) + [0, 0, 0.08])
            self.move(edge(start), secs=0.5)
            self.move(edge(end) + [0, 0, 0.01], secs=1.2,
                      during=lambda t: setattr(self, "lid_angle", start + (end - start) * t))
            self.move(edge(end) + [0, -0.06, 0.1], secs=0.5)
        elif sk == "fill_cup":
            under = S.DISPENSER + [0.02, 0, 0.07]
            self.move(under + [0, 0, 0.05] - self.grip_offset_world())
            self.move(under - self.grip_offset_world(), secs=0.4)
            self.color("stream", alpha=0.8)
            self.hold(1.2, lambda t: self.color(f"water_{a[0]}", alpha=0.85 * t))
            self.color("stream", alpha=0.0)
        elif sk == "pour":
            dst = poses_after[a[1]]
            above = dst + [0.09, 0, 0.16]
            self.move(above)
            p, _ = self.tcp()
            self.move(p, R_DOWN @ rot_x(0.0), secs=0.1)
            self.move(p + [0, 0, -0.02], rot_x(1.9) @ R_DOWN, secs=1.0,
                      during=lambda t: (self.color(f"water_{a[0]}", alpha=0.85 * (1 - t)),
                                        self.color(f"water_{a[1]}", alpha=0.85 * t)))
            self.move(p, R_DOWN, secs=0.8)
        elif sk in ("wipe_table", "wipe_shelf"):
            where = "table" if sk == "wipe_table" else "shelf"
            spots = [g for g in self.h.geoms if g.startswith(f"dirt_{where}")]
            for g in spots:
                c = self.m.geom_pos[self.h.geoms[g]].copy()
                z = c[2] + 0.015 + 0.01
                self.move(np.array([c[0], c[1], z + 0.1]), secs=0.6)
                self.move(np.array([c[0], c[1], z + 0.005]), secs=0.4)
                start = self.m.geom_rgba[self.h.geoms[g], 3]
                for k in range(3):
                    off = 0.04 if k % 2 == 0 else -0.04
                    self.move(np.array([c[0] + off, c[1] + 0.02 * k - 0.02, z]), secs=0.3,
                              during=lambda t, g=g, k=k, s=start: self.color(g, alpha=s * (1 - (k + t) / 3)))
                self.move(np.array([c[0], c[1], z + 0.1]), secs=0.4)
        elif sk == "press_button":
            top = S.BUTTON + [0, 0, 0.045]
            self.gripper(True, 0.2)
            self.move(top + [0, 0, 0.1])
            self.move(top + [0, 0, 0.0], secs=0.4)
            self.color("button_cap", rgb=(0.15, 0.85, 0.25))
            self.move(top + [0, 0, 0.1], secs=0.4)
        elif sk == "scan_barcode":
            self.move(S.SCANNER + [0, 0, 0.21] - self.grip_offset_world())
            self.hold(0.8, lambda t: self.color("scan_beam", alpha=0.9 if int(t * 8) % 2 == 0 else 0.2))
            self.color("scan_beam", alpha=0.0)
        elif sk == "inspect_object":
            look = np.array([0.42, 0.0, 0.32])
            self.move(look)
            self.move(look, rot_z(1.4) @ R_DOWN, secs=0.8)
            self.move(look, rot_x(0.6) @ R_DOWN, secs=0.8)
            self.move(look, R_DOWN, secs=0.6)
        elif sk == "handover_to_human":
            self.release_at(a[0], S.HUMAN_PALM + [0, 0, self.size_z(a[0]) - 0.02])
        elif sk == "align_peg":
            self.move(S.HOLE + [0, 0, 0.2])
            self.move(S.HOLE + [0, 0, 0.16], rot_z(0.15) @ R_DOWN, secs=0.4)
            self.move(S.HOLE + [0, 0, 0.16], secs=0.4)
        elif sk == "insert_peg":
            self.release_at(a[0], S.HOLE + [0, 0, 0.042])
        elif sk == "discard":
            name = a[0]
            self.move(S.CHUTE + [0, 0, 0.2])
            self.gripper(False)
            self.held = None
            start = self.d.mocap_pos[self.h.mocap[name]].copy()
            self.hold(0.6, lambda t: self.set_obj(name, start + [0, 0, -0.5 * t * t]))
            self.set_obj(name, np.array([0, 0, -2.0]))
        elif sk == "move_to_home":
            self._move_joints(self.home)
        elif sk == "shake_object":
            p, _ = self.tcp()
            for k in range(4):
                self.move(p + [0, 0.03 * (-1) ** k, 0], secs=0.15)
        elif sk == "empty_cup":
            p, _ = self.tcp()
            self.move(S.CHUTE + [0, 0, 0.25])
            self.move(S.CHUTE + [0, 0, 0.25], rot_x(1.9) @ R_DOWN, secs=0.8,
                      during=lambda t: self.color(f"water_{a[0]}", alpha=0.85 * (1 - t)))
            self.move(S.CHUTE + [0, 0, 0.25], R_DOWN, secs=0.6)
        else:
            self.hold(0.5)

    def grip_offset_world(self) -> np.ndarray:
        """Vector from the TCP to the held object's centre, in world frame."""
        _, r = self.tcp()
        return r @ self.grip_offset

    def _drag_contents(self) -> None:
        for name, (area, _) in list(self.slot_of.items()):
            if area in self.task.objects and self.task.objects[area] == "drawer":
                self.set_obj(name, self.container_pos(name, area) + [0, 0, self.size_z(name)])

    def _move_joints(self, q_goal: np.ndarray, secs: float = 1.2) -> None:
        q0 = self.q.copy()
        n = int(secs * FPS)
        for i in range(1, n + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * i / n)
            self.q = (1 - a) * q0 + a * q_goal
            self.frame()

    def place_all(self, facts) -> None:
        for name, p in self.pose_from_state(facts).items():
            self.set_obj(name, p)
        for f in facts:
            if f[0] == "filled":
                self.color(f"water_{f[1]}", alpha=0.85)
            if f[0] == "open" and self.task.objects.get(f[1]) == "drawer":
                self.drawer_open = S.DRAWER_TRAVEL
            if f[0] == "open" and self.task.objects.get(f[1]) == "box":
                self.lid_angle = 1.9
        if self.drawer_open:
            self._drag_contents()


def _slerp(r0: np.ndarray, r1: np.ndarray, a: float) -> np.ndarray:
    q0, q1 = mat2quat(r0), mat2quat(r1)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    q = (1 - a) * q0 + a * q1
    q /= np.linalg.norm(q)
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, q)
    return out.reshape(3, 3)


def render_plan(task, lib: SkillLibrary, plan: list[str], video: str | Path, gif: str | Path | None = None,
                retrieved: list[str] | None = None, width: int = 720, height: int = 540,
                planner: str = "LLM") -> list[np.ndarray]:
    from .overlay import Overlay

    world = World(dict(task.objects), facts_from_strings(task.init))
    steps = [Step(n, tuple(a.strip() for a in rest.rstrip(")").split(",") if a.strip()))
             for n, _, rest in (s.partition("(") for s in plan)]
    states = world.execute(lib, steps)
    player = Player(task, lib, width, height)
    ov = Overlay(task.instruction, plan, retrieved or [], width, height, planner=planner)
    player.overlay = ov
    player.place_all(states[0])
    ov.current = -1
    player.hold(0.8)
    for i, step in enumerate(steps):
        ov.current = i
        player.run_step(step, states[i], states[i + 1])
        # Snap to the symbolic state after each step so visuals never drift from the plan.
        for name, p in player.pose_from_state(states[i + 1]).items():
            if name != player.held:
                player.set_obj(name, p)
    ov.current = len(steps)
    ov.done = task.goal_obj.satisfied(states[-1])
    player._move_joints(player.home)
    player.hold(1.5)
    write_video(player.frames, video, gif)
    return player.frames


def write_video(frames: list[np.ndarray], video: str | Path, gif: str | Path | None = None) -> None:
    import imageio.v2 as imageio

    Path(video).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(video, frames, fps=FPS, codec="libx264", quality=7, macro_block_size=8)
    if gif:
        # Two-pass palette GIF via ffmpeg: ~10x smaller than a naive PIL GIF.
        import subprocess

        import imageio_ffmpeg

        ff = imageio_ffmpeg.get_ffmpeg_exe()
        vf = "fps=12,scale=720:-1:flags=lanczos"
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(video), "-vf",
                        f"{vf},split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                        str(gif)], check=True)
