"""MuJoCo tabletop scene: Menagerie UR5e + simple parallel gripper + work-cell fixtures.

Playback is kinematic: joint angles come from IK and objects are mocap bodies
that follow the gripper while grasped. It visualises the symbolic plan; it is not
a contact-rich physics simulation (that is what ur5e-policy-deploy is for).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

BLOCK = 0.025  # half size
CUP_R, CUP_H = 0.028, 0.045  # radius, half height
COLORS = {
    "red": (0.85, 0.2, 0.2), "blue": (0.2, 0.4, 0.9), "green": (0.2, 0.7, 0.3), "yellow": (0.95, 0.8, 0.2),
    "orange": (0.95, 0.5, 0.1), "purple": (0.6, 0.3, 0.8), "white": (0.92, 0.92, 0.92), "black": (0.15, 0.15, 0.15),
    "teal": (0.1, 0.6, 0.6), "pink": (0.95, 0.5, 0.7),
}

# Fixture layout (metres, robot base at the origin, table top at z = 0).
SHELF = np.array([0.18, 0.56, 0.20])  # centre of shelf top
SHELF_SLOTS = [np.array([x, 0.56, 0.20]) for x in (0.08, 0.16, 0.24, 0.31)]
TABLE_SLOTS = [np.array(p + (0.0,)) for p in [(0.46, -0.08), (0.46, 0.08), (0.56, 0.0), (0.36, 0.0),
                                                (0.56, -0.16), (0.56, 0.16), (0.36, -0.18), (0.36, 0.20)]]
BIN = np.array([0.28, -0.50, 0.0])
BOX = np.array([0.56, -0.42, 0.0])
CABINET = np.array([0.42, 0.50, 0.0])
DRAWER_TRAVEL = 0.15
HOLE = np.array([0.66, -0.20, 0.0])
BUTTON = np.array([0.68, 0.20, 0.0])
DISPENSER = np.array([0.10, -0.44, 0.0])
SCANNER = np.array([0.16, -0.26, 0.0])
CHUTE = np.array([0.02, -0.62, 0.0])
HUMAN_PALM = np.array([0.68, 0.36, 0.24])


def menagerie_dir() -> Path:
    env = os.environ.get("SKILLRAG_MENAGERIE")
    candidates = [Path(env)] if env else []
    candidates += [Path.home() / ".cache/skillrag/mujoco_menagerie"]
    for c in candidates:
        if (c / "universal_robots_ur5e/ur5e.xml").exists():
            return c
    raise FileNotFoundError("UR5e model not found. Run scripts/fetch_assets.sh or set SKILLRAG_MENAGERIE.")


@dataclass
class SceneHandles:
    model: mujoco.MjModel
    data: mujoco.MjData
    arm_qadr: np.ndarray
    finger_qadr: np.ndarray
    tcp_site: int
    mocap: dict[str, int]  # object or fixture name -> mocap index
    geoms: dict[str, int]  # named geoms whose colour is animated


def _box(body, name, size, pos, rgba, **kw):
    return body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=rgba, **kw)


def _cyl(body, name, r, h, pos, rgba, **kw):
    return body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, h, 0], pos=pos, rgba=rgba, **kw)


def build_scene(objects: dict[str, str]) -> SceneHandles:
    spec = mujoco.MjSpec.from_file(str(menagerie_dir() / "universal_robots_ur5e/ur5e.xml"))
    spec.option.gravity = [0, 0, 0]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    wb = spec.worldbody
    wb.add_light(pos=[0.3, 0.2, 2.0], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.2, 0.22, 0.25], rgb2=[0.17, 0.19, 0.22], width=512, height=512)
    floor_mat = spec.add_material(name="floor", texrepeat=[8, 8], reflectance=0.1)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    del tex
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, -0.75], material="floor")
    wood = [0.62, 0.5, 0.38, 1]
    _box(wb, "table", [0.55, 0.78, 0.02], [0.3, 0.0, -0.02], wood)
    for sx in (-1, 1):
        for sy in (-1, 1):
            _box(wb, "", [0.025, 0.025, 0.36], [0.3 + sx * 0.5, sy * 0.72, -0.4], [0.3, 0.3, 0.32, 1])

    grey, dark = [0.55, 0.57, 0.6, 1], [0.25, 0.26, 0.28, 1]
    # Shelf
    _box(wb, "shelf", [0.17, 0.08, 0.01], SHELF - [0, 0, 0.01], [0.85, 0.85, 0.88, 1])
    for dx in (-0.15, 0.15):
        _box(wb, "", [0.012, 0.06, 0.095], SHELF + [dx, 0, -0.105], grey)
    # Bin (open box)
    for d, s in [((0.085, 0), (0.005, 0.085)), ((-0.085, 0), (0.005, 0.085)), ((0, 0.085), (0.085, 0.005)), ((0, -0.085), (0.085, 0.005))]:
        _box(wb, "", [s[0], s[1], 0.04], BIN + [d[0], d[1], 0.04], [0.2, 0.45, 0.75, 1])
    # Cabinet shell (drawer is a mocap body)
    c = CABINET
    _box(wb, "", [0.12, 0.09, 0.005], c + [0, 0, 0.125], dark)
    _box(wb, "", [0.005, 0.09, 0.065], c + [-0.115, 0, 0.065], dark)
    _box(wb, "", [0.005, 0.09, 0.065], c + [0.115, 0, 0.065], dark)
    _box(wb, "", [0.12, 0.005, 0.065], c + [0, 0.085, 0.065], dark)
    # Peg-hole fixture, button, dispenser, scanner, chute
    _box(wb, "", [0.05, 0.05, 0.02], HOLE + [0, 0, 0.02], [0.4, 0.42, 0.45, 1])
    _cyl(wb, "", 0.02, 0.001, HOLE + [0, 0, 0.041], [0.05, 0.05, 0.05, 1])
    _box(wb, "", [0.04, 0.04, 0.015], BUTTON + [0, 0, 0.015], dark)
    _cyl(wb, "button_cap", 0.022, 0.008, BUTTON + [0, 0, 0.036], [0.85, 0.15, 0.15, 1])
    _box(wb, "", [0.03, 0.03, 0.16], DISPENSER + [-0.05, 0, 0.16], grey)
    _box(wb, "", [0.05, 0.015, 0.012], DISPENSER + [-0.01, 0, 0.30], grey)
    _cyl(wb, "nozzle", 0.008, 0.015, DISPENSER + [0.02, 0, 0.275], [0.2, 0.2, 0.2, 1])
    _cyl(wb, "stream", 0.004, 0.08, DISPENSER + [0.02, 0, 0.18], [0.3, 0.6, 1.0, 0.0], contype=0, conaffinity=0)
    _box(wb, "", [0.04, 0.03, 0.06], SCANNER + [0, 0, 0.06], dark)
    _box(wb, "scan_beam", [0.002, 0.06, 0.002], SCANNER + [0, 0, 0.125], [1, 0.1, 0.1, 0.0], contype=0, conaffinity=0)
    _box(wb, "", [0.06, 0.06, 0.005], CHUTE + [0, 0, 0.002], [0.1, 0.1, 0.1, 1])
    # Person's arm and hand for hand-overs
    skin = [0.87, 0.7, 0.58, 1]
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=list(HUMAN_PALM + [0.26, 0.05, -0.03]) + list(HUMAN_PALM + [0.05, 0, -0.02]),
                size=[0.028, 0, 0], rgba=[0.25, 0.35, 0.55, 1])
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[0.05, 0.04, 0.015], pos=HUMAN_PALM + [0, 0, -0.035], rgba=skin)
    # Dirt patches (fade out when wiped)
    for i, p in enumerate([(0.42, -0.30), (0.62, 0.06), (0.30, 0.32)]):
        _cyl(wb, f"dirt_table_{i}", 0.04, 0.0008, [p[0], p[1], 0.0008], [0.35, 0.25, 0.12, 0.85], contype=0, conaffinity=0)
    for i, x in enumerate((0.10, 0.22)):
        _cyl(wb, f"dirt_shelf_{i}", 0.03, 0.0008, [x, 0.56, 0.2008], [0.4, 0.38, 0.33, 0.8], contype=0, conaffinity=0)

    # Gripper on the tool flange
    flange = spec.body("wrist_3_link")
    g = flange.add_body(name="gripper", pos=[0, 0.1, 0], quat=[-1, 1, 0, 0])
    _box(g, "", [0.035, 0.012, 0.03], [0, 0, 0.03], [0.15, 0.15, 0.17, 1])
    for side, nm in ((1, "finger_l"), (-1, "finger_r")):
        f = g.add_body(name=nm, pos=[0, 0, 0.07])
        f.add_joint(name=nm, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[side, 0, 0], range=[0, 0.04])
        _box(f, "", [0.006, 0.01, 0.035], [side * 0.006, 0, 0.03], [0.3, 0.3, 0.32, 1])
    g.add_site(name="tcp", pos=[0, 0, 0.125])

    # Articulated fixtures and objects as mocap bodies
    def mocap_body(name, pos):
        return wb.add_body(name=f"m_{name}", mocap=True, pos=list(pos))

    d = mocap_body("drawer", CABINET + [0, 0, 0.0])
    _box(d, "", [0.105, 0.075, 0.004], [0, 0, 0.012], [0.75, 0.75, 0.78, 1])
    for dx in (-0.1, 0.1):
        _box(d, "", [0.004, 0.075, 0.04], [dx, 0, 0.05], [0.7, 0.7, 0.74, 1])
    _box(d, "", [0.105, 0.004, 0.04], [0, 0.075, 0.05], [0.7, 0.7, 0.74, 1])
    _box(d, "", [0.115, 0.006, 0.06], [0, -0.085, 0.065], [0.85, 0.55, 0.25, 1])
    _box(d, "", [0.04, 0.008, 0.008], [0, -0.1, 0.075], [0.15, 0.15, 0.15, 1])
    b = BOX
    for dd, s in [((0.07, 0), (0.004, 0.07)), ((-0.07, 0), (0.004, 0.07)), ((0, 0.07), (0.07, 0.004)), ((0, -0.07), (0.07, 0.004))]:
        _box(wb, "", [s[0], s[1], 0.04], b + [dd[0], dd[1], 0.04], [0.72, 0.55, 0.35, 1])
    lid = mocap_body("lid", BOX + [0, 0.07, 0.082])  # hinge on the far (+y) edge
    _box(lid, "", [0.074, 0.074, 0.003], [0, -0.07, 0], [0.65, 0.48, 0.3, 1])
    _box(lid, "", [0.02, 0.006, 0.006], [0, -0.14, 0.006], [0.15, 0.15, 0.15, 1])

    for name, typ in objects.items():
        if typ == "block":
            m = mocap_body(name, [0, 0, -1])
            _box(m, f"g_{name}", [BLOCK] * 3, [0, 0, 0], list(COLORS[name.split("_")[0]]) + [1])
        elif typ == "cup":
            m = mocap_body(name, [0, 0, -1])
            _cyl(m, f"g_{name}", CUP_R, CUP_H, [0, 0, 0], list(COLORS[name.split("_")[0]]) + [0.45])
            _cyl(m, f"water_{name}", CUP_R * 0.85, CUP_H * 0.75, [0, 0, -CUP_H * 0.2], [0.2, 0.5, 1.0, 0.0])
        elif typ == "sponge":
            m = mocap_body(name, [0, 0, -1])
            _box(m, f"g_{name}", [0.035, 0.022, 0.015], [0, 0, 0], [0.95, 0.85, 0.2, 1])
            _box(m, "", [0.035, 0.022, 0.004], [0, 0, -0.012], [0.2, 0.6, 0.3, 1])
        elif typ == "peg":
            m = mocap_body(name, [0, 0, -1])
            rgba = [0.7, 0.7, 0.72, 1] if name == "old_peg" else [0.9, 0.6, 0.15, 1]
            _cyl(m, f"g_{name}", 0.016, 0.04, [0, 0, 0], rgba)

    model = spec.compile()
    data = mujoco.MjData(model)
    arm = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    arm_qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in arm])
    finger_qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ("finger_l", "finger_r")])
    mocap = {}
    for i in range(model.nbody):
        if model.body_mocapid[i] >= 0:
            mocap[model.body(i).name[2:]] = int(model.body_mocapid[i])
    geoms = {model.geom(i).name: i for i in range(model.ngeom) if model.geom(i).name}
    data.qpos[arm_qadr] = [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0]
    mujoco.mj_forward(model, data)
    return SceneHandles(model, data, arm_qadr, finger_qadr, model.site("tcp").id, mocap, geoms)
