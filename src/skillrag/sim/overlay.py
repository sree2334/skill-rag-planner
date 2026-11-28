"""Side panel drawn next to each rendered frame: instruction, retrieved skills, plan progress."""

from __future__ import annotations

import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size: int, bold: bool = False, mono: bool = False):
    names = (["DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf"] if mono else ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"])
    name = names[0] if bold else names[1]
    for path in (f"/usr/share/fonts/truetype/dejavu/{name}", name):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


BG, FG, DIM, ACCENT, OK, CUR = (24, 26, 31), (235, 236, 240), (140, 145, 155), (120, 170, 255), (90, 200, 120), (255, 200, 80)


class Overlay:
    def __init__(self, instruction: str, plan: list[str], retrieved: list[str], width: int, height: int, panel: int = 384,
                 planner: str = "LLM"):
        self.instruction, self.plan, self.retrieved, self.planner = instruction, plan, retrieved, planner
        self.w, self.h, self.panel = width, height, panel
        self.current = -1
        self.done = False
        self.f_title, self.f_body = _font(15, bold=True), _font(14)
        self.f_mono, self.f_mono_b = _font(12, mono=True), _font(12, bold=True, mono=True)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        img = Image.new("RGB", (self.w + self.panel, self.h), BG)
        img.paste(Image.fromarray(frame), (0, 0))
        d = ImageDraw.Draw(img)
        x, y = self.w + 16, 14
        d.text((x, y), "INSTRUCTION", font=self.f_title, fill=ACCENT)
        y += 22
        for line in textwrap.wrap(f'"{self.instruction}"', 40):
            d.text((x, y), line, font=self.f_body, fill=FG)
            y += 18
        y += 10
        if self.retrieved:
            d.text((x, y), f"RETRIEVED SKILLS ({len(self.retrieved)})", font=self.f_title, fill=ACCENT)
            y += 22
            used = {p.split("(")[0] for p in self.plan}
            for s in self.retrieved:
                d.text((x, y), ("* " if s in used else "  ") + s, font=self.f_mono, fill=FG if s in used else DIM)
                y += 16
            y += 10
        d.text((x, y), f"PLAN - {self.planner}", font=self.f_title, fill=ACCENT)
        y += 22
        for i, step in enumerate(self.plan):
            if i < self.current or (self.done and i < len(self.plan)):
                mark, col, f = "v", OK, self.f_mono
            elif i == self.current:
                mark, col, f = ">", CUR, self.f_mono_b
            else:
                mark, col, f = " ", DIM, self.f_mono
            for j, line in enumerate(textwrap.wrap(step, 40)):
                d.text((x, y), (f"{mark} {i + 1}. " if j == 0 else "     ") + line, font=f, fill=col)
                y += 16
        if self.done:
            d.text((x, self.h - 34), "goal reached", font=self.f_title, fill=OK)
        d.text((12, self.h - 22), "UR5e - MuJoCo kinematic playback", font=self.f_mono, fill=(230, 230, 230))
        return np.asarray(img)
