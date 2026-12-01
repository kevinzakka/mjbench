#!/usr/bin/env python3
"""mujoco_warp's ALOHA pot scene, made runnable here: what scenes/aloha_pot.py starts from, for the arms and the table.

aloha_build.py MUJOCO_WARP_CHECKOUT

Writes .cache/aloha/pot.{xml,ctrl} and the pot's collision meshes. The arms come from the pinned menagerie
(.cache/menagerie/aloha). The replay's first state becomes a "test" keyframe. Taken from mujoco_warp 73d5627 (benchmarks/aloha).
"""

import re
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / ".cache" / "aloha"
MEN = ROOT / ".cache" / "menagerie" / "aloha"
SRC = Path(sys.argv[1]) / "benchmarks" / "aloha"

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "assets").mkdir(exist_ok=True)
fmt = lambda v: " ".join(f"{x:.9g}" for x in v)
s = (SRC / "scene_pot.xml").read_text()
# One mesh directory, the menagerie's; the files only mujoco_warp has are copied here and named from it.
s = re.sub(r'meshdir="[^"]*"', 'meshdir="../menagerie/aloha/assets"', s)
s = re.sub(r'texturedir="[^"]*"', 'texturedir="../menagerie/aloha/assets"', s)
if '<include file="aloha.xml"/>' in s:
  # Inlined, with its own includes: MuJoCo versions in the window resolve nested include paths differently.
  inner = lambda f: re.sub(r"^\s*<mujoco[^>]*>|</mujoco>\s*$", "", (MEN / f).read_text().strip())
  arms = inner("aloha.xml")
  arms = re.sub(r'<include file="([^"]+)"/>', lambda m: inner(m.group(1)), arms)
  arms = re.sub(r"\s*<compiler [^>]*/>", "", arms, count=1)
  s = s.replace('<include file="aloha.xml"/>', arms).replace("<compiler ", '<compiler angle="radian" autolimits="true" ', 1)
def local(m):
  f = m.group(1)
  if (MEN / "assets" / f).exists() or not (SRC / "assets" / f).exists():
    return m.group(0)
  shutil.copy(SRC / "assets" / f, OUT / "assets" / f)
  return f'file="../../../aloha/assets/{f}"'
s = re.sub(r'file="([^"]+\.(?:obj|stl|STL|png))"', local, s)
z = np.load(SRC / "lift_pot.npz")
key = f'    <key name="test" qpos="{fmt(z["qpos"][0])}" qvel="{fmt(z["qvel"][0])}"/>\n'
s = s.replace("<keyframe>\n", "<keyframe>\n" + key, 1) if "<keyframe>" in s else s.replace("</mujoco>", f"  <keyframe>\n{key}  </keyframe>\n</mujoco>")
(OUT / "pot.xml").write_text(s)
np.savetxt(OUT / "pot.ctrl", z["ctrl"], fmt="%.9g", delimiter=" ")
m = mujoco.MjModel.from_xml_path(str(OUT / "pot.xml"))
assert m.nq == z["qpos"].shape[1] and m.nu == z["ctrl"].shape[1], (m.nq, m.nu)
print(f"nq {m.nq} nv {m.nv} nu {m.nu} steps {len(z['ctrl'])} ({len(z['ctrl']) * m.opt.timestep:.2f} s)")
