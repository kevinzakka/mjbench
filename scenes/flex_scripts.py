#!/usr/bin/env python3
"""Scripted controls for MuJoCo's flex examples, so each benchmark run does what its model was built to show.

flex_scripts.py   writes scenes/flex/{gripper,bunny_shell,bag}.ctrl, one row per step (testspeed --ctrl)

gripper: the pads close on the box, then the hand lifts it.  bunny_shell: the plate presses the soft bunny and lets
go.  bag: the pull beads rise and the drawstring cinches the bag shut. Ramps are smoothstep.
"""

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FLEX = ROOT / ".cache" / "scenes" / "model" / "flex"


def ramp(t, t0, t1):
  x = np.clip((t - t0) / (t1 - t0), 0, 1)
  return x * x * (3 - 2 * x)


SCRIPTS = {
  "gripper": (1.4, lambda t: [0.4 * ramp(t, 0.35, 0.9), ramp(t, 0.0, 0.3)]),
  "bunny_shell": (1.2, lambda t: [0.3 * ramp(t, 0.0, 0.5) - 0.3 * ramp(t, 0.7, 1.0)]),
  "bag": (1.4, lambda t: [0.52 * ramp(t, 0.0, 0.8)]),
}
for name, (T, f) in SCRIPTS.items():
  m = mujoco.MjModel.from_xml_path(str(FLEX / f"{name}.xml"))
  n = int(round(T / m.opt.timestep))
  rows = np.array([f(k * m.opt.timestep) for k in range(n)])
  assert rows.shape[1] == m.nu, name
  np.savetxt(ROOT / "scenes" / "flex" / f"{name}.ctrl", rows, fmt="%.9g")
  print(name, n, "steps")
