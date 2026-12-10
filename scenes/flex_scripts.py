#!/usr/bin/env python3
"""Scripted controls for MuJoCo's flex examples, so each benchmark run does what its model was built to show.

flex_scripts.py   writes scenes/flex/NAME.ctrl, one row per step (testspeed --ctrl)

gripper: the pads close on the box, then the hand lifts it.  bunny_shell: the plate presses the soft bunny and lets
go; bunny_cage: a ball dents the middle of its back, holds, and lifts off.  bag: the pull beads rise and the drawstring cinches the bag shut.  knot: both knots are pulled tight.  osfp: the
transceiver latches, holds a 40 N tug (rated 130 N), and slides out once its pull tab is drawn; its servo is a
spring (4000 N/m), so a target past the seat pushes with a force. Ramps are smoothstep.

gripper, bunny_shell and bag are MuJoCo's own files at the pinned scenes_rev; knot and osfp are copies, in
scenes/flex/, from MuJoCo f94a70881 (model/flex), which the pinned revision predates; bunny_cage is reworked from
MuJoCo's bunny_shell as of ebe34840e (see its file).
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PINNED, COPIED = ROOT / ".cache" / "scenes" / "model" / "flex", ROOT / "scenes" / "flex"


def ramp(t, t0, t1):
  x = np.clip((t - t0) / (t1 - t0), 0, 1)
  return x * x * (3 - 2 * x)


def path(t, *legs):
  """A target that starts at 0 and moves through (t0, t1, to) legs in turn."""
  v, at = 0.0, 0.0
  for t0, t1, to in legs:
    v, at = v + (to - at) * ramp(t, t0, t1), to
  return v


SCRIPTS = {  # name: (directory, seconds, controls at time t in actuator order)
  "gripper": (PINNED, 1.4, lambda t: [0.4 * ramp(t, 0.35, 0.9), ramp(t, 0.0, 0.3)]),
  "bunny_shell": (PINNED, 1.2, lambda t: [0.3 * ramp(t, 0.0, 0.5) - 0.3 * ramp(t, 0.7, 1.0)]),
  "bunny_cage": (COPIED, 1.2, lambda t: [path(t, (0.1, 0.55, 0.09), (0.8, 1.0, 0.0))]),
  "bag": (PINNED, 1.4, lambda t: [0.52 * ramp(t, 0.0, 0.8)]),
  "knot": (COPIED, 3.4, lambda t: [0.36 * ramp(t, 0.2, 2.8), 0.26 * ramp(t, 0.2, 2.8)]),
  "osfp": (COPIED, 5.6, lambda t: [path(t, (0.3, 1.8, 0.070), (2.3, 2.6, 0.054), (3.6, 5.2, -0.01)),
                                   path(t, (3.0, 3.3, 0.006))]),
}
for name, (where, T, f) in SCRIPTS.items():
  xml = ET.parse(where / f"{name}.xml").getroot()
  dt = float(xml.find("option").get("timestep", 0.002))
  nu = len(list(xml.find("actuator")))
  rows = np.array([f(k * dt) for k in range(int(round(T / dt)))])
  assert rows.shape[1] == nu, name
  np.savetxt(ROOT / "scenes" / "flex" / f"{name}.ctrl", rows, fmt="%.9g")
  print(name, len(rows), "steps")
