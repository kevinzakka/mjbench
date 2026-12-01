#!/usr/bin/env python3
"""Two ALOHA arms, a pot and a carrot: the left arm takes the lid off by its handle and holds it aside, the right one
reaches into the pot and lifts the carrot out. The pot, lid and carrot are ours; the arms are Menagerie's, as mujoco_warp's
ALOHA scene has them. The motion is planned here, by inverse kinematics, as position targets for the arms' servos.

aloha_pot.py SCENE.xml OUT.xml OUT.ctrl   (SCENE.xml: aloha_build.py's .cache/aloha/pot.xml, whose pot is replaced)
"""

import re
import sys
from pathlib import Path

import mujoco
import numpy as np

src, out, ctrl = map(Path, sys.argv[1:4])
OLD = "partnet_100015/"
RADIUS, TOP, WALL, N = 0.115, 0.053, 0.003, 16  # metres; heights are from the pot's frame, 0.07 above the table
FLOOR, LOW = -0.062, -0.061  # the floor disc's centre, which stands on the table, and the wall's foot, which does not

# The carrot, a convex mesh lying on the pot's floor: rings of points along x, as (distance from the tip, radius), their
# centroid at the origin. Its straight taper rests on one of its 16 flat sides, so its axis tilts up by TILT.
PROFILE = np.array([(0, 0.003), (0.004, 0.006), (0.012, 0.008), (0.112, 0.020), (0.120, 0.018), (0.124, 0.010)])
h, r = np.diff(PROFILE[:, 0]), PROFILE[:, 1]
volume = h * (r[:-1] ** 2 + r[:-1] * r[1:] + r[1:] ** 2)
middle = PROFILE[:-1, 0] + h * (r[:-1] ** 2 + 2 * r[:-1] * r[1:] + 3 * r[1:] ** 2) / (4 * volume / h)
PROFILE[:, 0] -= volume @ middle / volume.sum()
ring = (np.arange(16) + 0.5) * np.pi / 8
carrot = np.array([[x, r * np.cos(t), r * np.sin(t)] for x, r in PROFILE for t in ring])
TILT = np.arctan(0.012 / 0.100 * np.cos(np.pi / 16))
RADIUS_HERE = np.interp(0, PROFILE[:, 0], PROFILE[:, 1]) * np.cos(np.pi / 16)
CARROT = [0, 0, 0.07 + FLOOR + WALL + RADIUS_HERE * np.cos(TILT) + 0.0002, np.cos(TILT / 2), 0, -np.sin(TILT / 2), 0]

boxes = []
for i in range(N):
  a = 2 * np.pi * i / N
  boxes.append(([RADIUS * np.cos(a), RADIUS * np.sin(a), (TOP + LOW) / 2], [np.cos(a / 2), 0, 0, np.sin(a / 2)],
                [WALL, (RADIUS + WALL) * np.tan(np.pi / N), (TOP - LOW) / 2]))
num = lambda v: " ".join(f"{x:.6g}" for x in v)
geom = lambda kind, size, pos, quat=None: (f'<geom class="pot" type="{kind}" size="{num(size)}" pos="{num(pos)}"'
                                           + (f' quat="{num(quat)}"' if quat is not None else "") + "/>")
wall = "\n".join("          " + geom("box", s, p, q) for p, q, s in boxes)
handles = "\n".join("          " + geom("box", [0.03, 0.03, 0.006], [0, y, 0.04]) for y in (0.148, -0.148))
legs = "\n".join("      " + geom("box", [0.0035, 0.0035, 0.018], [-0.005, y, 0.0215]) for y in (0.031, -0.031))
END = PROFILE[-1, 0]
leaves = "\n".join(f'      <geom class="pot" type="capsule" size="0.0016" fromto="{num([END - 0.002, 0, 0, END + 0.026, y, z])}" '
                   'rgba="0.25 0.5 0.18 1" contype="0" conaffinity="0" mass="0"/>'
                   for y, z in ((0, 0.004), (0.011, 0.001), (-0.010, 0.003), (0.004, 0.010)))
rim = "\n".join("      " + geom("sphere", [0.003], [RADIUS * np.cos(t), RADIUS * np.sin(t), 0]) for t in np.radians([90, 210, 330]))
body = f"""    <body name="pot" pos="0 0 0.07">
      <freejoint/>
      <geom class="pot" type="cylinder" size="{RADIUS} {WALL}" pos="0 0 {FLOOR}" mass="1.3"/>
{wall}
{handles}
    </body>
    <body name="carrot" pos="{num(CARROT[:3])}" quat="{num(CARROT[3:])}">
      <freejoint/>
      <geom class="pot" type="mesh" mesh="carrot" rgba="0.93 0.46 0.12 1" mass="0.03" friction="1.5 0.05 0.001"/>
{leaves}
    </body>
    <body name="lid" pos="0 0 {0.07 + TOP + 0.0031:.4f}">
      <freejoint/>
      {geom("cylinder", [0.117, 0.0025], [0, 0, 0.0025])}
{legs}
      <geom class="pot" type="box" size="0.0055 0.051 0.0055" pos="-0.005 0 0.0445" friction="2 0.05 0.001"/>
{rim}
      <geom class="pot" type="cylinder" size="0.106 0.004" pos="0 0 -0.004" mass="0.02"/>
    </body>
"""
s = src.read_text().replace('"../menagerie/', '"../../.cache/menagerie/')
at = s.index(f'    <body name="{OLD}">')
s = s[:at] + body + s[s.index("  </worldbody>", at):]
s = re.sub(rf' *<mesh name="{OLD}[^>]*/>\n', "", s)
s = re.sub(rf' *<default class="{OLD}">.*?\n    </default>\n', f'''    <default class="pot">
      <geom rgba="0.62 0.63 0.65 1"/>
    </default>
''', s, count=1, flags=re.S)
s = re.sub(r'(<key name="test" qpos="[^"]*) 0"', r'\1 %s 0 0 %.4f 1 0 0 0"' % (num(CARROT), 0.07 + TOP + 0.0031), s, count=1)
s = s.replace('qvel="' + " ".join("0" * 23), 'qvel="' + " ".join("0" * 34), 1)
s = re.sub(r'<keyframe>\n(.*?<key name="test"[^>]*/>).*?</keyframe>', r"<keyframe>\n\1\n  </keyframe>", s, flags=re.S)
mesh = " ".join(f"{x:.5g}" for x in carrot.reshape(-1))
s = s.replace("  <asset>\n", f'  <asset>\n    <mesh name="carrot" vertex="{mesh}"/>\n', 1)
assert "partnet" not in s
out.write_text(s)
m = mujoco.MjModel.from_xml_path(str(out))


# The arms' motion. Each hand points straight down, with its fingers closing along a horizontal direction.
SIDES = ("left", "right")
JOINTS = {k: [m.joint(f"{k}\\{j}").id for j in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")] for k in SIDES}
QPOS = {k: [m.jnt_qposadr[j] for j in JOINTS[k]] for k in SIDES}
DOF = {k: [m.jnt_dofadr[j] for j in JOINTS[k]] for k in SIDES}
LIM = {k: np.array([m.jnt_range[j] for j in JOINTS[k]]) for k in SIDES}
SITE = {k: m.site(f"{k}\\gripper").id for k in SIDES}
CTRL = {"left": 0, "right": 7}  # the first of each arm's 6 joint targets; its gripper's is the 7th
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("test").id)
START = d.qpos.copy()
HOME = {k: START[QPOS[k]].copy() for k in SIDES}


def ik(k, pos, yaw, q0):
  """Joint angles that put hand k at pos, pointing down, its fingers closing along the direction yaw."""
  down = np.array([0, 0, -1.0])
  best = None
  for sign in (1, -1):  # which finger is which
    y = sign * np.array([*yaw, 0.0])
    want = np.stack([down, y, np.cross(down, y)], 1)
    q = START.copy()
    q[QPOS[k]] = q0
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(400):
      d.qpos[:] = q
      mujoco.mj_kinematics(m, d), mujoco.mj_comPos(m, d)
      mujoco.mj_jacSite(m, d, jp, jr, SITE[k])
      R = d.site_xmat[SITE[k]].reshape(3, 3)
      err = np.r_[pos - d.site_xpos[SITE[k]], 0.25 * sum(np.cross(R[:, i], want[:, i]) for i in range(3))]
      J = np.vstack([jp[:, DOF[k]], 0.5 * jr[:, DOF[k]]])
      step = np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err), -0.12, 0.12)
      q[QPOS[k]] = np.clip(q[QPOS[k]] + step, LIM[k][:, 0] + 0.02, LIM[k][:, 1] - 0.02)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    R = d.site_xmat[SITE[k]].reshape(3, 3)
    off, turn = np.linalg.norm(pos - d.site_xpos[SITE[k]]), np.arccos(np.clip((np.trace(want.T @ R) - 1) / 2, -1, 1))
    cost = 10 * (off > 0.004) + turn + 0.1 * np.abs(q[QPOS[k]] - q0).sum()
    if best is None or cost < best[0]:
      best = (cost, q[QPOS[k]].copy(), off, turn)
  assert best[2] < 0.002 and best[3] < 0.02, (k, pos, best[2:])
  return best[1]


free = mujoco.MjModel.from_xml_path(str(out))  # the arms alone, to measure their droop against the servos
free.geom_contype[:] = free.geom_conaffinity[:] = 0


def target(k, q):
  """Servo targets that settle on q: an arm hangs a little below what it is told."""
  t = q.copy()
  for _ in range(5):
    e = mujoco.MjData(free)
    mujoco.mj_resetDataKeyframe(free, e, free.key("test").id)
    e.qpos[QPOS[k]] = q
    for _ in range(1200):
      for a in SIDES:
        e.ctrl[CTRL[a] : CTRL[a] + 6] = t if a == k else HOME[a]
        e.ctrl[CTRL[a] + 6] = 0.04 if a == k else 0.0084
      mujoco.mj_step(free, e)
    t = t + (q - e.qpos[QPOS[k]])
  return t


def reach(k, points, yaw):
  q, out_ = HOME[k], []
  for p in points:
    q = ik(k, np.array(p, float), yaw, q)
    out_.append(target(k, q))
  return out_


BAR = 0.07 + TOP + 0.0031 + 0.0445  # the handle's bar: the hand goes 2 cm below it
left = reach("left", [(-0.005, 0, BAR + 0.10), (-0.005, 0, BAR + 0.03), (-0.005, 0, BAR - 0.022),
                      (-0.005, 0, BAR + 0.128), (-0.12, -0.12, BAR + 0.148), (-0.22, -0.25, BAR + 0.128)], (1, 0))
right = reach("right", [(0, 0, h) for h in (0.26, 0.20, 0.15, 0.11, 0.06, 0.009)], (0, 1))
home = {k: target(k, HOME[k]) for k in SIDES}
OPEN, STEPS = 0.04, 2800
PLAN = {
  "left": [(0, home["left"], OPEN), (400, left[0], OPEN), (600, left[1], OPEN), (800, left[2], OPEN), (950, left[2], 0.0),
           (1200, left[3], 0.0), (1400, left[4], 0.0), (1650, left[5], 0.0)],
  "right": [(0, home["right"], OPEN), (1450, home["right"], OPEN), (1850, right[0], OPEN), (1920, right[1], OPEN),
            (1990, right[2], OPEN), (2060, right[3], OPEN), (2130, right[4], OPEN), (2230, right[5], OPEN),
            (2360, right[5], 0.0), (2480, right[4], 0.0), (2600, right[2], 0.0), (2750, right[0], 0.0)]}
u = np.zeros((STEPS, m.nu))
for k in SIDES:
  c = CTRL[k]
  for (t0, a, g0), (t1, b, g1) in zip(PLAN[k], PLAN[k][1:]):
    x = (np.arange(t0, t1) - t0) / (t1 - t0)
    x = x * x * (3 - 2 * x)
    u[t0:t1, c : c + 6], u[t0:t1, c + 6] = (1 - x)[:, None] * a + x[:, None] * b, g0 + (g1 - g0) * x
  u[PLAN[k][-1][0] :, c : c + 6], u[PLAN[k][-1][0] :, c + 6] = PLAN[k][-1][1], PLAN[k][-1][2]
np.savetxt(ctrl, u, fmt="%.5f")
print(out, "nv", m.nv, "nq", m.nq, "ngeom", m.ngeom, "nmesh", m.nmesh, "pot", m.body("pot").mass, "lid", m.body("lid").mass)
