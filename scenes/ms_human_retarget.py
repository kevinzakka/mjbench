#!/usr/bin/env python3
"""LAFAN1 mocap onto MS-Human-700: joint centres to joint centres, solved with MuJoCo's own Jacobians.

ms_human_retarget.py CLIP.bvh OUT.npz [--start S] [--seconds T]

Human onto human, so one scale (the ratio of leg lengths) and the feet set on the floor. Each frame is a damped
Gauss-Newton solve over MS-Human's independent joints, warm-started from the last frame, within joint limits and pulled
lightly toward the rest pose. The model's 42 couplings (a joint as a polynomial of another, about qpos0) are kept
exactly: a dependent joint is set from its driver, and its Jacobian column folds into the driver's by the chain rule.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

MODEL = Path(__file__).resolve().parent.parent / ".cache/menagerie/ms_human_700/MS-Human-700.xml"
# LAFAN1 joint -> MS-Human body whose origin is that joint's centre, and the target's weight.
KEYS = {
  "LeftUpLeg": ("femur_l", 1.0), "LeftLeg": ("tibia_l", 1.0), "LeftFoot": ("talus_l", 2.0), "LeftToe": ("toes_l", 1.0),
  "RightUpLeg": ("femur_r", 1.0), "RightLeg": ("tibia_r", 1.0), "RightFoot": ("talus_r", 2.0), "RightToe": ("toes_r", 1.0),
  "Spine": ("lumbar3", 0.5), "Spine1": ("thoracic12", 0.7), "Spine2": ("thoracic6", 0.7), "Neck": ("thoracic1", 0.7),
  "Head": ("head_neck", 0.5),
  "LeftArm": ("humerus_l", 1.0), "LeftForeArm": ("ulna_l", 0.7), "LeftHand": ("hand_l", 0.7),
  "RightArm": ("humerus_r", 1.0), "RightForeArm": ("ulna_r", 0.7), "RightHand": ("hand_r", 0.7),
}


def euler(order, deg):
  """The rotation of BVH channels listed in `order` (intrinsic, applied left to right)."""
  R = np.eye(3)
  for axis, a in zip(order, np.radians(deg), strict=True):
    c, s = np.cos(a), np.sin(a)
    R = R @ {"X": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "Y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
             "Z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]
  return R


def read_bvh(path):
  """Global joint positions (frames, joints, 3) in metres, z up, and the frame time."""
  lines = Path(path).read_text().split("\n")
  names, parents, offsets, channels, stack, k = [], [], [], [], [], 0
  while not lines[k].strip().startswith("MOTION"):
    t = lines[k].split()
    if t and t[0] in ("ROOT", "JOINT"):
      names.append(t[1]); parents.append(stack[-1] if stack else -1)
    elif t and t[0] == "End":
      names.append(None); parents.append(stack[-1])
    elif t and t[0] == "OFFSET":
      offsets.append(np.array(list(map(float, t[1:4]))))
    elif t and t[0] == "CHANNELS":
      channels.append((len(names) - 1, t[2:]))
    elif t and t[0] == "{":
      stack.append(len(names) - 1)
    elif t and t[0] == "}":
      stack.pop()
    k += 1
  frames, dt = int(lines[k + 1].split()[1]), float(lines[k + 2].split()[2])
  data = np.array([list(map(float, ln.split())) for ln in lines[k + 3:k + 3 + frames]])
  pos = np.zeros((frames, len(names), 3))
  for f in range(frames):
    R, p, col = [None] * len(names), [None] * len(names), 0
    local = {}
    for j, ch in channels:
      v = data[f, col:col + len(ch)]; col += len(ch)
      t = np.array([v[ch.index(a)] for a in ("Xposition", "Yposition", "Zposition")]) if "Xposition" in ch else None
      rot = [(c[0], x) for c, x in zip(ch, v, strict=True) if c.endswith("rotation")]
      local[j] = (t, euler("".join(a for a, _ in rot), [x for _, x in rot]))
    for j in range(len(names)):
      t, r = local.get(j, (None, np.eye(3)))
      off = t if t is not None else offsets[j]
      if parents[j] < 0:
        R[j], p[j] = r, off
      else:
        R[j], p[j] = R[parents[j]] @ r, p[parents[j]] + R[parents[j]] @ off
    pos[f] = np.array(p)
  pos = pos / 100.0
  pos = np.stack([pos[..., 2], pos[..., 0], pos[..., 1]], -1)  # y up -> z up, keeping a right-handed frame
  keep = [i for i, n in enumerate(names) if n]
  return {names[i]: pos[:, i] for i in keep}, dt


class Couplings:
  """MS-Human's joint equalities: y - y0 = poly(x - x0), y dependent, x its driver, about qpos0."""

  def __init__(self, m):
    self.rows = []
    for e in range(m.neq):
      if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT or m.eq_obj2id[e] < 0:
        continue
      y, x = m.eq_obj1id[e], m.eq_obj2id[e]
      self.rows.append((m.jnt_qposadr[y], m.jnt_dofadr[y], m.jnt_qposadr[x], m.jnt_dofadr[x], m.eq_data[e, :5].copy()))
    self.dep = {r[1] for r in self.rows}

  def apply(self, m, q):
    for qy, _, qx, _, c in self.rows:
      d = q[qx] - m.qpos0[qx]
      q[qy] = m.qpos0[qy] + c[0] + c[1] * d + c[2] * d**2 + c[3] * d**3 + c[4] * d**4

  def fold(self, m, q, J):
    """J over all dofs -> the same over independent dofs only (columns of dependent dofs added to their drivers')."""
    J = J.copy()
    for _, vy, qx, vx, c in self.rows:
      d = q[qx] - m.qpos0[qx]
      J[:, vx] += J[:, vy] * (c[1] + 2 * c[2] * d + 3 * c[3] * d**2 + 4 * c[4] * d**3)
    return J


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("bvh"); ap.add_argument("out")
  ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--seconds", type=float, default=20.0)
  a = ap.parse_args()
  m = mujoco.MjModel.from_xml_path(str(MODEL)); d = mujoco.MjData(m)
  C = Couplings(m)
  free = [v for v in range(m.nv) if v not in C.dep]
  bodies = {k: m.body(b).id for k, (b, _) in KEYS.items()}
  w = np.repeat([wt for _, wt in KEYS.values()], 3)

  pos, dt = read_bvh(a.bvh)
  f0, f1 = int(a.start / dt), int((a.start + a.seconds) / dt)
  pos = {k: v[f0:f1] for k, v in pos.items()}
  d.qpos[:] = m.qpos0; mujoco.mj_kinematics(m, d)
  X = {k: d.xpos[b].copy() for k, b in bodies.items()}
  hip_m = (X["LeftUpLeg"] + X["RightUpLeg"]) / 2
  # Each segment: the mocap's direction, MS-Human's length, from the hip centre outward.
  CHAINS = [("hip", "LeftUpLeg"), ("LeftUpLeg", "LeftLeg"), ("LeftLeg", "LeftFoot"), ("LeftFoot", "LeftToe"),
            ("hip", "RightUpLeg"), ("RightUpLeg", "RightLeg"), ("RightLeg", "RightFoot"), ("RightFoot", "RightToe"),
            ("hip", "Spine"), ("Spine", "Spine1"), ("Spine1", "Spine2"), ("Spine2", "Neck"), ("Neck", "Head"),
            ("Spine2", "LeftArm"), ("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"),
            ("Spine2", "RightArm"), ("RightArm", "RightForeArm"), ("RightForeArm", "RightHand")]
  P = dict(pos); P["hip"] = (pos["LeftUpLeg"] + pos["RightUpLeg"]) / 2
  Xm = dict(X); Xm["hip"] = hip_m
  leg_m = np.linalg.norm(X["LeftUpLeg"] - X["LeftLeg"]) + np.linalg.norm(X["LeftLeg"] - X["LeftFoot"])
  leg_h = np.median(np.linalg.norm(pos["LeftUpLeg"] - pos["LeftLeg"], axis=1) + np.linalg.norm(pos["LeftLeg"] - pos["LeftFoot"], axis=1))
  s = leg_m / leg_h  # the hip centre travels as far as legs of MS-Human's length carry it
  T = {"hip": P["hip"] * s}
  for parent, child in CHAINS:
    u = P[child] - P[parent]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    T[child] = T[parent] + u * np.linalg.norm(Xm[child] - Xm[parent])
  # Feet on the floor: the lowest ankle of the clip at MS-Human's standing ankle height.
  ground = min(X["LeftFoot"][2], X["RightFoot"][2]) - min(X["LeftToe"][2], X["RightToe"][2])
  low = min(T["LeftFoot"][:, 2].min(), T["RightFoot"][:, 2].min())
  for k in T:
    T[k] = T[k].copy(); T[k][:, 2] += ground + 0.015 - low
  # Planted feet stay planted: while the mocap foot is down and still, its targets hold where it landed.
  for side in ("Left", "Right"):
    foot, toe = pos[side + "Foot"], pos[side + "Toe"]
    speed = np.linalg.norm(np.gradient(foot[:, :2], dt, axis=0), axis=1)
    down = (foot[:, 2] < foot[:, 2].min() + 0.05) & (speed < 0.25)
    for k in (side + "Foot", side + "Toe"):
      held = None
      for f in range(len(down)):
        if down[f]:
          held = T[k][f].copy() if held is None else held
          T[k][f, :2] = held[:2]
        else:
          held = None
    print(f"{side} foot planted {down.mean() * 100:.0f}% of frames")
  print(f"scale {s:.3f}, {f1 - f0} frames at {1 / dt:.0f} fps")
  # The floor: each foot capsule's two end spheres stay above it (one-sided rows, held firmly).
  feet = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE and (m.geom_contype[g] or m.geom_conaffinity[g])
          and m.body(m.geom_bodyid[g]).name.startswith(("calcn", "toes"))]
  FLOOR_W = 100.0
  q = m.qpos0.copy()
  hips = T["hip"][0]
  d.qpos[:] = q; mujoco.mj_kinematics(m, d)
  hm = (d.xpos[bodies["LeftUpLeg"]] + d.xpos[bodies["RightUpLeg"]]) / 2
  for n, x in (("pelvis_tx", 0), ("pelvis_ty", 1), ("pelvis_tz", 2)):
    q[m.joint(n).qposadr[0]] += hips[x] - hm[x]
  lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]
  limited = m.jnt_limited.astype(bool)
  out, err, jac = [], [], np.zeros((3, m.nv))
  for f in range(f1 - f0):
    it = 0
    while True:
      C.apply(m, q); d.qpos[:] = q
      mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
      r, J = [], []
      for k, b in bodies.items():
        r.append(T[k][f] - d.xpos[b])
        mujoco.mj_jacBody(m, d, jac, None, b); J.append(jac.copy())
      # The floor, as one-sided rows: a foot capsule's end sphere within 5 mm of the floor is held above it. The loop
      # stops only on a pose with every foot out of the floor, so a step that overshoots is caught and undone.
      wf, debt = [], 0.0
      for g in feet:
        ax = d.geom_xmat[g].reshape(3, 3)[:, 2]
        for e in (1, -1):
          pt = d.geom_xpos[g] + e * m.geom_size[g, 1] * ax
          gap = pt[2] - m.geom_size[g, 0]  # the sphere's height above the floor
          debt = max(debt, -gap)
          if gap < 0.005:
            mujoco.mj_jac(m, d, jac, None, pt, m.geom_bodyid[g])
            r.append(np.array([0.0, 0.0, max(0.0, -gap) + 0.001])); J.append(np.array([np.zeros(m.nv), np.zeros(m.nv), jac[2]]))
            wf.append(FLOOR_W)
      # Stop on the pose that is kept: enough steps, and no foot more than 1 mm in the floor.
      if (it >= (25 if f == 0 else 10) and debt <= 0.001) or it >= 60:
        break
      it += 1
      r, J = np.concatenate(r), C.fold(m, q, np.concatenate(J))[:, free]
      wa = np.concatenate([w, np.repeat(wf, 3)]) if wf else w
      H = J.T @ (wa[:, None] * J) + 1e-3 * np.eye(len(free))
      prior = np.zeros(len(free))
      for i, v in enumerate(free):  # a light pull to the rest pose, except for the root
        j = m.dof_jntid[v]
        if m.jnt_bodyid[j] != m.body("pelvis").id:
          H[i, i] += 2e-3; prior[i] = 2e-3 * (m.qpos0[m.jnt_qposadr[j]] - q[m.jnt_qposadr[j]])
      # Active set: a joint at a limit that the step pushes further out is held, and the rest solve without it
      # (clipping after the step would throw away what the other rows, the floor's above all, asked of it).
      g_ = J.T @ (wa * r) + prior
      held = np.zeros(len(free), bool)
      for _ in range(4):
        keep = ~held
        dv = np.zeros(len(free)); dv[keep] = np.linalg.solve(H[np.ix_(keep, keep)], g_[keep])
        push = [i for i, v in enumerate(free) if limited[m.dof_jntid[v]] and not held[i] and (
          (q[m.jnt_qposadr[m.dof_jntid[v]]] <= lo[m.dof_jntid[v]] + 1e-9 and dv[i] < 0) or
          (q[m.jnt_qposadr[m.dof_jntid[v]]] >= hi[m.dof_jntid[v]] - 1e-9 and dv[i] > 0))]
        if not push:
          break
        held[push] = True
      for i, v in enumerate(free):
        j = m.dof_jntid[v]; qa = m.jnt_qposadr[j]
        q[qa] += dv[i]
        if limited[j]:
          q[qa] = np.clip(q[qa], lo[j], hi[j])
    C.apply(m, q)
    out.append(q.copy()); err.append(np.sqrt(np.mean(np.concatenate(r)[: 3 * len(bodies)].reshape(-1, 3) ** 2, axis=0).sum()))
    if f % 100 == 0:
      print(f"frame {f}: rms target error {err[-1] * 1000:.1f} mm", flush=True)
  qpos = np.array(out)
  res = max(abs(qp[qy] - (m.qpos0[qy] + c[0] + c[1] * (qp[qx] - m.qpos0[qx]) + c[2] * (qp[qx] - m.qpos0[qx]) ** 2
                + c[3] * (qp[qx] - m.qpos0[qx]) ** 3 + c[4] * (qp[qx] - m.qpos0[qx]) ** 4)) for qp in qpos for qy, _, qx, _, c in C.rows)
  np.savez(a.out, qpos=qpos, fps=1 / dt, clip=Path(a.bvh).stem, start=a.start, scale=s)
  print(f"{a.out}: {len(qpos)} frames; target error median {np.median(err) * 1000:.1f} mm, max {np.max(err) * 1000:.1f} mm; "
        f"coupling residual {res:.1e}")


if __name__ == "__main__":
  main()
