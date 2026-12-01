#!/usr/bin/env python3
"""Check runner/policy.h against this Python port of it on one scene: check_policy.py SCENE.xml CPP_TRACE [--steps N]

Both read everything from the scene. Prints the largest difference in observation and control per control step,
and whether the robot stayed up."""

import argparse

import mujoco
import numpy as np


def numeric(m, name):
  """A numeric, or the numerics name.0, name.1, ... joined."""
  find = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, n)  # noqa: E731
  read = lambda i: m.numeric_data[m.numeric_adr[i] : m.numeric_adr[i] + m.numeric_size[i]]  # noqa: E731
  if find(name) >= 0:
    return read(find(name)).copy()
  parts = []
  while find(f"{name}.{len(parts)}") >= 0:
    parts.append(read(find(f"{name}.{len(parts)}")))
  return np.concatenate(parts) if parts else None


class Policy:
  """runner/policy.h in Python."""

  def __init__(self, m):
    self.w, self.b = [], []
    while numeric(m, f"w{len(self.w)}") is not None:
      k = len(self.w)
      b = numeric(m, f"b{k}")
      self.w.append(numeric(m, f"w{k}").reshape(len(b), -1)), self.b.append(b)
    self.mean, self.scale = numeric(m, "obs_mean"), numeric(m, "obs_scale")
    self.offset, self.action_scale = numeric(m, "action_offset"), numeric(m, "action_scale")
    self.decimation = int(numeric(m, "decimation")[0])
    self.ref_q = numeric(m, "ref_joint_pos")
    if self.ref_q is not None:
      self.ref_p = numeric(m, "ref_anchor_pos").reshape(-1, 3)
      self.ref_r = numeric(m, "ref_anchor_quat").reshape(-1, 4)
      frames = len(self.ref_p)
      self.ref_q = self.ref_q.reshape(frames, -1)
      self.ref_v = numeric(m, "ref_joint_vel").reshape(frames, -1)
      self.mocap = m.body_mocapid[m.body("reference").id]
    act = numeric(m, "action_actuator")
    self.act = np.arange(m.nu) if act is None else act.astype(int)
    self.gain, self.damp = numeric(m, "reflex_gain"), numeric(m, "reflex_damp")
    self.last, self.frame = np.zeros(len(self.act)), 0

  def control(self, m, d):
    if not self.frame:
      self.rest = d.actuator_length[self.act].copy()
    parts = []
    if self.ref_q is not None:
      f = min(self.frame + 1, len(self.ref_p) - 1)
      parts += [self.ref_q[f], self.ref_v[f]]
    obs = np.concatenate(parts + [d.sensordata, self.last])
    x = (obs - self.mean) * self.scale
    for i, (w, b) in enumerate(zip(self.w, self.b, strict=True)):
      x = w @ x + b
      if i + 1 < len(self.w):
        x = np.where(x > 0, x, np.expm1(x))
    self.base = d.ctrl[self.act] = self.offset + self.action_scale * x
    self.last = x
    if self.ref_q is not None:
      g = min(self.frame + 2, len(self.ref_p) - 1)
      d.mocap_pos[self.mocap], d.mocap_quat[self.mocap] = self.ref_p[g], self.ref_r[g]
    self.frame += 1
    return obs

  def substep(self, d):
    if self.gain is not None:
      L, v = d.actuator_length[self.act], d.actuator_velocity[self.act]
      d.ctrl[self.act] = np.clip(self.base + self.gain * (L - self.rest) + self.damp * v, 0, 1)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("scene")
  p.add_argument("trace")
  p.add_argument("--steps", type=int, default=2000)
  a = p.parse_args()
  m = mujoco.MjModel.from_xml_path(a.scene)
  d = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d, m.key("init").id)
  mujoco.mj_forward(m, d)
  pol = Policy(m)
  cpp = np.loadtxt(a.trace)
  diffs, low = [], np.inf
  for k in range(min(len(cpp), a.steps // pol.decimation)):
    obs = pol.control(m, d)
    diffs.append(np.abs(np.concatenate([obs, d.ctrl]) - cpp[k]).max())
    for _ in range(pol.decimation):
      pol.substep(d)
      mujoco.mj_step(m, d)
    low = min(low, d.qpos[2])
  diffs = np.array(diffs)
  for k in (0, 1, 10, 50, 100, 200, len(diffs) - 1):
    if k < len(diffs):
      print(f"control step {k:4d}: max |diff| {diffs[k]:.1e}")
  print(f"base lowest height {low:.3f} m")


if __name__ == "__main__":
  main()
