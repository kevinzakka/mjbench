#!/usr/bin/env python3
"""Play scenes/sharpa_baoding.xml as the runner does (check_policy.py) and say how the balls went.

sharpa_baoding_check.py SCENE.xml [--seconds 20] [--starts 0] [--video OUT.mp4 [--visual TWIN.xml]]

Prints, for the run from the keyframe "init": balls dropped (a ball below the palm, far above it, off the circle by
more than 75 mm, or more than 20 mm from its target, where an episode ends), how fast the line between the balls turned,
and how far the balls were from their targets. --starts N repeats it from N starts with the balls and joints moved a
little, to show the run does not hang on a knife edge."""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import check_policy as C  # noqa: E402

PALM = "right_hand_C_MC"


def run(m, seconds, noise=0.0, seed=0, every=None):
  d = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d, m.key("init").id)
  rng = np.random.default_rng(seed)
  if noise:
    d.qpos[:22] += rng.uniform(-noise, noise, 22) * 5  # radians
    for i in range(2):
      adr = m.jnt_qposadr[m.joint(f"ball{i}").id]
      d.qpos[adr : adr + 2] += rng.uniform(-noise, noise, 2) * 0.1  # m
  mujoco.mj_forward(m, d)
  pol = C.Policy(m)
  palm = m.body(PALM).id
  base, rot = d.xpos[palm].copy(), d.xmat[palm].reshape(3, 3).copy()
  balls = [m.body(f"ball{i}").id for i in range(2)]
  sites = [m.site(f"target{i}").id for i in range(2)]
  steps = int(round(seconds / m.opt.timestep))
  frames, miss, angle, prev, dropped = [], [], 0.0, None, None
  for k in range(steps):
    if k % pol.decimation == 0:
      pol.control(m, d)
    mujoco.mj_step(m, d)
    if k % pol.decimation == pol.decimation - 1:
      p = [rot.T @ (d.xpos[b] - base) for b in balls]
      g = [rot.T @ (d.site_xpos[s] - base) for s in sites]
      gap = [np.linalg.norm(p[i][1:] - g[i][1:]) for i in range(2)]
      centre = 0.5 * (g[0] + g[1])
      off = [np.linalg.norm(p[i][1:] - centre[1:]) for i in range(2)]
      if dropped is None and any(p[i][0] < 0 or p[i][0] > 0.13 or off[i] > 0.075 or gap[i] > 0.02 for i in range(2)):
        dropped = d.time
      miss.append(np.mean(gap))
      line = p[0] - p[1]
      now = np.arctan2(line[2], line[1])
      if prev is not None:
        angle += (now - prev + np.pi) % (2 * np.pi) - np.pi
      prev = now
    if every and k % every == 0:
      frames.append(d.qpos.copy())
  return dict(dropped=dropped, miss=1000 * np.array(miss), turns=angle / (2 * np.pi), rate=angle / seconds), frames


def film(twin, states, path, fps, width=960, height=720):
  import mediapy

  spec = mujoco.MjSpec.from_file(twin)
  spec.worldbody.add_light(name="key", pos=[0.3, 0.3, 0.9], dir=[-0.3, -0.3, -0.9], castshadow=True)  # as site/render.py adds a studio light
  v = spec.compile()
  d = mujoco.MjData(v)
  r = mujoco.Renderer(v, height, width)
  cam = mujoco.MjvCamera()
  cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.075, 0.0, 0.125], 0.36, 200, -42
  opt = mujoco.MjvOption()
  out = []
  for q in states:
    d.qpos[:] = q
    mujoco.mj_forward(v, d)
    r.update_scene(d, cam, opt)
    out.append(r.render())
  mediapy.write_video(path, out, fps=fps)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("scene")
  p.add_argument("--seconds", type=float, default=20.0)
  p.add_argument("--starts", type=int, default=0)
  p.add_argument("--noise", type=float, default=0.01, help="moved starts: joints by up to 5x this (rad), balls by 0.1x (m)")
  p.add_argument("--video")
  p.add_argument("--visual")
  a = p.parse_args()
  m = mujoco.MjModel.from_xml_path(a.scene)
  fps = 30
  every = int(round(1 / fps / m.opt.timestep)) if a.video else None
  s, frames = run(m, a.seconds, every=every)
  late = s["miss"][len(s["miss"]) // 4 :]
  print(f"init: dropped {'never' if s['dropped'] is None else 'at %.2f s' % s['dropped']}, {s['turns']:+.2f} turns in {a.seconds:.0f} s "
        f"({s['rate']:+.2f} rad/s), off target mean {s['miss'].mean():.1f} mm (after the first quarter {late.mean():.1f}, worst {late.max():.1f})")
  bad = 0
  for k in range(a.starts):
    t, _ = run(m, a.seconds, noise=a.noise, seed=k)
    bad += t["dropped"] is not None
    print(f"start {k}: dropped {'never' if t['dropped'] is None else 'at %.2f s' % t['dropped']}, {t['rate']:+.2f} rad/s, off target {t['miss'].mean():.1f} mm")
  if a.starts:
    print(f"{bad} of {a.starts} moved starts dropped a ball")
  if a.video:
    film(a.visual or a.scene, frames, a.video, fps)
    print("wrote", a.video)


if __name__ == "__main__":
  main()
