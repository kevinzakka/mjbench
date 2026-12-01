#!/usr/bin/env python3
"""Play the Go1 scene with the Python port: path, trunk height above the ground, contacts, optional video.

go1_check.py SCENE.xml [--seconds 100] [--video OUT.mp4] [--plot OUT.png]
"""

import argparse
import subprocess

import mujoco
import numpy as np

import check_policy as C


def main():
  p = argparse.ArgumentParser()
  p.add_argument("scene")
  p.add_argument("--seconds", type=float, default=100.0)
  p.add_argument("--video")
  p.add_argument("--plot")
  a = p.parse_args()
  m = mujoco.MjModel.from_xml_path(a.scene)
  d = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d, m.key("init").id)
  mujoco.mj_forward(m, d)
  pol = C.Policy(m)
  trunk = m.body("robot/trunk").id
  terrain = m.geom("terrain").id
  feet = {g for g in range(m.ngeom) if (m.geom(g).name or "").endswith("_foot_collision")}
  steps = int(a.seconds / (m.opt.timestep * pol.decimation))
  renderer = None
  if a.video:
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
    renderer = mujoco.Renderer(m, 720, 1280)
    cam = mujoco.MjvCamera()
    cam.type, cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, trunk
    cam.distance, cam.azimuth, cam.elevation = 1.8, 135.0, -20.0
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 1
  hit, down = np.zeros(1, np.int32), np.array([0.0, 0.0, -1.0])
  xy, height, body_hits, frames, feet_down = [], [], 0, [], []
  for _ in range(steps):
    pol.control(m, d)
    for _ in range(pol.decimation):
      mujoco.mj_step(m, d)
    xy.append(d.xpos[trunk][:2].copy())
    height.append(mujoco.mj_ray(m, d, d.xpos[trunk].copy(), down, None, 1, trunk, hit))
    touching = {int(c.geom2 if c.geom1 == terrain else c.geom1) for c in d.contact[: d.ncon] if terrain in (c.geom1, c.geom2)}
    body_hits += bool(touching - feet)
    feet_down.append(len(touching & feet))
    if renderer and len(frames) < 50 * 20:
      renderer.update_scene(d, cam, opt)
      frames.append(renderer.render())
  xy, height = np.array(xy), np.array(height)
  r = np.linalg.norm(xy, axis=1)
  print(f"{a.seconds:.0f} s: trunk above ground min {height.min():.3f} median {np.median(height):.3f} m; "
        f"steps with a non-foot body on the ground {body_hits}; feet down mean {np.mean(feet_down):.2f}; "
        f"distance from centre {r.min():.2f}-{r.max():.2f} m; speed {np.linalg.norm(np.diff(xy, axis=0), axis=1).mean() / (m.opt.timestep * pol.decimation):.2f} m/s")
  if frames:
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "50", "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.video]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)
  if a.plot:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(5, 5))
    plt.plot(xy[:, 0], xy[:, 1], lw=0.8)
    plt.gca().set_aspect("equal")
    plt.xlim(-4, 4), plt.ylim(-4, 4), plt.grid(alpha=0.3), plt.title(f"Go1 path, {a.seconds:.0f} s")
    plt.savefig(a.plot, dpi=80)


if __name__ == "__main__":
  main()
