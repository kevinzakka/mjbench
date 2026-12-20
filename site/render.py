#!/usr/bin/env python3
"""Render each scene's benchmark run as a short looping video for the site, with one camera rule for all.

render.py [--scenes a,b] (--out site/media | --still OUT.png)

The run is the benchmark's: testspeed's control noise (Ornstein-Uhlenbeck toward each actuator's midpoint plus a
Halton sequence), or the scene's policy (scenes/check_policy.py). The camera looks at the smoothed centre of the
bounding box of everything that moves, from one fixed direction, at a distance fixed per scene so that the largest
box over the clip fits. A clip is the run's first CLIP seconds; a shorter run plays slowed to at least SHORT seconds.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "scenes")]
from common import resolve  # noqa: E402

CLIP, SHORT, FPS = 8.0, 3.0, 30
SS = 2  # drawn this much larger than the clip and averaged down
W, H = 960 * SS, 540 * SS
AZIMUTH, ELEVATION, FOVY, MARGIN, SMOOTH = 135.0, -15.0, 40.0, 1.1, 0.5
VIEW = {"sharpa_baoding": (200.0, -42.0),  # the balls are seen from above the palm
        "g1_pushrod": (65.0, -10.0),  # it turns half a circle: three-quarters from the front for most of it
        "flex_knot": (90.0, -15.0),  # the ropes run across the frame, not into it
        "flex_cloth": (160.0, -15.0),  # all three cloths in view as they land
        "flex_bunny_cage": (90.0, -10.0)}  # in profile, so the dent in the back shows
GRAVITY_UP = {"boxpile"}  # gravity is tilted in the model: the camera's up is against it, so the slide reads as a fall


def frame(view, up=(0.0, 0.0, 1.0)):
  """The camera's forward, right and up for an azimuth and elevation measured about `up`."""
  up = np.asarray(up, float) / np.linalg.norm(up)
  e1 = np.cross(up, [0.0, 1.0, 0.0] if abs(up[1]) < 0.9 else [1.0, 0.0, 0.0]); e1 /= np.linalg.norm(e1)
  e2 = np.cross(up, e1)
  if abs(up[2]) > 0.999:  # the z-up case matches MuJoCo's own free camera exactly
    e1, e2 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
  az, el = np.radians(view[0]), np.radians(view[1])
  fwd = np.cos(el) * (np.cos(az) * e1 + np.sin(az) * e2) + np.sin(el) * up
  right = np.cross(fwd, up); right /= np.linalg.norm(right)
  return fwd, right, np.cross(right, fwd)
RIG = ("extrusion", "corner", "angled", "d405", "overhead", "wormseye")
FLOORS = (int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_HFIELD))
THEMES = {"light": (250, 249, 246), "dark": (24, 24, 23)}  # app.css --paper


def options(m, args):
  for a in args:
    k, v = a.lstrip("-").split("=")
    if k in ("noisestd", "noiserate", "nenginethread"): continue
    if k == "solver": m.opt.solver = {"PGS": 0, "CG": 1, "Newton": 2}[v]
    elif k == "cone": m.opt.cone = {"Pyramidal": 0, "Elliptic": 1}[v]
    elif k == "integrator": m.opt.integrator = {"Euler": 0, "RK4": 1, "Implicit": 2, "ImplicitFast": 3}[v]


class Noise:
  """testspeed's CtrlNoise, step by step."""

  def __init__(self, m, std=0.01, rate=0.1):
    self.m, self.rate = m, np.exp(-m.opt.timestep / rate)
    self.scale = std * np.sqrt(1 - self.rate**2)
    lim = m.actuator_ctrllimited.astype(bool)
    r = m.actuator_ctrlrange
    self.mid = np.where(lim, 0.5 * (r[:, 0] + r[:, 1]), 0.0)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "test")
    if key >= 0:  # testspeed centres the noise on the "test" keyframe's controls
      self.mid = m.key_ctrl[key].copy()
    self.half = np.where(lim, 0.5 * (r[:, 1] - r[:, 0]), 1.0)
    self.lim, self.lo, self.hi = lim, r[:, 0], r[:, 1]
    self.step, self.prev = 0, None

  def __call__(self, d):
    m = self.m
    c = self.mid.copy() if self.prev is None else self.rate * self.prev + (1 - self.rate) * self.mid
    c += self.scale * self.half * np.array([2 * mujoco.mju_Halton(self.step, i + 2) - 1 for i in range(m.nu)])
    c = np.where(self.lim, np.clip(c, self.lo, self.hi), c)
    d.ctrl[:] = c
    self.prev, self.step = c, self.step + 1


class Replay:
  """A recorded control sequence, one row per step, held at its last row after it ends (as testspeed does)."""

  def __init__(self, m, path):
    self.rows, self.step = np.loadtxt(path).reshape(-1, m.nu), 0

  def __call__(self, d):
    d.ctrl[:] = self.rows[min(self.step, len(self.rows) - 1)]
    self.step += 1


def newest(scene):
  """The scene's file in the MJCF that current MuJoCo reads."""
  return resolve(scene.get("respelled", scene)["path"])


def rollout(scene):
  """The run, as qpos per frame, with the model to draw it on."""
  path = newest(scene)
  m = mujoco.MjModel.from_xml_path(str(path))
  options(m, scene["args"])
  d = mujoco.MjData(m)
  policy = scene.get("runner") == "policy"
  if policy:
    import check_policy as C

    mujoco.mj_resetDataKeyframe(m, d, m.key("init").id)
    pol = C.Policy(m)
  else:
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "test")
    if key >= 0:
      mujoco.mj_resetDataKeyframe(m, d, key)
    arg = lambda k, v: float(next((a.split("=")[1] for a in scene["args"] if a.startswith(f"--{k}=")), v))
    noise = Replay(m, resolve(scene["ctrl"])) if scene.get("ctrl") else Noise(m, arg("noisestd", 0.01), arg("noiserate", 0.1))
  mujoco.mj_forward(m, d)
  run = scene["nstep"] * m.opt.timestep
  sim = min(run, CLIP)
  slow = max(1.0, SHORT / sim)
  frames = int(round(sim * slow * FPS))
  every = sim / frames
  out, k, t0 = [], 0, d.time
  while len(out) < frames:
    while d.time - t0 < len(out) * every - 1e-9 and k < scene["nstep"]:  # a keyframe may start the clock late
      if policy:
        if k % pol.decimation == 0:
          pol.control(m, d)
        pol.substep(d)
      else:
        noise(d)
      mujoco.mj_step(m, d)
      k += 1
    out.append((d.qpos.copy(), d.mocap_pos.copy(), d.mocap_quat.copy()))
  return m, out, slow


def visual_twin(scene, m):
  """The model to draw, with the studio light added: for a policy scene its meshed twin (scenes/policy_scene.py,
  MJBENCH_VISUALS), whose state layout is the benchmark scene's; otherwise the scene itself."""
  path = newest(scene)
  named, twin = ROOT / ".cache" / "visual" / f"{scene['name']}.xml", ROOT / ".cache" / "visual" / path.name
  src = named if named.exists() else twin if scene.get("runner") == "policy" and twin.exists() else path
  spec = mujoco.MjSpec.from_file(str(src))
  spec.worldbody.add_light(name="studio", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True)
  v = spec.compile()
  assert v.nq == m.nq and v.nmocap == m.nmocap, scene["name"]
  return v


def bounds(m, d, geoms):
  """World-aligned box around each geom's tight local box (geom_aabb), as (lo, hi) rows."""
  c, h = m.geom_aabb[geoms, :3], m.geom_aabb[geoms, 3:]
  R = d.geom_xmat[geoms].reshape(-1, 3, 3)
  centre = d.geom_xpos[geoms] + np.einsum("gij,gj->gi", R, c)
  half = np.einsum("gij,gj->gi", np.abs(R), h)
  return centre - half, centre + half


POINTS = []  # per frame, from boxes(): the points the camera must keep in view


def corners(m, d, geoms):
  """The 8 corners of each geom's own tight box, in the world."""
  c, hl = m.geom_aabb[geoms, :3], m.geom_aabb[geoms, 3:]
  R = d.geom_xmat[geoms].reshape(-1, 3, 3)
  sgn = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
  local = c[:, None] + sgn[None] * hl[:, None]
  return (d.geom_xpos[geoms][:, None] + np.einsum("gij,gkj->gki", R, local)).reshape(-1, 3)


def boxes(m, states):
  """Per frame, the box around everything drawn but the floors: static scenery whole, moving geoms without the
  outliers (a box flung away), so that one stray body does not set the framing."""
  d = mujoco.MjData(m)
  drawn = [g for g in range(m.ngeom) if int(m.geom_type[g]) not in FLOORS and m.body_mocapid[m.geom_bodyid[g]] < 0
           and m.geom_rgba[g, 3] > 0 and m.geom_group[g] <= 2]
  moving = np.array([g for g in drawn if m.body_weldid[m.geom_bodyid[g]] != 0], int)
  static = np.array([g for g in drawn if m.body_weldid[m.geom_bodyid[g]] == 0], int)
  out = []
  POINTS.clear()
  for q, mp, mq in states:
    pts = []
    d.qpos[:] = q
    if m.nmocap == len(mp):
      d.mocap_pos[:], d.mocap_quat[:] = mp, mq
    mujoco.mj_kinematics(m, d)
    lo, hi = [], []
    if len(moving):
      a, b = bounds(m, d, moving)
      mid = 0.5 * (a + b)
      # Outliers by body, each body counted once, so an object of many pieces cannot outvote the robot holding it.
      owner = m.geom_bodyid[moving]
      ids = np.unique(owner)
      centre = np.array([mid[owner == i].mean(0) for i in ids])
      far = np.linalg.norm(centre - np.median(centre, 0), axis=1)
      # A robot's own limb is never one: a kinematic tree stays whole if any of its bodies is near.
      near = m.body_rootid[ids[far <= max(4 * np.median(far), 0.25)]]
      keep = np.isin(m.body_rootid[owner], near)
      lo.append(a[keep].min(0)), hi.append(b[keep].max(0))
      pts.append(corners(m, d, moving[keep]))
    if len(static) and not len(moving) and not m.nflex:  # scenery only when nothing moves
      a, b = bounds(m, d, static)
      lo.append(a.min(0)), hi.append(b.max(0))
    if m.nflex:  # flex bodies are vertices, not geoms
      mujoco.mj_flex(m, d)
      v = d.flexvert_xpos
      lo.append(v.min(0)), hi.append(v.max(0)); pts.append(v.copy())
    out.append((np.min(lo, 0), np.max(hi, 0)))
    POINTS.append(np.concatenate(pts) if pts else np.zeros((0, 3)))
  return np.array(out)


def cameras(bb, view=(AZIMUTH, ELEVATION), up=(0.0, 0.0, 1.0)):
  """Look at the box's smoothed centre; one distance per scene, the nearest from which every frame's box fits."""
  centre = 0.5 * (bb[:, 0] + bb[:, 1])
  n = min(len(centre) - 1, int(3 * SMOOTH * FPS))  # odd reflection: motion carries on past the ends, so nothing lags
  smooth = ndimage.gaussian_filter1d(np.pad(centre, ((n, n), (0, 0)), "reflect", reflect_type="odd"), SMOOTH * FPS / 2, axis=0, mode="nearest")[n : n + len(centre)]
  fwd, right, up = frame(view, up)
  tv = np.tan(np.radians(FOVY) / 2)
  th = tv * W / H
  dist = 0.0
  for k, c in enumerate(smooth):
    p = (POINTS[k] if k < len(POINTS) and len(POINTS[k]) else np.array(np.meshgrid(*zip(*bb[k]))).T.reshape(-1, 3)) - c
    dist = max(dist, np.max(MARGIN * np.abs(p @ right) / th - p @ fwd), np.max(MARGIN * np.abs(p @ up) / tv - p @ fwd))
  return smooth, dist


def studio(m, theme):
  """One look for every scene: no skybox, haze or reflections; one key light from the upper left with shadows and a
  soft fill; flat floors become shadow catchers (white, read back as shadow only); a heightfield stays a surface."""
  floors = [g for g in range(m.ngeom) if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE)]
  for g in floors:
    m.geom_matid[g], m.geom_rgba[g] = -1, (1, 1, 1, 1)
  for g in range(m.ngeom):
    if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_HFIELD):
      m.geom_matid[g], m.geom_rgba[g] = -1, (0.78, 0.77, 0.73, 1) if theme == "light" else (0.3, 0.295, 0.285, 1)
  for g in range(m.ngeom):  # ALOHA: hide the camera rig around the table; one wood tabletop for both scenes
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.mesh(m.geom_dataid[g]).name.startswith(RIG):
      m.geom_group[g] = 5
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.mesh(m.geom_dataid[g]).name == "tabletop":
      m.geom_matid[g], m.geom_rgba[g] = -1, (0.71, 0.56, 0.38, 1)
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.mesh(m.geom_dataid[g]).name == "tablelegs":
      m.geom_matid[g], m.geom_rgba[g] = -1, (0.62, 0.62, 0.64, 1)
  solid = [g for g in range(m.ngeom) if int(m.geom_type[g]) not in FLOORS]
  if not any(m.geom_group[g] <= 2 for g in solid):  # collision-only shapes, if that is all a model has
    m.geom_group[:] = 0
  if theme == "dark":  # black parts are lifted off the dark page
    for c in (m.mat_rgba, m.geom_rgba):
      black = c[:, :3].max(1) < 0.3
      c[black, :3] = 0.25 + 0.75 * c[black, :3]
  m.mat_reflectance[:] = 0
  m.vis.headlight.ambient[:] = (0.35,) * 3 if theme == "light" else (0.55,) * 3  # black parts must read on the dark page
  m.vis.headlight.diffuse[:] = (0.25, 0.25, 0.25)
  m.vis.headlight.specular[:] = (0.05, 0.05, 0.05)
  k = m.light("studio").id
  m.light_active[:] = 0
  m.light_active[k] = 1
  m.light_dir[k] = np.array([0.35, 0.45, -1.0]) / np.linalg.norm([0.35, 0.45, -1.0])
  m.light_diffuse[k], m.light_ambient[k], m.light_specular[k] = (0.6, 0.6, 0.6), (0.1, 0.1, 0.1), (0.15, 0.15, 0.15)
  return set(floors)


def masks(seg, floors, terrain=()):
  """Background and floor pixels, from segment ids read raw: the wrapper's segmentation lookup assumes ids no larger
  than ngeom + 1, which an MS-Human frame exceeds (such pixels are objects)."""
  F, flags = mujoco.mjtRndFlag, seg.scene.flags.copy()
  seg.scene.flags[F.mjRND_SEGMENT] = seg.scene.flags[F.mjRND_IDCOLOR] = True
  seg._gl_context.make_current()
  mujoco.mjr_render(seg._rect, seg.scene, seg._mjr_context)
  seg.scene.flags[:] = flags
  rgb = np.empty((H, W, 3), np.uint8)
  mujoco.mjr_readPixels(rgb, None, seg._rect, seg._mjr_context)
  ids = np.flipud(rgb.astype(np.int64) @ np.array([1, 1 << 8, 1 << 16]))
  floor_ids = [g.segid + 1 for g in seg.scene.geoms[: seg.scene.ngeom]
               if g.objtype == int(mujoco.mjtObj.mjOBJ_GEOM) and g.objid in floors and g.segid >= 0]
  ground = [g.segid + 1 for g in seg.scene.geoms[: seg.scene.ngeom]
            if g.objtype == int(mujoco.mjtObj.mjOBJ_GEOM) and g.objid in terrain and g.segid >= 0]
  return ids == 0, np.isin(ids, floor_ids), np.isin(ids, ground)


def draw(m, states, theme, only=None, view=(AZIMUTH, ELEVATION), up=None):
  """Frames on the site's paper: background pixels become the page colour; floor pixels become the page colour
  darkened by their shadow."""
  m.vis.global_.offwidth, m.vis.global_.offheight = W, H
  m.vis.global_.fovy = FOVY
  ink = np.array([28, 27, 26] if theme == "light" else [241, 240, 236], np.float32)
  floors = studio(m, theme)
  terrain = {g for g in range(m.ngeom) if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_HFIELD)}
  bb = boxes(m, states)
  look, dist = cameras(bb, view, up if up is not None else (0.0, 0.0, 1.0))
  if up is not None:  # the light falls along gravity too, tilted as the house light is
    fwd, right, upv = frame(view, up)
    k = m.light("studio").id
    ld = -upv * 1.0 + right * 0.35 + np.cross(upv, right) * 0.45
    m.light_dir[k] = ld / np.linalg.norm(ld)
  # The renderer's directional shadow map spans +-extent*shadowclip around the light and the camera's depth range;
  # fit both to the scene so a texel is small and the floor does not shadow itself.
  size = float(np.max(np.linalg.norm(bb[:, 1] - bb[:, 0], axis=1)))
  m.stat.extent = max(size, 3 * dist)  # the shadow map covers all the floor in view, steep views included
  m.vis.map.shadowclip = 1.0
  m.vis.map.znear, m.vis.map.zfar = 0.01 * dist / m.stat.extent, 4.0  # the light sits 2 extents out: see draw
  m.vis.quality.shadowsize = 8192
  r, seg = mujoco.Renderer(m, H, W), mujoco.Renderer(m, H, W)
  dep = None
  if terrain:  # the terrain is drawn as relief on the page, fading with distance: it needs each pixel's depth
    dep = mujoco.Renderer(m, H, W); dep.enable_depth_rendering()
    fwd0, right0, up0 = frame(view, up if up is not None else (0.0, 0.0, 1.0))
    th = np.tan(np.radians(FOVY) / 2); tw = th * W / H
    yy, xx = np.mgrid[0:H, 0:W]
    ray = fwd0 + ((xx + 0.5) / W * 2 - 1)[..., None] * tw * right0 + (1 - (yy + 0.5) / H * 2)[..., None] * th * up0
  r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = False
  r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
  r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = False
  cam = mujoco.MjvCamera()
  cam.azimuth, cam.elevation, cam.distance = view[0], view[1], dist
  d = mujoco.MjData(m)
  frames, paper = [], np.array(THEMES[theme], np.float32)
  shade = 0.55 if theme == "light" else 0.6  # how dark a full shadow is, relative to the page
  for k, ((q, mp, mq), c) in enumerate(zip(states, look, strict=True)):
    if only is not None and k not in only:
      continue
    d.qpos[:] = q
    if m.nmocap == len(mp):
      d.mocap_pos[:], d.mocap_quat[:] = mp, mq
    k = m.light("studio").id
    m.light_pos[k] = c - m.light_dir[k] * 2 * m.stat.extent  # before mj_forward, which places lights
    mujoco.mj_forward(m, d)
    cam.lookat[:] = c
    r.update_scene(d, cam)
    seg.update_scene(d, cam)
    if up is not None:  # MuJoCo's free camera keeps world z up; set the eye's frame directly
      for sc in (r.scene, seg.scene):
        for e in sc.camera:
          e.pos[:], e.forward[:], e.up[:] = c - dist * fwd, fwd, upv
    img = r.render().astype(np.float32)
    empty, floor, ground = masks(seg, floors, terrain)
    if ground.any():
      # A heightfield's slopes meet the light at grazing angles, where the shadow map flickers. Its shadow term is the
      # ratio of renders with and without shadows; a median filter keeps the robot's shadow and drops the specks.
      r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
      bare = r.render().astype(np.float32)
      r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
      ratio = np.where(ground, np.clip(img.mean(2) / np.maximum(bare.mean(2), 1), 0, 1), 1.0)
      ratio = ndimage.median_filter(ratio, size=3)
      img[ground] = bare[ground] * ratio[ground][:, None]
      # Relief: the terrain's shading, smoothed (facets keep their edges, grain is not amplified) and stretched over
      # its own range, as a modulation of the page: darker in light, lifted toward the ink in dark. Faded into the
      # page from 1 m out, before the shadow map's far grain can show.
      dep.update_scene(d, cam)
      P = (c - dist * fwd0) + ray * dep.render()[..., None]
      fade = np.clip((np.linalg.norm(P[..., :2] - c[:2], axis=-1) - 1.0) / 1.4, 0, 1)[..., None]
      lum = ndimage.median_filter(img.mean(2), size=3)[..., None]
      lo, hi = np.percentile(lum[ground], 10), np.percentile(lum[ground], 90)
      n = np.clip((lum - lo) / max(hi - lo, 1), -0.6, 1.4)
      relief = paper * np.clip(0.89 + 0.10 * n, 0.7, 1.03) if theme == "light" else paper + (ink - paper) * np.clip(0.05 + 0.08 * n, 0, 0.18)
      img[ground] = (relief * (1 - fade) + paper * fade)[ground]
    out = img.copy()
    out[empty] = paper
    if floor.any():
      # The floor as a shadow on the paper: how much darker each floor pixel is than lit floor, softened so that
      # shadow-map speckle and the anti-aliased rim of a finite plane do not show.
      lum = img.mean(2)
      lit = np.percentile(lum[floor], 98) or 1.0
      dark = np.where(floor, np.clip(1 - lum / lit, 0, 1), 0.0)
      # Within 2 pixels of an edge the floor is mixed with what it meets: take the nearest clean value there instead, and
      # soften over floor only, so that a shadow runs right up to the object that casts it.
      clean = ndimage.binary_erosion(floor, iterations=2)
      if clean.any():
        near = ndimage.distance_transform_edt(~clean, return_distances=False, return_indices=True)
        dark = np.where(floor, dark[tuple(near)], 0.0)
      dark = ndimage.gaussian_filter(dark, 1.5 * SS) / np.maximum(ndimage.gaussian_filter(floor.astype(float), 1.5 * SS), 1e-3)
      dark = np.clip((dark - 0.08) / 0.4, 0, 1)
      blobs, n = ndimage.label(dark > 0.05)  # a shadow is a sizeable blob; acne is clusters of specks
      if n:
        area = ndimage.sum(np.ones_like(dark), blobs, index=np.arange(1, n + 1))
        dark *= np.isin(blobs, 1 + np.flatnonzero(area >= 150 * SS**2))
      # A floor tilted against gravity is the scene's own ramp, so it is drawn, faintly.
      tone = paper if up is None else paper * 0.955 if theme == "light" else paper + (ink - paper) * 0.05
      out[floor] = tone * (1 - shade * dark[floor])[:, None]
    out = np.clip(out, 0, 255).reshape(H // SS, SS, W // SS, SS, 3).mean((1, 3))
    frames.append(out.round().astype(np.uint8))
  r.close(), seg.close()
  if dep is not None:
    dep.close()
  return frames


def upof(scene, m):
  return -m.opt.gravity / np.linalg.norm(m.opt.gravity) if scene["name"] in GRAVITY_UP else None


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--scenes", default="")
  p.add_argument("--out", help="directory for the clips (CLIP.THEME.mp4, poster CLIP.THEME.jpg) and index.json")
  p.add_argument("--still", help="the first frame of each clip, light and dark side by side, into this PNG")
  a = p.parse_args()
  cfg = json.load(open(ROOT / "config" / "scenes.json"))
  # One clip per model: scenes that differ only in engine options share the first such scene's clip.
  clip = {}
  for s in cfg["scenes"]:
    clip[s["name"]] = next(t["name"] for t in cfg["scenes"] if t["path"] == s["path"] and t.get("runner") == s.get("runner"))
  want = set(a.scenes.split(",")) if a.scenes else set(clip)
  todo = [s for s in cfg["scenes"] if clip[s["name"]] == s["name"] and s["name"] in {clip[n] for n in want}]
  rows = []
  for s in todo:
    m, states, slow = rollout(s)
    v = visual_twin(s, m)
    print(f"{s['name']:22s} {len(states)} frames{'  slowed %.0fx' % slow if slow > 1 else ''}", flush=True)
    if a.still:
      rows.append((s["name"], np.concatenate([draw(v, states, t, [0], VIEW.get(s["name"], (AZIMUTH, ELEVATION)), upof(s, v))[0] for t in ("light", "dark")], 1)))
      continue
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
      fr = draw(v, states, theme, view=VIEW.get(s["name"], (AZIMUTH, ELEVATION)), up=upof(s, v))
      cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W // SS}x{H // SS}", "-r", str(FPS), "-i", "-",
             "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int", "-c:v", "libx264", "-crf", "21", "-preset", "veryslow", "-pix_fmt", "yuv420p",
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart",
             str(out / f"{s['name']}.{theme}.mp4")]
      subprocess.run(cmd, input=b"".join(f.tobytes() for f in fr), check=True)
      Image.fromarray(fr[0]).save(out / f"{s['name']}.{theme}.jpg", quality=82)
  if a.out and not a.still:
    index = Path(a.out) / "index.json"
    old = json.loads(index.read_text()) if index.exists() else {}
    index.write_text(json.dumps({**old, **{n: c for n, c in clip.items() if (Path(a.out) / f"{c}.light.mp4").exists()}}, indent=1) + "\n")
  if a.still:
    sheet = []
    for name, row in rows:
      im = Image.fromarray(row)
      ImageDraw.Draw(im).text((8, 6), name, fill=(120, 120, 120))
      sheet.append(np.asarray(im))
    Image.fromarray(np.concatenate(sheet, 0)).save(a.still)
    print(a.still)


if __name__ == "__main__":
  main()
