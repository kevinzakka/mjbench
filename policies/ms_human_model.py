"""MS-Human-700 as both the mjlab task and the benchmark scene use it: one definition, so training and the
self-contained scene simulate the same model.

Two edits to the menagerie model, neither of which changes its physics:
- every body's inertia is pinned to what the menagerie model compiles to, so geoms can be dropped or swapped
  without moving a mass;
- each colliding mesh is replaced by its convex hull written inline (MuJoCo collides meshes as their convex hulls
  anyway), so the scene needs no mesh file. Visual meshes stay, by file, for rendering only."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

MENAGERIE = Path(__file__).resolve().parent.parent / ".cache/menagerie/ms_human_700"
TIMESTEP = 0.002  # the model's own
DECIMATION = 10  # 20 ms control
# What mjlab trains with and the scenes are written with (MuJoCo's defaults otherwise, as the model leaves them).
OPTION = dict(timestep=TIMESTEP, iterations=10, ls_iterations=50)


def _pin_inertia(spec: mujoco.MjSpec, model: mujoco.MjModel) -> None:
  for body in spec.bodies[1:]:
    i = model.body(body.name).id
    body.explicitinertial = True
    body.mass, body.ipos, body.iquat = model.body_mass[i], model.body_ipos[i], model.body_iquat[i]
    body.inertia = model.body_inertia[i]
    body.fullinertia = [np.nan] * 6


def _hull(model: mujoco.MjModel, geom: str) -> np.ndarray:
  """The compiled mesh's convex hull vertices, in the compiled geom frame."""
  mesh = model.geom_dataid[model.geom(geom).id]
  v = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
  return v[ConvexHull(v).vertices]


def _inline_hulls(spec: mujoco.MjSpec, model: mujoco.MjModel) -> None:
  for g in list(spec.geoms):
    if g.type != mujoco.mjtGeom.mjGEOM_MESH or not (g.contype or g.conaffinity):
      continue
    c = model.geom(g.name)
    spec.add_mesh(name=g.name + "_hull", uservert=_hull(model, g.name).reshape(-1).tolist())
    g.meshname, g.pos, g.quat = g.name + "_hull", c.pos.copy(), c.quat.copy()


def body_spec() -> mujoco.MjSpec:
  """The full body: 85 joints (an unactuated 6-joint root at the pelvis), 700 muscles."""
  spec = mujoco.MjSpec.from_file(str(MENAGERIE / "MS-Human-700.xml"))
  model = spec.compile()
  _pin_inertia(spec, model)
  _inline_hulls(spec, model)
  return spec


def quiet_sim_cfg():
  """mjlab's SimulationCfg, minus MuJoCo Warp's per-step print when the solver or line search uses all its
  iterations (with tolerance 1e-8 at 10 iterations that is most steps, and it floods the log). Real overflows (nefc,
  contacts) still warn."""
  import mujoco_warp as mjw
  from mjlab.sim import SimulationCfg

  @dataclass(kw_only=True)
  class QuietSimulationCfg(SimulationCfg):
    def apply_wp_opt(self, wp_opt) -> None:
      super().apply_wp_opt(wp_opt)
      wp_opt.warn_overflow = int(wp_opt.warn_overflow) & ~int(mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS)

  return QuietSimulationCfg
