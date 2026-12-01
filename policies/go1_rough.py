#!/usr/bin/env python3
"""mjlab's rough-terrain Go1 on the benchmark's own heightfield: blind (the actor without the height scan), elliptic
cone, no sensor noise. go1_rough.py [mjlab train arguments...]"""

import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

import mjlab.tasks  # noqa: F401
from mjlab.scripts import train
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.go1.env_cfgs import unitree_go1_rough_env_cfg
from mjlab.tasks.velocity.config.go1.rl_cfg import unitree_go1_ppo_runner_cfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeneratorCfg, TerrainGeometry, TerrainOutput

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scenes"))
import terrain as T  # noqa: E402

TASK = "Mjlab-Velocity-Mjbench-Blind-Unitree-Go1"
HEIGHTS, ORIGIN = T.heights()


@dataclass(kw_only=True)
class MjbenchTerrainCfg(SubTerrainCfg):
  """The benchmark's heightfield as one tile (difficulty is ignored)."""

  size: tuple[float, float] = (2 * T.SIZE, 2 * T.SIZE)

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    field = spec.add_hfield(name=f"mjbench_{len(spec.hfields)}", size=[T.SIZE, T.SIZE, T.ZMAX, 0.1], nrow=T.N, ncol=T.N, userdata=HEIGHTS)
    geom = spec.body("terrain").add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name, pos=[T.SIZE, T.SIZE, 0])
    return TerrainOutput(origin=np.array([T.SIZE, T.SIZE, ORIGIN * T.ZMAX]), geometries=[TerrainGeometry(geom=geom, hfield=field)])


def cfg(play=False):
  c = unitree_go1_rough_env_cfg(play=play)
  c.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    size=(2 * T.SIZE, 2 * T.SIZE), border_width=20.0, num_rows=10, num_cols=20, curriculum=False,
    sub_terrains={"mjbench": MjbenchTerrainCfg()},
  )
  c.curriculum.pop("terrain_levels", None)
  del c.observations["actor"].terms["height_scan"]
  c.observations["actor"].enable_corruption = False
  c.events.pop("encoder_bias", None)
  c.sim.mujoco.cone, c.sim.mujoco.impratio = "elliptic", 10.0
  return c


register_mjlab_task(task_id=TASK, env_cfg=cfg(), play_env_cfg=cfg(play=True), rl_cfg=unitree_go1_ppo_runner_cfg(), runner_cls=VelocityOnPolicyRunner)

if __name__ == "__main__":
  sys.argv = [sys.argv[0], TASK, *sys.argv[1:]]
  train.main()
