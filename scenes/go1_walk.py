#!/usr/bin/env python3
"""The Go1 circling on the terrain under an mjlab velocity policy with a fixed command, as one MJCF.

go1_walk.py SCENE_EXPORT_DIR POLICY_EXPORT_DIR OUT.xml   (the robot and floor from one mjlab export, the policy
from another trained with the same robot)
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

import policy_scene as P
import terrain as T

COMMAND = (0.6, 0.0, 0.5)  # m/s forward, m/s sideways, rad/s: a circle of radius 1.2 m about the field's centre
START = (0.0, -1.2)
PREFIX = "robot/"

export, policy, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
info = json.load(open(policy / "info.json"))
actor = dict(np.load(policy / "actor.npz"))
scene_info = json.load(open(export / "info.json"))
for key in ("joint_names", "default_joint_pos", "action_scale", "action_offset", "decimation"):
  assert scene_info[key] == info[key], f"{key} differs between the scene's robot and the policy's"
joints = [PREFIX + j for j in info["joint_names"]]
n = len(joints)

spec = mujoco.MjSpec.from_file(str(export / "scene.xml"))
P.strip_visuals(spec)
P.order_actuators(spec, joints)
h, origin = T.heights()
spec.add_hfield(name="terrain", nrow=T.N, ncol=T.N, size=[T.SIZE, T.SIZE, T.ZMAX, 0.1], userdata=[])
spec.hfield("terrain").userdata = h
floor = spec.geom("terrain")
floor.type, floor.hfieldname, floor.pos = mujoco.mjtGeom.mjGEOM_HFIELD, "terrain", [0, 0, -origin * T.ZMAX]
for s in list(spec.sensors):
  spec.delete(s)

S, O = mujoco.mjtSensor, mujoco.mjtObj
imu = PREFIX + "imu"
spec.add_sensor(type=S.mjSENS_VELOCIMETER, objtype=O.mjOBJ_SITE, objname=imu)
spec.add_sensor(type=S.mjSENS_GYRO, objtype=O.mjOBJ_SITE, objname=imu)
spec.add_sensor(type=S.mjSENS_FRAMEZAXIS, objtype=O.mjOBJ_XBODY, objname="world", reftype=O.mjOBJ_XBODY, refname=PREFIX + "trunk")
for j in joints:
  spec.add_sensor(type=S.mjSENS_JOINTPOS, objtype=O.mjOBJ_JOINT, objname=j)
for j in joints:
  spec.add_sensor(type=S.mjSENS_JOINTVEL, objtype=O.mjOBJ_JOINT, objname=j)

# The runner's input: velocimeter (3), gyro (3), the world's up axis in the trunk frame (3, the negated projected
# gravity), joint angles (n), joint rates (n), last action (n). The command is constant and folds into the bias.
sizes = {"base_lin_vel": 3, "base_ang_vel": 3, "projected_gravity": 3, "joint_pos": n, "joint_vel": n, "actions": n, "command": 3}
start, at = {}, 0
for t in info["obs_terms"]:
  start[t], at = at, at + sizes[t]
deflt = np.array(info["default_joint_pos"])
inputs = [(start["base_lin_vel"] + i, 1.0, 0.0) for i in range(3)]
inputs += [(start["base_ang_vel"] + i, 1.0, 0.0) for i in range(3)]
inputs += [(start["projected_gravity"] + i, -1.0, 0.0) for i in range(3)]
inputs += [(start["joint_pos"] + j, 1.0, -deflt[j]) for j in range(n)]
inputs += [(start["joint_vel"] + j, 1.0, 0.0) for j in range(n)]
inputs += [(start["actions"] + j, 1.0, 0.0) for j in range(n)]
arrays = P.fold(actor, inputs, {start["command"] + i: COMMAND[i] for i in range(3)})
arrays.update(decimation=[info["decimation"]], action_scale=info["action_scale"], action_offset=info["action_offset"])
P.add_numerics(spec, arrays)

model = spec.compile()
data = mujoco.MjData(model)
data.qpos[:3], data.qpos[3:7] = [*START, 1.0], [1, 0, 0, 0]
for j, name in enumerate(joints):
  data.qpos[model.jnt_qposadr[model.joint(name).id]] = deflt[j]
mujoco.mj_forward(model, data)
feet = [g for g in range(model.ngeom) if model.geom(g).name.endswith("_foot_collision")]
down, hit = np.array([0.0, 0.0, -1.0]), np.zeros(1, np.int32)
clear = min(mujoco.mj_ray(model, data, data.geom_xpos[g], down, None, 1, model.geom_bodyid[g], hit) - model.geom_size[g, 0] for g in feet)
qpos = data.qpos.copy()
qpos[2] -= clear - 0.001  # the lowest foot 1 mm above the ground
spec.add_key(name="init", qpos=qpos)
m = P.write(spec, out)
print(out, f"{out.stat().st_size / 1e6:.1f} MB", "nq", m.nq, "nu", m.nu, "nsensordata", m.nsensordata, "inputs", len(arrays["obs_mean"]), "terms", info["obs_terms"])
