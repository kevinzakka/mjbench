#!/usr/bin/env python3
"""The G1 with pushrod ankles walking a mocap clip under an mjlab tracking policy, as one MJCF.

g1_walk.py PUSHROD.xml MJLAB_EXPORT_DIR MOTION.npz OUT.xml
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

import policy_scene as P

pushrod, export, motion, out = Path(sys.argv[1]), Path(sys.argv[2]), np.load(sys.argv[3]), Path(sys.argv[4])
info = json.load(open(export / "info.json"))
actor = dict(np.load(export / "actor.npz"))
joints = info["joint_names"]
n = len(joints)
torso = info["body_names"].index("torso_link")
ref_p, ref_r = motion["body_pos_w"][:, torso], motion["body_quat_w"][:, torso]

spec = mujoco.MjSpec.from_file(str(pushrod))
# The closed ankle opens under implicitfast at mjlab's 5 ms; at 1 ms it holds. (discrete holds at 5 ms but only
# exists in MuJoCo from September 2026.)
CONTROL_DT, TIMESTEP = 0.02, 0.001
spec.option.integrator, spec.option.timestep = mujoco.mjtIntegrator.mjINT_IMPLICITFAST, TIMESTEP
P.strip_visuals(spec)
P.order_actuators(spec, joints)
for s in list(spec.sensors):
  spec.delete(s)
spec.worldbody.add_body(name="reference", mocap=True, pos=ref_p[1], quat=ref_r[1])

S, O = mujoco.mjtSensor, mujoco.mjtObj
for kind in (S.mjSENS_FRAMEPOS, S.mjSENS_FRAMEXAXIS, S.mjSENS_FRAMEYAXIS):
  spec.add_sensor(type=kind, objtype=O.mjOBJ_XBODY, objname="reference", reftype=O.mjOBJ_XBODY, refname="torso_link")
spec.add_sensor(type=S.mjSENS_VELOCIMETER, objtype=O.mjOBJ_SITE, objname="imu_in_pelvis")
spec.add_sensor(type=S.mjSENS_GYRO, objtype=O.mjOBJ_SITE, objname="imu_in_pelvis")
for j in joints:
  spec.add_sensor(type=S.mjSENS_JOINTPOS, objtype=O.mjOBJ_JOINT, objname=j)
for j in joints:
  spec.add_sensor(type=S.mjSENS_JOINTVEL, objtype=O.mjOBJ_JOINT, objname=j)

# mjlab's actor input: motion command (2n), anchor position (3), anchor orientation as rotation columns 0 and 1
# interleaved by row (6), base linear and angular velocity (3 + 3), joint angles from the default (n), joint rates (n),
# last action (n). The runner's: clip row (2n), then the sensors above in order, then the last action.
deflt = np.array(info["default_joint_pos"])
inputs = [(i, 1.0, 0.0) for i in range(2 * n)]
inputs += [(2 * n + i, 1.0, 0.0) for i in range(3)]
inputs += [(2 * n + 3 + 2 * r + col, 1.0, 0.0) for col in (0, 1) for r in range(3)]
inputs += [(2 * n + 9 + i, 1.0, 0.0) for i in range(6)]
inputs += [(2 * n + 15 + j, 1.0, -deflt[j]) for j in range(n)]
inputs += [(3 * n + 15 + j, 1.0, 0.0) for j in range(n)]
inputs += [(4 * n + 15 + j, 1.0, 0.0) for j in range(n)]
arrays = P.fold(actor, inputs)
arrays.update(
  decimation=[round(CONTROL_DT / TIMESTEP)], action_scale=info["action_scale"], action_offset=info["action_offset"],
  ref_joint_pos=motion["joint_pos"], ref_joint_vel=motion["joint_vel"], ref_anchor_pos=ref_p, ref_anchor_quat=ref_r,
)
P.add_numerics(spec, arrays)
key = spec.key("init")
key.mpos, key.mquat = ref_p[1], ref_r[1]
model = spec.compile()  # start with the lowest sole 1 mm above the floor
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("init").id)
mujoco.mj_kinematics(model, data)
soles = [g for g in range(model.ngeom) if "_foot" in (model.geom(g).name or "") and model.geom_contype[g]]
low = min(data.geom_xpos[g][2] - abs(data.geom_xmat[g][8]) * model.geom_size[g, 1] - model.geom_size[g, 0] for g in soles)
qpos = list(key.qpos)
qpos[2] += 0.001 - low
key.qpos = qpos
spec.comment = ""
m = P.write(spec, out)
print(out, f"{out.stat().st_size / 1e6:.1f} MB", "nq", m.nq, "nu", m.nu, "neq", m.neq, "nsensordata", m.nsensordata, "nmocap", m.nmocap, "inputs", len(arrays["obs_mean"]))
