#!/usr/bin/env python3
"""MS-Human walking a LAFAN1 clip, its muscles driven by an mjlab tracking policy through a stretch reflex, as one MJCF.

ms_human_walk.py CHECKPOINT.pt OUT.xml

The model, motion and reflex are policies/ms_human_track.py's; the floor and options are what mjlab trained on.
"""

import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

import policy_scene as P

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "policies"))
import ms_human_track as T  # noqa: E402

ckpt, out = sys.argv[1], Path(sys.argv[2])
actor = {k: v.numpy() for k, v in torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"].items()}
motion = np.load(T.MOTION)
tendons, _, gain = T.reflex_constants()

spec = T.floating_spec()
P.strip_visuals(spec)
for x in (*spec.materials, *spec.textures):  # the menagerie's table, on no geom: the scene must need no files
  if x.name in ("tablecube", "marblecube"):
    spec.delete(x)
if os.environ.get("MJBENCH_VISUALS"):  # the drawn twin: the bones themselves, not their hulls and collision capsules
  bones = {g.name: g for g in mujoco.MjSpec.from_file(str(T.H.MENAGERIE / "MS-Human-700.xml")).geoms}
  for g in spec.geoms:
    if g.meshname.endswith("_hull"):
      b = bones[g.name]
      g.meshname, g.pos, g.quat = b.meshname, b.pos, b.quat
    elif "_skin" in g.name:
      g.rgba[3] = 0
o = spec.option
o.timestep, o.integrator, o.iterations, o.ls_iterations, o.ccd_iterations = (
  T.H.TIMESTEP, mujoco.mjtIntegrator.mjINT_EULER, T.H.OPTION["iterations"], T.H.OPTION["ls_iterations"], 35)
spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01], friction=[1, 0.005, 0.0001])

anchor = spec.compile().body(T.ANCHOR).id - 1  # the motion's bodies exclude the world
ref_p, ref_r = motion["body_pos_w"][:, anchor], motion["body_quat_w"][:, anchor]
spec.worldbody.add_body(name="reference", mocap=True, pos=ref_p[1], quat=ref_r[1])
for s in list(spec.sensors):
  spec.delete(s)
S, O = mujoco.mjtSensor, mujoco.mjtObj
for kind in (S.mjSENS_FRAMEPOS, S.mjSENS_FRAMEXAXIS, S.mjSENS_FRAMEYAXIS):
  spec.add_sensor(type=kind, objtype=O.mjOBJ_XBODY, objname="reference", reftype=O.mjOBJ_XBODY, refname=T.ANCHOR)
spec.add_sensor(type=S.mjSENS_VELOCIMETER, objtype=O.mjOBJ_SITE, objname="imu")
spec.add_sensor(type=S.mjSENS_GYRO, objtype=O.mjOBJ_SITE, objname="imu")
m = spec.compile()
joints = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
for kind in (S.mjSENS_JOINTPOS, S.mjSENS_JOINTVEL):
  for j in joints:
    spec.add_sensor(type=kind, objtype=O.mjOBJ_JOINT, objname=j)

# mjlab's actor input, as for the G1 (scenes/g1_walk.py): motion command (2n), anchor position (3), anchor orientation
# as rotation columns 0 and 1 interleaved by row (6), base linear and angular velocity (6), joint angles from the clip's
# first frame (n), joint rates (n), last action (na).
n, na, deflt = len(joints), len(tendons), motion["joint_pos"][0]
inputs = [(i, 1.0, 0.0) for i in range(2 * n)]
inputs += [(2 * n + i, 1.0, 0.0) for i in range(3)]
inputs += [(2 * n + 3 + 2 * r + col, 1.0, 0.0) for col in (0, 1) for r in range(3)]
inputs += [(2 * n + 9 + i, 1.0, 0.0) for i in range(6)]
inputs += [(2 * n + 15 + j, 1.0, -deflt[j]) for j in range(n)]
inputs += [(3 * n + 15 + j, 1.0, 0.0) for j in range(n)]
inputs += [(4 * n + 15 + j, 1.0, 0.0) for j in range(na)]
arrays = P.fold(actor, inputs)
arrays.update(
  decimation=[T.H.DECIMATION], action_actuator=[list(m.actuator_trnid[:, 0]).index(m.tendon(t).id) for t in tendons],
  action_scale=np.full(na, -0.25), action_offset=np.zeros(na),
  reflex_gain=gain, reflex_damp=gain * T.REFLEX_DAMP,
  ref_joint_pos=motion["joint_pos"], ref_joint_vel=motion["joint_vel"], ref_anchor_pos=ref_p, ref_anchor_quat=ref_r,
)
P.add_numerics(spec, arrays)

# The clip's first frame, as mjlab resets to it: free joint at the pelvis (angular rate in its own frame).
q = np.concatenate([motion["body_pos_w"][0, 0], motion["body_quat_w"][0, 0], deflt])
R = np.zeros(9); mujoco.mju_quat2Mat(R, motion["body_quat_w"][0, 0])
w = R.reshape(3, 3).T @ motion["body_ang_vel_w"][0, 0]
v = np.concatenate([motion["body_lin_vel_w"][0, 0], w, motion["joint_vel"][0]])
spec.add_key(name="init", qpos=q, qvel=v, mpos=ref_p[1], mquat=ref_r[1])
m = P.write(spec, out)
print(out, f"{out.stat().st_size / 1e6:.1f} MB", "nu", m.nu, "actions", na, "nsensordata", m.nsensordata, "inputs", len(arrays["obs_mean"]))
