#!/usr/bin/env python3
"""The Sharpa Wave hand circling two Baoding balls in its palm under a policy, as one MJCF.

sharpa_baoding.py POLICY.npz OUT.xml [RATE]   (POLICY: policies/weights; MJBENCH_VISUALS=1 for the meshed twin)

The task: two targets travel round a small circle in the palm, opposite each other, and each ball is
to stay on its own. Here the targets are a dial: a body on a hinge about the palm's normal at the circle's centre,
spun up by a velocity servo (torque-limited, so at the 3 rad/s2 of training) to the one commanded rate, RATE. The
policy reads where the dial is (a site's framepos in the palm's frame gives the targets' phase), how fast it turns,
the joints, and each ball's position and velocity in the palm's frame; the command folds into the first layer.

The policy's action moves each joint's target part of the way toward it (by SMOOTH a control step). The runner's ctrl
is the network's output, so the network carries the targets itself: 22 units in each hidden layer pass the last
target through (ELU is the identity above zero), and the output is (1 - SMOOTH) * last + SMOOTH * 0.4 * action.
"""

import os
import sys
from pathlib import Path

import mujoco
import numpy as np

import policy_scene as P
import sharpa_hand as H

RATE = 2.0  # rad/s, the targets' rate: a lap every 3.1 s
PHASE = np.pi / 2  # the dial's angle at the start: the first ball toward the fingers
NJ, ACTION_SCALE = 22, 0.4
# The task's constants: the hand's rest pose, the circle's centre (in the palm's frame, toward the thumb and along the
# fingers), its radius and the balls' height above the palm
REST = np.array([0.85, -0.12, 0.54, -0.12, 1.08, 0.6, 0, 0.6, 0.6, 0.6, 0, 0.6, 0.6, 0.6, 0, 0.6, 0.6, 0.13, 0.6, 0, 0.6, 0.6])
CENTRE = np.array([-0.004, 0.092])
ORBIT, HEIGHT = H.BALL_RADIUS + 0.001, H.BALL_RADIUS + 0.017
SPIN_UP = 3.0  # rad/s2
DIAL_INERTIA, DIAL_KV = 1e-4, 1e-3
PASS = 64.0  # the offset that keeps a passed-through target above zero, where ELU is the identity


def network(z, nobs, nact):
  """The actor: obs -> 128 -> 128 -> act, ELU, normalised as (obs - mean) / (sqrt(var) + 1e-5)."""
  theta, hidden, off, layers = z["theta"], int(z["hidden"]), 0, []
  for i, o in ((nobs, hidden), (hidden, hidden), (hidden, nact)):
    layers.append((theta[off : off + i * o].reshape(o, i).astype(np.float64), theta[off + i * o : off + i * o + o].astype(np.float64)))
    off += i * o + o
  return layers, z["mean"].astype(np.float64), np.sqrt(z["var"].astype(np.float64)) + 1e-5


def main():
  global RATE
  z, out = np.load(sys.argv[1]), Path(sys.argv[2])
  RATE = float(sys.argv[3]) if len(sys.argv) > 3 else RATE
  smooth = float(z["smooth"])
  spec = H.build_spec()
  # the policy's frame: the palm's, fixed in the world
  m0 = spec.compile()
  palm = m0.body(H.PALM_BODY).id
  base, rot = m0.body_pos[palm].copy(), np.zeros(9)
  mujoco.mju_quat2Mat(rot, m0.body_quat[palm])
  rot = rot.reshape(3, 3)
  assert m0.body_parentid[palm] == 0 and m0.nu == NJ

  for b in spec.bodies[1:]:  # every body's inertia as compiled, before the drawing (which carries some) goes
    k = m0.body(b.name).id
    b.mass, b.ipos, b.iquat, b.inertia = m0.body_mass[k], m0.body_ipos[k], m0.body_iquat[k], m0.body_inertia[k]
    b.explicitinertial = True
  if os.environ.get("MJBENCH_VISUALS"):
    visuals(spec)
  else:
    P.strip_visuals(spec)

  # the dial of targets
  dial = spec.body(H.PALM_BODY).add_body(name="targets", pos=[HEIGHT, *CENTRE])
  dial.add_joint(name="targets", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0])
  dial.mass, dial.ipos, dial.iquat, dial.inertia, dial.explicitinertial = 1e-3, [0, 0, 0], [1, 0, 0, 0], [DIAL_INERTIA] * 3, True
  dial.add_site(name="target0", pos=[0, ORBIT, 0], size=[0.003, 0, 0], group=5)
  dial.add_site(name="target1", pos=[0, -ORBIT, 0], size=[0.003, 0, 0], group=5)
  spin = spec.add_actuator(name="targets", target="targets", trntype=mujoco.mjtTrn.mjTRN_JOINT)
  spin.gaintype, spin.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
  spin.gainprm[0], spin.biasprm[:3] = DIAL_KV, [0, 0, -DIAL_KV]
  spin.forcelimited, spin.forcerange = True, [-SPIN_UP * DIAL_INERTIA, SPIN_UP * DIAL_INERTIA]

  S, O = mujoco.mjtSensor, mujoco.mjtObj
  joints = [m0.joint(j).name for j in range(NJ)]
  for j in joints:
    spec.add_sensor(type=S.mjSENS_JOINTPOS, objtype=O.mjOBJ_JOINT, objname=j)
  for j in joints:
    spec.add_sensor(type=S.mjSENS_JOINTVEL, objtype=O.mjOBJ_JOINT, objname=j)
  for i in range(2):
    for kind in (S.mjSENS_FRAMEPOS, S.mjSENS_FRAMELINVEL):
      spec.add_sensor(type=kind, objtype=O.mjOBJ_XBODY, objname=f"ball{i}", reftype=O.mjOBJ_XBODY, refname=H.PALM_BODY)
  spec.add_sensor(type=S.mjSENS_FRAMEPOS, objtype=O.mjOBJ_SITE, objname="target0", reftype=O.mjOBJ_XBODY, refname=H.PALM_BODY)
  spec.add_sensor(type=S.mjSENS_JOINTVEL, objtype=O.mjOBJ_JOINT, objname="targets")

  # The runner's input r: joint angles (22), rates (22), each ball's position and velocity in the palm's frame (6 + 6),
  # the first target's position there (3), the dial's rate (1), the last action (23). The policy's input:
  # angles less REST, rates, the joint targets, the balls about (HEIGHT, CENTRE), sin and cos of the phase, the
  # targets' rate and the command. inputs[j] = (policy input, a, c): policy = a * r_j + c; None: not read.
  inputs = [(j, 1.0, -REST[j]) for j in range(NJ)] + [(NJ + j, 1.0, 0.0) for j in range(NJ)]
  for i in range(2):
    inputs += [(3 * NJ + 6 * i + k, 1.0, -[HEIGHT, *CENTRE][k]) for k in range(3)]
    inputs += [(3 * NJ + 6 * i + 3 + k, 1.0, 0.0) for k in range(3)]
  at = 3 * NJ + 12
  inputs += [None, (at + 1, 1 / ORBIT, -CENTRE[0] / ORBIT), (at, 1 / ORBIT, -CENTRE[1] / ORBIT), (at + 2, 1.0, 0.0)]
  # the last action: the runner's output is the joint target (smoothed) or the raw action (smooth = 1)
  target_per_x = 1.0 if smooth < 1 else ACTION_SCALE
  inputs += [(2 * NJ + j, target_per_x, 0.0) for j in range(NJ)] + [None]
  constants = {at + 3: RATE}

  (w0, b0), (w1, b1), (w2, b2) = network(z, 3 * NJ + 16, NJ)[0]
  mean, sd = network(z, 3 * NJ + 16, NJ)[1:]
  assert sorted([i[0] for i in inputs if i] + list(constants)) == list(range(len(mean)))
  nin = len(inputs)
  W0, B0 = np.zeros((w0.shape[0], nin)), b0.copy()
  obs_mean, obs_scale = np.zeros(nin), np.zeros(nin)
  for j, x in enumerate(inputs):
    if x is None:
      continue
    i, a, c = x
    if j >= nin - NJ - 1:  # the last action is read as it is, its normalisation in the first layer
      obs_scale[j], W0[:, j], B0 = 1.0, w0[:, i] * a / sd[i], B0 + w0[:, i] * (c - mean[i]) / sd[i]
    else:
      obs_mean[j], obs_scale[j], W0[:, j] = (mean[i] - c) / a, a / sd[i], w0[:, i]
  for i, v in constants.items():
    B0 += w0[:, i] * (v - mean[i]) / sd[i]
  W1, B1, W2, B2 = w1, b1, ACTION_SCALE * smooth * w2, ACTION_SCALE * smooth * b2
  if smooth < 1:  # pass the last target through both hidden layers
    last = np.arange(nin - NJ - 1, nin - 1)
    E = np.zeros((NJ, nin))
    E[np.arange(NJ), last] = 1.0
    W0, B0 = np.vstack([W0, E]), np.concatenate([B0, np.full(NJ, PASS)])
    W1 = np.block([[w1, np.zeros((w1.shape[0], NJ))], [np.zeros((NJ, w1.shape[1])), np.eye(NJ)]])
    B1 = np.concatenate([b1, np.zeros(NJ)])
    W2 = np.hstack([W2, (1 - smooth) * np.eye(NJ)])
    B2 = B2 - (1 - smooth) * PASS
  W2, B2 = np.vstack([W2, np.zeros((1, W2.shape[1]))]), np.concatenate([B2, [0.0]])  # the dial's servo
  arrays = dict(obs_mean=obs_mean, obs_scale=obs_scale, w0=W0, b0=B0, w1=W1, b1=B1, w2=W2, b2=B2)
  arrays.update(decimation=[10], action_offset=[*REST, RATE], action_scale=[*(1.0 if smooth < 1 else ACTION_SCALE,) * NJ, 0.0])
  P.add_numerics(spec, arrays)

  # the start: the hand at rest, the balls on their targets 12 mm above where they rest, the dial still
  m = spec.compile()
  qpos = m.qpos0.copy()
  qpos[:NJ] = REST
  for i in range(2):
    a = PHASE + np.pi * i
    adr = m.jnt_qposadr[m.joint(f"ball{i}").id]
    qpos[adr : adr + 3] = base + rot @ [HEIGHT + 0.012, *(CENTRE + ORBIT * np.array([np.cos(a), np.sin(a)]))]
    qpos[adr + 3 : adr + 7] = [1, 0, 0, 0]
  qpos[m.jnt_qposadr[m.joint("targets").id]] = PHASE
  spec.add_key(name="init", qpos=qpos, ctrl=[*REST, RATE])
  m = P.write(spec, out)
  print(out, f"{out.stat().st_size / 1e6:.1f} MB", "nq", m.nq, "nu", m.nu, "nsensordata", m.nsensordata, "inputs", nin, "smooth", smooth)


def visuals(spec):
  """The meshed twin: Menagerie's drawing of the hand, balls that show their rolling. No floor: the hand is mounted in space, and a floor would only cast a shadow
  far below it."""
  used = {g.meshname for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH}
  for mesh in list(spec.meshes):
    if mesh.name not in used:
      spec.delete(mesh)
  for mat in spec.materials:  # Menagerie's fingertip pads are bright green; the real hand's are dark rubber
    if mat.name == "green":
      mat.rgba = [0.16, 0.16, 0.18, 1]
  for i, colour in enumerate(H.BALL_COLOURS):
    tex = spec.add_texture(name=f"ball{i}", type=mujoco.mjtTexture.mjTEXTURE_CUBE, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=colour[:3], rgb2=[0.55 + 0.45 * c for c in colour[:3]], width=128, height=128)
    spec.add_material(name=f"ball{i}", textures=["", tex.name], specular=0.5, shininess=0.6)
    spec.geom(f"ball{i}").material = f"ball{i}"
  spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080


if __name__ == "__main__":
  main()
