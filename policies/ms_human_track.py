#!/usr/bin/env python3
"""MS-Human-700 (700 muscles) walking from mocap: mjlab's motion tracking (BeyondMimic) on the full body.

ms_human_track.py [mjlab train arguments...]

The model is ms_human_model's body with its 6-joint root (3 slides, 3 hinges, all unactuated) as one free joint, which
is the same physics and is what mjlab's tracking resets. The motion is a LAFAN1 walk retargeted onto MS-Human
(scenes/ms_human_retarget.py), resampled to the 50 Hz control rate. Actions are target lengths for a stretch reflex in each
muscle (see MuscleReflexAction). No sim2real extras: no observation noise, encoder bias, friction randomisation or pushes.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scripts import train
from mjlab.sim import MujocoCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ms_human_model as H  # noqa: E402

TASK = "Mjlab-Tracking-MS-Human"
ROOT_JOINTS = ("pelvis_tz", "pelvis_ty", "pelvis_tx", "pelvis_tilt", "pelvis_list", "pelvis_rotation")
CACHE = Path(__file__).resolve().parent.parent / ".cache"
RETARGETED = CACHE / "ms_human_walk.npz"
MOTION = CACHE / "ms_human_walk_motion.npz"
FPS = 1.0 / (H.TIMESTEP * H.DECIMATION)
ANCHOR = "thoracic7"
BODIES = ("pelvis", "femur_l", "tibia_l", "calcn_l", "femur_r", "tibia_r", "calcn_r", ANCHOR,
          "humerus_l", "ulna_l", "hand_l", "humerus_r", "ulna_r", "hand_r")
# Episodes end when a foot leaves its reference (vertically), not a hand: a light arm under exploration
# noise floats up within 0.6 s, which would end every episode before the walk is seen. Hands still count in the reward.
ENDS = ("calcn_l", "calcn_r")
# Actions drive a stretch reflex, the muscle analogue of mjlab's PD actuators: ctrl = -0.25 a + k (L - L0) + d dL/dt,
# clamped to [0, 1]. The gain k makes REFLEX_RAD of rotation of the joints a muscle crosses a quarter of its force, as
# mjlab's action scale (0.25 x effort / stiffness) does for a joint; d keeps the G1's ratio to k (2 zeta / omega, zeta 2
# at 10 Hz).
REFLEX_RAD = 0.15
REFLEX_DAMP = 2 * 2.0 / (2 * np.pi * 10)


def reflex_constants():
  """Each muscle that moves a joint, at the clip's first frame: its tendon's name, length L0 and gain k (per metre).
  Muscles between bones the model welds together (intercostals, multifidus) have no moment arm and are left out."""
  m = floating_spec().compile(); d = mujoco.MjData(m); z = np.load(MOTION)
  d.qpos[:3], d.qpos[3:7], d.qpos[7:] = z["body_pos_w"][0, 0], z["body_quat_w"][0, 0], z["joint_pos"][0]
  mujoco.mj_forward(m, d)
  J = np.zeros((m.ntendon, m.nv))
  mujoco.mju_sparse2dense(J, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
  tid = m.actuator_trnid[:, 0]
  arm = np.linalg.norm(J[tid, 6:], axis=1)
  on = arm > 1e-6
  return [m.tendon(t).name for t in tid[on]], d.ten_length[tid[on]].copy(), 0.25 / (REFLEX_RAD * arm[on])


@dataclass(kw_only=True)
class MuscleReflexActionCfg(BaseActionCfg):
  def build(self, env):
    return MuscleReflexAction(self, env)


class MuscleReflexAction(BaseAction):
  """Each physics step: ctrl = clamp(-0.25 a + k (L - L0) + k REFLEX_DAMP dL/dt, 0, 1), as runner/policy.h does."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    names, L0, k = reflex_constants()
    assert names == list(self._target_names), "action order must match reflex_constants()"
    self._L0, self._k = (torch.tensor(x, device=self.device, dtype=torch.float32) for x in (L0, k))

  def apply_actions(self):
    L, v = (x[:, self._target_ids] for x in (self._entity.data.tendon_len, self._entity.data.tendon_vel))
    act = -0.25 * self._raw_actions + self._k * (L - self._L0 + REFLEX_DAMP * v)
    self._entity.set_tendon_effort_target(act.clamp(0.0, 1.0), tendon_ids=self._target_ids)


def floating_spec() -> mujoco.MjSpec:
  """The body with a free root, and an IMU on the pelvis (velocimeter and gyro, as mjlab's tracking observes)."""
  spec = H.body_spec()
  pelvis = spec.body("pelvis")
  for j in list(pelvis.joints):
    spec.delete(j)
  pelvis.add_freejoint(name="root")
  for k in list(spec.keys):
    spec.delete(k)
  pelvis.add_site(name="imu", size=[0.01], group=4)
  spec.add_sensor(name="imu_lin_vel", type=mujoco.mjtSensor.mjSENS_VELOCIMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
  spec.add_sensor(name="imu_ang_vel", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
  return spec


def make_motion() -> None:
  """The retargeted clip (root as 6 joints, 30 fps) as mjlab's motion file for the free-root model, at the control rate:
  joint positions and velocities, and every body's world pose and velocity."""
  src = np.load(RETARGETED)
  q6 = src["qpos"]
  m6 = mujoco.MjModel.from_xml_path(str(H.MENAGERIE / "MS-Human-700.xml")); d6 = mujoco.MjData(m6)
  sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scenes"))
  from ms_human_retarget import Couplings
  COUPLINGS = Couplings(m6)
  mf = floating_spec().compile(); df = mujoco.MjData(mf)
  t_src = np.arange(len(q6)) / float(src["fps"])
  t = np.arange(0, t_src[-1], 1 / FPS)
  qf = np.zeros((len(t), mf.nq))
  for k, tk in enumerate(t):  # interpolate the source in joint space, then express its pelvis pose as the free joint
    i = min(int(tk * src["fps"]), len(q6) - 2); a = tk * src["fps"] - i
    d6.qpos[:] = (1 - a) * q6[i] + a * q6[i + 1]
    COUPLINGS.apply(m6, d6.qpos)  # interpolation bends the polynomial couplings; put them back
    mujoco.mj_kinematics(m6, d6)
    p = m6.body("pelvis").id
    qf[k, :3], qf[k, 3:7] = d6.xpos[p], d6.xquat[p]
    for j in range(mf.njnt):
      if mf.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
        qf[k, mf.jnt_qposadr[j]] = d6.qpos[m6.jnt_qposadr[m6.joint(mf.joint(j).name).id]]
  nb = mf.nbody - 1
  pos, quat = np.zeros((len(t), nb, 3)), np.zeros((len(t), nb, 4))
  for k in range(len(t)):
    df.qpos[:] = qf[k]; mujoco.mj_kinematics(mf, df)
    pos[k], quat[k] = df.xpos[1:], df.xquat[1:]
  dt = 1 / FPS
  lin = np.gradient(pos, dt, axis=0)
  ang = np.zeros_like(pos)  # world angular velocity from successive orientations
  for k in range(len(t) - 1):
    for b in range(nb):
      dq = np.zeros(4); qi = np.zeros(4)
      mujoco.mju_negQuat(qi, quat[k, b]); mujoco.mju_mulQuat(dq, quat[k + 1, b], qi)
      v = np.zeros(3); mujoco.mju_quat2Vel(v, dq, dt); ang[k, b] = v
  ang[-1] = ang[-2]
  hinge = [mf.jnt_qposadr[j] for j in range(mf.njnt) if mf.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
  jp = qf[:, hinge]
  np.savez(MOTION, fps=np.array([FPS]), joint_pos=jp, joint_vel=np.gradient(jp, dt, axis=0), body_pos_w=pos,
           body_quat_w=quat, body_lin_vel_w=lin, body_ang_vel_w=ang)
  print(f"{MOTION}: {len(t)} frames at {FPS:.0f} Hz, {nb} bodies, {len(hinge)} joints")


def cfg(play: bool = False):
  if not MOTION.exists():
    make_motion()
  c = make_tracking_env_cfg()
  m = floating_spec().compile()
  start = np.load(MOTION)["joint_pos"][0]
  names = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
  c.scene.entities = {"robot": EntityCfg(
    spec_fn=floating_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0, 0, 1.0), joint_pos=dict(zip(names, map(float, start), strict=True))),
    articulation=EntityArticulationInfoCfg(
      actuators=(XmlActuatorCfg(target_names_expr=(".*",), transmission_type=TransmissionType.TENDON),)),
  )}
  c.scene.sensors = ()
  c.rewards.pop("self_collisions", None)
  c.rewards.pop("joint_limit", None)  # a hardware guard; nothing here to protect
  c.rewards["action_rate_l2"].weight = -0.1 * 29 / len(reflex_constants()[0])  # the G1's weight, per muscle
  c.actions = {"muscles": MuscleReflexActionCfg(entity_name="robot", actuator_names=reflex_constants()[0],
                                               transmission_type=TransmissionType.TENDON, preserve_order=True)}
  motion = c.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  motion.motion_file, motion.anchor_body_name, motion.body_names = str(MOTION), ANCHOR, BODIES
  motion.joint_position_range = (0.0, 0.0)  # per-joint reset noise would break the 42 couplings
  motion.pose_range, motion.velocity_range = {}, {}  # no root kick or tilt at reset: hardware robustness, not needed here
  for k in ("push_robot", "encoder_bias", "foot_friction"):
    c.events.pop(k, None)
  c.events["base_com"].params["asset_cfg"].body_names = (ANCHOR,)
  c.events.pop("base_com", None)
  c.terminations["ee_body_pos"].params["body_names"] = ENDS
  for g in ("actor", "critic"):
    c.observations[g] = ObservationGroupCfg(terms={k: v for k, v in c.observations[g].terms.items()},
                                            concatenate_terms=True, enable_corruption=False)
    for term in c.observations[g].terms.values():
      term.noise = None
  # The model's own integrator (Euler) and ccd setting: mjlab's default, implicitfast, differentiates all 700 muscle
  # forces every step (1.5x the cost) and is not what the model or the benchmark scene uses.
  c.sim = H.quiet_sim_cfg()(nconmax=60, njmax=400, mujoco=MujocoCfg(
    timestep=H.TIMESTEP, iterations=H.OPTION["iterations"], ls_iterations=H.OPTION["ls_iterations"],
    integrator="euler", ccd_iterations=35))
  c.decimation = H.DECIMATION
  c.viewer.body_name = ANCHOR
  if play:
    c.episode_length_s = int(1e9)
    motion.pose_range, motion.velocity_range, motion.sampling_mode = {}, {}, "start"
  return c


def rl_cfg() -> RslRlOnPolicyRunnerCfg:
  """mjlab's G1 tracking PPO, the actor widened for the muscles. The KL target and the entropy bonus are sums over
  action dimensions, so both are scaled from the G1's 29 to the muscles' count (unscaled, the learning rate sits at its
  floor and the entropy bonus outbids the reward)."""
  n = len(reflex_constants()[0])
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(hidden_dims=(512, 256, 256), activation="elu", obs_normalization=True,
                        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 256), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.005 * 29 / n, num_learning_epochs=5,
      num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive", gamma=0.99, lam=0.95,
      desired_kl=0.01 * n / 29, max_grad_norm=1.0),
    experiment_name="ms_human_track", save_interval=100, num_steps_per_env=24, max_iterations=4000,
  )


register_mjlab_task(task_id=TASK, env_cfg=cfg(), play_env_cfg=cfg(play=True), rl_cfg=rl_cfg(),
                    runner_cls=MotionTrackingOnPolicyRunner)

_run_train = train.run_train


def run_train(*args, **kwargs):
  """mjlab's run_train from this module, so a multi-GPU worker that unpickles it imports the module and with it the
  task's registration (mjlab only discovers the tasks in its own package)."""
  return _run_train(*args, **kwargs)


def main(argv):
  train.run_train = run_train
  sys.argv = [sys.argv[0], TASK, *argv]
  train.main()


if __name__ == "__main__":
  main(sys.argv[1:])
