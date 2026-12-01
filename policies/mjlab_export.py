#!/usr/bin/env python3
"""Export an mjlab task's scene, actor and a short trace: mjlab_export.py TASK CHECKPOINT OUT_DIR [MOTION.npz]"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK, ckpt, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
motion = sys.argv[4] if len(sys.argv) > 4 else None
out.mkdir(parents=True, exist_ok=True)
if TASK.startswith("Mjlab-Velocity-Mjbench"):
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  import go1_rough  # noqa: F401  (registers the task)
env_cfg, agent_cfg = load_env_cfg(TASK, play=True), load_rl_cfg(TASK)
if motion:
  env_cfg.commands["motion"].motion_file = motion
env_cfg.scene.num_envs = 1
env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(wrapped, asdict(agent_cfg), device="cuda:0")
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

mujoco.mj_saveModel(env.sim.mj_model, str(out / "model.mjb"))
spec = env.scene.spec.copy()
o = env.sim.mj_model.opt
spec.option.timestep, spec.option.iterations, spec.option.ls_iterations = o.timestep, o.iterations, o.ls_iterations
spec.option.integrator, spec.option.cone, spec.option.impratio, spec.option.solver = o.integrator, o.cone, o.impratio, o.solver
spec.option.tolerance, spec.option.ls_tolerance = o.tolerance, o.ls_tolerance
(out / "scene.xml").write_text(spec.to_xml())
robot = env.scene["robot"]
obs = wrapped.get_observations()
rec = {"qpos": [], "qvel": [], "obs": [], "action": []}
with torch.no_grad():
  for _ in range(20):
    a = policy(obs)
    rec["qpos"].append(env.sim.data.qpos[0].cpu().numpy().tolist())
    rec["qvel"].append(env.sim.data.qvel[0].cpu().numpy().tolist())
    rec["obs"].append(obs["actor"][0].cpu().numpy().tolist() if hasattr(obs, "keys") else obs[0].cpu().numpy().tolist())
    rec["action"].append(a[0].cpu().numpy().tolist())
    obs, _, _, _ = wrapped.step(a)
def per_joint(x):
  return (torch.as_tensor(x).expand(1, len(robot.joint_names))[0] if torch.as_tensor(x).dim() < 2 else x[0]).cpu().numpy().tolist()


info = {
  "joint_names": list(robot.joint_names),
  "body_names": list(robot.body_names),
  "step_dt": env.step_dt,
  "decimation": env_cfg.decimation,
  "obs_terms": list(env.observation_manager.active_terms["actor"]),
  "actuator_names": [env.sim.mj_model.actuator(i).name for i in range(env.sim.mj_model.nu)],
  "default_joint_pos": robot.data.default_joint_pos[0].cpu().numpy().tolist(),
  "action_scale": per_joint(env.action_manager.get_term("joint_pos")._scale),
  "action_offset": per_joint(env.action_manager.get_term("joint_pos")._offset),
}
json.dump(info, open(out / "info.json", "w"), indent=1)
json.dump(rec, open(out / "trace.json", "w"))
sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
np.savez(out / "actor.npz", **{k: v.numpy() for k, v in sd.items()})
print("saved", out, "nq", env.sim.mj_model.nq, "nu", env.sim.mj_model.nu, "timestep", env.sim.mj_model.opt.timestep)
