"""Write a self-contained policy scene: one MJCF holding the model, the mjlab policy and everything it reads."""

import os
import tempfile
from pathlib import Path

import mujoco
import numpy as np


def strip_visuals(spec: mujoco.MjSpec) -> None:
  """Drop mesh geoms that collide with nothing (every body keeps its explicit inertia), then unused meshes.

  With MJBENCH_VISUALS set the meshes stay, by absolute path: the meshed twin site/render.py draws the run on. Its
  value, if not "1", is the mesh directory (an mjlab export names meshes it loaded from mjlab's asset zoo)."""
  if v := os.environ.get("MJBENCH_VISUALS"):
    base = Path(spec.modelfiledir).resolve()
    spec.meshdir = v if v != "1" else str(base / spec.meshdir)
    spec.texturedir = str(base / spec.texturedir)
    return
  for g in list(spec.geoms):
    if g.type == mujoco.mjtGeom.mjGEOM_MESH and not (g.contype or g.conaffinity):
      spec.delete(g)
  used = {g.meshname for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH}
  for mesh in list(spec.meshes):
    if mesh.name not in used:
      spec.delete(mesh)
  if filed := sorted(m.name for m in spec.meshes if m.file):  # meshes written inline (vertices) are fine
    raise ValueError(f"colliding mesh geoms remain: {filed}")
  spec.meshdir = spec.texturedir = ""


def order_actuators(spec: mujoco.MjSpec, joints: list[str]) -> None:
  """Re-add the actuators so that actuator i drives joints[i]."""
  by_joint = {a.target: a for a in spec.actuators}
  saved = []
  for j in joints:
    a = by_joint[j]
    saved.append(dict(name=a.name, target=a.target, gaintype=a.gaintype, biastype=a.biastype, dyntype=a.dyntype,
                      gainprm=a.gainprm.copy(), biasprm=a.biasprm.copy(), dynprm=a.dynprm.copy(),
                      forcerange=a.forcerange.copy(), ctrlrange=a.ctrlrange.copy(), gear=a.gear.copy(),
                      forcelimited=a.forcelimited, ctrllimited=a.ctrllimited))
  for a in list(spec.actuators):
    spec.delete(a)
  for s in saved:
    a = spec.add_actuator(name=s["name"], target=s["target"], trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.gaintype, a.biastype, a.dyntype = s["gaintype"], s["biastype"], s["dyntype"]
    a.gainprm, a.biasprm, a.dynprm = s["gainprm"], s["biasprm"], s["dynprm"]
    a.forcerange, a.ctrlrange, a.gear = s["forcerange"], s["ctrlrange"], s["gear"]
    a.forcelimited, a.ctrllimited = s["forcelimited"], s["ctrllimited"]


def fold(actor: dict, inputs: list[tuple[int, float, float]], constants: dict[int, float] | None = None) -> dict:
  """The rsl_rl actor (obs_normalizer._mean/_std, mlp.{i}.weight/bias) rewritten for the runner's inputs.

  inputs[j] = (i, a, c): the runner's input j is the policy's input i as policy_i = a * input_j + c.
  constants: policy inputs that never change, folded into the first bias."""
  mean = np.asarray(actor["obs_normalizer._mean"], np.float64).reshape(-1)
  scale = 1.0 / (np.asarray(actor["obs_normalizer._std"], np.float64).reshape(-1) + 1e-2)
  layers = sorted({int(k.split(".")[1]) for k in actor if k.startswith("mlp.") and k.endswith(".weight")})
  w = [np.asarray(actor[f"mlp.{l}.weight"], np.float64) for l in layers]
  b = [np.asarray(actor[f"mlp.{l}.bias"], np.float64) for l in layers]
  constants = constants or {}
  used = sorted([i for i, _, _ in inputs] + list(constants))
  if used != list(range(len(mean))):
    raise ValueError("every policy input must be fed exactly once")
  for i, v in constants.items():
    b[0] = b[0] + w[0][:, i] * (v - mean[i]) * scale[i]
  idx = [i for i, _, _ in inputs]
  a = np.array([x for _, x, _ in inputs])
  c = np.array([x for _, _, x in inputs])
  out = {"obs_mean": (mean[idx] - c) / a, "obs_scale": a * scale[idx], "w0": w[0][:, idx].reshape(-1), "b0": b[0]}
  for k in range(1, len(w)):
    out[f"w{k}"], out[f"b{k}"] = w[k].reshape(-1), b[k]
  return out


CHUNK = 500  # MuJoCo's MJCF reader took at most 500 values per numeric before November 2026


def add_numerics(spec: mujoco.MjSpec, arrays: dict) -> None:
  """Each array as a numeric, or as numerics name.0, name.1, ... of at most CHUNK values."""
  for name, data in arrays.items():
    flat = np.asarray(data, np.float64).reshape(-1)
    if len(flat) <= CHUNK:
      spec.add_numeric(name=name, data=flat.tolist())
      continue
    for k, start in enumerate(range(0, len(flat), CHUNK)):
      spec.add_numeric(name=f"{name}.{k}", data=flat[start : start + CHUNK].tolist())


def write(spec: mujoco.MjSpec, out: Path) -> mujoco.MjModel:
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(spec.to_xml())
  with tempfile.TemporaryDirectory() as tmp:  # loads with nothing else around it
    alone = Path(tmp) / out.name
    alone.write_text(out.read_text())
    return mujoco.MjModel.from_xml_path(str(alone))
