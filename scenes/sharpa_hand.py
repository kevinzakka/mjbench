"""The Sharpa Wave right hand palm up with two Baoding balls, from mjbench's own Menagerie checkout: the model its
policy was trained on.

Every collision shape is a capsule: Menagerie's fingers are capsules already, and the palm's 32 convex meshes, the
pinky metacarpal's mesh and the five knuckle cylinders are replaced by capsules fitted to them. The hand touches the balls and its fingers touch each other; the palm touches only the balls.
"""

from pathlib import Path

import mujoco
import numpy as np

MENAGERIE = Path(__file__).resolve().parent.parent / ".cache" / "menagerie"
TIMESTEP, TILT = 0.002, 8.0  # the palm tipped this many degrees toward the fingertips
# In the hand's frame the fingers run along z, the palm faces +x and the thumb is at +y. Each palm capsule runs
# along z under the inner surface: (y, z from, z to, surface x at the near end, at the far end).
PALM_RADIUS = 0.020
PALM = (
  (-0.0300, 0.0080, 0.0270, 0.0160, 0.0227),
  (-0.0150, 0.0040, 0.0760, 0.0243, 0.0199),
  (0.0000, 0.0040, 0.0810, 0.0239, 0.0183),
  (0.0150, 0.0040, 0.0820, 0.0219, 0.0185),
  (0.0300, 0.0420, 0.0810, 0.0150, 0.0210),
)
PINKY = (0.0115, (0.0017, -0.0072, 0.0509), (0.0014, -0.0072, 0.0159))  # radius and ends, pinky metacarpal frame
BALL_RADIUS, BALL_MASS = 0.022, 0.1
BALL_COLOURS = ([0.85, 0.2, 0.2, 1], [0.2, 0.35, 0.85, 1])
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
PALM_BODY = "right_hand_C_MC"


def approximate(spec):
  capsule = dict(type=mujoco.mjtGeom.mjGEOM_CAPSULE, group=3, density=0, rgba=[0.2, 0.6, 0.2, 0.25])
  for geom in list(spec.geoms):
    if geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.contype:
      spec.delete(geom)
  for i, (y, z0, z1, x0, x1) in enumerate(PALM):
    spec.body(PALM_BODY).add_geom(name=f"palm_capsule{i}", size=[PALM_RADIUS, 0, 0],
                                  fromto=[x0 - PALM_RADIUS, y, z0, x1 - PALM_RADIUS, y, z1], **capsule)
  spec.body("right_pinky_MC").add_geom(name="pinky_MC_capsule", size=[PINKY[0], 0, 0], fromto=[*PINKY[1], *PINKY[2]], **capsule)
  for geom in list(spec.geoms):
    if geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER:  # same radius; a capsule's half-length is between its cap centres
      geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
      geom.size = [geom.size[0], max(geom.size[1] - geom.size[0], 0.0005), 0]


def build_spec(menagerie=MENAGERIE):
  hand = mujoco.MjSpec.from_file(str(Path(menagerie) / "sharpa_wave" / "right_hand.xml"))
  approximate(hand)
  folder = Path(menagerie).resolve() / "sharpa_wave" / hand.meshdir
  for mesh in hand.meshes:  # by absolute path: a spec attached with no prefix writes no meshdir
    mesh.file = str(folder / mesh.file)
  hand.meshdir = ""
  for joint in hand.joints:
    joint.frictionloss = 0.0  # none in training
  for geom in hand.geoms:
    if not geom.contype:
      continue
    geom.contype, geom.conaffinity = 1, 2  # the hand touches what it holds
    digit = next((k for k, f in enumerate(DIGITS) if f in geom.name), None)
    if digit is not None and "VL" not in geom.name and "pinky_MC" not in geom.name:
      # each digit's segments past the knuckle touch every other digit's, never their own
      geom.contype, geom.conaffinity = 1 | 4 << digit, 2 | (0b11111 ^ 1 << digit) << 2
  spec = mujoco.MjSpec()
  spec.modelname = "sharpa_baoding"
  spec.option.timestep, spec.option.integrator = TIMESTEP, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone, spec.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0
  # palm up: the hand's +x (out of the palm) to the world's +z, fingers along the world's +x; then tipped about y
  half, upright, quat = np.radians(TILT) / 2, [0, np.sqrt(0.5), 0, np.sqrt(0.5)], np.zeros(4)
  mujoco.mju_mulQuat(quat, np.array([np.cos(half), 0, np.sin(half), 0]), np.array(upright))
  mount = spec.worldbody.add_frame(pos=[0, 0, 0.1], quat=quat)
  spec.attach(hand, frame=mount, prefix="")
  for i in range(2):  # they touch the hand and each other
    ball = spec.worldbody.add_body(name=f"ball{i}", pos=[0.08, 0.04 * (i - 0.5), 0.2])
    ball.add_freejoint(name=f"ball{i}")
    ball.add_geom(name=f"ball{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_RADIUS, 0, 0], mass=BALL_MASS,
                  rgba=BALL_COLOURS[i], contype=2, conaffinity=3, priority=1)
  return spec
