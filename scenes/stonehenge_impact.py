#!/usr/bin/env python3
"""Stonehenge from the moment the wrecking ball arrives: MuJoCo's model, started from its own state 0.1 s before
the first ball-stone contact (a "test" keyframe, which testspeed starts from), so the timed run is the impact and the
settling rather than four seconds of a swinging pendulum.

stonehenge_impact.py OUT.xml
"""

import sys
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / ".cache" / "scenes" / "model" / "replicate" / "stonehenge.xml"
LEAD = 0.1

out = Path(sys.argv[1]).resolve()
m = mujoco.MjModel.from_xml_path(str(SRC))
d = mujoco.MjData(m)
ball = max(range(1, m.nbody), key=lambda b: m.body_mass[b])
states = []
while True:
  mujoco.mj_step(m, d)
  states.append((d.time, d.qpos.copy(), d.qvel.copy()))
  if any(ball in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]) and m.geom_bodyid[c.geom1] and m.geom_bodyid[c.geom2]
         for c in d.contact[: d.ncon]):
    break
hit = d.time
t, qpos, qvel = next(s for s in reversed(states) if s[0] <= hit - LEAD)
fmt = lambda v: " ".join(f"{x:.9g}" for x in v)
exact = lambda v: " ".join(repr(float(x)) for x in v)
# Every body written out, so the file stands alone and loads before MuJoCo checked keyframes against <replicate>.
bodies = []
for i in range(1, m.nbody):
  g = m.body_geomadr[i]
  box = m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
  bodies.append(f'''    <body pos="{exact(m.body_pos[i])}" quat="{exact(m.body_quat[i])}">
      <freejoint/>
      <geom{' type="box"' if box else ""} size="{exact(m.geom_size[g][: 3 if box else 1])}"/>
    </body>''')
out.write_text(f"""<mujoco model="stonehenge impact">
  <statistic meansize="1"/>
  <worldbody>
    <light directional="true" pos="-50 -20 10" dir="5 2 -1" diffuse="1 1 1"/>
    <geom type="plane" size="30 30 .1" rgba="0 1 0 1"/>
    <geom type="plane" pos="38 0 5" size="10 30 .1" euler="0 -30 0" rgba="0 .8 0 1"/>
{chr(10).join(bodies)}
  </worldbody>
  <keyframe>
    <key name="test" time="{t:.6g}" qpos="{fmt(qpos)}" qvel="{fmt(qvel)}"/>
  </keyframe>
</mujoco>
""")
print(out, f"first contact at {hit:.3f} s; keyframe at {t:.3f} s")
