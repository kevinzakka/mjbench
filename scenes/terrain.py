#!/usr/bin/env python3
"""Deterministic rolling terrain for a menagerie robot: terrain.py ROBOT_XML OUT_XML"""

import random
import sys
from pathlib import Path

N = 160
SIZE = 4.0
ZMAX = 0.3
OCTAVES = ((2.0, 1.0), (0.8, 0.4), (0.3, 0.2), (0.12, 0.12))


def lattice(seed, n):
  rng = random.Random(seed)
  return [[rng.random() for _ in range(n + 1)] for _ in range(n + 1)]


def smooth(t):
  return t * t * t * (t * (6 * t - 15) + 10)


def noise(grid, x, y):
  i, j = int(x), int(y)
  u, v = smooth(x - i), smooth(y - j)
  a = grid[i][j] + u * (grid[i + 1][j] - grid[i][j])
  b = grid[i][j + 1] + u * (grid[i + 1][j + 1] - grid[i][j + 1])
  return a + v * (b - a)


def heights():
  grids = [(wl, amp, lattice(k, int(2 * SIZE / wl) + 2)) for k, (wl, amp) in enumerate(OCTAVES)]
  h = []
  for r in range(N):
    y = SIZE - 2 * SIZE * r / (N - 1)
    for c in range(N):
      x = -SIZE + 2 * SIZE * c / (N - 1)
      z = sum(amp * noise(g, (x + SIZE) / wl, (y + SIZE) / wl) for wl, amp, g in grids)
      h.append(z)
  lo, hi = min(h), max(h)
  h = [(z - lo) / (hi - lo) for z in h]
  return h, h[(N // 2) * N + N // 2]


def main():
  robot, out = sys.argv[1], Path(sys.argv[2])
  h, origin = heights()
  elev = " ".join(f"{z:.4f}" for z in h)
  out.write_text(f"""<mujoco model="terrain">
  <include file="{robot}"/>
  <statistic center="0 0 0.3" extent="2"/>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.32 0.34 0.36" rgb2="0.27 0.29 0.31" width="512" height="512" mark="edge" markrgb="0.45 0.47 0.5"/>
    <material name="ground" texture="grid" texrepeat="16 16" reflectance="0"/>
    <hfield name="terrain" nrow="{N}" ncol="{N}" size="{SIZE} {SIZE} {ZMAX} 0.1" elevation="{elev}"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="terrain" type="hfield" hfield="terrain" material="ground" pos="0 0 {-origin * ZMAX:.4f}"/>
  </worldbody>
</mujoco>
""")


if __name__ == "__main__":
  main()
