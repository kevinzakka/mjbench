#!/usr/bin/env python3
"""A/B with an A/A control: ab.py BASE COMMIT [--scenes a,b] [--pairs 20]"""

import argparse
import concurrent.futures as cf
import json
import math
import random
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import cpus, run_scene  # noqa: E402
from common import config, machine, pin, resolve, runner, scene_args  # noqa: E402


def ci(ratios, n=4000):
  """Median ratio and a 95% bootstrap interval, as percent change in time."""
  logs = [math.log(r) for r in ratios]
  rng = random.Random(0)
  meds = sorted(statistics.median(rng.choices(logs, k=len(logs))) for _ in range(n))
  pct = lambda x: 100 * (math.exp(x) - 1)
  return pct(statistics.median(logs)), pct(meds[int(0.025 * n)]), pct(meds[int(0.975 * n)])


def instructions(exe, scene, cpus):
  cmd = ["perf", "stat", "-x,", "-e", "instructions:u", *pin(cpus), str(exe),
         str(resolve(scene["path"])), f"--nstep={scene['nstep']}", "--format=json", *scene_args(scene)]
  if not shutil.which("perf"):
    return None
  out = subprocess.run(cmd, capture_output=True, text=True)
  for line in out.stderr.splitlines():
    if "instructions" in line:
      try:
        return int(line.split(",")[0])
      except ValueError:
        return None
  return None


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("base")
  ap.add_argument("commit")
  ap.add_argument("--scenes", default="")
  ap.add_argument("--pairs", type=int, default=20)
  args = ap.parse_args()

  cfg, M = config(), machine()
  scenes = [s for s in cfg["scenes"] if s["kind"] == "workload" and s["group"] == "rigid"]
  if args.scenes:
    want = args.scenes.split(",")
    scenes = [s for s in cfg["scenes"] if s["name"] in want]
  cpus_of = lambda s: cpus(M, s)
  exes = {(sha, s["name"]): runner(sha, s) for sha in (args.base, args.commit) for s in scenes}

  def one(s):
    c = cpus_of(s)
    A, B = exes[args.base, s["name"]], exes[args.commit, s["name"]]
    ab = run_scene(B, A, s, c, args.pairs, math.inf)
    aa = run_scene(A, A, s, c, args.pairs, math.inf)
    ia, ib = instructions(A, s, c), instructions(B, s, c)
    return s["name"], ab, aa, ia, ib

  by_worker = {}
  for s in scenes:
    by_worker.setdefault(s["worker"], []).append(s)
  rows = []
  with cf.ThreadPoolExecutor(len(by_worker)) as ex:
    for res in ex.map(lambda ss: [one(s) for s in ss], by_worker.values()):
      rows += res

  print(f"A/B {args.commit} vs {args.base}, {args.pairs} pairs per scene; "
        f"time change, + = slower (95% CI)")
  print(f"{'scene':14s} {'commit vs base':>26s} {'A/A control':>24s} {'instr':>8s}  physics")
  for name, ab, aa, ia, ib in sorted(rows):
    m, lo, hi = ci(ab["ratio_all"])
    m0, lo0, hi0 = ci(aa["ratio_all"])
    sig = "*" if lo > 0 or hi < 0 else " "
    di = f"{100 * (ib / ia - 1):+.2f}%" if ia and ib else "n/a"
    s = next(x for x in scenes if x["name"] == name)
    same = all(ab[k] == aa[k] for k in ("ncon", "nefc")) and \
        abs(ab["iters_per_step"] - aa["iters_per_step"]) < 1e-6
    phys = "same" if same else (f"ncon {aa['ncon']}->{ab['ncon']} nefc {aa['nefc']}->{ab['nefc']} "
                                f"iters {aa['iters_per_step']:.2f}->{ab['iters_per_step']:.2f}")
    print(f"{name:14s} {m:+6.2f}% [{lo:+6.2f},{hi:+6.2f}]{sig} {m0:+6.2f}% [{lo0:+5.2f},{hi0:+5.2f}] "
          f"{di:>8s}  {phys}")


if __name__ == "__main__":
  main()
