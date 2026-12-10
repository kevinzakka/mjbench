#!/usr/bin/env python3
"""Time built commits against the reference: bench.py SHA... [--scenes a,b] [--pairs N] [--force] [--out DIR]"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, LIBS, config, machine, library, pin, predates, resolve, retired, retry, runner, scene_args, write_json, TRIES  # noqa: E402
from engine_hash import engine_hash  # noqa: E402
from fingerprint import fingerprint  # noqa: E402

MAX_OTHERS = 0.5  # cores busy with something else, while timing (0.05 when quiet)


def run_once(exe, scene, cpus):
  cmd = [*pin(cpus), str(exe), str(resolve(scene["path"])), f"--nstep={scene['nstep']}",
         "--format=json", *scene_args(scene)]
  with tempfile.TemporaryDirectory() as cwd:  # where MuJoCo logs its warnings: a full buffer, a diverged state
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=cwd)
    log = Path(cwd) / "MUJOCO_LOG.TXT"
    if log.exists() and "WARNING" in log.read_text():
      raise RuntimeError("warned: " + log.read_text().strip().splitlines()[-1])
  if out.returncode != 0 or "{" not in out.stdout:
    raise RuntimeError(" | ".join((out.stdout + out.stderr).strip().splitlines()[-3:]))
  return json.loads(out.stdout[out.stdout.index("{"):])


def run_scene(exe, ref, scene, cpus, pairs, slow_run_s, alone=True):
  """The scene's timing, or None if it is slow and other scenes may be running: one pair cannot cancel their coming
  and going (the commit would run beside them, the reference after them), so it is timed alone."""
  # AB, BA, AB...: the per-pair ratio cancels machine drift.
  com = [run_once(exe, scene, cpus)]
  if com[0]["us_per_step"] * scene["nstep"] * 1e-6 > slow_run_s:
    if not alone:
      return None
    pairs = 1
  refs = [run_once(ref, scene, cpus)]
  for i in range(1, pairs):
    if i % 2:
      refs.append(run_once(ref, scene, cpus))
      com.append(run_once(exe, scene, cpus))
    else:
      com.append(run_once(exe, scene, cpus))
      refs.append(run_once(ref, scene, cpus))
  us = [r["us_per_step"] for r in com]
  ref_us = [r["us_per_step"] for r in refs]
  ratios = [c / r for c, r in zip(us, ref_us)]
  mid = com[sorted(range(pairs), key=lambda i: ratios[i])[pairs // 2]]
  return {"us_per_step": statistics.median(us), "us_per_step_all": us, "ref_us_per_step_all": ref_us,
          "ratio": statistics.median(ratios), "ratio_all": ratios,
          "iters_per_step": mid["iters_per_step"], "ncon": mid["ncon"], "nefc": mid["nefc"],
          "nv": mid["nv"], "timers": mid["timers"], "cpus": str(cpus)}


def cpu_seconds():
  """CPU time the machine has spent on everything but this process and its finished runs (Linux)."""
  stat = Path("/proc/stat")
  if not stat.exists():
    return 0.0
  user, nice, system, _idle, _iowait, irq, softirq, steal, *_ = map(int, stat.read_text().split("\n", 1)[0].split()[1:])
  return (user + nice + system + irq + softirq + steal) / os.sysconf("SC_CLK_TCK") - sum(os.times()[:4])


def cpus(M, s):
  if "cores" not in M:
    return None
  threaded = any(a.startswith("--nenginethread") for a in s["args"])
  return ",".join(map(str, M["groups"][s["worker"]])) if threaded else M["cores"][s["worker"]]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("shas", nargs="+")
  ap.add_argument("--scenes", default="")
  ap.add_argument("--pairs", type=int)
  ap.add_argument("--force", action="store_true")
  ap.add_argument("--out", default=str(DATA))
  args = ap.parse_args()

  cfg, M = config(), machine()
  scenes = [s for s in cfg["scenes"] if not args.scenes or s["name"] in args.scenes.split(",")]
  pairs = args.pairs or cfg["pairs"]
  ref_of = lambda s: s.get("reference", cfg["reference"])  # noqa: E731  a scene the reference cannot load has its own
  if any(not (LIBS / r / "testspeed").exists() for r in {ref_of(s) for s in scenes}):
    sys.exit("reference not built: run bench/prepare.sh")

  def built(sha, scene):
    try:
      return runner(sha, scene)
    except Exception as e:  # noqa: BLE001  a runner that does not compile against this commit
      return e

  shas = [s for s in args.shas if (LIBS / s / "testspeed").exists()]
  for s in set(args.shas) - set(shas):
    print(f"{s}: not built", file=sys.stderr)

  def settle():  # the load that preparing, or something else, left behind
    while os.getloadavg()[0] >= M["max_load"]:
      time.sleep(5)

  # Before timing, never during.
  with ThreadPoolExecutor(16) as ex:
    meta = dict(zip(shas, ex.map(lambda s: (engine_hash(s), fingerprint(s, cfg["scenes"])), shas)))
    exes = {(sha, s["name"]): built(sha, s) for s in scenes for sha in [ref_of(s), *shas]}
  settle()
  load = os.getloadavg()[0]

  def measure(sha, todo):
    by_worker = {}
    for s in todo:
      by_worker.setdefault(s["worker"], []).append(s)

    def work(ss, alone=len(todo) == 1):
      res, err = {}, {}
      for s in ss:
        try:
          if predates(sha, s):
            raise RuntimeError(f"predates {s['since']}, which the scene needs")
          if retired(sha, s):
            raise RuntimeError(f"retired at {s['until']}, which no longer runs it")
          exe, ref = exes[sha, s["name"]], exes[ref_of(s), s["name"]]
          if isinstance(exe, Exception) or isinstance(ref, Exception):
            raise RuntimeError(f"runner not built: {exe if isinstance(exe, Exception) else ref}")
          res[s["name"]] = run_scene(exe, ref, s, cpus(M, s), pairs, cfg["slow_run_s"], alone)
          if res[s["name"]] and "reference" in s:
            res[s["name"]]["reference"] = s["reference"]
        except Exception as e:  # noqa: BLE001  old commits cannot load newer scenes
          err[s["name"]] = str(e)
      return res, err

    results, errors = {}, {}
    with ThreadPoolExecutor(max(1, len(by_worker))) as ex:
      for res, err in ex.map(work, by_worker.values()):
        results.update(res)
        errors.update(err)
    res, err = work([s for s in todo if s["name"] in results and results[s["name"]] is None], alone=True)
    results.update(res)
    errors.update(err)
    return {n: r for n, r in results.items() if r}, errors

  for sha in shas:
    path = Path(args.out) / M["id"] / f"{sha}.json"
    old = json.loads(path.read_text()) if path.exists() else {"scenes": {}, "errors": {}}
    lib = library(sha)
    if old.get("library", lib) != lib:
      print(f"{sha}: not the build its record was timed with", flush=True)
      continue
    done = set(old["scenes"]) | set(old["errors"]) - retry(old)
    todo = [s for s in scenes if args.force or s["name"] not in done]
    names = {s["name"] for s in todo}
    kept = lambda k: {n: v for n, v in old[k].items() if n not in names}  # noqa: E731
    t0 = time.time()
    for _ in range(TRIES):
      before, t = cpu_seconds(), time.time()
      res, err = measure(sha, todo)
      if (others := (cpu_seconds() - before) / (time.time() - t)) < MAX_OTHERS:
        break
      print(f"{sha}: something else used {others:.1f} cores; again", flush=True)
      settle()
    else:
      sys.exit(f"{sha}: not timed, the machine is busy")  # what came before is saved, and this one is picked again
    results, errors = kept("scenes") | res, kept("errors") | err
    tries = {n: old.get("tries", {}).get(n, int(n in old["errors"])) + (n in names) for n in errors}

    write_json(path, {
        "commit": json.loads((LIBS / sha / "commit.json").read_text()),
        "machine": M["id"], "reference": cfg["reference"],
        "scenes_rev": cfg["scenes_rev"], "menagerie_rev": cfg["menagerie_rev"], "pairs": pairs,
        "library": lib, "engine_hash": meta[sha][0], "fingerprint": meta[sha][1],
        "load_before": load, "other_cores": round(others, 2), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scenes": dict(sorted(results.items())), "errors": dict(sorted(errors.items())),
        **({"tries": t} if (t := {n: k for n, k in sorted(tries.items()) if k > 1}) else {})})
    print(f"{sha}: {len(results)} scenes, {len(errors)} unsupported, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
  main()
