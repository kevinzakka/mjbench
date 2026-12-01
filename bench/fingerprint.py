#!/usr/bin/env python3
"""Hash of the final simulation state per scene: equal hashes mean bit-identical results."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LIBS, build_runner, config, machine, pin, resolve, runner, scene_args, write_json  # noqa: E402

CAP = 2000


def run(sha, scene, cpus):
  exe = build_runner(sha, "fingerprint") if scene.get("runner", "testspeed") == "testspeed" else runner(sha, scene)
  cmd = [*pin(cpus), str(exe), str(resolve(scene["path"])), f"--nstep={min(scene['nstep'], CAP)}",
         "--format=json", *scene_args(scene)]
  out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
  if out.returncode != 0 or "{" not in out.stdout:
    text = (out.stdout + out.stderr).strip()
    return "error: " + (text.splitlines()[-1][:120] if text else "")
  return json.loads(out.stdout[out.stdout.index("{"):])["state_hash"]


def fingerprint(sha, scenes=None):
  scenes = scenes or config()["scenes"]
  path = LIBS / sha / "fingerprint.json"
  have = json.loads(path.read_text()) if path.exists() else {}
  todo = [s for s in scenes if have.get(s["name"], "error").startswith("error")]
  if todo:
    cpus = machine().get("fingerprint_cpus")
    for s in todo:
      have[s["name"]] = run(sha, s, cpus)
    write_json(path, have)
  return have


if __name__ == "__main__":
  with ThreadPoolExecutor(20) as ex:
    list(ex.map(fingerprint, sys.argv[1:]))
