import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
LIBS = CACHE / "libs"
SRC = CACHE / "mujoco-src"
SCENES = CACHE / "scenes"
MENAGERIE = CACHE / "menagerie"
DATA = ROOT / "data"


def config():
  return json.loads((ROOT / "config" / "scenes.json").read_text())


def machine():
  mid = os.environ.get("MJBENCH_MACHINE")
  if not mid:
    sys.exit("set MJBENCH_MACHINE")
  return json.loads((ROOT / "config" / "machines" / f"{mid}.json").read_text())


def resolve(path):
  kind, rel = path.split(":", 1)
  return {"mj": SCENES, "menagerie": MENAGERIE, "repo": ROOT}[kind] / rel


def model(exe, scene):
  """The scene's file for the commit that built exe: from `respelled.from` on, the same workload in newer MJCF."""
  new = scene.get("respelled")
  return resolve(new["path"] if new and reaches(Path(exe).parent.name, new["from"]) else scene["path"])


def scene_args(scene):
  """A scene's runner arguments; a recorded control sequence (config "ctrl") is passed as --ctrl."""
  return [*scene["args"], *([f"--ctrl={resolve(scene['ctrl'])}"] if scene.get("ctrl") else [])]


TRIES = 3


def permanent(error):
  """A scene the commit's MuJoCo cannot load fails every time; any other error may be a one-off."""
  return any(k in error for k in ("XML Error", "engine error", "predates", "retired"))


@functools.lru_cache(None)
def reaches(sha, first):
  """Whether the commit is `first` or comes after it."""
  rc = subprocess.run(["git", "-C", str(SRC), "merge-base", "--is-ancestor", first, sha], capture_output=True).returncode
  if rc > 1:
    raise RuntimeError(f"cannot place {sha} against {first}")
  return rc == 0


def predates(sha, scene):
  """Whether the commit is older than the scene's `since`: the first engine that runs the workload as defined, where
  an older one would load the model and run something else."""
  return "since" in scene and not reaches(sha, scene["since"])


def retired(sha, scene):
  """Whether the commit is at or after the scene's `until`: the first engine that no longer runs it."""
  return "until" in scene and reaches(sha, scene["until"])


def retry(record):
  """The record's failed scenes that are worth timing again."""
  tries, names = record.get("tries", {}), {s["name"] for s in config()["scenes"]}
  return {n for n, e in record["errors"].items() if n in names and not permanent(e) and tries.get(n, 1) < TRIES}


def runner(sha, scene):
  """The executable that times a scene against a commit's library: testspeed, or a runner/ program built here."""
  name = scene.get("runner", "testspeed")
  return LIBS / sha / "testspeed" if name == "testspeed" else build_runner(sha, name)


def library(sha):
  """The sha256 of the commit's libmujoco: a record and a re-timing of it must be of the same build."""
  return hashlib.sha256((LIBS / sha / "lib" / "libmujoco.so").read_bytes()).hexdigest()


def build_runner(sha, name):
  """runner/NAME.cc compiled against the commit's own headers and library, once."""
  exe = LIBS / sha / name
  if exe.exists():
    return exe
  with tempfile.TemporaryDirectory() as tmp:
    arch = subprocess.run(["git", "-C", str(SRC), "archive", sha, "include"], capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", tmp], input=arch.stdout, check=True)
    out = exe.with_suffix(".tmp")
    subprocess.run(["g++", "-O2", "-std=c++20", "-pthread", str(ROOT / "runner" / f"{name}.cc"),
                    "-I", f"{tmp}/include", "-L", str(LIBS / sha / "lib"), "-lmujoco",
                    "-Wl,-rpath,$ORIGIN/lib", "-o", str(out)], check=True, capture_output=True)
    out.replace(exe)
  return exe


def pin(cpus):
  return ["taskset", "-c", str(cpus)] if cpus is not None and shutil.which("taskset") else []


def toolchain():
  first = lambda *cmd: subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines()[0]
  return {"gcc": first("gcc", "--version"), "cmake": first("cmake", "--version")}


def check_toolchain():
  # Code layout depends on the compiler, so a new toolchain is a new machine series.
  want, have = machine()["toolchain"], toolchain()
  bad = [f"{k}: want '{want[k]}', have '{have.get(k)}'" for k in want if want[k] != have.get(k)]
  if bad:
    sys.exit("toolchain changed: " + "; ".join(bad))


def write_json(path, doc):
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(path.suffix + ".tmp")
  tmp.write_text(json.dumps(doc, indent=1) + "\n")
  tmp.replace(path)


if __name__ == "__main__":
  check_toolchain()
