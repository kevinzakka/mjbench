#!/usr/bin/env bash
# Keep the references' builds and the KEEP (30) newest commits'; any other is rebuilt when it is needed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
python3 - "${KEEP:-30}" "$ROOT" <<'PY'
import json, shutil, sys
from pathlib import Path
keep, root = int(sys.argv[1]), Path(sys.argv[2])
cfg = json.loads((root / "config/scenes.json").read_text())
refs = {cfg["reference"], *(s["reference"] for s in cfg["scenes"] if "reference" in s)}
builds = sorted((json.loads((d / "commit.json").read_text())["position"], d.name, d)
                for d in (root / ".cache/libs").iterdir() if (d / "commit.json").exists())
for _, name, d in builds[:-keep]:
  if name not in refs:
    shutil.rmtree(d)
PY
