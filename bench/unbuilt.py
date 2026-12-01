#!/usr/bin/env python3
"""Record which of the given commits failed to build: unbuilt.py SHA..."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, DATA, LIBS, machine, write_json  # noqa: E402

path = DATA / machine()["id"] / "unbuilt.json"
out = json.loads(path.read_text()) if path.exists() else {}
for sha in sys.argv[1:]:
  if (LIBS / sha / "testspeed").exists():
    out.pop(sha, None)
    continue
  logs = sorted((CACHE / "faillogs").glob(f"{sha}.attempt*.log"), key=lambda p: p.stat().st_mtime)[-1:]
  lines = [l for p in logs for l in p.read_text(errors="replace").splitlines() if "error:" in l or "Error" in l]
  out[sha] = {"error": lines[0].strip()[:200] if lines else "unknown", "tries": out.get(sha, {}).get("tries", 0) + 1}
write_json(path, dict(sorted(out.items())))
