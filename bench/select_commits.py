#!/usr/bin/env python3
"""Commits to measure, oldest first: select_commits.py --since "3 months ago" | --new; or --newest, the last one measured"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, SRC, TRIES, config, machine, predates, retry  # noqa: E402


def revs(*args):
  return subprocess.run(["git", "-C", str(SRC), "rev-list", "--first-parent", "--reverse",
                         "--abbrev-commit", "--abbrev=9", *args],
                        capture_output=True, text=True, check=True).stdout.split()


def position(sha):
  return int(revs("--count", sha)[0])


def missing(sha, record, scenes):
  """Whether the record lacks a scene that names its first commit (`since`) and the commit is not older: a scene
  added later, which the nightly then times on the commits it covers."""
  return any(s["name"] not in record["scenes"] and s["name"] not in record["errors"] and not predates(sha, s)
             for s in scenes if "since" in s)


def main():
  ap = argparse.ArgumentParser()
  g = ap.add_mutually_exclusive_group(required=True)
  g.add_argument("--since")
  g.add_argument("--new", action="store_true")
  g.add_argument("--newest", action="store_true")
  args = ap.parse_args()
  cfg = config()
  paths = cfg["paths"]
  d = DATA / machine()["id"]
  have = {p.stem for p in d.glob("*.json") if p.stem != "unbuilt"}
  unbuilt = json.loads((d / "unbuilt.json").read_text()) if (d / "unbuilt.json").exists() else {}
  again = {s for s, u in unbuilt.items() if u["tries"] < TRIES}

  if args.since:
    window = revs(f"--since={args.since}", "origin/main")
    touched = revs(f"--since={args.since}", "origin/main", "--", *paths)
    pick = [window[0], *[s for s in touched if s not in (window[0], window[-1])], window[-1]]
  else:
    newest = max(have, key=lambda s: json.loads((d / f"{s}.json").read_text())["commit"]["position"])
    if args.newest:
      return print(newest)
    pick = revs(f"{newest}..origin/main", "--", *paths)
    records = {s: json.loads((d / f"{s}.json").read_text()) for s in have}
    again |= {s for s, r in records.items() if retry(r) or missing(s, r, cfg["scenes"])}
    pick = [*sorted(again - set(pick), key=position), *pick]
  print("\n".join(s for s in pick if s in again or s not in have | set(unbuilt)))


if __name__ == "__main__":
  main()
