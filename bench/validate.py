#!/usr/bin/env python3
"""Compare a re-measurement with the original: validate.py data/<machine> .cache/validate/<machine>"""

import json
import math
import statistics
import sys
from pathlib import Path


def se_log(ratios):
  x = sorted(math.log(r) for r in ratios)
  if len(x) < 2:
    return None
  if len(x) == 5:
    return (x[3] - x[1]) / 0.99 * 0.5356
  return statistics.stdev(x) * 1.2533 / math.sqrt(len(x))


def main():
  orig, val = Path(sys.argv[1]), Path(sys.argv[2])
  rows = []
  for f in sorted(val.glob("*.json")):
    o = orig / f.name
    if not o.exists():
      continue
    a, b = json.loads(o.read_text()), json.loads(f.read_text())
    for name, rb in b["scenes"].items():
      ra = a["scenes"].get(name)
      if not ra:
        continue
      d = math.log(rb["ratio"] / ra["ratio"])
      sa, sb = se_log(ra["ratio_all"]), se_log(rb["ratio_all"])
      sig = math.hypot(sa, sb) if sa and sb else None
      rows.append((f.stem, name, d, sig))
  if not rows:
    sys.exit("no overlapping measurements")

  ad = sorted(abs(r[2]) for r in rows)
  z = [abs(d) / s for _, _, d, s in rows if s]
  print(f"{len(rows)} commit x scene pairs re-measured across {len({r[0] for r in rows})} commits")
  print(f"|difference|: median {100 * statistics.median(ad):.2f}%, "
        f"p90 {100 * ad[int(0.9 * len(ad))]:.2f}%, max {100 * ad[-1]:.2f}%")
  if z:
    over = sum(x > 3 for x in z)
    print(f"beyond 3 sigma: {over}/{len(z)} ({100 * over / len(z):.1f}%; ~0.3% expected if the "
          f"error bars are right, a few % is tolerable given non-normal noise)")
  print("\nper scene (mean signed difference shows a systematic shift; should be ~0):")
  for name in sorted({r[1] for r in rows}):
    ds = [r[2] for r in rows if r[1] == name]
    print(f"  {name:20s} n={len(ds):3d}  mean {100 * statistics.mean(ds):+5.2f}%  "
          f"median |d| {100 * statistics.median(abs(x) for x in ds):4.2f}%")
  worst = sorted(rows, key=lambda r: -abs(r[2]))[:5]
  print("\nlargest differences:")
  for sha, name, d, s in worst:
    print(f"  {sha} {name:20s} {100 * d:+6.2f}%" + (f"  ({abs(d) / s:.1f} sigma)" if s else ""))


if __name__ == "__main__":
  main()
