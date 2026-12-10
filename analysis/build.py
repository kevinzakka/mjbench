#!/usr/bin/env python3
"""data/<machine>/*.json -> site/data.json

Change classes at a fitted level change:
  layout    same engine code, bit-identical results
  model     same engine code, different results
  workload  code changed; contacts/rows >5% or iterations >10%
  code      code changed, same work
"""

import argparse
import datetime
import json
import math
import os
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STAGES = [
    ("kinematics", "Kinematics & inertia", ["pos_kinematics", "pos_inertia"]),
    ("collision", "Collision", ["pos_collision"]),
    ("setup", "Constraint setup", ["pos_make", "pos_project"]),
    ("solver", "Constraint solver", ["constraint"]),
    ("velocity", "Velocity & actuation", ["velocity", "actuation"]),
    ("other", "Integration & other", None),
]
MIN_STEPS = 6
PHYS_TOL = 1e-4
NOISE_FLOOR = 5e-4
MIN_SEG = 1         # two real changes can land on adjacent commits
TRANSIENT_K = 2
PENALTY_K = 2.0
CLEAR_K = 3.0
# Iterations wiggle a few % from numerics alone.
WORK_TOL = {"ncon": 0.05, "nefc": 0.05, "iters": 0.10}


def sig(x, n=4):
  return float(f"{x:.{n}g}")


def mad_sigma(d):
  m = statistics.median(d)
  return 1.4826 * statistics.median(abs(x - m) for x in d)


def correct_drift(docs):
  ref = {}
  for doc in docs:
    for name, r in doc["scenes"].items():
      ref.setdefault(name, []).extend(r["ref_us_per_step_all"])
  ref_med = {k: statistics.median(v) for k, v in ref.items()}
  for doc in docs:
    for name, r in doc["scenes"].items():
      raw = r["us_per_step"]
      r["us_per_step_all"] = [x * ref_med[name] for x in r["ratio_all"]]
      r["us_per_step"] = r["ratio"] * ref_med[name]
      f = r["us_per_step"] / raw if raw else 1.0
      r["timers"] = {k: v * f for k, v in r["timers"].items()}


def fold_stages(t, us_step):
  out, acc = {}, 0.0
  for key, _, names in STAGES:
    if names is not None:
      out[key] = sum(t.get(n, 0.0) for n in names)
      acc += out[key]
  total = t.get("step", 0.0) or acc
  out["other"] = max(total - acc, 0.0)
  scale = us_step / total if total else 1.0
  return {k: sig(v * scale) for k, v in out.items()}


def rep_se(reps):
  x = sorted(math.log(v) for v in reps)
  n = len(x)
  if n < 2:
    return None
  if n == 5:
    return (x[3] - x[1]) / 0.99 * 0.5356
  return statistics.stdev(x) * 1.2533 / math.sqrt(n)


def steps(v):
  return [math.log(v[i - 1] / v[i]) if i and v[i] and v[i - 1] else None for i in range(len(v))]


def step_noise(d, fallback):
  d = [x for x in d if x is not None]
  return max(mad_sigma(d) if len(d) >= MIN_STEPS else fallback, NOISE_FLOOR)


def chain_mean(names, series, n):
  """Chain-linked log mean of single builds; a scene joins without a jump."""
  last = {}
  d, se, count = [None] * n, [None] * n, [0] * n
  for i in range(n):
    have = [w for w in names if series[w]["us"][i] is not None]
    count[i] = len(have)
    if have:
      se[i] = math.sqrt(sum(series[w]["se"][i] ** 2 for w in have)) / len(have)
    linked = [w for w in have if w in last]
    if linked:
      d[i] = sum(math.log(last[w] / series[w]["us"][i]) for w in linked) / len(linked)
    for w in have:
      last[w] = series[w]["us"][i]
  first = next((i for i in range(n) if count[i]), None)
  level, acc = [None] * n, 0.0
  for i in range(n):
    if first is not None and i >= first:
      acc += d[i] or 0.0
      level[i] = acc
  typical = statistics.median([x for x in se if x is not None] or [0.0])
  return {"scenes": names, "first": first,
          "starts": {w: next((i for i in range(n) if series[w]["us"][i] is not None), None) for w in names},
          "count": count, "level": [sig(x, 6) if x else x for x in level],
          "se": [sig(x, 3) if x is not None else None for x in se],
          "noise": sig(step_noise(d, math.sqrt(2) * typical), 3)}


def pelt(y, var, penalty, min_seg):
  n = len(y)
  cs, cs2 = [0.0], [0.0]
  for v in y:
    cs.append(cs[-1] + v)
    cs2.append(cs2[-1] + v * v)

  def cost(a, b):
    s, s2, m = cs[b] - cs[a], cs2[b] - cs2[a], b - a
    return (s2 - s * s / m) / var

  F = [-penalty] + [math.inf] * n
  last = [0] * (n + 1)
  cand = [0]
  for t in range(min_seg, n + 1):
    best, arg = math.inf, 0
    for s in cand:
      if t - s >= min_seg:
        c = F[s] + cost(s, t) + penalty
        if c < best:
          best, arg = c, s
    F[t], last[t] = best, arg
    cand = [s for s in cand if t - s < min_seg or F[s] + cost(s, t) <= F[t]] + [t - min_seg + 1]
  bounds, t = [], n
  while t > 0:
    bounds.append((last[t], t))
    t = last[t]
  return bounds[::-1]


def merge_transients(segs, y, thresh):
  """Merge 1-2 build excursions that return to the same level."""
  segs = list(segs)
  med = lambda a, b: statistics.median(y[a:b])
  merged = True
  while merged:
    merged = False
    for j in range(1, len(segs) - 1):
      a, b = segs[j]
      if b - a <= TRANSIENT_K and abs(med(*segs[j - 1]) - med(*segs[j + 1])) < thresh:
        segs[j - 1:j + 2] = [(segs[j - 1][0], segs[j + 1][1])]
        merged = True
        break
  return segs


def classify(S, C, n, scene_meta, docs):
  same = [i for i in range(1, n) if C[i]["engine_same"]]
  stage_keys = [k for k, _, _ in STAGES]

  def state_same(i, name):
    a, b = docs[i - 1]["fingerprint"].get(name), docs[i]["fingerprint"].get(name)
    if not a or not b or a.startswith("error") or b.startswith("error"):
      return None
    return a == b

  for meta in scene_meta:
    name = meta["name"]
    s = S[name]
    us = s["us"]
    idx = [i for i in range(n) if us[i]]
    y = [math.log(us[i]) for i in idx]
    s["state_same"] = [state_same(i, name) if i else None for i in range(n)]
    null_steps = [math.log(us[i] / us[i - 1]) for i in same if us[i] and us[i - 1] and s["state_same"][i]]
    null_sigma = mad_sigma(null_steps) / math.sqrt(2) if len(null_steps) >= 10 else meta["noise"] / math.sqrt(2)
    null_sigma = max(null_sigma, 0.003)
    meta["null_sigma"], meta["null_n"] = round(null_sigma, 5), len(null_steps)

    segs = pelt(y, null_sigma ** 2, PENALTY_K * math.log(len(y)), MIN_SEG)
    segs = merge_transients(segs, y, CLEAR_K * null_sigma * math.sqrt(2))
    fit, changes = [], []
    for a, b in segs:
      fit.append({"from": idx[a], "to": idx[b - 1], "us": round(math.exp(statistics.median(y[a:b])), 5), "k": b - a})
    for j in range(1, len(fit)):
      i = fit[j]["from"]
      delta = math.log(fit[j - 1]["us"] / fit[j]["us"])  # + = faster
      st = s["state_same"][i]
      if C[i]["engine_same"]:
        cls = "layout" if st else "model" if st is False else "unverified"
      elif any(s[k][i] is not None and s[k][i - 1] and abs(s[k][i] / s[k][i - 1] - 1) > tol
               for k, tol in WORK_TOL.items()):
        cls = "workload"
      else:
        cls = "code"
      lo = [k for k in range(fit[j - 1]["from"], i) if us[k]][-5:]
      hi = [k for k in range(i, fit[j]["to"] + 1) if us[k]][:5]
      sd = {}
      for key in stage_keys:
        a_ = [s["stages"][key][k] for k in lo if s["stages"][key][k] is not None]
        b_ = [s["stages"][key][k] for k in hi if s["stages"][key][k] is not None]
        if a_ and b_:
          sd[key] = round(statistics.median(a_) - statistics.median(b_), 4)
      changes.append({
          "i": i, "delta": round(delta, 5),
          "se": round(null_sigma * math.sqrt(1 / fit[j - 1]["k"] + 1 / fit[j]["k"]), 5),
          "class": cls, "clear": abs(delta) > CLEAR_K * null_sigma * math.sqrt(2),
          "bitexact": bool(cls == "code" and st),
          "stage": max(sd, key=lambda k: abs(sd[k])) if sd else None, "stage_us": sd,
          "phys": {k: [s[k][i - 1], s[k][i]] for k in ("ncon", "nefc", "iters") if s[k][i - 1] is not None}
          if cls in ("workload", "model") else None})
    s["fit"], s["changes"] = fit, changes
  return same


def headline(S, C, n, scene_meta, means, same):
  groups = {}
  sigma_of = {m["name"]: m["null_sigma"] for m in scene_meta}
  for g, m in means.items():
    names = m["scenes"]
    per_scene = {}
    for name in names:
      f, us = S[name]["fit"], S[name]["us"]
      ii = [i for i in range(n) if us[i]]
      tot = math.log(f[0]["us"] / f[-1]["us"])
      per_scene[name] = {
          "speedup": round(math.exp(tot), 4), "log": round(tot, 5), "se": round(sigma_of[name] * math.sqrt(2), 5),
          "since": ii[0], "since_date": C[ii[0]]["date"][:10], "single_build": round(us[ii[0]] / us[ii[-1]], 4),
          "median10": round(statistics.median(us[i] for i in ii[:10]) / statistics.median(us[i] for i in ii[-10:]), 4),
          "first_seg_k": f[0]["k"], "last_seg_k": f[-1]["k"]}
    start = min(p["since"] for p in per_scene.values())
    full = [nm for nm in names if per_scene[nm]["since"] == start]
    gm = statistics.mean(per_scene[nm]["log"] for nm in full)
    gse = statistics.mean(per_scene[nm]["se"] for nm in full)
    contrib = {}
    for nm in full:
      for ch in S[nm]["changes"]:
        e = contrib.setdefault(ch["i"], {"i": ch["i"], "log": 0.0, "scenes": {}, "top": 0.0})
        e["log"] += ch["delta"] / len(full)
        e["scenes"][nm] = round(ch["delta"], 5)
        if abs(ch["delta"]) > abs(e["top"]):
          e["top"], e["class"] = ch["delta"], ch["class"]
    gsteps = []
    for i in same:
      if all(S[nm]["state_same"][i] for nm in full):
        v = [math.log(S[nm]["us"][i - 1] / S[nm]["us"][i]) for nm in full if S[nm]["us"][i] and S[nm]["us"][i - 1]]
        if len(v) == len(full):
          gsteps.append(statistics.mean(v))
    gnull = mad_sigma(gsteps) if len(gsteps) >= 10 else None
    rows = sorted(contrib.values(), key=lambda e: -abs(e["log"]))
    for e in rows:
      e.pop("top")
      e["clear"] = gnull is not None and abs(e["log"]) > CLEAR_K * gnull
      e["log"] = round(e["log"], 5)
    geo = lambda key: round(math.exp(statistics.mean(math.log(per_scene[nm][key]) for nm in full)), 4)
    groups[g] = {"scenes": names, "full_range": full, "per_scene": per_scene,
                 "speedup": round(math.exp(gm), 4), "log": round(gm, 5), "se": round(gse, 5),
                 "single_build": geo("single_build"), "median10": geo("median10"),
                 "contributors": rows, "null_step_sigma": round(gnull, 5) if gnull else None}
  return groups


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--machine", default=os.environ.get("MJBENCH_MACHINE"))
  ap.add_argument("--out", default=str(ROOT / "site" / "data.json"))
  args = ap.parse_args()
  machines = sorted(p.name for p in (ROOT / "data").iterdir() if p.is_dir())
  mid = args.machine or (machines[0] if len(machines) == 1 else None)
  if mid not in machines:
    raise SystemExit(f"--machine must be one of {machines}")
  M = json.loads((ROOT / "config" / "machines" / f"{mid}.json").read_text())
  cfg = json.loads((ROOT / "config" / "scenes.json").read_text())
  ddir = ROOT / "data" / mid

  docs = [json.loads(p.read_text()) for p in ddir.glob("*.json") if p.stem not in ("unbuilt",)]
  docs.sort(key=lambda d: d["commit"]["position"])
  correct_drift(docs)
  n = len(docs)
  C = [{k: d["commit"][k] for k in ("sha", "short", "date", "author", "subject")} for d in docs]
  for i, d in enumerate(docs):
    C[i]["engine_same"] = bool(i and d["engine_hash"] == docs[i - 1]["engine_hash"])
    C[i]["nowerror"] = "patched" in d["commit"]

  scenes = [s for s in cfg["scenes"] if any(s["name"] in d["scenes"] for d in docs)]
  S, scene_meta = {}, []
  col = lambda rows, f, k=4: [sig(f(r), k) if r else None for r in rows]
  for s in scenes:
    name = s["name"]
    rows = [d["scenes"].get(name) for d in docs]
    se = [rep_se(r["us_per_step_all"]) if r else None for r in rows]
    typical = statistics.median([x for x in se if x is not None] or [0.0])
    se = [typical if (r and x is None) else x for r, x in zip(rows, se)]
    rep_step = math.sqrt(2) * typical
    us = [r["us_per_step"] if r else None for r in rows]
    folded = [fold_stages(r["timers"], r["us_per_step"]) if r else None for r in rows]
    stages = {k: [f[k] if f else None for f in folded] for k, _, _ in STAGES}
    S[name] = {
        "us": col(rows, lambda r: r["us_per_step"], 5),
        "lo": col(rows, lambda r: min(r["us_per_step_all"]), 5),
        "hi": col(rows, lambda r: max(r["us_per_step_all"]), 5),
        "se": [sig(x, 3) if x is not None else None for x in se],
        "iters": col(rows, lambda r: r["iters_per_step"], 6),
        "ncon": col(rows, lambda r: r["ncon"], 6),
        "nefc": col(rows, lambda r: r["nefc"], 6),
        "stages": stages,
        "stage_noise": {k: sig(step_noise(steps(v), 2 * rep_step), 3) for k, v in stages.items()},
        "pairs": [len(r["us_per_step_all"]) if r else None for r in rows],
    }
    first = next(r for r in rows if r)
    scene_meta.append({"name": name, "kind": s["kind"], "covers": s["covers"], "args": s["args"],
                       "path": s["path"], "nstep": s["nstep"], "nv": first["nv"], "group": s["group"], "tags": s.get("tags", []),
                       "cpus": first["cpus"], "threaded": any(a.startswith("--nenginethread") for a in s["args"]),
                       "noise": sig(step_noise(steps(us), rep_step), 3),
                       **{k: s[k] for k in ("until", "ended", "replaced_by") if k in s}})

  groups_def = [(g, [s["name"] for s in scenes if s["kind"] == "workload" and s["group"] == g]) for g in ("rigid", "deformable")]
  groups_def.append(("probe", [s["name"] for s in scenes if s["kind"] != "workload"]))
  means = {g: chain_mean(names, S, n) for g, names in groups_def if names}
  same = classify(S, C, n, scene_meta, docs)
  groups = headline(S, C, n, scene_meta, means, same)

  unbuilt = json.loads((ddir / "unbuilt.json").read_text()) if (ddir / "unbuilt.json").exists() else {}
  data = {
      "schema": 4,
      "generated": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
      "repo": "https://github.com/google-deepmind/mujoco",
      "machine": {k: M.get(k) for k in ("id", "name", "arch", "cpu", "os", "cores", "toolchain")},  # cpu: core count
      "source": cfg.get("source"),
      "reps": cfg["pairs"], "reference": cfg["reference"], "slow_run_s": cfg["slow_run_s"],
      "scenes_rev": cfg["scenes_rev"], "menagerie_rev": cfg["menagerie_rev"],
      "rules": {"sigma_k": CLEAR_K, "phys_tol": PHYS_TOL},
      "stages": [{"key": k, "label": l, "timers": t or []} for k, l, t in STAGES],
      "scenes": scene_meta, "commits": C, "series": S, "means": means, "groups": groups,
      "unbuilt": unbuilt,
  }
  out = Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  tmp = out.with_suffix(".tmp")
  tmp.write_text(json.dumps(data, separators=(",", ":")))
  tmp.replace(out)

  print(f"{n} commits x {len(scenes)} scenes -> {out} ({out.stat().st_size // 1024} KB); "
        f"{len(same)}/{n - 1} steps engine-identical")
  for g, v in groups.items():
    print(f"  {g}: fitted {v['speedup']:.4f}x ±{100 * v['se']:.1f}% (single-build {v['single_build']:.3f}x, "
          f"median-of-10 {v['median10']:.3f}x)")
    for e in [e for e in v["contributors"] if e["clear"]][:6]:
      print(f"     {C[e['i']]['short']} {100 * (math.exp(e['log']) - 1):+5.1f}% {e['class']:8s} {C[e['i']]['subject'][:56]}")


if __name__ == "__main__":
  main()
