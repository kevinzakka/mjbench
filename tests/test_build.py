"""The analysis on made-up records: what the page claims about a step must follow from the numbers."""

import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import build as B  # noqa: E402

SCENE = "humanoid"


def record(i, us, engine="e", state="s", ncon=10.0, nefc=40.0, iters=3.0, ref=10.0, drift=1.0, rng=None):
  """One commit's record: a scene that takes `us` on a machine running `drift` times slow."""
  noise = [1 + (rng.gauss(0, 0.002) if rng else 0.0) for _ in range(5)]
  times, refs = [us * drift * k for k in noise], [ref * drift] * 5
  ratios = [a / b for a, b in zip(times, refs)]
  med = sorted(times)[2]
  return {"commit": {"sha": f"{i:040d}", "short": f"{i:09d}", "date": f"2026-09-{1 + i // 24:02d}T{i % 24:02d}:00:00+00:00",
                     "author": "a", "subject": f"commit {i}", "position": i},
          "engine_hash": engine, "fingerprint": {SCENE: state}, "errors": {},
          "scenes": {SCENE: {"us_per_step": med, "us_per_step_all": times, "ref_us_per_step_all": refs,
                             "ratio": sorted(ratios)[2], "ratio_all": ratios, "iters_per_step": iters, "ncon": ncon,
                             "nefc": nefc, "nv": 27, "cpus": "0",
                             "timers": {"step": med, "constraint": 0.5 * med, "pos_collision": 0.2 * med}}}}


def analyse(records):
  """build.py's own main on a copy of the repo that holds only these records."""
  with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "data" / "m").mkdir(parents=True)
    (root / "config" / "machines").mkdir(parents=True)
    (root / "analysis").mkdir()
    (root / "analysis" / "build.py").write_text((ROOT / "analysis" / "build.py").read_text())
    (root / "config" / "scenes.json").write_text(json.dumps({
        "reference": "r", "scenes_rev": "r", "menagerie_rev": "r", "pairs": 5, "slow_run_s": 8,
        "scenes": [{"name": SCENE, "path": "mj:x.xml", "args": [], "nstep": 1, "covers": "", "kind": "workload",
                    "group": "rigid"}]}))
    (root / "config" / "machines" / "m.json").write_text(json.dumps({"id": "m"}))
    for r in records:
      (root / "data" / "m" / f"{r['commit']['short']}.json").write_text(json.dumps(r))
    out = root / "data.json"
    subprocess.run([sys.executable, str(root / "analysis" / "build.py"), "--machine", "m", "--out", str(out)],
                   check=True, capture_output=True)
    return json.loads(out.read_text())


def clear(data):
  return [c for c in data["series"][SCENE]["changes"] if c["clear"]]


class Step(unittest.TestCase):
  """A 20% step at commit 30 of 60, with one engine or state on each side."""

  def step(self, **after):
    rng = random.Random(1)
    return analyse([record(i, 20.0 if i < 30 else 16.0, rng=rng, **(after if i >= 30 else {})) for i in range(60)])

  def only(self, data):
    found = clear(data)
    self.assertEqual([c["i"] for c in found], [30])
    self.assertAlmostEqual(found[0]["delta"], math.log(20 / 16), delta=0.01)
    return found[0]

  def test_code(self):
    self.assertEqual(self.only(self.step(engine="f", state="t"))["class"], "code")

  def test_code_bit_identical(self):
    c = self.only(self.step(engine="f"))
    self.assertEqual(c["class"], "code")
    self.assertTrue(c["bitexact"])

  def test_workload(self):
    self.assertEqual(self.only(self.step(engine="f", state="t", ncon=12.0))["class"], "workload")

  def test_small_work_change_is_code(self):
    self.assertEqual(self.only(self.step(engine="f", state="t", ncon=10.3))["class"], "code")

  def test_layout(self):
    self.assertEqual(self.only(self.step())["class"], "layout")

  def test_model(self):
    self.assertEqual(self.only(self.step(state="t"))["class"], "model")

  def test_unverified(self):
    self.assertEqual(self.only(self.step(state="error: x"))["class"], "unverified")

  def test_headline(self):
    self.assertAlmostEqual(self.step(engine="f")["groups"]["rigid"]["speedup"], 1.25, delta=0.01)


class Quiet(unittest.TestCase):
  def test_noise_is_not_a_step(self):
    for seed in range(5):
      rng = random.Random(seed)
      self.assertEqual(clear(analyse([record(i, 20.0, rng=rng) for i in range(80)])), [])

  def test_one_percent_is_fitted_but_not_clear(self):
    data = analyse([record(i, 20.0 if i < 30 else 19.8) for i in range(60)])
    self.assertEqual([c["i"] for c in data["series"][SCENE]["changes"]], [30])
    self.assertEqual(clear(data), [])

  def test_machine_drift_cancels(self):
    data = analyse([record(i, 20.0, drift=1.0 if i < 30 else 1.3) for i in range(60)])
    self.assertEqual(data["series"][SCENE]["changes"], [])
    self.assertAlmostEqual(data["groups"]["rigid"]["speedup"], 1.0, places=3)

  def test_two_build_excursion_is_merged(self):
    rng = random.Random(2)
    self.assertEqual(clear(analyse([record(i, 23.0 if i in (30, 31) else 20.0, rng=rng) for i in range(60)])), [])


class Parts(unittest.TestCase):
  def test_pelt_finds_both_steps(self):
    y = [0.0] * 20 + [1.0] * 20 + [0.5] * 20
    self.assertEqual(B.pelt(y, 0.01, 2 * math.log(60), 1), [(0, 20), (20, 40), (40, 60)])

  def test_stages_sum_to_the_step(self):
    self.assertAlmostEqual(sum(B.fold_stages({"step": 8.0, "constraint": 4.0, "pos_collision": 2.0}, 10.0).values()), 10.0, places=2)

  def test_joining_scene_does_not_move_the_mean(self):
    s = {"a": {"us": [10.0, 10.0, 10.0, 10.0], "se": [0.01] * 4}, "b": {"us": [None, None, 90.0, 90.0], "se": [None, None, 0.01, 0.01]}}
    self.assertEqual(B.chain_mean(["a", "b"], s, 4)["level"], [0.0] * 4)

  def test_leaving_scene_does_not_move_the_mean(self):
    s = {"a": {"us": [10.0, 10.0, 10.0, 10.0], "se": [0.01] * 4}, "b": {"us": [90.0, 90.0, None, None], "se": [0.01, 0.01, None, None]}}
    self.assertEqual(B.chain_mean(["a", "b"], s, 4)["level"], [0.0] * 4)


if __name__ == "__main__":
  unittest.main()
