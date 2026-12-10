"""The page's group mean (site/app.js, run in Node) on made-up series: a retired scene must not move it."""

import json
import math
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HARNESS = """
const vm = require("node:vm"), fs = require("node:fs");
const ctx = vm.createContext({ console, Math, Date, Map, Set, JSON, Number, String, Array, Object, Infinity, NaN, isFinite });
vm.runInContext(fs.readFileSync(process.argv[1], "utf8").replace(/\\nboot\\(\\);\\s*$/, "\\n"), ctx);
vm.runInContext(`D = ${process.argv[2]}; derive();`, ctx);
const out = {};
for (const [k, expr] of Object.entries(JSON.parse(process.argv[3]))) out[k] = vm.runInContext(expr, ctx);
console.log(JSON.stringify(out));
"""


def series(us):
  """One scene's series with one fitted segment per run of equal values."""
  fit, i = [], 0
  while i < len(us):
    j = i
    while j + 1 < len(us) and us[j + 1] == us[i]:
      j += 1
    if us[i] is not None:
      fit.append({"from": i, "to": j, "us": us[i], "k": j - i + 1})
    i = j + 1
  return {"us": us, "fit": fit, "changes": []}


def page(scenes, exprs):
  """Evaluate exprs on the page after derive(), for scenes {name: (us, until)}."""
  n = len(next(iter(scenes.values()))[0])
  data = {
      "commits": [{"sha": f"{i:09d}" + "0" * 31, "short": f"{i:09d}", "date": f"2026-12-{1 + i:02d}T00:00:00Z"} for i in range(n)],
      "scenes": [{"name": k, "null_sigma": 0.01, **({"until": u} if u else {})} for k, (_, u) in scenes.items()],
      "series": {k: series(us) for k, (us, _) in scenes.items()},
      "means": {"deformable": {"scenes": list(scenes), "first": 0}},
      "groups": {},
  }
  out = subprocess.run(["node", "-e", HARNESS, str(ROOT / "site" / "app.js"), json.dumps(data), json.dumps(exprs)],
                       check=True, capture_output=True, text=True).stdout
  return json.loads(out)


@unittest.skipUnless(shutil.which("node"), "needs node")
class GroupMean(unittest.TestCase):
  LIVE = ([10.0, 10.0, 10.0, 10.0, 5.0, 5.0], None)
  RETIRED = ([10.0, 10.0, 5.0, None, None, None], "000000003")

  def test_retired_scene_keeps_its_last_level(self):
    r = page({"a": self.LIVE, "b": self.RETIRED}, {"cum": "gfit('deformable', 0, 5)"})
    self.assertAlmostEqual(r["cum"]["l"], math.log(2), places=9)
    self.assertEqual((r["cum"]["n"], r["cum"]["ended"]), (2, 1))

  def test_steps_sum_to_the_cumulative(self):
    r = page({"a": self.LIVE, "b": self.RETIRED},
             {"steps": "[1, 2, 3, 4, 5].map((i) => gfit('deformable', i - 1, i).l)", "cum": "gfit('deformable', 0, 5).l"})
    self.assertAlmostEqual(sum(r["steps"]), r["cum"], places=9)

  def test_missing_live_scene_is_not_carried(self):
    r = page({"a": self.LIVE, "c": ([10.0, 10.0, 5.0, 5.0, 5.0, None], None)}, {"cum": "gfit('deformable', 0, 5)"})
    self.assertEqual(r["cum"]["n"], 1)

  def test_retired_scene_leaves_a_window_that_starts_after_it(self):
    r = page({"a": self.LIVE, "b": self.RETIRED}, {"cum": "(A = 3, gfit('deformable', 3, 5))", "gone": "gone('b')"})
    self.assertEqual(r["cum"]["n"], 1)
    self.assertTrue(r["gone"])

  def test_until_not_yet_reached_is_live(self):
    r = page({"a": self.LIVE, "b": (self.RETIRED[0], "fffffffff")}, {"ended": "ended('b', 5)", "gone": "gone('b')"})
    self.assertEqual((r["ended"], r["gone"]), (False, False))


if __name__ == "__main__":
  unittest.main()
