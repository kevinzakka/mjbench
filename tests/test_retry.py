"""What is timed, or built, again after a failure."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import common  # noqa: E402
import select_commits  # noqa: E402

LOAD = "XML Error: Schema violation: unrecognized attribute: 'ipc'"


class Retry(unittest.TestCase):
  def test_only_one_off_failures_until_the_limit(self):
    errors = {"a": LOAD, "b": "Error: engine error: flag ipc requires solver='CG'", "c": "timed out", "d": "timed out"}
    with mock.patch.object(common, "config", lambda: {"scenes": [{"name": n} for n in "abcd"]}):
      self.assertEqual(common.retry({"errors": errors | {"retired": "timed out"}, "tries": {"d": common.TRIES}}), {"c"})

  def test_selected_again(self):
    record = lambda i, e: {"commit": {"position": i}, "scenes": {}, "errors": e}
    records = {"good": record(1, {}), "old": record(2, {"s": LOAD}), "flaky": record(3, {"s": "timed out"}), "last": record(4, {})}
    unbuilt = {"again": {"error": "x", "tries": 1}, "gone": {"error": "x", "tries": common.TRIES}}

    def revs(*args):
      if args[0] == "--count":
        return [{"flaky": "3", "again": "5"}[args[1]]]
      return ["again", "gone", "new"]

    with tempfile.TemporaryDirectory() as t:
      d = Path(t) / "m"
      d.mkdir()
      for k, r in records.items():
        (d / f"{k}.json").write_text(json.dumps(r))
      (d / "unbuilt.json").write_text(json.dumps(unbuilt))
      with mock.patch.multiple(select_commits, DATA=Path(t), machine=lambda: {"id": "m"}, config=lambda: {"paths": [], "scenes": [{"name": "s"}]}, revs=revs), \
          mock.patch.object(common, "config", lambda: {"scenes": [{"name": "s"}]}), \
          mock.patch.object(sys, "argv", ["x", "--new"]), mock.patch("builtins.print") as out:
        select_commits.main()
    self.assertEqual(out.call_args[0][0].split(), ["flaky", "again", "new"])

  def test_a_later_scene_from_its_first_commit(self):
    scenes = [{"name": "s", "since": "first"}]
    before = mock.patch.object(select_commits, "predates", lambda sha, s: sha == "older")
    with before:
      self.assertTrue(select_commits.missing("newer", {"scenes": {}, "errors": {}}, scenes))
      self.assertFalse(select_commits.missing("older", {"scenes": {}, "errors": {}}, scenes))
      self.assertFalse(select_commits.missing("newer", {"scenes": {"s": {}}, "errors": {}}, scenes))
      self.assertFalse(select_commits.missing("newer", {"scenes": {}, "errors": {"s": "x"}}, scenes))
      self.assertFalse(select_commits.missing("newer", {"scenes": {}, "errors": {}}, [{"name": "s"}]))

  def test_a_respelled_scene_per_commit(self):
    s = {"path": "repo:old.xml", "respelled": {"from": "first", "path": "repo:new.xml"}}
    with mock.patch.object(common, "reaches", lambda sha, first: sha == "newer"):
      self.assertEqual(common.model("libs/newer/testspeed", s).name, "new.xml")
      self.assertEqual(common.model("libs/older/testspeed", s).name, "old.xml")
      self.assertEqual(common.model("libs/newer/testspeed", {"path": "repo:old.xml"}).name, "old.xml")


if __name__ == "__main__":
  unittest.main()
