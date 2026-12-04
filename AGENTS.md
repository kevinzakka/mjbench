# AGENTS.md

Instructions for anyone, human or coding agent, changing mjbench. Read this before editing.

## What this is

mjbench times `mj_step` for every engine commit on MuJoCo `main`, on fixed machines, and publishes a static dashboard.

## Layout

```
config/scenes.json         reference commit, pinned scene and menagerie revisions, the scenes
config/machines/<id>.json  one per machine series: hardware, pinned cores, toolchain
bench/                     prepare, select, build, bench (timing), fingerprint, engine hash, nightly, backfill
runner/                    testspeed (JSON) and the single-header policy runner (policy.h)
scenes/                    scene builders and what they need: keyframes, control files, policy scenes
policies/                  training code for the policy scenes (mjlab)
analysis/build.py          data/<machine>/*.json -> site/data.json
data/<machine>/<sha>.json  one record per commit; the only thing the bench machine pushes
site/                      the dashboard: index.html, app.js, app.css (design language at its top), media/ (from render.py);
                           serve.py previews it, stage.sh builds the published copy
tests/                     the analysis, on made-up records: python3 -m unittest discover tests
```

## Invariants

- **A series never changes.** For one machine id, never change the reference commit, scene or menagerie revisions, cores, pairs, toolchain or runner sources. Changing any of them starts a new series, with a new machine id.
- **Never time on a busy machine.** Timing runs pinned, one scene per core, with the load below the machine's `max_load`. Nothing else runs on the machine meanwhile: no training, no rendering, no builds.
- **A scene too slow for pairs is timed alone,** after the others (`run_scene`): with one pair, the commit would run beside the other scenes and the reference after them.
- **A scene is a workload, defined in full.** Its model, start state (a `test` keyframe, `init` for a policy scene), controls (testspeed noise, a `ctrl` file, or a policy), step count and reference build (the config's, unless the scene names its own because that one cannot load it) are part of it. If any of these change, the scene's history is invalid. Re-measure it, and first delete its entries from every `.cache/libs/<sha>/fingerprint.json`, because fingerprints are cached by scene name.
- **Check that the timed window covers what the scene is about.** Watch the rollout before adding or changing a scene: its main event should happen inside the window, from a clean start state (no penetration).
- **Prefer closed loop where the task needs it.** Policies drive anything that would fail without feedback (balance, in-hand manipulation). Position-target replays are acceptable when they are closed at the servo level and their contact outcome is stable across the window. Check this by timing the replay on the oldest and newest commits and comparing contacts and rows.
- **Policy scenes are self-contained MJCF.** Weights, normaliser and constants live in `<custom><numeric>` (chunked to at most 500 values for old MuJoCo). Observations come only from sensors in the file, the next row of a clip if there is one, and the last action. The runner times only `mj_step`.
- **Old MuJoCo must load every scene** back to the window's first commit. Check with `.cache/libs/<oldest sha>/testspeed`.

## Verifying

- Claims come with evidence: the command run, the numbers it printed, the frames looked at.
- **Scenes:** render a contact sheet of the start, middle and end of the timed run (`site/render.py --still`) and look at it.
- **Site changes:** screenshot in light and dark at 1440 px and 400 px wide. Drive interactions in real Chrome (the DevTools protocol), not only screenshots.
- **Measurements:** compare against an A/B re-run (`bench/ab.py`) before believing a surprising step.

## Style

- Minimal. No comments that restate code; a docstring says what and why.
- The site follows the design language written at the top of `site/app.css` (three type sizes, colour by role). Add to it rather than around it.
- Stats, not prose, on the page; detail goes in hover cards.
