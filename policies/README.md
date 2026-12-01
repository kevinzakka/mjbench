Training for the policy scenes. Nothing here is needed to run the benchmark: each scene in `scenes/` already holds its
weights. The walkers train in [mjlab](https://github.com/mujocolab/mjlab).

| Scene | Train | Build |
|---|---|---|
| `go1_terrain` | `go1_rough.py` | `mjlab_export.py`, then `scenes/go1_walk.py` |
| `g1_pushrod` | mjlab's G1 tracking task | `mjlab_export.py`, then `scenes/g1_walk.py` |
| `ms_human_walk` | `scenes/ms_human_retarget.py` on a LAFAN1 clip, then `ms_human_track.py` | `scenes/ms_human_walk.py` |
| `sharpa_baoding` | | `scenes/sharpa_baoding.py` on `weights/sharpa_baoding.npz` |
