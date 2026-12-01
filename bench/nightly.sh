#!/usr/bin/env bash
# Measure new commits on mujoco main and push the records. PUSH=0 to skip the push.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
: "${MJBENCH_MACHINE:?}"
mkdir -p .cache/logs
exec > >(tee -a ".cache/logs/nightly-$(date +%F).log") 2>&1
exec 9> .cache/nightly.lock
flock -n 9 || exit 0

# Only committed code times anything, and only data is pushed.
[[ "$(git branch --show-current)" == main && -z "$(git status --porcelain -- . ':!data')" ]] || { echo "not a clean main"; exit 1; }
git pull -q --ff-only
[[ -z "$(git log --oneline '@{u}..' -- . ':!data')" ]] || { echo "unpushed code"; exit 1; }
python3 bench/common.py
bench/guard.sh || exit 0
bench/prepare.sh

new="$(python3 bench/select_commits.py --new)"
mapfile -t todo < <(printf "%s" "$new")
echo "$(date +%T) ${#todo[@]} new commits"
((${#todo[@]})) || exit 0

built=()
for s in "${todo[@]}"; do
  bench/build_commit.sh "$s" && built+=("$s") || true
done
python3 bench/unbuilt.py "${todo[@]}"

if ((${#built[@]})); then
  bench/guard.sh || exit 0
  python3 bench/bench.py "${built[@]}"
fi

python3 analysis/build.py --out .cache/check.json
git add data/
git diff --cached --quiet && exit 0
git commit -q -m "Time MuJoCo through $(python3 bench/select_commits.py --newest)"
[[ "${PUSH:-1}" == 1 ]] && git push -q
bench/prune.sh
