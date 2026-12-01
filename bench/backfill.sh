#!/usr/bin/env bash
# Measure a whole window for a new machine series: backfill.sh ["3 months ago"]
# Builds first, then times in progressive passes (every 16th commit, 8th, ... all), then validates.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
: "${MJBENCH_MACHINE:?}"
NSLOT="${NSLOT:-3}"
python3 bench/common.py || exit 1
bench/prepare.sh || exit 1
built() { [[ -x ".cache/libs/$1/testspeed" ]]; }

mapfile -t all < <(python3 bench/select_commits.py --since "${1:-3 months ago}")
echo "$(date +%T) ${#all[@]} commits"

todo=(); for s in "${all[@]}"; do built "$s" || todo+=("$s"); done
chunk=$(( (${#todo[@]} + NSLOT - 1) / NSLOT ))
mkdir -p .cache/logs
for ((k = 0; k < NSLOT; k++)); do
  ( for s in "${todo[@]:$((k * chunk)):$chunk}"; do
      SLOT=$k JOBS=$(( $(nproc) / NSLOT )) bench/build_commit.sh "$s" || true
    done ) > ".cache/logs/build-slot$k.log" 2>&1 &
done
wait
for s in "${all[@]}"; do built "$s" || SLOT=0 bench/build_commit.sh "$s" >> .cache/logs/build-retry.log 2>&1 || true; done
python3 bench/unbuilt.py "${all[@]}"
ok=(); for s in "${all[@]}"; do built "$s" && ok+=("$s"); done
echo "$(date +%T) built ${#ok[@]}/${#all[@]}"

declare -A seen
for stride in 16 8 4 2 1; do
  pass=()
  for ((i = 0; i < ${#ok[@]}; i += stride)); do
    s="${ok[$i]}"; [[ -n "${seen[$s]:-}" ]] || { pass+=("$s"); seen[$s]=1; }
  done
  s="${ok[-1]}"; [[ -n "${seen[$s]:-}" ]] || { pass+=("$s"); seen[$s]=1; }
  ((${#pass[@]})) || continue
  echo "$(date +%T) stride $stride: ${#pass[@]} commits"
  python3 bench/bench.py "${pass[@]}"
  python3 analysis/build.py || true
done

mapfile -t sample < <(printf "%s\n" "${ok[@]}" | python3 -c 'import random,sys; v=sys.stdin.read().split(); random.seed(7); print("\n".join(random.sample(v, min(16, len(v)))))')
rm -rf .cache/build-[0-9]* .cache/mujoco-src-[0-9]*
python3 bench/bench.py "${sample[@]}" --force --out .cache/validate
python3 bench/validate.py "data/$MJBENCH_MACHINE" ".cache/validate/$MJBENCH_MACHINE" | tee "data/$MJBENCH_MACHINE/validation.txt"
