#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
C="$ROOT/.cache"
cfg() { python3 -c "import json,sys; print(json.load(open('$ROOT/config/scenes.json'))[sys.argv[1]])" "$1"; }
mkdir -p "$C"

[[ -d "$C/mujoco-src/.git" ]] || git clone -q https://github.com/google-deepmind/mujoco.git "$C/mujoco-src"
git -C "$C/mujoco-src" fetch -q origin main

rev="$(cfg scenes_rev)"
if [[ "$(cat "$C/scenes/.rev" 2>/dev/null)" != "$rev" ]]; then
  rm -rf "$C/scenes"; mkdir -p "$C/scenes"
  git -C "$C/mujoco-src" archive "$rev" model test/benchmark/testdata | tar -x -C "$C/scenes"
  echo "$rev" > "$C/scenes/.rev"
fi

rev="$(cfg menagerie_rev)"
if [[ ! -d "$C/menagerie/.git" ]]; then  # only the models used, without the history's files: 3 GB otherwise
  git clone -q --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git "$C/menagerie"
  git -C "$C/menagerie" sparse-checkout set aloha ms_human_700 sharpa_wave
fi
git -C "$C/menagerie" cat-file -e "$rev^{commit}" 2>/dev/null || git -C "$C/menagerie" fetch -q origin
git -C "$C/menagerie" checkout -q --detach "$rev"

for ref in $(python3 -c "import json; c=json.load(open('$ROOT/config/scenes.json')); print(*{c['reference'], *(s['reference'] for s in c['scenes'] if 'reference' in s)})"); do
  "$ROOT/bench/build_commit.sh" "$ref"
done
