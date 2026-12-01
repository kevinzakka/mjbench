#!/usr/bin/env bash
# build_commit.sh SHA  (env: SLOT, JOBS) -> .cache/libs/<sha>/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# A library holds its source paths, so it is the same build only in the same folder: a timed commit's, if it has one.
SLOT="${SLOT-$(cat "$ROOT"/data/"${MJBENCH_MACHINE:-*}"/"$1".json 2>/dev/null | python3 -c 'import json,sys; t=sys.stdin.read(); print(json.loads(t)["commit"].get("slot", "") if t else "")' || true)}"
MAIN="$ROOT/.cache/mujoco-src"
SRC="$MAIN${SLOT:+-$SLOT}"
BUILD="$ROOT/.cache/build${SLOT:+-$SLOT}"
JOBS="${JOBS:-$(nproc)}"
FAILLOGS="$ROOT/.cache/faillogs"
[[ -d "$SRC" ]] || git clone -q "$MAIN" "$SRC"
[[ "$SRC" == "$MAIN" ]] || git -C "$SRC" fetch -q "$MAIN" '+refs/remotes/origin/main:refs/remotes/origin/main'

sha="$(git -C "$SRC" rev-parse --short=9 "$1")"
OUT="$ROOT/.cache/libs/$sha"
if [[ -x "$OUT/testspeed" ]]; then echo "$sha: cached"; exit 0; fi

git -C "$SRC" checkout -q -f --detach "$sha"
PATCHED=""

build() {
  cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
    -DMUJOCO_BUILD_EXAMPLES=OFF -DMUJOCO_BUILD_SIMULATE=OFF -DMUJOCO_BUILD_STUDIO=OFF \
    -DMUJOCO_BUILD_TESTS=OFF -DMUJOCO_TEST_PYTHON_UTIL=OFF > "$BUILD.configure.log" 2>&1 \
    || { echo configure; return 1; }
  cmake --build "$BUILD" --target mujoco -j "$JOBS" > "$BUILD.build.log" 2>&1 \
    || { echo build; return 1; }
}

for attempt in 1 2 3; do
  if stage=$(build); then break; fi
  mkdir -p "$FAILLOGS"
  cp "$BUILD.configure.log" "$FAILLOGS/$sha.attempt$attempt.configure.log" 2>/dev/null || true
  cp "$BUILD.build.log" "$FAILLOGS/$sha.attempt$attempt.build.log" 2>/dev/null || true
  echo "$sha: $stage failed, attempt $attempt"
  if [[ $attempt == 3 ]]; then echo "$sha: giving up"; exit 1; fi
  # Newer GCC promotes some warnings to errors via the repo's -Werror. If that is all that
  # failed, retry without -Werror; codegen is unaffected.
  if [[ -z "$PATCHED" && $stage == build ]] && grep -q -- "-Werror" "$BUILD.build.log" \
      && ! grep -E "error:" "$BUILD.build.log" | grep -qvE "\[-Werror|binary constants are a C2X"; then
    sed -i '/^ *-Werror$/d' "$SRC/cmake/MujocoOptions.cmake"
    PATCHED="built without -Werror"
    continue
  fi
  # Stale FetchContent state (e.g. qhull patch re-applied) only clears with a clean build dir.
  [[ $stage == configure || $attempt == 2 ]] && rm -rf "$BUILD"
  sleep 5
done

TMP="$OUT.tmp.$$"
rm -rf "$TMP"; mkdir -p "$TMP/lib"
# Only this build's library: the build dir can hold stale .so files from other commits.
real="$(readlink -f "$BUILD/lib/libmujoco.so")"
cp -a "$real" "$TMP/lib/"
soname="$(readelf -d "$real" | sed -n 's/.*SONAME.*\[\(.*\)\]/\1/p')"
for link in "$soname" libmujoco.so; do
  [[ "$link" == "$(basename "$real")" ]] || ln -sf "$(basename "$real")" "$TMP/lib/$link"
done
cp -a "$SRC/include" "$TMP/include"

g++ -O2 -std=c++20 -pthread "$ROOT/runner/testspeed.cc" -I "$TMP/include" \
  -L "$TMP/lib" -lmujoco -Wl,-rpath,'$ORIGIN/lib' -o "$TMP/testspeed" \
  || { echo "$sha: runner compile failed"; rm -rf "$TMP"; exit 1; }

position="$(git -C "$SRC" rev-list --first-parent --count "$sha")"
git -C "$SRC" show -s --format='%H%x00%h%x00%cI%x00%an%x00%s' --abbrev=9 "$sha" \
  | PATCHED="$PATCHED" POSITION="$position" SLOT="$SLOT" python3 -c '
import json, os, sys
sha, short, date, author, subject = sys.stdin.read().rstrip("\n").split("\x00")
d = {"sha": sha, "short": short, "date": date, "author": author, "subject": subject,
     "position": int(os.environ["POSITION"])}
if os.environ["PATCHED"]:
  d["patched"] = os.environ["PATCHED"]
if os.environ["SLOT"]:
  d["slot"] = os.environ["SLOT"]
print(json.dumps(d))' > "$TMP/commit.json"
[[ -n "$PATCHED" ]] && git -C "$SRC" checkout -q -f -- .
rm -rf "$TMP/include"
rm -rf "$OUT"; mv "$TMP" "$OUT"

resolved="$(ldd "$OUT/testspeed" | awk '/libmujoco/ {print $3}')"
if [[ "$(readlink -f "$resolved")" != "$(readlink -f "$OUT/lib/$soname")" ]]; then
  echo "$sha: runner loads $resolved, not this build"; rm -rf "$OUT"; exit 1
fi
echo "$sha: built"
