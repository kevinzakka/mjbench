#!/usr/bin/env bash
# Build the published page into _site/. Cloudflare Pages runs this on every push to main.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf _site
mkdir _site
cp -r site/*.html site/*.css site/*.js site/*.json site/media _site/

machines=(data/*/)
if ((${#machines[@]} == 1)); then
  python3 analysis/build.py --out _site/data.json
else  # one data file per machine, listed for the header's switch
  for d in "${machines[@]}"; do
    id="$(basename "$d")"
    python3 analysis/build.py --machine "$id" --out "_site/$id.json"
  done
  python3 - "${machines[@]}" > _site/machines.json <<'PY'
import json, pathlib, sys
ids = [pathlib.Path(d).name for d in sys.argv[1:]]
cfg = [json.load(open(f"config/machines/{i}.json")) for i in ids]
print(json.dumps([{"id": m["id"], "name": m["name"], "arch": m["arch"], "file": f"{m['id']}.json"} for m in cfg]))
PY
fi
