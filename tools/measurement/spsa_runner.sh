#!/usr/bin/env bash
# SPSA variant runner (macOS): rebuild a staged variant and play a short
# node-limited match against the reference binary, then write score.json.
#
# Usage: spsa_runner.sh <dir> <tag> <params-json> [games]
# Environment:
#   SPSA_REFERENCE  reference engine binary (default ~/koi-run/koi-spsa-base)
#   SPSA_OPENINGS   opening corpus (default tests/data/openings/openings-release-strength-160.txt)
#   SPSA_NODES      nodes per move (default 10000)
#   SPSA_EVAL_FILE  optional NNUE path forwarded via -KoiEvalFile
set -euo pipefail
if [ "$#" -lt 3 ]; then
    echo "usage: spsa_runner.sh <dir> <tag> <params-json> [games]" >&2
    exit 2
fi
dir=$1
tag=$2
games=${4:-50}
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"

reference=${SPSA_REFERENCE:-$HOME/koi-run/koi-spsa-base}
openings=${SPSA_OPENINGS:-tests/data/openings/openings-release-strength-160.txt}
nodes=${SPSA_NODES:-10000}
default_eval="$root/artifacts/networks/koi-v11-hm10-h256-l16-l216-selfplay-7m-sf19.nnue"
if [ "${SPSA_EVAL_FILE+set}" = set ]; then
    eval_file="$SPSA_EVAL_FILE"
elif [ -f "$default_eval" ]; then
    eval_file="$default_eval"
else
    eval_file=""
fi
if [ -e "$dir" ] && [ ! -d "$dir" ]; then
    echo "staging directory points to an existing regular file: $dir" >&2
    exit 2
fi
mkdir -p "$dir"
if [[ ! "$games" =~ ^[1-9][0-9]*$ ]]; then
    echo "games must be a positive integer: $games" >&2
    exit 2
fi
if [[ ! "$nodes" =~ ^[1-9][0-9]*$ ]]; then
    echo "SPSA_NODES must be a positive integer: $nodes" >&2
    exit 2
fi
if [ ! -f "$openings" ]; then
    echo "opening corpus is missing or not a regular file: $openings" >&2
    exit 2
fi
if [ -n "$eval_file" ] && [ ! -f "$eval_file" ]; then
    echo "eval file is missing or not a regular file: $eval_file" >&2
    exit 2
fi
half=$(( games / 2 ))
if [ "$half" -lt 1 ]; then
    half=1
fi
if [ ! -x "$reference" ] || [ -d "$reference" ]; then
    echo "reference engine is missing: $reference" >&2
    exit 3
fi

cleanup() {
    git checkout -- src/ 2>/dev/null || true
}
trap cleanup EXIT

git checkout -- src/ 2>/dev/null || true
if [ -d "$dir/src" ]; then
    cp -R "$dir/src/." src/
fi
cmake --build build/release --target koi koi_replay -j 6 > "$dir/build.log" 2>&1

awk '!/^[[:space:]]*(#|$)/' "$openings" | head -n "$half" > "$dir/openings.txt"
if [ ! -s "$dir/openings.txt" ]; then
    echo "opening corpus produced no playable openings: $openings" >&2
    exit 2
fi

match_args=(-KoiOwnBook false -OpponentOwnBook false)
if [ -n "$eval_file" ]; then
    python3 - "$eval_file" "$dir/opponent-options.json" <<'PY'
import json
import pathlib
import sys

pathlib.Path(sys.argv[2]).write_text(
    json.dumps({"EvalFile": sys.argv[1]}) + "\n",
    encoding="utf-8",
    newline="\n",
)
PY
    match_args+=(-KoiEvalFile "$eval_file" -OpponentOptionsJsonPath "$dir/opponent-options.json")
fi

for color in white black; do
    pwsh -NoProfile -File tools/stability/uci_match.ps1 \
        -KoiPath build/release/koi \
        -OpponentPath "$reference" \
        -KoiColor "$color" \
        -Games 1 \
        -Nodes "$nodes" \
        -CompactSearchInfo \
        -ReplayPath build/release/koi-replay \
        -OpeningFile "$dir/openings.txt" \
        -OutputDirectory "$dir/match-$color" \
        "${match_args[@]}" > "$dir/match-$color.log" 2>&1
done

python3 - "$dir/match-white" "$dir/match-black" "$dir/score.json" <<'PY'
import json
import os
import pathlib
import sys
import tempfile

scores = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
total = 0.0
count = 0
for match_dir in sys.argv[1:3]:
    files = sorted(pathlib.Path(match_dir).glob("*.json"))
    if not files:
        continue
    document = json.loads(files[-1].read_text(encoding="utf-8"))
    color = str(document.get("configuration", {}).get("koi_color", "white")).lower()
    for game in document.get("games", []):
        result = game.get("result")
        if result in scores:
            value = scores[result]
            total += value if color == "white" else 1.0 - value
            count += 1
if count == 0:
    raise SystemExit("spsa_runner: no completed games produced a score")
out_path = pathlib.Path(sys.argv[3])
fd, tmp_name = tempfile.mkstemp(prefix=".score.", suffix=".tmp", dir=str(out_path.parent))
try:
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps({"score": total / count, "games": count}))
    os.replace(tmp_name, out_path)
except BaseException:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise
PY
echo "VARIANT-SCORE $tag $(cat "$dir/score.json")"
