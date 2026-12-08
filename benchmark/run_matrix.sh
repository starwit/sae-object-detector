#!/bin/bash
# Runs the benchmark scenarios for the current code and, if given, an old version (baseline) of the detector.
# Starts and stops its own Valkey on port 6390 (docker or valkey-server).
#
# Usage (from anywhere): [MODELS="trt pt pt16"] benchmark/run_matrix.sh <video> [baseline code dir]
#   MODELS selects the settings.bench.<model>.yaml variants (default: the NVIDIA variants "trt pt pt16",
#   e.g. MODELS="arc ov cpu" on an Intel machine)
# Result: benchmark/results-matrix-<host>-<time>.jsonl and a summary table
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

USAGE="Usage: $0 <video> [baseline code dir]"
[ $# -ge 1 ] || die "$USAGE"
VIDEO=$(realpath "$1" 2>/dev/null || echo "$1")
BASELINE=${2:+$(realpath "$2")}
MODELS=${MODELS:-trt pt pt16}
RESULTS=results-matrix-$(hostname)-$(date +%Y%m%d-%H%M).jsonl

check_basics "$VIDEO"
[ -z "$BASELINE" ] || [ -f "$BASELINE/main.py" ] || die "No main.py in baseline dir '$BASELINE'"
for model in $MODELS; do [ -f settings.bench.$model.yaml ] || die "No settings.bench.$model.yaml"; done

# Plan all runs first, so progress can be shown as [i/n]
RUNS=()  # entries: name|code dir|settings|streams|mode|fps|description
for code in baseline new; do
    [ $code = baseline ] && [ -z "$BASELINE" ] && continue
    dir=$([ $code = baseline ] && echo "$BASELINE" || echo "..")
    for model in $MODELS; do
        [ $code = baseline ] && [ $model = pt16 ] && continue  # fp16 had no effect in the old code
        s=settings.bench.$model.yaml
        RUNS+=("$code-$model-A|$dir|$s|1|flat|0|1 stream, flat out")
        RUNS+=("$code-$model-B|$dir|$s|8|flat|0|8 streams, flat out")
        RUNS+=("$code-$model-C|$dir|$s|8|realtime|3|8 streams, 3 fps each")
        if [ $model = trt ]; then RUNS+=("$code-$model-C2|$dir|$s|8|realtime|15|8 streams, 15 fps each"); fi
    done
done

start_valkey
echo "== ${#RUNS[@]} runs, ~$(( ${#RUNS[@]} * 3 / 2 )) minutes (models: $MODELS${BASELINE:+, baseline: $BASELINE})"
i=0
for run in "${RUNS[@]}"; do
    IFS='|' read -r name dir settings streams mode fps description <<< "$run"
    i=$((i + 1))
    echo "-- [$i/${#RUNS[@]}] $name: $description"
    bench_quiet "$name" --name "$name" --code-dir "$dir" --settings "$settings" --streams "$streams" --mode "$mode" \
        --fps "$fps" --video "$VIDEO" --warmup 15 --duration 30 --results "$RESULTS"
done

echo
echo "== Summary ($RESULTS)"
$PY summary.py "$RESULTS" | tee "${RESULTS%.jsonl}.txt"
