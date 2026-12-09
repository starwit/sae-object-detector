#!/bin/bash
# Runs the benchmark scenarios for the current code and, if given, an old version (baseline) of the detector.
# Starts and stops its own Valkey on port 6390 (docker or valkey-server).
#
# Usage (from anywhere): [MODELS="trt pt pt16"] benchmark/run_matrix.sh <video> [baseline code dir]
#   MODELS selects the settings.bench.<model>.yaml variants (default: the NVIDIA variants "trt pt pt16",
#   e.g. MODELS="arc" on an Intel GPU, MODELS="ov cpu" on the CPU). Missing models are built (build_model.py).
# Result: benchmark/results-matrix-<host>-<time>/ (results, summary, model ceiling, system info, logs) and a .tgz of it
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

USAGE="Usage: $0 <video> [baseline code dir]"
[ $# -ge 1 ] || die "$USAGE"
VIDEO=$(realpath "$1" 2>/dev/null || echo "$1")
BASELINE=${2:+$(realpath "$2")}
MODELS=${MODELS:-trt pt pt16}
OUT=results-matrix-$(hostname)-$(date +%Y%m%d-%H%M)

check_basics "$VIDEO"
[ -z "$BASELINE" ] || [ -f "$BASELINE/main.py" ] || die "No main.py in baseline dir '$BASELINE'"
HAS_CUDA=$($PY -c "import torch; print(int(torch.cuda.is_available()))")
for model in $MODELS; do
    [ -f settings.bench.$model.yaml ] || die "No settings.bench.$model.yaml"
    device=$($PY -c "import yaml; print(yaml.safe_load(open('settings.bench.$model.yaml'))['model'].get('device', 'cuda'))")
    [[ $device != cuda* ]] || [ "$HAS_CUDA" = 1 ] \
        || die "'$model' needs an NVIDIA GPU (device: $device), but CUDA is not available. Choose other variants, e.g. MODELS=arc"
done
echo "== Models (missing ones are built)"
for model in $MODELS; do
    $PY -u build_model.py settings.bench.$model.yaml 2>&1 | tee -a models/build.log \
        | grep --line-buffered '^\[build\]' | sed 's/^\[build\]/  /' || true
    weights=$($PY -c "import yaml; print(yaml.safe_load(open('settings.bench.$model.yaml'))['model']['weights_path'])")
    [ -e "$weights" ] || die "Building '$weights' for '$model' failed, see benchmark/models/build.log"
done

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

mkdir -p "$OUT/logs"
write_sysinfo "$OUT/sysinfo.txt"

echo "== Model ceiling (raw model speed, no pipeline)"
for model in $MODELS; do
    s=settings.bench.$model.yaml
    device=$($PY -c "import yaml; print(yaml.safe_load(open('$s'))['model'].get('device', 'cuda'))")
    # The CPU does ~3 fps: batch 1 only, few iterations
    if [ "$device" = cpu ]; then ceil=(--batches 1 --iters 5); else ceil=(--batches 1,2,4,8 --iters 30); fi
    echo "### $model" >> "$OUT/ceiling.txt"
    if out=$($PY model_ceiling.py --settings "$s" "${ceil[@]}" 2>&1); then
        echo "$out" | grep '^batch' | sed "s/^/   $model: /"
    else
        echo "   $model: FAILED, see $OUT/ceiling.txt"
    fi
    echo "$out" >> "$OUT/ceiling.txt"
done

start_valkey
echo "== ${#RUNS[@]} runs, ~$(( ${#RUNS[@]} * 3 / 2 )) minutes (models: $MODELS${BASELINE:+, baseline: $BASELINE})"
i=0
for run in "${RUNS[@]}"; do
    IFS='|' read -r name dir settings streams mode fps description <<< "$run"
    i=$((i + 1))
    echo "-- [$i/${#RUNS[@]}] $name: $description"
    bench_quiet "$name" --name "$name" --code-dir "$dir" --settings "$settings" --streams "$streams" --mode "$mode" \
        --fps "$fps" --video "$VIDEO" --warmup 15 --duration 30 --results "$OUT/results.jsonl"
    cp logs/"$name".*.log "$OUT/logs/" 2>/dev/null || true
done

echo
echo "== Summary"
$PY summary.py "$OUT/results.jsonl" | tee "$OUT/summary.txt"
tar czf "$OUT.tgz" "$OUT"
echo
echo "Results: $(realpath "$OUT") (packed: $OUT.tgz)"
