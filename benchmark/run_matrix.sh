#!/bin/bash
# Runs the benchmark scenarios for the current code and, if given, an old version (baseline) of the detector.
# Usage: [MODELS="trt pt pt16"] ./run_matrix.sh <video> [baseline code dir]
#   MODELS selects the settings.bench.<model>.yaml variants (default: the NVIDIA variants "trt pt pt16",
#   e.g. MODELS="arc ov cpu" on an Intel machine)
# Requires a private Valkey on port 6390: docker run -d --rm --name od-bench-valkey -p 6390:6379 valkey/valkey:8 valkey-server --save "" --appendonly no
set -u
VIDEO=${1:?Usage: ./run_matrix.sh <video> [baseline code dir]}
BASELINE=${2:-}
MODELS=${MODELS:-trt pt pt16}
PY=../.venv/bin/python
run() { # name code_dir settings streams mode fps
    $PY bench.py --name "$1" --code-dir "$2" --settings "$3" --streams "$4" --mode "$5" --fps "$6" --video "$VIDEO" --warmup 15 --duration 30 | tail -1
}
NEW=..
for code in baseline new; do
    [ $code = baseline ] && [ -z "$BASELINE" ] && continue
    dir=$([ $code = baseline ] && echo "$BASELINE" || echo "$NEW")
    for model in $MODELS; do
        [ $code = baseline ] && [ $model = pt16 ] && continue  # fp16 had no effect in the old code
        s=settings.bench.$model.yaml
        run "$code-$model-A"  "$dir" $s 1 flat 0
        run "$code-$model-B"  "$dir" $s 8 flat 0
        run "$code-$model-C"  "$dir" $s 8 realtime 3
        if [ $model = trt ]; then run "$code-$model-C2" "$dir" $s 8 realtime 15; fi
    done
done
