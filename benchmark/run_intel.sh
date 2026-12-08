#!/bin/bash
# Benchmarks the object detector with OpenVINO on an Intel GPU (integrated or discrete Arc) and packs the results.
#
# Usage (from anywhere): benchmark/run_intel.sh <video>
#   video              any traffic video to feed
#   OD_QUICK=1         short runs, batch 1 and 8 only: checks the setup in a few minutes
#   OD_ALLOW_NO_GPU=1  continue even if OpenVINO finds no GPU (then OpenVINO runs on the CPU; for testing the script)
#
# Needs: the project venv (poetry install), docker or valkey-server, a free port 6390.
# Optional: intel_gpu_top (package intel-gpu-tools, needs root or CAP_PERFMON) for GPU utilization.
# Result: benchmark/results-<host>-<time>.tgz
set -euo pipefail
cd "$(dirname "$0")"

PY="$(cd .. && pwd)/.venv/bin/python"  # not realpath: that resolves the venv symlink to the system python
[ $# -ge 1 ] || { echo "Usage: $0 <video>" >&2; exit 1; }
VIDEO=$(realpath "$1" 2>/dev/null || echo "$1")
PORT=6390
QUICK=${OD_QUICK:-0}
OUT=results-$(hostname)-$(date +%Y%m%d-%H%M)

die() { echo "ERROR: $*" >&2; exit 1; }

# ---------------------------------------------------------------- pre-flight
[ -x "$PY" ] || die "No venv at .venv. Run 'poetry install' in the repository root first."
[ -f "$VIDEO" ] || die "Video '$VIDEO' not found."

$PY -c "from turbojpeg import TurboJPEG; TurboJPEG()" 2>/dev/null \
    || die "libturbojpeg not found (needed by producer and detector). Install it, e.g. 'sudo apt install libturbojpeg0'."

echo "== OpenVINO devices"
$PY -c "
import openvino as ov
core = ov.Core()
print('OpenVINO', ov.__version__)
for d in core.available_devices:
    print(f'  {d}: {core.get_property(d, \"FULL_DEVICE_NAME\")}')
"
# OpenVINO also lists other vendors' OpenCL GPUs (e.g. NVIDIA) as GPU, but cannot run on them
if ! $PY -c "
import openvino as ov, sys
core = ov.Core()
sys.exit(0 if any(d.startswith('GPU') and 'Intel' in core.get_property(d, 'FULL_DEVICE_NAME') for d in core.available_devices) else 1)"; then
    if [ "${OD_ALLOW_NO_GPU:-0}" = 1 ]; then
        echo "WARNING: OpenVINO finds no Intel GPU, continuing anyway (OD_ALLOW_NO_GPU=1): OpenVINO will run on the CPU"
    else
        die "OpenVINO finds no Intel GPU. Install Intel's GPU compute runtime (Level Zero / OpenCL, e.g. packages intel-opencl-icd and libze1 / intel-level-zero-gpu) and add your user to the group 'render' (log in again afterwards)."
    fi
fi

if command -v intel_gpu_top >/dev/null; then
    if (timeout 2 intel_gpu_top -J -s 500 2>&1 || true) | grep -q '"engines"'; then
        echo "== intel_gpu_top works, GPU utilization will be measured"
    else
        echo "WARNING: intel_gpu_top cannot read the GPU (try: sudo setcap cap_perfmon=ep \$(command -v intel_gpu_top)); GPU utilization will be empty"
    fi
else
    echo "WARNING: intel_gpu_top not installed (package intel-gpu-tools); GPU utilization will be empty"
fi

# ---------------------------------------------------------------- private Valkey
if $PY -c "import socket, sys; sys.exit(0 if socket.socket().connect_ex(('localhost', $PORT)) == 0 else 1)"; then
    die "Port $PORT is already in use. The benchmark flushes its Valkey, so it needs its own: stop whatever runs on $PORT."
fi
VALKEY_PID=""
cleanup() {
    if [ -n "$VALKEY_PID" ]; then kill "$VALKEY_PID" 2>/dev/null || true; fi
    docker stop od-bench-valkey >/dev/null 2>&1 || true
}
trap cleanup EXIT
if docker info >/dev/null 2>&1; then
    docker run -d --rm --name od-bench-valkey -p $PORT:6379 valkey/valkey:8 valkey-server --save '' --appendonly no >/dev/null
elif command -v valkey-server >/dev/null; then
    valkey-server --port $PORT --save '' --appendonly no >/dev/null &
    VALKEY_PID=$!
else
    die "Neither docker (usable by this user) nor valkey-server is available to start a private Valkey."
fi
for _ in $(seq 50); do
    $PY -c "import valkey; valkey.Valkey(port=$PORT).ping()" 2>/dev/null && break
    sleep 0.2
done
$PY -c "import valkey; valkey.Valkey(port=$PORT).ping()" || die "Valkey on port $PORT did not come up"
echo "== Valkey running on port $PORT"

# ---------------------------------------------------------------- models
# Two exports: batch=1 lets ultralytics run whole batches in one request (LATENCY mode),
# batch=8 makes it run one async request per image (CUMULATIVE_THROUGHPUT mode)
export_openvino() { # batch target_dir
    [ -d "models/$2" ] && return
    echo "== Exporting OpenVINO model with batch=$1 to models/$2"
    rm -rf models/.export && mkdir -p models/.export
    [ -f models/yolov8m.pt ] && cp models/yolov8m.pt models/.export/
    (cd models/.export && $PY -c "from ultralytics import YOLO; YOLO('yolov8m.pt').export(format='openvino', imgsz=(736, 1280), dynamic=True, batch=$1)" > export.log 2>&1) \
        || { tail -20 models/.export/export.log; die "Export failed"; }
    [ -f models/yolov8m.pt ] || cp models/.export/yolov8m.pt models/
    mv models/.export/yolov8m_openvino_model "models/$2"
    rm -rf models/.export
}
export_openvino 1 yolov8m_b1_openvino_model
export_openvino 8 yolov8m_b8_openvino_model

# ---------------------------------------------------------------- measurements
mkdir -p "$OUT/logs"
{
    echo "## host";    hostname; uname -r
    echo "## cpu";     lscpu
    echo "## memory";  head -1 /proc/meminfo
    echo "## gpu";     (command -v lspci >/dev/null && lspci -k | grep -A3 -E 'VGA|Display|3D') || echo "lspci not available"
    echo "## openvino"; $PY -c "
import openvino as ov
core = ov.Core()
print(ov.__version__)
for d in core.available_devices:
    print(d, core.get_property(d, 'FULL_DEVICE_NAME'))
"
    echo "## versions"; $PY -c "import torch, ultralytics; print('torch', torch.__version__, 'ultralytics', ultralytics.__version__)"
    echo "## code";    git -C .. rev-parse --short HEAD 2>/dev/null || echo unknown
} > "$OUT/sysinfo.txt" 2>&1

if [ "$QUICK" = 1 ]; then
    BATCHES="1 8"; WARMUP=5; DURATION=10; ITERS=5; CEIL_BATCHES=1,8
    echo "== Quick mode: ~5 minutes"
else
    BATCHES="1 2 4 8"; WARMUP=15; DURATION=30; ITERS=20; CEIL_BATCHES=1,4,8
    echo "== Full run: ~20 minutes"
fi

echo "== Model ceiling (raw model speed)"
for m in b1 b8; do
    echo "### intel:gpu $m" >> "$OUT/ceiling.txt"
    $PY model_ceiling.py "models/yolov8m_${m}_openvino_model" --device intel:gpu --batches $CEIL_BATCHES --iters $ITERS >> "$OUT/ceiling.txt" 2>&1 || echo "failed" >> "$OUT/ceiling.txt"
done
echo "### intel:cpu b1" >> "$OUT/ceiling.txt"
$PY model_ceiling.py models/yolov8m_b1_openvino_model --device intel:cpu --batches 1 --iters 3 >> "$OUT/ceiling.txt" 2>&1 || echo "failed" >> "$OUT/ceiling.txt"
grep -E "^###|^batch|Using OpenVINO" "$OUT/ceiling.txt" || true

bench() { # name model streams mode fps [max batch size]
    local args=(--name "intel-$1" --settings settings.bench.arc.yaml --video "$VIDEO" --streams "$3" --mode "$4" --fps "$5"
                --warmup $WARMUP --duration $DURATION --results "$OUT/results.jsonl"
                --detector-env "MODEL__WEIGHTS_PATH=$PWD/models/yolov8m_$2_openvino_model")
    [ -n "${6:-}" ] && args+=(--max-batch-size "$6")
    echo "-- $1"
    $PY bench.py "${args[@]}" | tail -1 || echo "run $1 failed, see $OUT/logs"
    cp logs/intel-$1.*.log "$OUT/logs/" 2>/dev/null || true
}

echo "== Detector benchmarks"
for m in b1 b8; do
    for bs in $BATCHES; do bench "$m-1stream-bs$bs" $m 1 flat 0 $bs; done
    [ "$QUICK" = 1 ] || bench "$m-8streams" $m 8 flat 0
done
[ "$QUICK" = 1 ] || bench "b1-8streams-realtime3fps" b1 8 realtime 3

# ---------------------------------------------------------------- summary
echo "== Summary"
$PY - "$OUT/results.jsonl" <<'PYEOF' | tee "$OUT/summary.txt"
import json, sys
print(f"{'run':38} {'fps':>6} {'gpu%':>5} {'cpu ms/f':>9} {'batch':>6} {'p50 ms':>8}  device")
try:
    lines = open(sys.argv[1]).read().splitlines()
except FileNotFoundError:
    lines = []
for line in lines:
    r = json.loads(line)
    fmt = lambda v: '-' if v is None else v
    print(f"{r['name']:38} {r['fps']:>6} {fmt(r['gpu_util']):>5} {r['cpu_ms_per_frame']:>9} {fmt(r['stages'].get('avg_batch')):>6} "
          f"{fmt(r['lat_p50_ms']):>8}  {fmt(r.get('openvino_device'))}")
    if r.get('openvino_device') and 'GPU' not in r['openvino_device']:
        print('   ^ WARNING: OpenVINO did not run on the GPU')
PYEOF

tar czf "$OUT.tgz" "$OUT"
echo
echo "Done. Please send: $(realpath "$OUT.tgz")"
