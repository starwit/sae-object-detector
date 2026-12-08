# Shared helpers for the run_*.sh scripts. Source it from benchmark/.

PY="$(cd .. && pwd)/.venv/bin/python"  # not realpath: that resolves the venv symlink to the system python
PORT=6390

die() { echo "ERROR: $*" >&2; exit 1; }

check_basics() { # video
    [ -x "$PY" ] || die "No venv at .venv. Run 'poetry install' in the repository root first."
    [ -f "$1" ] || die "Video '$1' not found."
    $PY -c "from turbojpeg import TurboJPEG; TurboJPEG()" 2>/dev/null \
        || die "libturbojpeg not found (needed by producer and detector). Install it, e.g. 'sudo apt install libturbojpeg0'."
}

# Starts a private Valkey on $PORT without persistence (docker, else valkey-server) and stops it on exit.
# bench.py flushes it before every run, so it refuses a port that is already in use.
start_valkey() {
    if $PY -c "import socket, sys; sys.exit(0 if socket.socket().connect_ex(('localhost', $PORT)) == 0 else 1)"; then
        die "Port $PORT is already in use. The benchmark flushes its Valkey, so it needs its own: stop whatever runs on $PORT."
    fi
    VALKEY_PID=""
    trap stop_valkey EXIT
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
}

stop_valkey() {
    if [ -n "${VALKEY_PID:-}" ]; then kill "$VALKEY_PID" 2>/dev/null || true; fi
    docker stop od-bench-valkey >/dev/null 2>&1 || true
}

# Runs bench.py with the given arguments and prints one short result line (the full result goes to --results)
bench_quiet() { # label bench.py args...
    local label=$1; shift
    local out
    if out=$($PY bench.py "$@" 2>&1 | tail -1) && [ "${out:0:1}" = "{" ]; then
        echo "$out" | $PY summary.py --short -
    else
        echo "   FAILED: $label ($out), see logs/"
    fi
}

# Hardware and software versions, so results from other machines can be compared
write_sysinfo() { # file
    {
        echo "## host";     hostname; uname -r
        echo "## cpu";      lscpu | grep -v -E '^(Flags|Vulnerability)'
        echo "## memory";   head -1 /proc/meminfo
        echo "## gpu";      (command -v lspci >/dev/null && lspci -k | grep -A3 -E 'VGA|Display|3D') || echo "lspci not available"
        if command -v nvidia-smi >/dev/null; then
            echo "## nvidia"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
        fi
        echo "## openvino"; $PY -c "
import openvino as ov
core = ov.Core()
print(ov.__version__)
for d in core.available_devices:
    print(d, core.get_property(d, 'FULL_DEVICE_NAME'))
" 2>&1 | tail -5
        echo "## versions"; $PY -c "
import importlib.metadata as m
for p in ('torch', 'torchvision', 'ultralytics', 'openvino', 'tensorrt-cu12'):
    try:
        print(p, m.version(p))
    except m.PackageNotFoundError:
        print(p, 'not installed')
" 2>&1
        echo "## code";     git -C .. rev-parse --short HEAD 2>/dev/null || echo unknown
    } > "$1" 2>&1
}
