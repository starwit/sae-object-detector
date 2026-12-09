# Object detector benchmark

Tools to measure how well the object detector uses the GPU, and how much CPU it needs for that.
They run the real stage (`main.py`) against a private Valkey, feed it pre-encoded JPEG frames, and read its output streams.

| File | Purpose |
|---|---|
| `bench.py` | Runs one scenario end to end (producer + detector + measurement) and prints/appends a JSON result |
| `produce.py` | Load generator: publishes JPEG frames from a video to `videosource:streamN` |
| `model_ceiling.py` | Raw model throughput without the pipeline (GPU-resident input, no pre/post-processing) |
| `run_matrix.sh` | Model ceiling plus all scenarios for the current code, and optionally the old code (baseline); packs everything into one results folder |
| `build_model.py` | Builds the model a settings file expects if it is missing (TensorRT engine, OpenVINO export, `.pt` download) |
| `summary.py` | Prints a results file (JSON lines) as a table |
| `common.sh` | Helpers of `run_matrix.sh` (pre-flight checks, private Valkey, progress output, system info) |
| `settings.bench.{trt,pt,pt16}.yaml` | Detector settings per model variant on the GPU (TensorRT engine, PyTorch fp32, PyTorch fp16) |
| `settings.bench.{cpu,ov}.yaml` | Detector settings on the CPU (PyTorch, OpenVINO with `device: intel:cpu`; plain `cpu` would let OpenVINO pick AUTO, i.e. an Intel GPU if present) |
| `settings.bench.arc.yaml` | OpenVINO on an Intel GPU (`device: intel:gpu`, integrated or Arc) |

## Setup

1. For `bench.py` alone, start a **private** Valkey on port 6390 (the `run_*.sh` scripts start and stop their own).
   Do not use a Valkey that other components use: `bench.py` flushes it before every run (and refuses to run against
   port 6379).
   ```bash
   docker run -d --rm --name od-bench-valkey -p 6390:6379 valkey/valkey:8 valkey-server --save "" --appendonly no
   ```
2. The models live in `benchmark/models/` (git-ignored). `run_matrix.sh` builds missing ones itself; for `bench.py`
   alone, build them with `../.venv/bin/python build_model.py settings.bench.trt.yaml [...]`. It downloads `yolov8m.pt`
   if needed and exports at the settings' inference size: TensorRT fp16, dynamic, max batch 8; OpenVINO dynamic, batch 1.
   The engine build takes ~5 minutes. Don't run other GPU work meanwhile; TensorRT uses the free GPU memory for tactic
   selection. The full export output goes to `models/build.log` (with `run_matrix.sh`).
3. The detector and the producer need the system library libturbojpeg (`sudo apt install libturbojpeg0`).
4. The producer reads frames from a video (`--video`, required). Any traffic video works; it
   is scaled to 1280x720 and JPEG-encoded once at startup, so the producer itself stays cheap.

All commands below run from `benchmark/` with the project venv (`../.venv/bin/python`).

## Scenarios

| | Producer | What it shows |
|---|---|---|
| **A** | 1 stream, `--mode flat` | Replay of a single stream as fast as the detector can go |
| **B** | 8 streams, `--mode flat` | Maximum throughput with many cameras |
| **C** | 8 streams, `--mode realtime --fps 3` | CPU cost per frame at the same, moderate load for every configuration |
| **C2** | 8 streams, `--mode realtime --fps 15` | Real-time load close to the GPU limit (latency) |

Producer modes:
- `flat` keeps the consumer-group lag of each input stream at `--max-lag` (default 16), polling every 5 ms. The detector
  never starves and Valkey never trims unread frames. The detector must run with `redis.input_backpressure.enabled`
  so that the lag is visible (the bench settings do).
- `realtime` publishes each stream at a fixed rate, like cameras. Nothing waits for the detector; if it is too slow,
  latency grows until frames get trimmed (MAXLEN 64).
- `visionlib` publishes through visionlib's `ValkeyPublisher` with backpressure, like a real replay pipeline. Its gate
  polls the lag only every 200 ms with a threshold of 5, so it can starve a fast detector. Use it to measure that
  effect, not the detector.

## Running

One scenario:
```bash
../.venv/bin/python bench.py --name trt-B --settings settings.bench.trt.yaml --streams 8 --mode flat --video traffic.mp4
```
Useful options: `--code-dir` (run another checkout of the detector, e.g. a `git worktree` of an older commit),
`--max-batch-size`, `--warmup`/`--duration` (seconds), `--detector-env KEY=VALUE` (any setting, e.g.
`--detector-env DECODE_WORKERS=2`), `--wrap` (command prefix for the detector, e.g. a profiler).

Before/after comparison of all scenarios (~20 minutes):
```bash
git worktree add --detach /tmp/od-baseline <old commit>
./run_matrix.sh traffic.mp4 /tmp/od-baseline
```
Without the baseline directory only the current code runs. The model variants come from `MODELS` (default `trt pt pt16`),
e.g. `MODELS="ov cpu" ./run_matrix.sh traffic.mp4`. The script builds missing models (see Setup), measures the model ceiling
of each variant, starts and stops its own Valkey on port 6390 (docker or `valkey-server`; it aborts if the port is taken),
prints a short line per run, and ends with a summary table. Everything goes to `results-matrix-<host>-<time>/`
(`results.jsonl`, `summary.txt`, `ceiling.txt`, `sysinfo.txt`, `logs/`), and a `.tgz` of it. To print any results file as
a table: `../.venv/bin/python summary.py results.jsonl`.

Model ceiling (the most fps the full detector can reach; `--settings` takes weights, device, fp16 and size from bench settings):
```bash
../.venv/bin/python model_ceiling.py --settings settings.bench.arc.yaml
../.venv/bin/python model_ceiling.py models/yolov8m.engine
../.venv/bin/python model_ceiling.py models/yolov8m.pt --fp16
```

Profiling with py-spy (ptrace is usually restricted to child processes, so py-spy launches the detector):
```bash
../.venv/bin/python bench.py --name prof --settings settings.bench.trt.yaml --streams 8 --video traffic.mp4 \
  --wrap "py-spy record --native --threads --format raw -r 100 -o prof.txt --"
```
py-spy only samples Python threads. CPU burnt in native thread pools (OpenMP, BLAS) shows up in `cpu_cores` and
`thread_cores`, but not in the profile.

## Result fields

Each run prints one JSON line and appends it to `results.jsonl`. All values cover the measurement window only.

| Field | Meaning |
|---|---|
| `fps` | Output frames per second over all streams |
| `gpu_util` | Mean GPU utilization in %: `nvidia-smi` (share of time a kernel was running, only the GPU the detector runs on) or `intel_gpu_top` (busiest engine). Empty if neither works |
| `gpu_util_source`, `host` | Where `gpu_util` came from, and the machine |
| `device` | The configured `model.device` |
| `openvino_device` | The device OpenVINO actually ran on (from the detector log). `intel:gpu` silently falls back to `AUTO` (usually the CPU) if the GPU is unusable, so check this |
| `cpu_cores` | Detector CPU time (all threads, user + system) / wall time |
| `cpu_ms_per_frame` | Detector CPU time per output frame (the efficiency metric) |
| `lat_p50_ms`, `lat_p95_ms` | Time from frame creation in the producer until the output is read. Only meaningful in `realtime` mode; in `flat` mode it is dominated by the `--max-lag` frames waiting in Valkey |
| `threads` | Maximum OS thread count of the detector |
| `ctx_sw_per_frame` | Context switches (all threads) per frame |
| `thread_cores` | CPU cores used per OS thread name (the detector names its threads `od-reader`, `od-decode`, `od-inference`, `od-output`) |
| `stages` | From the detector's Prometheus metrics: `avg_batch` and milliseconds per frame of each stage |
| `det_per_frame`, `order_violations`, `lost` | Sanity checks: detections per frame, frames out of order within a stream, frames trimmed before they could be read |

The machine should be otherwise idle. Desktop applications that use the GPU or CPU add noise of a few percent.

## Other machines

Run `./run_matrix.sh <video>` (without baseline) and send back the `results-matrix-<host>-<time>.tgz` it prints.

**NVIDIA:** TensorRT engines are specific to the GPU and TensorRT version: build the engine on the machine itself.
`run_matrix.sh` does that if `models/yolov8m.engine` is missing; delete an engine copied from another machine.

**Intel GPU (integrated or Arc), OpenVINO:** `MODELS=arc ./run_matrix.sh <video>`. It exports the model with batch
size 1 if `models/yolov8m_openvino_model` is missing (an older export with another batch size must be deleted first).
If OpenVINO cannot use the GPU, it silently falls back to the CPU; the summary warns about that (column `device`).
Prerequisites:
- Intel's GPU compute runtime (Level Zero / OpenCL), and the user in the group `render`. OpenVINO must list an Intel
  `GPU` device; the script prints the devices it sees. OpenVINO also lists other vendors' OpenCL GPUs, but cannot use them.
  - Install: Intel's [GPU driver docs](https://dgpu-docs.intel.com/driver/client/overview.html) (per distribution, also
    for integrated GPUs) and OpenVINO's [GPU configuration](https://docs.openvino.ai/2025/get-started/install-openvino/configurations/configurations-intel-gpu.html).
    On recent Ubuntu the distribution packages are usually enough, e.g.
    `sudo apt install intel-opencl-icd libze1 libze-intel-gpu1 clinfo` (names differ between releases; older ones have
    `intel-level-zero-gpu` instead of `libze-intel-gpu1`). Arc B-series and Lunar Lake and newer need a recent runtime, so
    prefer Intel's repository on older distributions.
  - Group: `sudo usermod -aG render $USER`, then log in again.
  - Check: `clinfo -l` should list an Intel GPU, and
    `../.venv/bin/python -c "import openvino as ov; print(ov.Core().available_devices)"` should contain `GPU`.
- For `gpu_util`: `intel_gpu_top` (package `intel-gpu-tools`). It needs root or `CAP_PERFMON`
  (`sudo setcap cap_perfmon=ep $(command -v intel_gpu_top)`); with the `xe` kernel driver (newer Arc), it needs a recent
  version. Without it, `gpu_util` stays empty; fps and CPU are measured anyway. With several Intel GPUs it reports the first.
- The export decides how ultralytics batches: exported with `batch=1` (and `dynamic=True`), a batch runs as one request
  (LATENCY mode); exported with `batch=8`, each image of a batch runs as its own async request (CUMULATIVE_THROUGHPUT).
  The `batch=1` export is clearly better, and the default `max_batch_size` of 8 fits; see the results below. To compare
  exports or batch sizes, run `bench.py` with `--detector-env MODEL__WEIGHTS_PATH=<abs path>` and `--max-batch-size`.

## Results

Measured 2026-12-07 on an RTX 3070 (8 GB) with a 12-thread CPU. yolov8m, input 736x1280, `max_batch_size` 8,
frames are 1280x720 JPEGs (~180 KiB). "Before" is commit `83ee325`; "after" is the pipelined stage. 30 s measurement
after 15 s warmup. In every run nothing was lost and no frame came out of order.

**Model ceiling** (`model_ceiling.py`, fps at batch 1 / 8): TensorRT fp16 170 / 211, PyTorch fp16 76 / 88, PyTorch fp32 44 / 50.

### Maximum throughput

| Model | Scenario | fps before → after | GPU util | CPU cores | CPU ms/frame | Threads |
|---|---|---|---|---|---|---|
| TensorRT fp16 | A: 1 stream | 54 → **172** | 42% → 96% | 4.6 → 1.6 | 84 → **9.3** | 22 → 13 |
| TensorRT fp16 | B: 8 streams | 54 → **175** | 42% → 94% | 4.6 → 1.6 | 85 → **9.3** | 22 → 13 |
| PyTorch fp32 | A: 1 stream | 29 → **47** | 71% → 99% | 2.9 → 1.2 | 101 → **25** | 22 → 13 |
| PyTorch fp32 | B: 8 streams | 27 → **45** | 73% → 99% | 2.8 → 1.2 | 104 → **26** | 22 → 13 |
| PyTorch fp16 | A: 1 stream | – → **85** | – → 98% | – → 1.3 | – → **15** | 13 |
| PyTorch fp16 | B: 8 streams | – → **85** | – → 97% | – → 1.3 | – → **15** | 13 |

The new code reaches 82–93% of the model ceiling and keeps the GPU 94–99% busy. Before, PyTorch fp16 was identical to
fp32, because `model.fp16` never took effect.

### Real-time load (8 streams)

| Model | Offered load | fps before → after | CPU ms/frame | Latency p50 / p95 (ms) | Avg batch (after) |
|---|---|---|---|---|---|
| TensorRT fp16 | C: 8 × 3 fps | 24 → 24 | 108 → **15** | 75 / 117 → **19 / 47** | 1.3 |
| TensorRT fp16 | C2: 8 × 15 fps | 54 (overloaded) → **120** | 85 → **10** | 4318 / 4394 → **20 / 33** | 1.5 |
| PyTorch fp32 | C: 8 × 3 fps | 24 → 24 | 120 → **29** | 151 / 248 → **75 / 115** | 1.8 |
| PyTorch fp16 | C: 8 × 3 fps | – → 24 | – → **23** | – → **72 / 91** | 2.7 |

At light load, batches stay small (low latency). They grow automatically as load rises.

### Batch size, single stream (GPU)

1 stream flat-out, `max_batch_size` 1 / 2 / 4 / 8:

| Model | fps | GPU util | CPU ms/frame |
|---|---|---|---|
| TensorRT fp16 | 143 / 159 / 173 / 179 | 91% / 93% / 94% / 96% | 10.0 / 9.4 / 9.3 / 9.0 |
| PyTorch fp16 | 70 / 76 / 80 / 86 | 94% / 96% / 97% / 98% | 17.5 / 16.2 / 15.7 / 14.9 |

Batching also pays off for a single replayed stream (+25%). At a real-time 30 fps (TensorRT), every `max_batch_size` gives the
same latency (p50 26–28 ms, p95 31 ms): batches only form when frames queue up, so a large limit costs nothing at light load.

### CPU (`device: cpu`)

yolov8m, 736x1280, i5-12600KF (6 cores / 12 threads). The model alone does 2.7 fps (PyTorch) and 3.0 fps (OpenVINO) at
batch 1; at batch 4, PyTorch drops to 2.4 fps and OpenVINO stays at 3.1 fps. Flat-out, 1 stream / 8 streams:

| Model | Code | fps | CPU ms/frame |
|---|---|---|---|
| PyTorch | before | 2.6 / 2.5 | 2286 / 2353 |
| PyTorch | after, `max_batch_size` 1 | 2.5 / 2.3 | 2360 / 2560 |
| PyTorch | after, `max_batch_size` 8 | 2.4 / 2.0 | 2482 / 2970 |
| OpenVINO | before | 3.0 / 2.7 | 1978 / 2166 |
| OpenVINO | after, `max_batch_size` 1 | 2.8 / 3.0 | 1968 / 1986 |
| OpenVINO | after, `max_batch_size` 8 | 3.0 / 3.0 | 1871 / 1963 |

On the CPU the model uses ~99% of the CPU time, so the pipeline changes neither help nor hurt much (PyTorch is a few
percent slower: the decode threads compete with torch's threads for the cores). Batching does not help on the CPU
(PyTorch gets slower) and only adds latency, so `max_batch_size` defaults to 1 on device `cpu`.

### Intel GPU (`device: intel:gpu`, OpenVINO)

Measured 2026-12-08 on a Core Ultra 5 225H (14 cores) with integrated Arc 140T graphics (i915 driver),
OpenVINO 2025.4.1, yolov8m 736x1280 (fp32 export, the GPU plugin computes in fp16). Everything ran on `GPU.0`.

**Model ceiling** (fps at batch 1 / 4 / 8): `batch=1` export 30 / 36 / 37, `batch=8` export 30 / 30 / 30. With the
`batch=8` export, ultralytics runs each image as its own async request, which gains nothing from batching. On the CPU of
the same machine the model does 3.0 fps.

Detector, `batch=1` export, flat-out:

| Scenario | `max_batch_size` | fps | GPU util | CPU ms/frame |
|---|---|---|---|---|
| 1 stream | 1 | 24.0 | 80% | 48 |
| 1 stream | 2 | 28.0 | 82% | 35 |
| 1 stream | 4 | 26.2 | 68% | 29 |
| 1 stream | 8 | **28.8** | 69% | **22** |
| 8 streams | 8 (default) | 28.5 | 69% | 22 |

The `batch=8` export reaches only 23–26 fps at 45–52 ms CPU per frame (an extra OpenVINO thread keeps 0.75 cores busy).
So export OpenVINO models for Intel GPUs with `batch=1, dynamic=True` and keep the default `max_batch_size` of 8.
8 streams at 3 fps each (24 fps) run at ~85% load; p50 latency 2 s, partly still backlog from the warmup.

The pipeline reaches ~77% of the model ceiling. The rest is the inference thread preparing the next batch on the CPU
(~5.6 ms per frame: padding, layout, /255) while the GPU waits; on CUDA this runs on the GPU instead.

Before two fixes it reached 20 fps at 300–400 ms CPU per frame (6–7 cores): torch used all 14 threads for this CPU-side
preparation (spin-waiting OpenMP workers), and normalization used a lookup table (`lut[x]`, 16 ms per frame on the CPU)
instead of a plain division (1–2 ms). Now torch runs with 1 thread on `intel:` devices as well, and normalization is a
division on every device.

### Where the gains come from

Profiling the old code showed one thread that did everything in sequence: the GPU idled while the CPU decoded, prepared
and serialized frames, and the other way around. The biggest individual costs:
- **Thread oversubscription:** the CPU-side `float()/255` of every frame ran on torch's OpenMP pool (one thread per
  physical core, spin-waiting). That pool caused most of the ~4.6 cores. On CPUs with 20+ threads this gets worse,
  because torch and OpenCV size their pools by core count. The detector now pins torch to 1 thread on GPU devices and
  runs OpenCV sequentially; its only CPU parallelism is the decode pool (`decode_workers`, default 4).
- **NMS:** ultralytics silently fell back to a pure-Python NMS loop with one GPU sync per kept box, because torchvision was
  not imported. That was ~28% of the main thread. This fallback also left duplicate boxes (IoU > 0.9) in the output.
- **Per-element GPU reads:** output protos were filled with `float(tensor[i])` on GPU tensors, which syncs for every value.

What the new code does instead:
- Read, decode (thread pool), inference and output run as a pipeline. Frames are decoded while the GPU works.
- Frames are decoded straight into pinned memory and sent to the GPU as uint8. Padding and normalization happen there.
- Results come back with one transfer per batch, and outputs are published with one Valkey round-trip per batch.

At high load, the remaining CPU time is mostly JPEG decoding (~4.5 ms per frame) plus the inference thread
spin-waiting on the GPU (~1 core). Making that thread sleep instead (CUDA blocking sync) was tried: decoding got
correspondingly more expensive, so it was a net loss.
