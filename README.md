# Object Detector

This component is part of the Starwit Awareness Engine (SAE). See umbrella repo here: https://github.com/starwit/starwit-awareness-engine

## How to set up
- Make sure you have Poetry installed (otherwise see here: https://python-poetry.org/docs/#installing-with-the-official-installer)
- Set environment variable `NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP=True` (otherwise `tensorrt-*` installation will fail)
- Run `poetry install`

The dev group in `pyproject.toml` pins torch, torchvision, TensorRT, OpenVINO and Ultralytics to the versions in the Docker base image
[sae-cv-base](https://github.com/starwit/sae-cv-base), so a local environment has all backends of the `cuda` variant plus OpenVINO.

## Image variants
The Docker image is published in one variant per target hardware, as `starwitorg/sae-object-detector:<version>-<variant>`
(e.g. `5.0.0-cuda`). There is no tag without variant suffix from 5.0.0 on. Pick the variant that fits both the hardware and the model format:

| Variant | Hardware / `model.device` | Model formats | Host requirements |
| --- | --- | --- | --- |
| `cuda` | Nvidia GPU (`cuda`, `cuda:0`, ...), also `cpu` | TensorRT `.engine`, `.pt` | Nvidia driver >= 570, NVIDIA Container Toolkit, `--gpus all` |
| `openvino` | Intel GPU (`intel:gpu`), `intel:cpu`, `cpu` | OpenVINO, `.pt` (`.pt` only on `cpu`) | for Intel GPUs: `/dev/dri` passed into the container |
| `cpu` | `cpu`, `intel:cpu` | OpenVINO, `.pt` | none |

- `cuda` is by far the largest image (~10 GB). `openvino` and `cpu` contain a CPU-only PyTorch, so `cuda:*` devices do not work there.
- `intel:*` devices need an OpenVINO model, see [model development](doc/Model_Development.md).
- The detector stops with an error naming the variant it needs if model format or device do not fit the image
  (Ultralytics' automatic installation of missing backends is disabled in the image).
- All variants contain `yolov8n.pt` and `yolov8m.pt` in `/code`. Other models have to be mounted or installed from a weights image.

## GPU Requirements (Nvidia)
- PyTorch is built against CUDA 12.8 (`cu128`). The host needs an Nvidia driver **>= 570**.
- Supported GPU architectures: Turing (sm_75), Ampere (sm_80/86), Hopper (sm_90) and Blackwell (sm_100/120, e.g. RTX 50xx).
  Older GPUs (Volta and earlier) are no longer supported.
- TensorRT engines are tied to the GPU and the TensorRT/CUDA version they were built with. After switching to a new GPU (e.g. Blackwell), rebuild them (see [model development](doc/Model_Development.md)).

## How to Build

See [dev readme](doc/DEV_README.md) for build instructions.

## How it works
The stage runs as a pipeline of threads (read, decode, inference, output), see [inference pipeline](doc/DEV_README.md#inference-pipeline)
for the threads, queues and where the bottlenecks are.

## Model Development
In order to detect objects a trained model is necessary. See [model development](doc/Model_Development.md) documentation for more details.

## Github Workflows and Versioning

The following Github Actions are available:

* [PR build](.github/workflows/pr_build.yaml): Runs for each pull request to main branch. `poetry install` and `poetry run pytest` are executed, to compile and test python code.
  Also builds the Docker image in all three variants (without pushing) and checks that `objectdetector` can be imported in each.
* [Build and publish latest image](.github/workflows/build-publish-latest.yml): Manually executed action. Builds and pushes all three variants
  to Docker Hub as `<version>-<run number>-<variant>`.
* [Create release](.github/workflows/create-release.yml): Manually executed action. Creates a github release with tag and pushes the docker image
  in all three variants (`<version>-<variant>`) to Docker Hub, by using and incrementing the version in pyproject.toml. Poetry is updating to next version by using "patch, minor and major" keywords. If you want to change to non-incremental version, set version in directly in pyproject.toml and execute create release afterwards.

## Dependabot Version Update

With [dependabot.yml](.github/dependabot.yml) a scheduled version update via Dependabot is configured. Dependabot creates a pull request if newer versions are available and the compilation is checked via PR build.

## Changelog
### Unreleased
- **Breaking:** the Docker image comes in three hardware variants, published as `<version>-cuda`, `<version>-openvino` and `<version>-cpu`
  (see [image variants](#image-variants)); there is no plain `<version>` tag anymore. Existing deployments must add the variant suffix
  to the image tag, and choose the variant that fits their model format and device
- Update `sae-cv-base` to 1.0.0 (variants of the same libraries as 0.3.0: PyTorch 2.7.1, TensorRT 10.13.2.6, OpenVINO 2025.4.1, Ultralytics 8.3.191).
  The `openvino` and `cpu` images are ~2 GB instead of ~13 GB
- **Breaking:** the image only bundles `yolov8n.pt` and `yolov8m.pt` (no longer `yolov8s/l/x.pt`)
- Clear startup errors when model format or device do not fit the image (TensorRT model without TensorRT, OpenVINO model without OpenVINO,
  `cuda` device without CUDA). Ultralytics no longer tries to pip-install missing backends at runtime (`YOLO_AUTOINSTALL=false`)
- Throughput: the stage now runs as a pipeline of threads (read, decode, inference, output), so the GPU works while the
  CPU decodes and serializes. With yolov8m at 1280x736 on an RTX 3070 this roughly triples throughput (TensorRT) at a
  fraction of the CPU time per frame; see [benchmark](benchmark/README.md)
- Normalization and letterbox padding run on the inference device; input frames are transferred as uint8
- Native thread pools are capped (torch, OpenCV, BLAS), which avoids oversubscription on CPUs with many cores
- Intel GPUs (OpenVINO, `intel:gpu`): ~40% more throughput at a fraction of the CPU time (integrated Arc 140T: 20 → 29 fps,
  300 → 22 ms CPU per frame). Export OpenVINO models with `batch=1`, see [model development](doc/Model_Development.md)
- Batches form dynamically from the frames that queue up while the model is busy: small batches (low latency) at light load,
  full batches under load
- **Breaking:** `max_batch_interval` is removed (an old value is ignored). `max_batch_size` is optional and defaults to the
  TensorRT engine's maximum batch size, 1 on device `cpu` (batching does not help there), or 8 otherwise
- New settings `decode_workers` and `model.cpu_threads`
- Removed the Debian/APT packaging (no longer maintained); releases ship as Docker image only
- Fix: `model.fp16` had no effect for PyTorch models and crashed TensorRT models (it was passed to the wrong AutoBackend parameter)
- Compatibility: existing TensorRT engines keep working. An explicit `max_batch_size` larger than the engine's maximum is capped
  (with a warning). A model returning fewer results than frames is now an error instead of silently dropping frames.
  See the TensorRT requirements in [model development](doc/Model_Development.md)
- Fix: non max suppression could leave duplicate boxes (ultralytics' fallback NMS was used because torchvision was not imported)
- Fix: frames of different sizes can be mixed in one batch
- Frames that cannot be decoded are skipped with a warning instead of stopping the stage
- New metrics: `object_detector_decode_duration`, `_preprocess_duration`, `_inference_duration`, `_postprocess_duration`;
  `object_detector_get_duration` now measures from decode start to serialized output per frame

### 4.3.1
- Update `sae-cv-base` to 0.3.0 (PyTorch 2.7.1 built against CUDA 12.8, adds support for Nvidia Blackwell GPUs / sm_120, e.g. RTX 5070 Ti)
- Requires Nvidia driver >= 570; drops support for GPUs older than Turing (sm_75)
- TensorRT stays at 10.13.2.6; existing engines keep working on their GPUs, but a new GPU (e.g. Blackwell) needs its own engine (or a portable one)

### 4.3.0
- Update `visionlib` to 1.x (migration from redis-py to valkey-py)
- Add optional backpressure, separately configurable for input (`redis.input_backpressure`) and output (`redis.output_backpressure`), both off by default: messages are slowed down instead of dropped when a stage cannot keep up

### 4.2.1
- Update `sae-cv-base` to 0.2.0 (relevant for docker build)
- Update `openvino` to 2025.4.1

### 4.0.0
- Explicitly support PyTorch (on CPU, Nvidia and Intel GPU), TensorRT (on Nvidia) and OpenVINO (on Intel) versions of YOLO models
- Update CUDA libs -> TensorRT recompilation is needed!
- Improve error messages regarding model configuration
- Breaking config changes
  - Move `inference_size` and `classes` into `.model`
  - Rename `fp16_quantization` to `fp16`