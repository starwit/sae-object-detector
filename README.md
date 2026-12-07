# Object Detector

This component is part of the Starwit Awareness Engine (SAE). See umbrella repo here: https://github.com/starwit/starwit-awareness-engine

## How to set up
- Make sure you have Poetry installed (otherwise see here: https://python-poetry.org/docs/#installing-with-the-official-installer)
- Set environment variable `NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP=True` (otherwise `tensorrt-*` installation will fail)
- Run `poetry install`

## GPU Requirements (Nvidia)
- PyTorch is built against CUDA 12.8 (`cu128`). The host needs an Nvidia driver **>= 570**.
- Supported GPU architectures: Turing (sm_75), Ampere (sm_80/86), Hopper (sm_90) and Blackwell (sm_100/120, e.g. RTX 50xx).
  Older GPUs (Volta and earlier) are no longer supported.
- TensorRT engines are tied to the GPU and the TensorRT/CUDA version they were built with. After switching to a new GPU (e.g. Blackwell), rebuild them (see [model development](doc/Model_Development.md)).

## How to Build

See [dev readme](doc/DEV_README.md) for build instructions.

## Model Development
In order to detect objects a trained model is necessary. See [model development](doc/Model_Development.md) documentation for more details.

## Github Workflows and Versioning

The following Github Actions are available:

* [PR build](.github/workflows/pr-build.yml): Builds python project for each pull request to main branch. `poetry install` and `poetry run pytest` are executed, to compile and test python code.
* [Build and publish latest image](.github/workflows/build-publish-latest.yml): Manually executed action. Same like PR build. Additionally puts latest docker image to internal docker registry.
* [Create release](.github/workflows/create-release.yml): Manually executed action. Creates a github release with tag, docker image in internal docker registry, helm chart in chartmuseum by using and incrementing the version in pyproject.toml. Poetry is updating to next version by using "patch, minor and major" keywords. If you want to change to non-incremental version, set version in directly in pyproject.toml and execute create release afterwards.

## Dependabot Version Update

With [dependabot.yml](.github/dependabot.yml) a scheduled version update via Dependabot is configured. Dependabot creates a pull request if newer versions are available and the compilation is checked via PR build.

## Changelog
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