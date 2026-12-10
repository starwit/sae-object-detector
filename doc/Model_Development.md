# Nvidia TensorRT
A model optimized with Nvidia TensorRT can be much faster (200-300% increase in throughput), but is a lot more difficult to handle
compare to the pytorch model, which is very portable.\
Other detector settings strongly depend on the parameters that were used for the TensorRT optimizization, e.g. inference size and batch size.\
Also, the installed Nvidia driver and CUDA component versions need to be tightly managed. The Docker image currently requires an Nvidia driver >= 570 (CUDA 12.8).\
TensorRT engines only run in the `cuda` variant of the Docker image (see [image variants](../README.md#image-variants)).

## Requirements for running a TensorRT engine
An engine only runs if all of these match:
- **TensorRT version**: the engine must be built with the same TensorRT version the detector uses (`tensorrt-cu12` in `pyproject.toml`, currently 10.13.2.6).
- **GPU**: the same GPU model the engine was built on, or any Ampere+ GPU for a portable engine (see [Portable engines](#portable-engines-hardware-compatibility-mode)).
- **Driver**: Nvidia driver >= 570 (CUDA 12.8).
- **Input size**: the detector letterboxes each frame to `model.inference_size`, padding only up to the next multiple of 32
  (e.g. 1280x720 frames with `inference_size: [736, 1280]` -> 736x1280). That shape must lie within the engine's optimization profile
  (engines exported with `dynamic=True`) or equal the engine's fixed input shape (engines exported without `dynamic`).
- **Batch size**: the engine's maximum batch size is the `batch` export parameter. The detector uses it as batch limit, unless `max_batch_size`
  is set lower (a larger value is capped, with a warning). Export with e.g. `batch=8` to batch at all; an engine exported with `batch=1`
  processes one frame at a time. Larger batches need more GPU memory and a longer build.
- **Precision** is fixed when the engine is built (`half=True` -> fp16). The `model.fp16` setting has no effect for engines.

## Running TensorRT optimizations
Nvidia documentation states that ideally the TensorRT optimizations should be run on exactly the same GPU model that will be used for inferencing. If that is not possible, the next best thing is running the optimization process on the smallest GPU variant (that is going to be used) of a certain generation and it should translate reasonably well to bigger variants.\
If one engine needs to run on several GPU models, build a portable engine instead (see [Portable engines](#portable-engines-hardware-compatibility-mode)).

## Portable engines (hardware compatibility mode)
By default, a TensorRT engine only runs on the GPU model it was built on. Since TensorRT 8.6, hardware compatibility mode
can build an engine that runs on any Ampere or newer GPU (e.g. built on an A2000, run on an RTX 4000 Ada or an L4).

Things to keep in mind:
- Portable engines can be somewhat slower than engines built for one specific GPU, because TensorRT can only use optimizations
  that work on every supported architecture. Measure throughput on the target hardware.
- Hardware compatibility is only supported on desktop and server GPUs, not on Jetson devices or DLA.
- The engine still only works with the TensorRT version it was built with (see `tensorrt-cu12` in `pyproject.toml`).
  So the build machine and the target machine must use the same TensorRT version.
- All other build parameters (inference size, batch size, half precision) still apply, as described above.

### Example using ultralytics TensorRT adapter
The ultralytics `export()` function has no parameter for the hardware compatibility level, so the TensorRT builder
has to be patched before exporting:
```python
import tensorrt
from ultralytics import YOLO

# Ultralytics' export() has no option for the hardware compatibility level,
# so patch the TensorRT builder to apply it to every builder config it creates.
_orig_create_builder_config = tensorrt.Builder.create_builder_config

def _create_builder_config(self):
    config = _orig_create_builder_config(self)
    config.hardware_compatibility_level = tensorrt.HardwareCompatibilityLevel.AMPERE_PLUS
    return config

tensorrt.Builder.create_builder_config = _create_builder_config

model = YOLO('yolo11m.pt')

model.export(
    format='engine',
    device=0,
    imgsz=(736,1280),
    dynamic=True,
    batch=8,  # maximum batch size of the engine; the detector batches up to this
    half=True,
)  # creates 'yolo11m.engine', usable on all Ampere+ GPUs
```

### Example using TensorRT tools on Jetson Orin NX (temporary notes)
Additionally to running the Python snippet from above (which has not been tested on the Jetson, but should work!),
it is also possible to use the TensorRT tools to do the same optimization.\
Assuming that the TensorRT tools are installed, you can use the commandline tool `trtexec` to convert a model. First, you have to convert the model to ONNX format.
```bash
# Export YOLO model to ONNX format (apparently this defines the maximum input dimensions and batch size the tensorrt model will be able to accept in the next step, even if the latter is also set to dynamic)
yolo export model=yolov8m.pt format=onnx simplify=True dynamic=True batch=4 imgsz=1280 half=True

# Convert ONNX model to TensorRT engine format, explicitly specifying the range of dynamic dimensions
trtexec --onnx=yolov8m.onnx --saveEngine=yolov8m.engine --fp16 --minShapes=images:1x3x640x640 --optShapes=images:4x3x736x1280 --maxShapes=images:4x3x736x1280
```

# Intel OpenVINO
For Intel GPUs (`device: intel:gpu`, integrated or Arc) and `intel:cpu`, export the model to OpenVINO with batch size 1 and
dynamic shapes, and point `model.weights_path` at the exported directory. OpenVINO models run in the `openvino` variant of the
Docker image (Intel GPU and CPU) or the `cpu` variant (`intel:cpu` only), see [image variants](../README.md#image-variants):
```python
from ultralytics import YOLO
YOLO('yolov8m.pt').export(format='openvino', imgsz=(736, 1280), dynamic=True, batch=1)
```
The detector still batches (`max_batch_size` defaults to 8): with a `batch=1` export, ultralytics runs a whole batch as one
inference request. This needs `dynamic=True`: an export without it has a fixed input shape, so the detector limits
batches to the export's batch size (1 frame at a time with `batch=1`). An export with `batch=8` makes it run every image as its own asynchronous request instead, which was
~20% slower on an integrated Arc GPU and needed twice the CPU. See the Intel results in [benchmark](../benchmark/README.md).
