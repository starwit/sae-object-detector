import importlib.util
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

import torch
# Importing torchvision makes ultralytics' non_max_suppression use torchvision.ops.nms (a single CUDA kernel)
# instead of its pure-torch fallback, which loops in Python and syncs with the GPU for every kept box
import torchvision  # noqa: F401
import logging
from prometheus_client import Summary
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils.nms import non_max_suppression

from .config import ModelConfig, LogLevel

logger = logging.getLogger(__name__)

MODEL_DURATION = Summary('object_detector_model_duration', 'How long the model call takes until its GPU work is done (without NMS; includes the tail of the asynchronous input upload)')
NMS_DURATION = Summary('object_detector_nms_duration', 'How long non-max suppression takes')

# Source: https://github.com/ultralytics/ultralytics/blob/248405ab9221a56b2a13d28d7a56db4d9fdba2ae/ultralytics/nn/autobackend.py#L160
index_to_type = {
    0: 'pt',
    1: 'jit',
    2: 'onnx',
    3: 'xml',
    4: 'engine',
    5: 'coreml',
    6: 'saved_model',
    7: 'pb',
    8: 'tflite',
    9: 'edgetpu',
    10: 'tfjs',
    11: 'paddle',
    12: 'mnn',
    13: 'ncnn',
    14: 'imx',
    15: 'rknn',
    16: 'triton',
}

class ModelType(str, Enum):
    PT = 'PT'
    OPENVINO = 'OPENVINO'
    TENSORRT = 'TENSORRT'

class Model:
    """
    The Model class encapsulates the loading, configuration, and inference of object detection models
    using the Ultralytics backend. It determines the model type based on the provided weights, validates
    configuration and device compatibility.
    """
    def __init__(self, config: ModelConfig, log_level: LogLevel = LogLevel.INFO):
        logger.setLevel(log_level.value)
        self._config = config
        self._model_type = self._determine_model_type(config.weights_path)
        logger.info(f'Detected model type: {self._model_type.name}')
        self._check_weights_path(config.weights_path)
        self._check_configuration()
        self._model = AutoBackend(str(config.weights_path), self._get_device(config.device), fp16=config.fp16)

    def _determine_model_type(self, weights_path: Path) -> ModelType:
        model_type = AutoBackend._model_type(str(weights_path))
        if model_type[0]:
            return ModelType.PT
        elif model_type[3]:
            return ModelType.OPENVINO
        elif model_type[4]:
            return ModelType.TENSORRT
        else:
            raise ValueError(f'Unsupported model type found at {weights_path}: {index_to_type[model_type.index(True)]}')
        
    def _check_weights_path(self, weights_path: Path):
        if not weights_path.exists() and not self._config.auto_download:
            raise ValueError(f'No such file or directory found at {weights_path} and auto_download==False')
        
    def _check_configuration(self):
        if self._config.device.startswith('intel:') and self._model_type != ModelType.OPENVINO:
            raise ValueError(f'Only OpenVINO models are supported with `intel:*` device type')
        # The docker image comes in hardware variants (cuda, openvino, cpu) that only contain some backends.
        # Fail here with a clear message instead of letting ultralytics try to pip-install the missing backend.
        if self._model_type == ModelType.TENSORRT and importlib.util.find_spec('tensorrt') is None:
            raise ValueError('TensorRT models need the `tensorrt` package, which this environment lacks. '
                             'Use the `cuda` variant of the docker image (or a `.pt` / OpenVINO model).')
        if self._model_type == ModelType.OPENVINO and importlib.util.find_spec('openvino') is None:
            raise ValueError('OpenVINO models need the `openvino` package, which this environment lacks. '
                             'Use the `openvino` (Intel GPU) or `cpu` variant of the docker image (or a `.pt` model).')
        if self._config.device.startswith('cuda') and not torch.cuda.is_available():
            if torch.version.cuda is None:
                raise ValueError(f'Device `{self._config.device}` needs CUDA, but this PyTorch build is CPU-only. '
                                 'Use the `cuda` variant of the docker image, or device `cpu` / `intel:*`.')
            raise ValueError(f'Device `{self._config.device}` needs CUDA, but no NVIDIA GPU is visible. '
                             'Check the driver and that the container gets the GPU (e.g. `docker run --gpus all`).')
        
    def _get_device(self, device_str: str) -> torch.device | str:
        if self._model_type == ModelType.TENSORRT:
            return torch.device(device_str)
        return device_str

    def __call__(self, input_tensor: torch.Tensor) -> List[torch.Tensor]:
        """Run model and NMS on a prepared NCHW input tensor (on `self.device`, dtype `self.input_dtype`).
        Returns one (n, 6) tensor [x1, y1, x2, y2, conf, cls] per image, on the model device."""
        with MODEL_DURATION.time():
            yolo_prediction = self._model(input_tensor)
            # CUDA kernels run asynchronously: wait for them here, or their time is attributed to NMS (whose
            # data-dependent indexing is the first sync). Costs no throughput, as NMS would block right after anyway.
            if input_tensor.is_cuda:
                torch.cuda.synchronize(input_tensor.device)

        with NMS_DURATION.time():
            predictions = non_max_suppression(
                yolo_prediction, 
                conf_thres=self._config.confidence_threshold, 
                iou_thres=self._config.iou_threshold,
                classes=self._config.classes,
                agnostic=self._config.nms_agnostic,
            )

        return predictions

    @property
    def device(self) -> torch.device:
        """The device the input tensor has to be on."""
        # Currently, we cannot use torch.device('xpu') with Intel GPU. As soon as we've managed to enable xpu support for pytorch we can change this
        # We currently rely on Ultralytics intel support to move the tensor to the GPU internally
        if self._model_type == ModelType.TENSORRT or self._config.device.startswith('cuda'):
            return torch.device(self._config.device)
        return torch.device('cpu')

    @property
    def input_dtype(self) -> torch.dtype:
        """The dtype the model expects (AutoBackend detects it from the engine for TensorRT)."""
        return torch.half if self._model.fp16 and self.device.type == 'cuda' else torch.float

    @property
    def max_batch_size(self) -> Optional[int]:
        """The largest batch the model accepts, if it is limited (TensorRT engines, static OpenVINO exports), else None."""
        if self._model_type == ModelType.OPENVINO:
            # Exports without `dynamic=True` have a fixed input shape, so they only accept their export batch size
            batch_dim = self._model.ov_compiled_model.input(0).get_partial_shape()[0]
            return None if batch_dim.is_dynamic else batch_dim.get_length()
        if self._model_type != ModelType.TENSORRT:
            return None
        if self._model.dynamic and self._model.is_trt10:
            # Maximum shape of the engine's optimization profile
            return self._model.model.get_tensor_profile_shape('images', 0)[2][0]
        # Static engine (or TensorRT < 10): the binding shape is fixed
        return self._model.bindings['images'].shape[0]

    @property
    def stride(self) -> int:
        return self._model.stride
    
    @property
    def names(self) -> Dict[int, str]:
        return self._model.names