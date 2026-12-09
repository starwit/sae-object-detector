import importlib.util
from pathlib import Path

import pytest
import torch

from objectdetector.config import ModelConfig
from objectdetector.model import Model, ModelType


def test_detector_import():
    try:
        from objectdetector.detector import Detector
    except ImportError as e:
        pytest.fail(f"ObjectDetector import failed: {e}")


def _unchecked_model(weights: str, device: str, model_type: ModelType) -> Model:
    # Bypass __init__ (which loads the model) to test the configuration checks alone
    model = Model.__new__(Model)
    model._config = ModelConfig(weights_path=Path(weights), device=device)
    model._model_type = model_type
    return model


def _without_packages(monkeypatch, *missing: str):
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name, *a, **kw: None if name in missing else find_spec(name, *a, **kw))


def test_tensorrt_model_without_tensorrt(monkeypatch):
    _without_packages(monkeypatch, 'tensorrt')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    with pytest.raises(ValueError, match='`cuda` variant'):
        _unchecked_model('model.engine', 'cuda:0', ModelType.TENSORRT)._check_configuration()


def test_openvino_model_without_openvino(monkeypatch):
    _without_packages(monkeypatch, 'openvino')
    with pytest.raises(ValueError, match='`openvino`.*`cpu` variant'):
        _unchecked_model('model_openvino_model', 'intel:cpu', ModelType.OPENVINO)._check_configuration()


def test_cuda_device_with_cpu_only_torch(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.version, 'cuda', None)
    with pytest.raises(ValueError, match='CPU-only'):
        _unchecked_model('yolov8n.pt', 'cuda:0', ModelType.PT)._check_configuration()


def test_cuda_device_without_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.version, 'cuda', '12.8')
    with pytest.raises(ValueError, match='no NVIDIA GPU'):
        _unchecked_model('yolov8n.pt', 'cuda:0', ModelType.PT)._check_configuration()


def test_pt_model_on_cpu_passes(monkeypatch):
    _without_packages(monkeypatch, 'tensorrt', 'openvino')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    _unchecked_model('yolov8n.pt', 'cpu', ModelType.PT)._check_configuration()
