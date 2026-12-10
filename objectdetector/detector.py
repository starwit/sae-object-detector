import logging
import time
from typing import List, NamedTuple, Optional

import numpy as np
import torch
from prometheus_client import Counter, Histogram, Summary
from ultralytics.utils.checks import check_imgsz
from visionapi.common_pb2 import MessageType
from visionapi.sae_pb2 import SaeMessage, VideoFrame

from .batch import BatchEntry
from .config import ObjectDetectorConfig
from .model import Model
from .preprocess import Letterbox, assemble_batch, decode_frame

logging.basicConfig(format='%(asctime)s %(name)-15s %(levelname)-8s %(threadName)-12s %(message)s')
logger = logging.getLogger(__name__)

GET_DURATION = Histogram('object_detector_get_duration', 'The time it takes from starting to decode a frame until its detection result is serialized (includes waiting in the pipeline)',
                         buckets=(0.0025, 0.005, 0.0075, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.5, 1))
OBJECT_COUNTER = Counter('object_detector_object_counter', 'How many objects have been detected')
PROTO_SERIALIZATION_DURATION = Summary('object_detector_proto_serialization_duration', 'The time it takes to create a serialized output proto')
PROTO_DESERIALIZATION_DURATION = Summary('object_detector_proto_deserialization_duration', 'The time it takes to deserialize an input proto')
DECODE_DURATION = Summary('object_detector_decode_duration', 'The time it takes to deserialize an input proto and decode its frame (per frame, on a decode worker)')
PREPROCESS_DURATION = Summary('object_detector_preprocess_duration', 'The time it takes to assemble a batch on the inference device (per batch)')
INFERENCE_DURATION = Summary('object_detector_inference_duration', 'The time it takes to run model and NMS and fetch the results (per batch)')
POSTPROCESS_DURATION = Summary('object_detector_postprocess_duration', 'The time it takes to scale boxes and create all output protos (per batch)')


# Batch limit for models without an inherent one (PyTorch, OpenVINO). Larger batches barely add throughput,
# but need more memory and make the batch after a stall (e.g. a Valkey hiccup) take long.
DEFAULT_MAX_BATCH_SIZE = 8
# On device 'cpu', batching does not increase throughput (PyTorch even gets slower), it only adds latency
DEFAULT_MAX_BATCH_SIZE_CPU = 1


class DecodedFrame(NamedTuple):
    stream_key: str
    video_frame: VideoFrame
    image: torch.Tensor  # uint8 HWC RGB, letterbox content size
    geometry: Letterbox
    start_time: float


class InferenceResult(NamedTuple):
    predictions: np.ndarray  # (N, 6) [x1, y1, x2, y2, conf, cls] in letterboxed pixel coordinates, all frames
    counts: List[int]  # number of predictions per frame
    inference_time_us: int


class Detector:
    def __init__(self, config: ObjectDetectorConfig) -> None:
        self._config = config
        logger.setLevel(self._config.log_level.value)

        logger.info('Setting up object-detector model...')
        self._model = Model(self._config.model, self._config.log_level)
        self._input_image_size = check_imgsz(self._config.model.inference_size, stride=self._model.stride)
        self._pin_memory = self._model.device.type == 'cuda'

        self.max_batch_size = self._effective_max_batch_size()

        effective_classes = self._config.model.classes
        if not effective_classes:
            # Choose all classes if no filter is configured
            effective_classes = list(self._model.names.keys())

        # The parts of the output message that never change are serialized once. Concatenating serialized
        # protobuf messages is equivalent to merging them, so they are appended to each per-frame message.
        static_msg = SaeMessage()
        for class_id in effective_classes:
            static_msg.model_metadata.class_names[class_id] = self._model.names[class_id]
        static_msg.type = MessageType.SAE
        self._static_output_bytes = static_msg.SerializeToString()

    def _effective_max_batch_size(self) -> int:
        configured, model_max = self._config.max_batch_size, self._model.max_batch_size
        if configured is None:
            if model_max is not None:
                effective = model_max
            elif self._config.model.device == 'cpu':
                effective = DEFAULT_MAX_BATCH_SIZE_CPU
            else:
                effective = DEFAULT_MAX_BATCH_SIZE
        elif model_max is not None and configured > model_max:
            logger.warning(f'max_batch_size {configured} is larger than the model supports, using {model_max} '
                           f'(export the model with a larger batch size, or dynamic for OpenVINO, to use bigger batches)')
            effective = model_max
        else:
            effective = configured
        logger.info(f'Using max batch size {effective}')
        return effective

    def __call__(self, input_batch, *args, **kwargs) -> List[BatchEntry]:
        return self.get(input_batch)

    @torch.no_grad()
    def get(self, input_batch: List[BatchEntry]) -> List[BatchEntry]:
        '''Synchronous decode -> infer -> postprocess of one batch (the stage runs these steps pipelined instead).'''
        frames = [f for f in map(self.decode, input_batch) if f is not None]
        if not frames:
            return []
        return self.postprocess(frames, self.infer(frames))

    def decode(self, entry: BatchEntry) -> Optional[DecodedFrame]:
        '''Deserialize the input proto and decode its frame. Thread-safe, meant to run on worker threads.'''
        start_time = time.perf_counter()
        try:
            sae_msg = SaeMessage()
            with PROTO_DESERIALIZATION_DURATION.time():
                sae_msg.ParseFromString(entry.proto_data)
            decoded = decode_frame(sae_msg.frame, self._input_image_size, self._model.stride, self._pin_memory)
        except Exception:
            logger.warning(f'Could not decode message from {entry.stream_key}, skipping it', exc_info=True)
            return None
        if decoded is None:
            logger.warning(f'Message from {entry.stream_key} contains no frame data, skipping it')
            return None
        image, geometry = decoded
        DECODE_DURATION.observe(time.perf_counter() - start_time)
        return DecodedFrame(entry.stream_key, sae_msg.frame, image, geometry, start_time)

    @torch.no_grad()
    def infer(self, frames: List[DecodedFrame]) -> InferenceResult:
        '''Run the model on a batch of decoded frames. Must always be called from the same thread.'''
        with PREPROCESS_DURATION.time():
            input_tensor = assemble_batch([f.image for f in frames], [f.geometry for f in frames],
                                          self._model.device, self._model.input_dtype)

        inference_start = time.perf_counter_ns()
        with INFERENCE_DURATION.time():
            predictions = self._model(input_tensor)
            if len(predictions) != len(frames):
                # E.g. a TensorRT engine rejecting the input shape; never drop frames silently
                raise RuntimeError(f'Model returned {len(predictions)} results for {len(frames)} frames '
                                   f'(input shape {tuple(input_tensor.shape)}), check inference_size and max_batch_size against the model')
            counts = [len(p) for p in predictions]
            # A single device-to-host transfer (and sync) for the whole batch
            all_predictions = torch.cat(predictions).float().cpu().numpy() if sum(counts) > 0 else np.empty((0, 6), dtype=np.float32)
        inference_time_us = (time.perf_counter_ns() - inference_start) // 1000

        return InferenceResult(all_predictions, counts, inference_time_us)

    def postprocess(self, frames: List[DecodedFrame], result: InferenceResult) -> List[BatchEntry]:
        '''Map boxes back to normalized frame coordinates and create the output protos.'''
        with POSTPROCESS_DURATION.time():
            output_batch = []
            per_frame_time_us = result.inference_time_us // len(frames)
            offset = 0
            for frame, count in zip(frames, result.counts):
                predictions = result.predictions[offset:offset + count]
                offset += count
                OBJECT_COUNTER.inc(count)

                boxes = scale_and_normalize_boxes(predictions[:, :4], frame.geometry)
                if self._config.drop_edge_detections:
                    keep = ~edge_mask(boxes)
                    boxes, predictions = boxes[keep], predictions[keep]

                output_batch.append(BatchEntry(frame.stream_key, self._create_output(boxes, predictions, frame.video_frame, per_frame_time_us)))
                GET_DURATION.observe(time.perf_counter() - frame.start_time)
        return output_batch

    @PROTO_SERIALIZATION_DURATION.time()
    def _create_output(self, boxes: np.ndarray, predictions: np.ndarray, frame_proto: VideoFrame, inference_time_us: int) -> bytes:
        sae_msg = SaeMessage()

        confidences = predictions[:, 4].tolist()
        class_ids = predictions[:, 5].astype(np.int64).tolist()
        for (min_x, min_y, max_x, max_y), confidence, class_id in zip(boxes.tolist(), confidences, class_ids):
            detection = sae_msg.detections.add()
            bounding_box = detection.bounding_box
            bounding_box.min_x = min_x
            bounding_box.min_y = min_y
            bounding_box.max_x = max_x
            bounding_box.max_y = max_y
            detection.confidence = confidence
            detection.class_id = class_id

        sae_msg.frame.CopyFrom(frame_proto)
        sae_msg.metrics.detection_inference_time_us = inference_time_us

        return sae_msg.SerializeToString() + self._static_output_bytes


def scale_and_normalize_boxes(boxes: np.ndarray, geometry: Letterbox) -> np.ndarray:
    '''Map xyxy boxes from letterboxed pixel coordinates to normalized [0, 1] coordinates of the original frame
    (the decoded image size, which is authoritative over the size the proto claims).'''
    g = geometry
    out = np.empty(boxes.shape, dtype=np.float64)
    out[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - g.left) / g.gain, 0, g.orig_w) / g.orig_w
    out[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - g.top) / g.gain, 0, g.orig_h) / g.orig_h
    return out


def edge_mask(boxes: np.ndarray) -> np.ndarray:
    '''True for normalized boxes touching the frame edge.'''
    return (boxes[:, 0] < 0.01) | (boxes[:, 1] < 0.01) | (boxes[:, 2] > 0.99) | (boxes[:, 3] > 0.99)
