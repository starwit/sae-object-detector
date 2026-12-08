import ctypes
import logging
import queue
import signal
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, List

import cv2
import torch
from prometheus_client import Counter, Histogram, start_http_server
from visionlib.pipeline import ValkeyConsumer, ValkeyPipelinePublisher

from .batch import BATCH_SIZE, BatchEntry, collect_batch, put
from .config import ObjectDetectorConfig
from .detector import Detector

logger = logging.getLogger(__name__)

REDIS_PUBLISH_DURATION = Histogram('object_detector_redis_publish_duration', 'The time it takes to push a batch of messages onto the Redis streams',
                                   buckets=(0.0025, 0.005, 0.0075, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25))
FRAME_COUNTER = Counter('object_detector_frame_counter', 'How many frames have been consumed from the Redis input stream')

# How long a blocking stream read may take before the reader re-checks whether it should stop
READ_BLOCK_MS = 500


def set_native_thread_name(name: str) -> None:
    '''Make the thread name visible to the OS (top -H, /proc/<pid>/task/*/comm). Linux only, best effort.'''
    try:
        ctypes.CDLL(None).prctl(15, name.encode()[:15], 0, 0, 0)  # 15 = PR_SET_NAME
    except Exception:
        pass


def configure_threads(config: ObjectDetectorConfig) -> None:
    '''Keep native libraries from spawning thread pools that compete with our own threads.

    The only intended CPU parallelism are the decode workers. OpenCV and torch would otherwise use one thread per core
    each, which on large CPUs creates far more runnable threads than cores (and spin-waiting OpenMP workers).
    '''
    # 0 = OpenCV runs every function sequentially in the calling thread (no OpenCV thread pool)
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)

    if config.model.device.startswith('cuda') or str(config.model.weights_path).endswith('.engine'):
        # torch only launches GPU work, a CPU thread pool would only spin
        torch.set_num_threads(1)
    elif config.model.cpu_threads is not None:
        torch.set_num_threads(config.model.cpu_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        logger.warning('Could not set torch inter-op threads (parallel work has already started)')
    logger.info(f'Threads: torch intra-op {torch.get_num_threads()}, inter-op {torch.get_num_interop_threads()}, '
                f'cv2 {cv2.getNumThreads()}, decode workers {config.decode_workers}')


class Pipeline:
    '''Runs the stage as a pipeline of threads, so that the GPU works while the CPU decodes and serializes.

    reader -> decode pool -> inference -> output

    - reader: reads messages from Valkey and submits each to the decode pool. The futures go into a bounded queue in
      arrival order, so per-stream order is preserved and backpressure reaches Valkey when we fall behind.
    - decode pool: parses protos and decodes frames (TurboJPEG/cv2 release the GIL, so this scales across cores).
    - inference: forms batches dynamically from whatever is decoded/queued, runs the model, fetches results once.
    - output: maps boxes back, serializes output protos and publishes them in one round-trip per batch.
    '''

    def __init__(self, config: ObjectDetectorConfig, detector: Detector, consume: ValkeyConsumer,
                 publish: ValkeyPipelinePublisher, stop_event: threading.Event) -> None:
        self._config = config
        self._detector = detector
        self._consume = consume
        self._publish = publish
        self._stop_event = stop_event
        self._errors: List[BaseException] = []

        self._decode_pool = ThreadPoolExecutor(config.decode_workers, thread_name_prefix='decode',
                                               initializer=lambda: set_native_thread_name('od-decode'))
        # Enough decoded/in-flight frames to always have the next full batch ready, but no more (bounded memory,
        # and frames that are not read yet stay in Valkey where input backpressure can see them)
        self._frame_queue: queue.Queue[Future] = queue.Queue(maxsize=max(2 * detector.max_batch_size, config.decode_workers))
        self._output_queue: queue.Queue = queue.Queue(maxsize=2)

    def run(self) -> None:
        '''Run until the stop event is set. Raises the first error any pipeline thread ran into.'''
        threads = [
            threading.Thread(target=self._guard(self._read_loop), name='reader', daemon=True),
            threading.Thread(target=self._guard(self._inference_loop), name='inference', daemon=True),
            threading.Thread(target=self._guard(self._output_loop), name='output', daemon=True),
        ]
        for t in threads:
            t.start()

        # Wait in short intervals so that signal handlers run promptly in the main thread
        while not self._stop_event.wait(0.5):
            pass

        for t in threads:
            t.join(timeout=5)
            if t.is_alive():
                logger.warning(f'Thread {t.name} did not stop in time')
        self._decode_pool.shutdown(wait=False, cancel_futures=True)

        if self._errors:
            raise self._errors[0]

    def _guard(self, fn: Callable[[], None]) -> Callable[[], None]:
        def wrapper():
            set_native_thread_name(f'od-{threading.current_thread().name}')
            try:
                fn()
            except BaseException as e:
                logger.exception(f'Error in pipeline thread {threading.current_thread().name}')
                self._errors.append(e)
            finally:
                # Any thread ending (error or not) ends the stage
                self._stop_event.set()
        return wrapper

    def _read_loop(self) -> None:
        for stream_key, proto_data in self._consume():
            if self._stop_event.is_set():
                return
            if stream_key is None:
                continue
            FRAME_COUNTER.inc()
            future = self._decode_pool.submit(self._detector.decode, BatchEntry(stream_key, proto_data))
            if not put(self._frame_queue, future, self._stop_event):
                return

    def _inference_loop(self) -> None:
        while True:
            futures = collect_batch(self._frame_queue, self._detector.max_batch_size, self._stop_event)
            if futures is None:
                return
            frames = [f for f in (future.result() for future in futures) if f is not None]
            if not frames:
                continue
            BATCH_SIZE.observe(len(frames))
            result = self._detector.infer(frames)
            if not put(self._output_queue, (frames, result), self._stop_event):
                return

    def _output_loop(self) -> None:
        prefix = self._config.redis.output_stream_prefix
        while not self._stop_event.is_set():
            try:
                frames, result = self._output_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            output_batch = self._detector.postprocess(frames, result)
            with REDIS_PUBLISH_DURATION.time():
                self._publish([(f'{prefix}:{entry.stream_key.split(":")[-1]}', entry.proto_data) for entry in output_batch])


def run_stage():

    stop_event = threading.Event()

    # Register signal handlers
    def sig_handler(signum, _):
        signame = signal.Signals(signum).name
        print(f'Caught signal {signame} ({signum}). Exiting...')
        stop_event.set()

    signal.signal(signal.SIGTERM, sig_handler)
    signal.signal(signal.SIGINT, sig_handler)

    # Load config from settings.yaml / env vars
    CONFIG = ObjectDetectorConfig()

    logger.setLevel(CONFIG.log_level.value)

    configure_threads(CONFIG)

    logger.info(f'Starting prometheus metrics endpoint on port {CONFIG.prometheus_port}')

    start_http_server(CONFIG.prometheus_port)

    logger.info(f'Starting object detector stage. Config: {CONFIG.model_dump_json(indent=2)}')

    detector = Detector(CONFIG)

    input_backpressure = CONFIG.redis.input_backpressure
    output_backpressure = CONFIG.redis.output_backpressure

    consume = ValkeyConsumer(CONFIG.redis.host, CONFIG.redis.port,
                             stream_keys=[f'{CONFIG.redis.input_stream_prefix}:{id}' for id in CONFIG.redis.stream_ids],
                             block=READ_BLOCK_MS,
                             enable_backpressure=input_backpressure.enabled)
    publish = ValkeyPipelinePublisher(CONFIG.redis.host, CONFIG.redis.port,
                                      enable_backpressure=output_backpressure.enabled,
                                      backpressure_threshold=output_backpressure.threshold,
                                      fail_open_timeout=output_backpressure.fail_open_timeout)

    with consume, publish:
        Pipeline(CONFIG, detector, consume, publish, stop_event).run()
