import logging
import signal
import threading

from prometheus_client import start_http_server
from visionlib.pipeline import ValkeyConsumer, ValkeyPipelinePublisher

from .config import ObjectDetectorConfig
from .detector import Detector
from .pipeline import Pipeline, configure_threads

logger = logging.getLogger(__name__)

# How long a blocking stream read may take before the reader re-checks whether it should stop
READ_BLOCK_MS = 500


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

    # Applies to all loggers of this package that do not set their own level (e.g. objectdetector.pipeline)
    logging.getLogger('objectdetector').setLevel(CONFIG.log_level.value)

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
