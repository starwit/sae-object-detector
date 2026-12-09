import queue
import threading
from typing import Any, List, NamedTuple, Optional

from prometheus_client import Histogram

BATCH_SIZE = Histogram('object_detector_batch_size', 'The size of the batches being processed',
                       buckets=(1, 2, 4, 8, 12, 16, 20, 24, 28, 32))

POLL_INTERVAL = 0.1


class BatchEntry(NamedTuple):
    stream_key: str
    proto_data: bytes


def collect_batch(source: queue.Queue, max_batch_size: int, stop_event: threading.Event) -> Optional[List[Any]]:
    '''Dynamic batching: block until one item is available, then take whatever else is already queued
    (up to `max_batch_size`), without waiting for more.

    While inference is busy, items pile up in the queue, so batches grow with load automatically and stay small
    (lowest latency) when load is light. Returns None once `stop_event` is set.
    '''
    batch = []
    while not batch:
        if stop_event.is_set():
            return None
        try:
            batch.append(source.get(timeout=POLL_INTERVAL))
        except queue.Empty:
            continue

    while len(batch) < max_batch_size:
        try:
            batch.append(source.get_nowait())
        except queue.Empty:
            break
    return batch


def put(target: queue.Queue, item: Any, stop_event: threading.Event) -> bool:
    '''Blocking put into a bounded queue that gives up when `stop_event` is set. Returns whether the item was put.'''
    while not stop_event.is_set():
        try:
            target.put(item, timeout=POLL_INTERVAL)
            return True
        except queue.Full:
            continue
    return False
