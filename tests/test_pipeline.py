import random
import threading
import time

import pytest

from objectdetector.batch import BatchEntry
from objectdetector.config import ObjectDetectorConfig
from objectdetector.pipeline import Pipeline


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    # Do not pick up a local settings.yaml or environment overrides
    monkeypatch.setenv('SETTINGS_FILE', str(tmp_path / 'missing.yaml'))
    monkeypatch.delenv('LOG_LEVEL', raising=False)


def make_config(**overrides):
    values = dict(model={'weights_path': 'none.pt'}, redis={'stream_ids': ['s1', 's2', 's3']}, decode_workers=3)
    values.update(overrides)
    return ObjectDetectorConfig(**values)


class FakeConsumer:
    def __init__(self, messages):
        self._messages = messages

    def __call__(self):
        for m in self._messages:
            yield m
        while True:
            time.sleep(0.01)
            yield None, None


class FakeDetector:
    max_batch_size = 4

    def __init__(self, fail_on_batch=None):
        self.batch_sizes = []
        self._fail_on_batch = fail_on_batch

    def decode(self, entry):
        # Decode times vary, so futures complete out of order
        time.sleep(random.uniform(0, 0.005))
        return entry

    def infer(self, frames):
        if self._fail_on_batch is not None and len(self.batch_sizes) == self._fail_on_batch:
            raise RuntimeError('inference failed')
        self.batch_sizes.append(len(frames))
        time.sleep(0.01)  # "GPU" busy, lets frames pile up
        return None

    def postprocess(self, frames, result):
        return frames


class Collector:
    def __init__(self):
        self.published = []

    def __call__(self, entries):
        self.published.extend(entries)


def run_pipeline(pipeline, stop_event):
    errors = []
    t = threading.Thread(target=lambda: _run(pipeline, errors))
    t.start()
    return t, errors


def _run(pipeline, errors):
    try:
        pipeline.run()
    except Exception as e:
        errors.append(e)


def test_order_preserved_and_batches_grow():
    random.seed(0)
    n = 300
    messages = [(f'in:s{i % 3 + 1}', f'{i}'.encode()) for i in range(n)]
    stop = threading.Event()
    detector, collector = FakeDetector(), Collector()
    pipeline = Pipeline(make_config(), detector, FakeConsumer(messages), collector, stop)
    t, errors = run_pipeline(pipeline, stop)

    deadline = time.monotonic() + 10
    while len(collector.published) < n and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()
    t.join(timeout=10)

    assert not t.is_alive()
    assert not errors
    assert [int(data) for _, data in collector.published] == list(range(n))
    assert collector.published[0] == ('objectdetector:s1', b'0')
    assert max(detector.batch_sizes) == 4  # input arrives faster than "inference", so batches fill up


def test_error_in_thread_stops_stage():
    messages = [('in:s1', f'{i}'.encode()) for i in range(50)]
    stop = threading.Event()
    pipeline = Pipeline(make_config(), FakeDetector(fail_on_batch=2), FakeConsumer(messages), Collector(), stop)
    t, errors = run_pipeline(pipeline, stop)
    t.join(timeout=10)
    assert not t.is_alive()
    assert len(errors) == 1 and 'inference failed' in str(errors[0])


def test_stop_while_idle():
    stop = threading.Event()
    pipeline = Pipeline(make_config(), FakeDetector(), FakeConsumer([]), Collector(), stop)
    t, errors = run_pipeline(pipeline, stop)
    time.sleep(0.3)
    started = time.monotonic()
    stop.set()
    t.join(timeout=10)
    assert not t.is_alive() and not errors
    assert time.monotonic() - started < 2
