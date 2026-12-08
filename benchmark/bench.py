"""Run one benchmark scenario end to end against a private Valkey and print a JSON summary.

Starts the producer and the detector (from --code-dir, with --settings), waits for warmup, then measures for
--duration seconds:
  fps                 detector output frames/s (all streams)
  gpu_util            mean utilization of the detector's GPU during the window (%; nvidia-smi or intel_gpu_top)
  cpu_cores           detector process CPU time / wall time (user+sys, all threads)
  cpu_ms_per_frame    detector CPU time per output frame
  lat_p50/p95_ms      now - frame.timestamp_utc_ms at the time the output is read
  threads             detector OS thread count (max during window)
  ctx_sw_per_frame    voluntary+involuntary context switches per output frame
  order_violations    frames whose timestamp went backwards within a stream
  lost                messages added to output streams but trimmed before we could read them
"""
import argparse
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional

import psutil
import pybase64
import valkey
import yaml
from prometheus_client.parser import text_string_to_metric_families
from visionapi.sae_pb2 import SaeMessage

HERE = Path(__file__).resolve().parent


def _id(entry_id: str):
    ms, seq = entry_id.split('-')
    return int(ms), int(seq)


class OutputReader(threading.Thread):
    """Reads all output streams, records (stream, entry id, frame timestamp, receive time, detections)."""

    def __init__(self, host, port, keys):
        super().__init__(daemon=True)
        self.client = valkey.Valkey(host, port)
        self.ids = {k: '0' for k in keys}
        self.stop = threading.Event()
        self.records = []
        self.order_violations = 0
        self.last_ts = {}

    def run(self):
        while not self.stop.is_set():
            res = self.client.xread(self.ids, count=1000, block=100)
            if not res:
                continue
            now_ms = time.time() * 1000
            for key, entries in res:
                key = key.decode()
                for entry_id, fields in entries:
                    entry_id = entry_id.decode()
                    self.ids[key] = entry_id
                    msg = SaeMessage()
                    msg.ParseFromString(pybase64.b64decode(fields[b'proto_data_b64']))
                    ts = msg.frame.timestamp_utc_ms
                    if ts < self.last_ts.get(key, 0):
                        self.order_violations += 1
                    self.last_ts[key] = ts
                    self.records.append((key, _id(entry_id), ts, now_ms, len(msg.detections)))

    def snapshot(self):
        """Per stream: (last generated entry id, entries added so far)."""
        snap = {}
        for k in self.ids:
            try:
                info = self.client.xinfo_stream(k)
                snap[k] = (_id(info['last-generated-id'].decode()), info['entries-added'])
            except valkey.exceptions.ResponseError:
                snap[k] = ((0, 0), 0)
        return snap

    def window(self, start, end):
        """Records whose entry id lies in (start, end] of their stream, and the number of entries added in that range."""
        recs = [r for r in self.records if start[r[0]][0] < r[1] <= end[r[0]][0]]
        added = sum(end[k][1] - start[k][1] for k in end)
        return recs, added


def parse_intel_gpu_top(stream):
    """Yield the utilization (busiest engine, %) of each sample in `intel_gpu_top -J` output.

    The output is one JSON array that grows over time, so samples are decoded one object at a time. Taking the busiest
    engine covers integrated and discrete Arc GPUs, whose engines are named differently (Render/3D, Compute, ...).
    """
    decoder = json.JSONDecoder()
    buffer = ''
    for chunk in stream:
        buffer += chunk
        while True:
            buffer = buffer.lstrip(' \t\r\n[,')
            try:
                sample, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                break  # incomplete object, wait for more output
            buffer = buffer[end:]
            busy = [e.get('busy', 0.0) for e in sample.get('engines', {}).values()]
            if busy:
                yield max(busy)


def nvidia_gpu_of(pid: int) -> Optional[str]:
    """UUID of the GPU the process uses, from nvidia-smi's compute apps (None if not listed)."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in out.splitlines():
        app_pid, _, uuid = line.partition(',')
        if app_pid.strip() == str(pid):
            return uuid.strip()
    return None


class GpuSampler(threading.Thread):
    """Samples GPU utilization with whatever tool is available: nvidia-smi or intel_gpu_top (else nothing)."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.values = []
        self.proc = None
        self.source = None
        if shutil.which('nvidia-smi'):
            self.source = 'nvidia-smi'
            cmd = ['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits', '-lms', '200']
            # Without -i, nvidia-smi prints one line per GPU, so idle GPUs would be averaged in
            gpu_uuid = nvidia_gpu_of(pid)
            if gpu_uuid:
                cmd += ['-i', gpu_uuid]
            else:
                print('Could not find the detector\'s GPU in nvidia-smi, gpu_util is averaged over all GPUs', flush=True)
        elif shutil.which('intel_gpu_top'):
            self.source = 'intel_gpu_top'
            cmd = ['intel_gpu_top', '-J', '-s', '200']
        else:
            print('No nvidia-smi or intel_gpu_top found, GPU utilization is not measured', flush=True)
            return
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def run(self):
        if self.proc is None:
            return
        if self.source == 'nvidia-smi':
            for line in self.proc.stdout:
                try:
                    self.values.append(float(line.strip()))
                except ValueError:
                    pass
        else:
            self.values.extend(parse_intel_gpu_top(self.proc.stdout))  # yields per sample as lines arrive

    def close(self):
        if self.proc is not None:
            self.proc.terminate()
        if self.source and not self.values:
            print(f'{self.source} delivered no samples (missing permissions?), GPU utilization is not measured', flush=True)


def openvino_device(detector_log: Path):
    """The device OpenVINO really runs on, from AutoBackend's log line. AutoBackend silently falls back to
    'AUTO' (which may pick the CPU) if the requested device is not available."""
    for line in detector_log.read_text(errors='replace').splitlines():
        if 'Using OpenVINO' in line and ' on ' in line:
            return line.rsplit(' on ', 1)[1].strip().rstrip('.')
    return None


def ctx_switches(pid):
    """Voluntary + involuntary context switches summed over all threads (psutil only reports the main thread)."""
    total = 0
    for task in Path(f'/proc/{pid}/task').iterdir():
        try:
            for line in (task / 'status').read_text().splitlines():
                if line.startswith(('voluntary_ctxt_switches', 'nonvoluntary_ctxt_switches')):
                    total += int(line.split()[1])
        except FileNotFoundError:
            pass
    return total


def thread_cpu(pid):
    """CPU seconds per thread name (summed over threads with the same name)."""
    tick = os.sysconf('SC_CLK_TCK')
    out = {}
    for task in Path(f'/proc/{pid}/task').iterdir():
        try:
            name = (task / 'comm').read_text().strip()
            fields = (task / 'stat').read_text().rsplit(')', 1)[1].split()
            out[name] = out.get(name, 0) + (int(fields[11]) + int(fields[12])) / tick
        except (FileNotFoundError, ProcessLookupError):
            pass
    return out


def scrape_metrics(port):
    """Sum/count of the detector's summaries and histograms (both old and new metric names)."""
    try:
        text = urllib.request.urlopen(f'http://localhost:{port}/metrics', timeout=2).read().decode()
    except OSError:
        return {}
    values = {}
    for family in text_string_to_metric_families(text):
        if not family.name.startswith('object_detector'):
            continue
        for sample in family.samples:
            if sample.name.endswith(('_sum', '_count')) and not sample.labels.get('le'):
                values[sample.name] = values.get(sample.name, 0) + sample.value
    return values


def metric_deltas(m0, m1, frames):
    """Mean batch size and per-frame milliseconds of each stage in the window."""
    out = {}
    d = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
    if d.get('object_detector_batch_size_count'):
        out['avg_batch'] = round(d['object_detector_batch_size_sum'] / d['object_detector_batch_size_count'], 2)
    for k, v in d.items():
        if k.endswith('_sum') and 'batch_size' not in k and 'counter' not in k and frames:
            out[k.removeprefix('object_detector_').removesuffix('_duration_sum') + '_ms_per_frame'] = round(v * 1000 / frames, 2)
    return out


def pct(values, p):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--settings', required=True, help='Detector settings yaml')
    p.add_argument('--code-dir', default=str(HERE.parent), help='Directory containing main.py of the detector to test')
    p.add_argument('--host', default='localhost')
    p.add_argument('--port', type=int, default=6390)
    p.add_argument('--video', required=True, help='Video for the producer (any traffic video)')
    p.add_argument('--streams', type=int, default=1)
    p.add_argument('--mode', choices=['realtime', 'flat', 'visionlib'], default='flat')
    p.add_argument('--fps', type=float, default=10)
    p.add_argument('--max-lag', type=int, default=16)
    p.add_argument('--max-batch-size', type=int, default=None, help='Default: the detector default (engine maximum, or 8)')
    p.add_argument('--warmup', type=float, default=20)
    p.add_argument('--duration', type=float, default=30)
    p.add_argument('--detector-env', action='append', default=[], help='Extra KEY=VALUE env for the detector')
    p.add_argument('--wrap', default='', help='Command prefix for the detector, e.g. a profiler (metrics then refer to the child python process)')
    p.add_argument('--results', default=str(HERE / 'results.jsonl'))
    args = p.parse_args()

    if args.port == 6379:
        sys.exit('Refusing to benchmark against port 6379 (shared Valkey)')

    client = valkey.Valkey(args.host, args.port)
    client.flushall()

    stream_ids = [f'stream{i + 1}' for i in range(args.streams)]
    log_dir = HERE / 'logs'
    log_dir.mkdir(exist_ok=True)

    producer = subprocess.Popen([sys.executable, str(HERE / 'produce.py'), '--host', args.host, '--port', str(args.port),
                                 '--streams', str(args.streams), '--mode', args.mode, '--fps', str(args.fps),
                                 '--max-lag', str(args.max_lag), '--video', args.video],
                                stdout=open(log_dir / f'{args.name}.producer.log', 'w'), stderr=subprocess.STDOUT)
    # Let the producer pre-encode and create the streams/groups before the detector joins
    while b'Producing' not in (log_dir / f'{args.name}.producer.log').read_bytes():
        if producer.poll() is not None:
            sys.exit('Producer died, see log')
        time.sleep(0.2)

    env = dict(os.environ)
    env.update({
        'SETTINGS_FILE': str(Path(args.settings).resolve()),
        'REDIS__HOST': args.host,
        'REDIS__PORT': str(args.port),
        'REDIS__STREAM_IDS': json.dumps(stream_ids),
        'PROMETHEUS_PORT': '8199',
        'LOG_LEVEL': 'INFO',
    })
    # Weights paths in the bench settings are relative to benchmark/ (the detector runs in --code-dir)
    model_settings = yaml.safe_load(Path(args.settings).read_text())['model']
    weights = model_settings['weights_path']
    if not Path(weights).is_absolute():
        env['MODEL__WEIGHTS_PATH'] = str(HERE / weights)
    if args.max_batch_size is not None:
        env['MAX_BATCH_SIZE'] = str(args.max_batch_size)
    for kv in args.detector_env:
        k, v = kv.split('=', 1)
        env[k] = v
    device = env.get('MODEL__DEVICE', model_settings.get('device'))
    detector = subprocess.Popen(args.wrap.split() + [sys.executable, 'main.py'], cwd=args.code_dir, env=env,
                                stdout=open(log_dir / f'{args.name}.detector.log', 'w'), stderr=subprocess.STDOUT)
    dproc = psutil.Process(detector.pid)
    if args.wrap:
        time.sleep(2)
        dproc = next(c for c in dproc.children(recursive=True) if 'main.py' in ' '.join(c.cmdline()))

    reader = OutputReader(args.host, args.port, [f'objectdetector:{s}' for s in stream_ids])
    reader.start()
    gpu = None
    try:
        # Warmup: wait until output flows, then the warmup period
        t0 = time.monotonic()
        while reader.ids and all(v == '0' for v in reader.ids.values()):
            if detector.poll() is not None:
                raise RuntimeError('Detector died during startup, see log')
            if time.monotonic() - t0 > 180:
                raise RuntimeError('No output within 180s')
            time.sleep(0.5)
        time.sleep(args.warmup)

        gpu = GpuSampler(dproc.pid)
        gpu.start()
        cpu0 = dproc.cpu_times()
        ctx0 = ctx_switches(dproc.pid)
        m0 = scrape_metrics(8199)
        tc0 = thread_cpu(dproc.pid)
        snap0 = reader.snapshot()
        wall0 = time.monotonic()
        max_threads = 0
        while time.monotonic() - wall0 < args.duration:
            if detector.poll() is not None:
                raise RuntimeError('Detector died during measurement, see log')
            max_threads = max(max_threads, dproc.num_threads())
            time.sleep(0.5)
        snap1 = reader.snapshot()
        wall = time.monotonic() - wall0
        cpu1 = dproc.cpu_times()
        ctx1 = ctx_switches(dproc.pid)
        m1 = scrape_metrics(8199)
        tc1 = thread_cpu(dproc.pid)
        time.sleep(1)  # let the reader drain what was added in the window
        recs, added = reader.window(snap0, snap1)

        cpu_s = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
        ctx = ctx1 - ctx0
        n = max(added, 1)
        latencies = [r[3] - r[2] for r in recs]
        result = {
            'name': args.name,
            'host': socket.gethostname(),
            'mode': args.mode,
            'streams': args.streams,
            'fps_in': args.fps if args.mode == 'realtime' else None,
            'fps': round(added / wall, 1),
            'gpu_util': round(statistics.mean(gpu.values), 1) if gpu.values else None,
            'gpu_util_source': gpu.source if gpu.values else None,
            'device': device,
            'openvino_device': openvino_device(log_dir / f'{args.name}.detector.log'),
            'cpu_cores': round(cpu_s / wall, 2),
            'cpu_ms_per_frame': round(cpu_s * 1000 / n, 2),
            'lat_p50_ms': round(pct(latencies, 50), 1) if latencies else None,
            'lat_p95_ms': round(pct(latencies, 95), 1) if latencies else None,
            'threads': max_threads,
            'ctx_sw_per_frame': round(ctx / n, 1),
            'det_per_frame': round(sum(r[4] for r in recs) / max(len(recs), 1), 2),
            'order_violations': reader.order_violations,
            'lost': added - len(recs),
            'detector_env': args.detector_env,
            'stages': metric_deltas(m0, m1, added),
            'thread_cores': {k: round((v - tc0.get(k, 0)) / wall, 2) for k, v in sorted(tc1.items(), key=lambda kv: -(kv[1] - tc0.get(kv[0], 0)))
                             if (v - tc0.get(k, 0)) / wall >= 0.01},
        }
        print(json.dumps(result), flush=True)
        with open(args.results, 'a') as f:
            f.write(json.dumps(result) + '\n')
    finally:
        if gpu:
            gpu.close()
        reader.stop.set()
        # With --wrap, stop the wrapped detector so the wrapper (e.g. profiler) can finish and write its output
        (dproc if args.wrap else detector).send_signal(signal.SIGTERM)
        producer.send_signal(signal.SIGTERM)
        try:
            detector.wait(timeout=60 if args.wrap else 15)
        except subprocess.TimeoutExpired:
            print('WARNING: detector did not exit within 15s after SIGTERM, killing', flush=True)
            detector.kill()
        producer.wait(timeout=10)


if __name__ == '__main__':
    main()
