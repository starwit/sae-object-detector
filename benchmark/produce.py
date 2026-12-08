"""Load generator for object-detector benchmarks.

Pre-encodes frames from a video once (so producing is cheap) and publishes SaeMessages with JPEG frames
to `<prefix>:streamN`. Modes:
  realtime  publish each stream at a fixed fps (like live cameras; nothing waits for the detector)
  flat      publish as fast as the detector consumes, by keeping the consumer-group lag at --max-lag
            (polled tightly, so the producer never starves the detector)
  visionlib publish as fast as possible through visionlib's ValkeyPublisher with backpressure enabled
            (what a real replay pipeline does)
"""
import argparse
import signal
import threading
import time

import cv2
import pybase64
import valkey
from turbojpeg import TurboJPEG
from visionapi.common_pb2 import MessageType
from visionapi.sae_pb2 import SaeMessage
from visionlib.pipeline import ValkeyPublisher

GROUP = 'visionlib-default-group'


def load_frames(video: str, count: int, width: int, height: int, quality: int, skip: int):
    jpeg = TurboJPEG()
    cap = cv2.VideoCapture(video)
    frames = []
    idx = 0
    while len(frames) < count:
        ok, img = cap.read()
        if not ok:
            break
        idx += 1
        if idx % skip != 0:
            continue
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        frames.append(jpeg.encode(img, quality=quality))
    cap.release()
    if not frames:
        raise RuntimeError(f'Could not read any frames from {video}')
    return frames


def make_messages(frames, width, height, source_id):
    msgs = []
    for f in frames:
        msg = SaeMessage()
        msg.type = MessageType.SAE
        msg.frame.source_id = source_id
        msg.frame.shape.width = width
        msg.frame.shape.height = height
        msg.frame.shape.channels = 3
        msg.frame.frame_data_jpeg = f
        msgs.append(msg)
    return msgs


def group_lag(client: valkey.Valkey, key: str) -> int:
    for g in client.xinfo_groups(key):
        if g.get('name') == GROUP.encode():
            lag = g.get('lag')
            return lag if lag is not None else 0
    return 0


def run_stream(args, stream_id: str, msgs, stop: threading.Event, counter: dict):
    key = f'{args.prefix}:{stream_id}'
    client = valkey.Valkey(args.host, args.port)
    try:
        client.xgroup_create(key, GROUP, id='$', mkstream=True)
    except valkey.exceptions.ResponseError as e:
        if 'BUSYGROUP' not in str(e):
            raise

    def payload(i):
        msg = msgs[i % len(msgs)]
        msg.frame.timestamp_utc_ms = int(time.time() * 1000)
        return {'proto_data_b64': pybase64.b64encode(msg.SerializeToString())}

    i = 0
    if args.mode == 'realtime':
        period = 1.0 / args.fps
        next_t = time.monotonic()
        while not stop.is_set():
            client.xadd(key, payload(i), maxlen=args.maxlen)
            i += 1
            counter[stream_id] = i
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()  # fell behind, do not burst
    elif args.mode == 'flat':
        pipe = client.pipeline(transaction=False)
        while not stop.is_set():
            room = args.max_lag - group_lag(client, key)
            if room <= 0:
                time.sleep(0.005)  # --max-lag frames are buffered, so this poll interval cannot starve the detector
                continue
            for _ in range(room):
                pipe.xadd(key, payload(i), maxlen=args.maxlen)
                i += 1
            pipe.execute()
            counter[stream_id] = i
    elif args.mode == 'visionlib':
        with ValkeyPublisher(args.host, args.port, enable_backpressure=True) as publish:
            while not stop.is_set():
                msg = msgs[i % len(msgs)]
                msg.frame.timestamp_utc_ms = int(time.time() * 1000)
                publish(key, msg.SerializeToString())
                i += 1
                counter[stream_id] = i


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--host', default='localhost')
    p.add_argument('--port', type=int, default=6390)
    p.add_argument('--prefix', default='videosource')
    p.add_argument('--video', default='/home/florian/Videos/WOB_counter.mp4')
    p.add_argument('--frames', type=int, default=300, help='Number of distinct frames to pre-encode (looped)')
    p.add_argument('--skip', type=int, default=2, help='Use every n-th video frame')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--quality', type=int, default=85)
    p.add_argument('--streams', type=int, default=1)
    p.add_argument('--mode', choices=['realtime', 'flat', 'visionlib'], default='flat')
    p.add_argument('--fps', type=float, default=10, help='Per-stream fps in realtime mode')
    p.add_argument('--max-lag', type=int, default=16, help='Target consumer-group lag in flat mode')
    p.add_argument('--maxlen', type=int, default=64, help='Stream MAXLEN for realtime/flat modes')
    p.add_argument('--duration', type=float, default=0, help='Stop after n seconds (0 = until killed)')
    args = p.parse_args()

    frames = load_frames(args.video, args.frames, args.width, args.height, args.quality, args.skip)
    print(f'Pre-encoded {len(frames)} frames, avg {sum(map(len, frames)) / len(frames) / 1024:.0f} KiB', flush=True)

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    counter = {}
    threads = []
    for n in range(args.streams):
        sid = f'stream{n + 1}'
        msgs = make_messages(frames, args.width, args.height, sid)
        # Offset start frame per stream so batches contain different images
        msgs = msgs[n * 37 % len(msgs):] + msgs[:n * 37 % len(msgs)]
        t = threading.Thread(target=run_stream, args=(args, sid, msgs, stop, counter), daemon=True)
        t.start()
        threads.append(t)
    print('Producing', flush=True)

    start = time.monotonic()
    while not stop.is_set():
        stop.wait(1)
        if args.duration and time.monotonic() - start > args.duration:
            stop.set()
    for t in threads:
        t.join(timeout=2)
    print(f'Produced {sum(counter.values())} messages', flush=True)


if __name__ == '__main__':
    main()
