"""Measure the raw model throughput (GPU-resident input, no pre/post-processing, no NMS).

This is the upper bound the full detector can reach on a given GPU ("GPU saturated").
Usage: python model_ceiling.py models/yolov8m.engine [--fp16] [--height 736 --width 1280] [--device intel:gpu]
       python model_ceiling.py --settings settings.bench.trt.yaml   (weights, device, fp16 and size from the bench settings)
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from ultralytics.nn.autobackend import AutoBackend


def main():
    p = argparse.ArgumentParser()
    p.add_argument('weights', nargs='?')
    p.add_argument('--settings', help='Take weights, device, fp16 and inference size from these bench settings')
    p.add_argument('--fp16', action='store_true')
    p.add_argument('--height', type=int, default=736)
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--batches', default='1,2,4,8')
    p.add_argument('--iters', type=int, default=50)
    p.add_argument('--cudnn-benchmark', action='store_true')
    p.add_argument('--device', default='cuda', help='cuda, cpu, or intel:gpu / intel:cpu (OpenVINO models)')
    args = p.parse_args()
    if args.settings:
        m = yaml.safe_load(Path(args.settings).read_text())['model']
        args.weights = str(Path(__file__).parent / m['weights_path'])  # relative to benchmark/, like in bench.py
        args.device = m.get('device', args.device)
        args.fp16 = m.get('fp16', False)
        args.height, args.width = m.get('inference_size', (args.height, args.width))
    if not args.weights:
        p.error('weights or --settings is required')

    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    # For OpenVINO, AutoBackend takes the 'intel:*' string and the input stays a CPU tensor
    intel = args.device.startswith('intel:')
    device = torch.device('cpu') if intel else torch.device(args.device)
    sync = torch.cuda.synchronize if device.type == 'cuda' else (lambda: None)
    model = AutoBackend(args.weights, args.device if intel else device, fp16=args.fp16)
    dtype = torch.half if model.fp16 and device.type == 'cuda' else torch.float

    results = {}
    with torch.no_grad():
        for bs in map(int, args.batches.split(',')):
            x = torch.rand(bs, 3, args.height, args.width, device=device, dtype=dtype)
            for _ in range(10 if device.type == 'cuda' else 2):
                model(x)
            sync()
            t = time.perf_counter()
            for _ in range(args.iters):
                model(x)
            sync()
            dt = time.perf_counter() - t
            results[bs] = round(bs * args.iters / dt, 1)
            print(f'batch {bs}: {results[bs]} fps ({dt / args.iters * 1000:.1f} ms/batch)', flush=True)
    print(json.dumps({'weights': args.weights, 'fp16': model.fp16, 'fps_by_batch': results}))


if __name__ == '__main__':
    main()
