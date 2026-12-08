#!/usr/bin/env python3
"""Prints bench.py results (JSON lines) as a table.

Usage: summary.py results.jsonl [--expect-gpu]   ('-' reads stdin)
       summary.py --short -                      one short line per result (progress output of the run_*.sh scripts)
"""
import argparse
import json
import sys


def fmt(v):
    return '-' if v is None else v


def main():
    p = argparse.ArgumentParser()
    p.add_argument('results')
    p.add_argument('--short', action='store_true')
    p.add_argument('--expect-gpu', action='store_true', help='Warn about OpenVINO runs that did not run on a GPU')
    args = p.parse_args()

    try:
        lines = (sys.stdin if args.results == '-' else open(args.results)).read().splitlines()
    except FileNotFoundError:
        lines = []
    results = [json.loads(line) for line in lines if line.strip()]

    if args.short:
        for r in results:
            print(f"   {r['fps']} fps, GPU {fmt(r['gpu_util'])}%, {r['cpu_ms_per_frame']} ms CPU/frame, "
                  f"batch {fmt(r['stages'].get('avg_batch'))}, p50 {fmt(r['lat_p50_ms'])} ms")
        return

    if not results:
        print('No results')
        return
    show_device = any(r.get('openvino_device') for r in results)
    width = max(len(r['name']) for r in results)
    print(f"{'run':{width}} {'fps':>6} {'gpu%':>5} {'cores':>6} {'cpu ms/f':>9} {'batch':>6} {'p50 ms':>8} {'p95 ms':>8}"
          + ('  device' if show_device else ''))
    for r in results:
        print(f"{r['name']:{width}} {r['fps']:>6} {fmt(r['gpu_util']):>5} {r['cpu_cores']:>6} {r['cpu_ms_per_frame']:>9} "
              f"{fmt(r['stages'].get('avg_batch')):>6} {fmt(r['lat_p50_ms']):>8} {fmt(r['lat_p95_ms']):>8}"
              + (f"  {fmt(r.get('openvino_device'))}" if show_device else ''))
        if args.expect_gpu and r.get('openvino_device') and 'GPU' not in r['openvino_device']:
            print('   ^ WARNING: OpenVINO did not run on the GPU')


if __name__ == '__main__':
    main()
