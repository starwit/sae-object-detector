"""Builds the model a settings file expects, if it is missing.

The weights path (relative to the settings file's directory) decides what is built from <name>.pt in the same
directory (downloaded by ultralytics if missing), at the settings' inference size:
  <name>.pt                 downloaded only
  <name>.engine             TensorRT, fp16, dynamic, max batch 8 (build on the target machine, takes ~5 minutes)
  <name>_openvino_model     OpenVINO, dynamic, batch 1 (one request per batch, best on Intel GPUs)

Usage: build_model.py <settings.yaml> [...]
"""
import argparse
import os
import sys
from pathlib import Path

import yaml


def build(settings_file: Path):
    model = yaml.safe_load(settings_file.read_text())['model']
    target = (settings_file.parent / model['weights_path']).resolve()
    if target.exists():
        print(f'[build] {target.name}: exists')
        return
    name = target.name
    if name.endswith('.pt'):
        export = None
    elif name.endswith('.engine'):
        export = dict(format='engine', device=0, dynamic=True, batch=8, half=True)
    elif name.endswith('_openvino_model'):
        export = dict(format='openvino', dynamic=True, batch=1)
    else:
        sys.exit(f'{name}: do not know how to build this')

    base = name.removesuffix('.pt').removesuffix('.engine').removesuffix('_openvino_model')
    target.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(target.parent)  # ultralytics downloads the .pt and writes the export next to it
    from ultralytics import YOLO
    yolo = YOLO(f'{base}.pt')
    if export:
        print(f'[build] {name}: building (this can take minutes)', flush=True)
        out = yolo.export(imgsz=tuple(model['inference_size']), **export)
        if Path(out).resolve() != target:
            sys.exit(f'{name}: export wrote {out} instead')
    print(f'[build] {name}: built')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('settings', nargs='+', type=Path)
    for s in parser.parse_args().settings:
        build(s.resolve())
