"""Frame decoding and batch tensor assembly.

Decoding runs on CPU worker threads (TurboJPEG and cv2 release the GIL). Each frame is decoded straight into a
(pinned, if CUDA) uint8 HWC RGB tensor, already resized to its letterbox size. Padding, NCHW permutation,
dtype conversion and normalization happen on the inference device in `assemble_batch`.

The letterbox geometry mirrors ultralytics' `LetterBox(new_shape, auto=True, stride=stride)` exactly, so results
are identical to running that transform on the CPU.
"""
from typing import List, NamedTuple, Optional, Tuple

import cv2
import numpy as np
import torch
from turbojpeg import TJPF_RGB, TurboJPEG

PAD_VALUE = 114

_jpeg = TurboJPEG()


class Letterbox(NamedTuple):
    # Size of the resized image content (before padding)
    inner_h: int
    inner_w: int
    # Padding to reach the letterboxed shape (ultralytics semantics)
    top: int
    bottom: int
    left: int
    right: int
    # Scale factor applied to the original image
    gain: float
    # Size of the original image
    orig_h: int
    orig_w: int

    @property
    def shape(self) -> Tuple[int, int]:
        return self.inner_h + self.top + self.bottom, self.inner_w + self.left + self.right


def letterbox_geometry(h: int, w: int, new_shape: Tuple[int, int], stride: int) -> Letterbox:
    """Same arithmetic as ultralytics.data.augment.LetterBox.__call__ with auto=True, center=True, scaleup=True."""
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad_w, new_unpad_h = int(round(w * r)), int(round(h * r))
    dw, dh = new_shape[1] - new_unpad_w, new_shape[0] - new_unpad_h
    dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    dw /= 2
    dh /= 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return Letterbox(new_unpad_h, new_unpad_w, top, bottom, left, right, r, h, w)


def _alloc(h: int, w: int, pin: bool) -> torch.Tensor:
    # Pinned allocations are served from torch's caching host allocator, so this is cheap after warmup
    return torch.empty((h, w, 3), dtype=torch.uint8, pin_memory=pin)


def decode_frame(frame_proto, new_shape: Tuple[int, int], stride: int, pin: bool) -> Optional[Tuple[torch.Tensor, Letterbox]]:
    """Decode a VideoFrame proto into a uint8 HWC RGB tensor at letterbox content size (no padding yet).

    Returns None if the frame carries no image data.
    """
    h, w = frame_proto.shape.height, frame_proto.shape.width
    if frame_proto.frame_data_jpeg:
        jpeg_buf = frame_proto.frame_data_jpeg
        w, h, _, _ = _jpeg.decode_header(jpeg_buf)
        lb = letterbox_geometry(h, w, new_shape, stride)
        if (lb.inner_h, lb.inner_w) == (h, w):
            out = _alloc(h, w, pin)
            _jpeg.decode(jpeg_buf, pixel_format=TJPF_RGB, dst=out.numpy())
        else:
            img = _jpeg.decode(jpeg_buf, pixel_format=TJPF_RGB)
            out = _alloc(lb.inner_h, lb.inner_w, pin)
            cv2.resize(img, (lb.inner_w, lb.inner_h), dst=out.numpy(), interpolation=cv2.INTER_LINEAR)
        return out, lb
    elif frame_proto.frame_data:
        if not (h and w):
            return None
        channels = frame_proto.shape.channels or 3
        img = np.frombuffer(frame_proto.frame_data, dtype=np.uint8).reshape((h, w, channels))[..., :3]
        lb = letterbox_geometry(h, w, new_shape, stride)
        out = _alloc(lb.inner_h, lb.inner_w, pin)
        if (lb.inner_h, lb.inner_w) == (h, w):
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB, dst=out.numpy())
        else:
            resized = cv2.resize(img, (lb.inner_w, lb.inner_h), interpolation=cv2.INTER_LINEAR)
            cv2.cvtColor(resized, cv2.COLOR_BGR2RGB, dst=out.numpy())
        return out, lb
    return None


_lut_cache = {}


def _normalization_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """uint8 -> normalized value lookup table. Computed on the CPU, where float division is exact; CUDA divides by
    multiplying with the reciprocal, which differs in the last bit for half of all values. With the table, the model
    input is bit-identical on every device to the previous `torch.from_numpy(img).float() / 255.0`."""
    key = (device, dtype)
    if key not in _lut_cache:
        _lut_cache[key] = (torch.arange(256, dtype=torch.uint8).float() / 255.0).to(dtype).to(device)
    return _lut_cache[key]


def assemble_batch(images: List[torch.Tensor], geometries: List[Letterbox], device: torch.device,
                   dtype: torch.dtype) -> torch.Tensor:
    """Build the normalized NCHW model input on `device` from decoded HWC RGB uint8 frames.

    The batch is as large as the largest letterboxed frame. Each frame sits at its own letterbox offset (top/left),
    so its boxes can be mapped back with its own geometry. Extra space from mixed sizes goes to bottom/right.
    """
    lut = _normalization_lut(device, dtype)
    batch_h = max(g.shape[0] for g in geometries)
    batch_w = max(g.shape[1] for g in geometries)
    out = lut[PAD_VALUE].expand(len(images), 3, batch_h, batch_w).clone()
    non_blocking = device.type == 'cuda'
    for i, (img, g) in enumerate(zip(images, geometries)):
        dev_img = img.to(device, non_blocking=non_blocking)
        out[i, :, g.top:g.top + g.inner_h, g.left:g.left + g.inner_w] = lut[dev_img.permute(2, 0, 1).int()]
    return out
