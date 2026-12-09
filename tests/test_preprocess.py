import numpy as np
import pytest
import torch
from turbojpeg import TurboJPEG
from ultralytics.data.augment import LetterBox
from visionapi.sae_pb2 import VideoFrame

from objectdetector.preprocess import PAD_VALUE, assemble_batch, decode_frame, letterbox_geometry

STRIDE = 32
jpeg = TurboJPEG()


def make_image(h, w, seed=0):
    rng = np.random.default_rng(seed)
    # Smooth-ish content so JPEG artifacts don't dominate, plus noise
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([(x * 255 // max(w - 1, 1)), (y * 255 // max(h - 1, 1)), ((x + y) % 256)], axis=-1).astype(np.int16)
    img += rng.integers(-20, 20, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def jpeg_frame(img):
    frame = VideoFrame()
    frame.shape.height, frame.shape.width, frame.shape.channels = img.shape
    frame.frame_data_jpeg = jpeg.encode(img)
    return frame


def raw_frame(img):
    frame = VideoFrame()
    frame.shape.height, frame.shape.width, frame.shape.channels = img.shape
    frame.frame_data = img.tobytes()
    return frame


def reference_input(bgr_img, new_shape):
    '''The previous implementation: LetterBox on the CPU, HWC BGR -> CHW RGB, float / 255.'''
    out = LetterBox(new_shape, auto=True, stride=STRIDE)(image=bgr_img)
    out = np.ascontiguousarray(out.transpose((2, 0, 1))[::-1])
    return torch.from_numpy(out).float() / 255.0


@pytest.mark.parametrize('h,w,new_shape', [
    (720, 1280, (736, 1280)),   # typical: frame already at inference width, only padding
    (720, 1280, (720, 1280)),
    (1080, 1920, (736, 1280)),  # downscale
    (480, 640, (736, 1280)),    # upscale
    (701, 999, (640, 640)),     # odd sizes
])
@pytest.mark.parametrize('kind', ['jpeg', 'raw'])
def test_matches_ultralytics_letterbox(h, w, new_shape, kind):
    img = make_image(h, w)
    frame = jpeg_frame(img) if kind == 'jpeg' else raw_frame(img)
    # The reference sees exactly the pixels we decode (JPEG decode is deterministic)
    ref_bgr = jpeg.decode(frame.frame_data_jpeg) if kind == 'jpeg' else img

    image, geometry = decode_frame(frame, new_shape, STRIDE, pin=False)
    batch = assemble_batch([image], [geometry], torch.device('cpu'), torch.float)

    expected = reference_input(ref_bgr, new_shape)
    assert batch.shape[1:] == expected.shape
    assert torch.equal(batch[0], expected)
    assert (geometry.orig_h, geometry.orig_w) == (h, w)


def test_half_matches_float_then_cast():
    img = make_image(720, 1280)
    image, geometry = decode_frame(jpeg_frame(img), (736, 1280), STRIDE, pin=False)
    as_float = assemble_batch([image], [geometry], torch.device('cpu'), torch.float)
    as_half = assemble_batch([image], [geometry], torch.device('cpu'), torch.half)
    assert torch.equal(as_half, as_float.half())


def test_mixed_sizes_in_one_batch():
    imgs = [make_image(720, 1280, 1), make_image(1080, 1920, 2), make_image(480, 640, 3)]
    decoded = [decode_frame(jpeg_frame(i), (736, 1280), STRIDE, pin=False) for i in imgs]
    batch = assemble_batch([d[0] for d in decoded], [d[1] for d in decoded], torch.device('cpu'), torch.float)

    assert batch.shape[0] == 3
    for i, (img, (_, g)) in enumerate(zip(imgs, decoded)):
        expected = reference_input(jpeg.decode(jpeg_frame(img).frame_data_jpeg), (736, 1280))
        h, w = g.shape
        # Each frame sits in the top-left corner with its own letterbox padding; the rest is padding as well
        assert torch.equal(batch[i, :, :h, :w], expected)
        assert torch.all(batch[i, :, h:, :] == PAD_VALUE / 255.0)
        assert torch.all(batch[i, :, :, w:] == PAD_VALUE / 255.0)


def test_geometry_matches_ultralytics_shape():
    for h, w in [(720, 1280), (1080, 1920), (333, 777), (1280, 720)]:
        g = letterbox_geometry(h, w, (736, 1280), STRIDE)
        assert g.shape == LetterBox((736, 1280), auto=True, stride=STRIDE)(image=np.zeros((h, w, 3), np.uint8)).shape[:2]


def test_frame_without_data():
    frame = VideoFrame()
    frame.shape.height, frame.shape.width = 720, 1280
    assert decode_frame(frame, (736, 1280), STRIDE, pin=False) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_cuda_matches_cpu():
    imgs = [make_image(720, 1280, s) for s in range(4)]
    decoded = [decode_frame(jpeg_frame(i), (736, 1280), STRIDE, pin=True) for i in imgs]
    on_cpu = assemble_batch([d[0] for d in decoded], [d[1] for d in decoded], torch.device('cpu'), torch.float)
    for dtype in (torch.float, torch.half):
        on_gpu = assemble_batch([d[0] for d in decoded], [d[1] for d in decoded], torch.device('cuda'), dtype)
        # CUDA divides via the reciprocal, which can differ from the CPU in the last bit
        torch.testing.assert_close(on_gpu.cpu(), on_cpu.to(dtype), rtol=0, atol=torch.finfo(dtype).eps)
    # The CPU path is bit-identical to the previous implementation
    expected = reference_input(jpeg.decode(jpeg_frame(imgs[0]).frame_data_jpeg), (736, 1280))
    assert torch.equal(on_cpu[0], expected)
