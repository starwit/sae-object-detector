import numpy as np
import torch
from ultralytics.utils.ops import scale_boxes

from objectdetector.detector import edge_mask, scale_and_normalize_boxes
from objectdetector.preprocess import letterbox_geometry


def reference(boxes, letterboxed_shape, h, w):
    '''The previous implementation: ultralytics scale_boxes, then divide by the frame size.'''
    pred = torch.from_numpy(boxes.copy())
    pred = scale_boxes(letterboxed_shape, pred, (h, w))
    pred[:, [0, 2]] /= w
    pred[:, [1, 3]] /= h
    return pred.numpy()


def random_boxes(n, max_h, max_w, seed=0):
    rng = np.random.default_rng(seed)
    xy1 = rng.uniform(-20, [max_w, max_h], size=(n, 2))
    wh = rng.uniform(1, 300, size=(n, 2))
    return np.concatenate([xy1, xy1 + wh], axis=1).astype(np.float32)


def test_matches_ultralytics_scale_boxes():
    for h, w in [(720, 1280), (1080, 1920), (480, 640)]:
        g = letterbox_geometry(h, w, (736, 1280), 32)
        boxes = random_boxes(200, *g.shape)
        np.testing.assert_allclose(scale_and_normalize_boxes(boxes, g), reference(boxes, g.shape, h, w), rtol=0, atol=1e-5)


def test_empty():
    g = letterbox_geometry(720, 1280, (736, 1280), 32)
    assert scale_and_normalize_boxes(np.empty((0, 4), np.float32), g).shape == (0, 4)


def test_edge_mask_matches_previous_rule():
    boxes = np.random.default_rng(1).uniform(-0.05, 1.05, size=(500, 4))

    def is_edge(min_x, min_y, max_x, max_y):
        return any((min_x < 0.01, min_y < 0.01, max_x > 0.99, max_y > 0.99))

    assert edge_mask(boxes).tolist() == [is_edge(*b) for b in boxes.tolist()]
