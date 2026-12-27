import cv2 as cv
import numpy as np
import pytest

from src.demo import synthetic_road
from src.lane_detection import LaneNotFound, estimate_lane, get_bright_pixels, trace_lane
from src.preprocessing import direction, read_video


@pytest.mark.parametrize("bend, label", [(-250, 0), (0, 1), (250, 2)])
def test_geometry(bend, label):
    fit = estimate_lane(synthetic_road(bend))
    assert direction(fit.dx) == label
    assert fit.left(719) < fit.right(719)
    assert fit.dy < 0


def test_noise_and_missing_markings():
    frame = synthetic_road(200)
    frame[::13, ::17] = 255
    assert direction(estimate_lane(frame).dx) == 2
    with pytest.raises(LaneNotFound):
        estimate_lane(np.zeros_like(frame))


def test_threshold_and_left_border():
    pixels = np.array([[[176, 176, 176], [255, 175, 255]]])
    assert get_bright_pixels(pixels).tolist() == [[True, False]]
    mask = np.zeros((200, 400), dtype=bool)
    mask[:, [12, 370]] = True
    lane = trace_lane(mask, 12)
    assert lane[:, 12].all() and not lane[:, 370].any()


def test_video_roundtrip(tmp_path):
    path = tmp_path / "fixture.avi"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    assert writer.isOpened()
    try:
        for bend in [0, 0, 0, 0, -250, 0, 250]:
            writer.write(cv.cvtColor(synthetic_road(bend), cv.COLOR_RGB2BGR))
    finally:
        writer.release()
    x, y = read_video(path, interval=1)
    assert x.shape == (3, 5, 240, 320, 1)
    assert not x[:, :, :120].any()
    assert y.tolist() == [0, 1, 2]
