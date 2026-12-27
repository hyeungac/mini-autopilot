"""Sample each video independently and keep overlapping windows within a recording."""

from pathlib import Path

import cv2 as cv
import numpy as np

from .lane_detection import LaneNotFound, estimate_lane

CLASSES = ("left", "straight", "right")
WINDOW = 5
FRAME_SHAPE = (240, 320, 1)


def direction(dx):
    """Map signed horizontal displacement to a class, with inclusive deadband."""
    return 0 if dx < -10 else 2 if dx > 10 else 1


def make_windows(frames, offsets):
    """Drop windows ending in an unlabelled frame rather than guessing the label."""
    frames, offsets = np.asarray(frames), np.asarray(offsets, dtype=float)
    if frames.ndim != 4 or offsets.shape != (len(frames),):
        raise ValueError("Expected one offset per frame in an NHWC array")
    if len(frames) < WINDOW:
        return frames[:0, None].repeat(WINDOW, axis=1), np.empty(0, dtype=int)
    view = np.lib.stride_tricks.sliding_window_view(frames, WINDOW, axis=0)
    last = offsets[WINDOW - 1:]
    valid = np.isfinite(last)
    return np.moveaxis(view, -1, 1)[valid], np.array([direction(x) for x in last[valid]], dtype=int)


def read_video(path, interval=30):
    """Sample every 30th frame. Lane geometry uses the original resolution."""
    if interval < 1:
        raise ValueError("Frame interval must be positive")
    cap = cv.VideoCapture(str(path))
    frames, offsets = [], []
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        index = 0
        while cap.grab():
            sample = index % interval == 0
            index += 1
            if not sample:
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                raise ValueError(f"Could not decode frame {index - 1} of {path}")
            try:
                dx = estimate_lane(cv.cvtColor(bgr, cv.COLOR_BGR2RGB)).dx
            except LaneNotFound:
                dx = np.nan
            gray = cv.cvtColor(cv.resize(bgr, (320, 240)), cv.COLOR_BGR2GRAY)
            gray[:120] = 0
            frames.append(gray[..., None])
            offsets.append(dx)
    finally:
        cap.release()
    if len(frames) < WINDOW:
        raise ValueError(f"{path} needs at least five sampled frames")
    return make_windows(frames, offsets)


def split_sources(train, validation):
    """Reject accidental reuse of a path or symlink across sets."""
    train, validation = ([Path(p).resolve() for p in group] for group in (train, validation))
    if not train or not validation or set(train) & set(validation):
        raise ValueError("Use separate videos for training and validation")
    return train, validation


def dataset(paths):
    chunks = [read_video(path) for path in paths]
    x, y = (np.concatenate(group) for group in zip(*chunks))
    if not len(y):
        raise ValueError("No labelled sequences found. Check the road markings.")
    return x, y
