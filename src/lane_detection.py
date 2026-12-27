"""Estimate signed lateral displacement in image pixels from bright lane markings."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from numpy.polynomial import Polynomial


class LaneNotFound(ValueError):
    """The frame lacks sufficient evidence for a pair of lane curves."""


@dataclass
class LaneFit:
    left: Polynomial
    right: Polynomial
    dx: float
    dy: float


def get_bright_pixels(rgb):
    """Keep pixels above the notebook threshold in all three RGB channels."""
    return np.all(rgb > 175, axis=-1)


def get_lane_beginnings(mask):
    """Estimate the two lane positions from a histogram of the bottom 5%."""
    counts = mask[int(0.95 * len(mask)):].sum(axis=0)
    columns = np.flatnonzero(counts > counts.max() / 3)
    if columns.size < 2:
        raise LaneNotFound("No lane pair at the base of the frame")
    middle = columns.mean()
    left = int(np.median(columns[columns < middle]))
    right = int(np.median(columns[columns > middle]))
    if right - left < mask.shape[1] * 0.1:
        raise LaneNotFound("Lane starts too close together")
    return left, right


def trace_lane(mask, x):
    """Follow one marking with up to nine sliding windows, clipped at borders."""
    height, width = mask.shape
    lane = np.zeros_like(mask)
    for bottom in range(height, max(0, height - 9 * 72), -72):
        top = max(0, bottom - 72)
        start, end = max(0, x - 110), min(width, x + 110)
        region = mask[top:bottom, start:end]
        columns = np.nonzero(region)[1]
        if not columns.size:
            break
        lane[top:bottom, start:end] = region
        x = start + int(columns.mean())
    return lane


def lane_edges(lane):
    """Suppress isolated pixels and close gaps before detecting horizontal contrast."""
    cross = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    clean = cv.erode(lane.astype(np.uint8), cross, iterations=3)
    clean = cv.morphologyEx(clean, cv.MORPH_CLOSE, cross, iterations=10)
    kernel = np.tile([-1, 0, 1], (3, 1)).astype(np.float32)
    return cv.filter2D(clean, cv.CV_16S, kernel) != 0


def fit_edge(edge):
    rows, columns = np.nonzero(edge)
    if np.unique(rows).size < 3:
        raise LaneNotFound("Not enough distinct rows to fit a quadratic")
    return Polynomial.fit(rows, columns, deg=2).convert()


def estimate_lane(rgb):
    """Fit x(y) on each side and follow the centre's tangent circle for 350 px."""
    mask = get_bright_pixels(rgb)
    starts = get_lane_beginnings(mask)
    left, right = [fit_edge(lane_edges(trace_lane(mask, x))) for x in starts]
    centre = (left + right) / 2
    y = len(mask) - min(len(mask), 9 * 72) / 2
    slope = centre.deriv()(y)
    curvature = centre.deriv(2)(y) / (1 + slope**2) ** 1.5
    if abs(curvature) < 1e-10:
        return LaneFit(left, right, 0.0, -350.0)
    angle = 350 * curvature
    return LaneFit(left, right, float((1 - np.cos(angle)) / curvature),
                   float(-np.sin(angle) / curvature))
