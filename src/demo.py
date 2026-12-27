"""Render a deterministic lane-fitting demo without training data or weights."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from .lane_detection import estimate_lane
from .preprocessing import CLASSES, direction

HEIGHT, WIDTH = 720, 1280
MINT = "#66efbf"
WHITE = "#eff5fa"
MUTED = "#a8bacb"


def synthetic_road(bend):
    """Draw two quadratic markings. Positive bend points right."""
    rgb = np.full((HEIGHT, WIDTH, 3), (33, 46, 61), np.uint8)
    y = np.arange(HEIGHT)
    t = (HEIGHT - y) / HEIGHT
    centre = WIDTH / 2 + bend * t**2
    half = 400 - t * 248
    for sign in (-1, 1):
        x = centre + sign * half
        xy = np.column_stack([x, y]).astype(np.int32)
        cv.polylines(rgb, [xy], False, (244, 247, 249), 20)
    return rgb


def font(size, bold=False):
    face = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(face), size)


def render(bend):
    rgb = synthetic_road(bend)
    fit = estimate_lane(rgb)
    name = CLASSES[direction(fit.dx)]
    canvas = Image.new("RGB", (1080, 452), "#101b29")
    pen = ImageDraw.Draw(canvas)
    pen.text((32, 21), "01   Synthetic road", font=font(23, True), fill=WHITE)
    pen.text((556, 21), "02   Lane fit", font=font(23, True), fill=WHITE)
    pen.text((1048, 21), name.upper(), anchor="ra", font=font(23, True), fill=MINT)
    w, h = 492, 277
    frame = Image.fromarray(rgb).resize((w, h))
    canvas.paste(frame, (32, 74))
    canvas.paste(frame, (556, 74))

    def point(x, y):
        return (556 + x * w / WIDTH, 74 + y * h / HEIGHT)

    rows = np.arange(HEIGHT - 9 * 72, HEIGHT, 2)
    for curve in [fit.left, fit.right]:
        pen.line([point(curve(y), y) for y in rows], fill="#48bbff", width=4)
    centre = (fit.left + fit.right) / 2
    for y in rows[::22]:
        pen.line([point(centre(k), k) for k in range(y, min(y + 24, HEIGHT))],
                 fill=MINT, width=5)
    pen.text((32, 381), "Every frame is generated in Python", font=font(19), fill=MUTED)
    pen.text((556, 381), "Lateral shift", font=font(19), fill=MUTED)
    pen.text((1048, 377), f"{fit.dx:+.1f} px", font=font(22, True), fill=WHITE, anchor="ra")
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/lane-demo.gif"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames = [render(round(250 * np.cos(angle))) for angle in np.linspace(0, 2*np.pi, 40, endpoint=False)]
    frames[0].save(args.out, format="GIF", save_all=True, append_images=frames[1:],
                   duration=125, loop=0, optimize=True)
    print(args.out)


if __name__ == "__main__":
    main()
