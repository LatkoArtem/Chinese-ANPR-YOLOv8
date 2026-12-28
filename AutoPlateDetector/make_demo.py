"""Draws a short road video with invented licence plates, so that the project can be tried
without showing anybody's car.

    python make_demo.py                              demo.mp4 and demo_truth.csv, 4 cars
    python make_demo.py --cars 40 --seed 1 --out many.mp4

The plates are random. Their second character is W, Y or Z in provinces that do not use
these letters, so they should not match a real car.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from video_demo import ALPHANUM, HERE, PROVINCES

W, H, FPS = 1280, 720, 20
HORIZON = 250
FRAMES = 50          # how long one car is in the picture
GAP = 25             # frames between two cars
CAR_W, CAR_H = 900, 720
PLATE_W, PLATE_H = 440, 140
TRUTH = ["frame", "plate", "x1", "y1", "x2", "y2"]


def random_plate(rng):
    province = rng.choice([p for p in PROVINCES if p not in "粤川鲁京鄂"])
    return province + rng.choice("WYZ") + "".join(rng.choice(ALPHANUM) for _ in range(5))


def draw_plate(text):
    """A blue plate, 440 x 140 mm, one pixel per millimetre."""
    font = ImageFont.truetype(str(HERE / "fonts/NotoSansSC-Bold-plates.otf"), 120)
    plate = Image.new("RGB", (PLATE_W, PLATE_H), (20, 70, 170))
    d = ImageDraw.Draw(plate)
    d.rounded_rectangle((4, 4, PLATE_W - 5, PLATE_H - 5), 10, outline="white", width=3)
    for i, char in enumerate(text):
        glyph = Image.new("L", (200, 200))
        ImageDraw.Draw(glyph).text((40, 10), char, font=font, fill=255)
        glyph = glyph.crop(glyph.getbbox())
        width = 45 if glyph.width > 40 else 18  # the digit 1 is narrow
        x = 15 + i * 57 + (22 if i > 1 else 0) + (45 - width) // 2
        plate.paste("white", (x, 25), glyph.resize((width, 90)))
    d.ellipse((131, 65, 141, 75), fill="white")
    return plate


def draw_car(text, colour):
    """The front of a car. Returns the picture and where the plate is on it."""
    car = Image.new("RGBA", (CAR_W, CAR_H))
    d = ImageDraw.Draw(car)
    dark = tuple(c // 2 for c in colour)
    for x in (70, 700):
        d.rounded_rectangle((x, 540, x + 130, 715), 30, fill=(20, 20, 22))
    d.polygon([(200, 40), (700, 40), (800, 270), (100, 270)], fill=dark)
    d.polygon([(225, 62), (675, 62), (755, 255), (145, 255)], fill=(45, 58, 70))
    d.rounded_rectangle((35, 250, 865, 640), 60, fill=colour)
    d.rounded_rectangle((250, 330, 650, 420), 18, fill=(28, 28, 32))
    for y in range(345, 415, 16):
        d.line((262, y, 638, y), fill=(95, 95, 100), width=3)
    for x in (70, 680):
        d.rounded_rectangle((x, 330, x + 150, 410), 30, fill=(235, 235, 215), outline=dark, width=5)
    d.rounded_rectangle((60, 560, 840, 650), 30, fill=dark)
    box = (320, 455, 580, 455 + 260 * PLATE_H // PLATE_W)
    car.paste(draw_plate(text).resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS), box[:2])
    return cv2.cvtColor(np.array(car), cv2.COLOR_RGBA2BGRA), box


def draw_road(noise):
    sky = np.linspace((205, 190, 175), (225, 220, 215), HORIZON)[:, None]
    ground = np.linspace((95, 98, 98), (70, 72, 74), H - HORIZON)[:, None]
    road = np.vstack([sky, ground]).repeat(W, axis=1) + noise.normal(0, 6, (H, W, 1))
    road = road.clip(0, 255).astype(np.uint8)
    cv2.fillPoly(road, [np.array([(0, HORIZON), (W // 2 - 110, HORIZON), (0, 520)])], (70, 110, 85))
    cv2.fillPoly(road, [np.array([(W, HORIZON), (W // 2 + 110, HORIZON), (W, 520)])], (70, 110, 85))
    for a, b in ((0.02, 0.12), (0.2, 0.36), (0.5, 0.8)):
        y1, y2 = (int(HORIZON + (H - HORIZON) * k) for k in (a, b))
        cv2.fillPoly(road, [np.array([(W // 2 - int(9 * a) - 1, y1), (W // 2 + int(9 * a) + 1, y1),
                                      (W // 2 + int(9 * b) + 1, y2), (W // 2 - int(9 * b) - 1, y2)])], (225, 225, 225))
    return road


def place(car, box, frame, age, lane, tilt):
    """Puts a car on the frame. It comes closer: its size is one over the distance."""
    scale = 1 / (4.6 - 3.3 * age / (FRAMES - 1))
    centre = W / 2 + lane * 520 * scale
    move = cv2.getRotationMatrix2D((CAR_W / 2, CAR_H), tilt, scale)
    move[:, 2] += centre - CAR_W / 2, HORIZON + 560 * scale - CAR_H
    layer = cv2.warpAffine(car, move, (W, H), flags=cv2.INTER_AREA)
    x, y, w, h = cv2.boundingRect(layer[..., 3])
    part, layer = frame[y:y + h, x:x + w], layer[y:y + h, x:x + w]
    alpha = layer[..., 3:] / np.float32(255)
    part[:] = part * (1 - alpha) + layer[..., :3] * alpha
    x1, y1, x2, y2 = box
    corners = np.array([(x1, y1, 1), (x2, y1, 1), (x2, y2, 1), (x1, y2, 1)]) @ move.T
    return [*corners.min(axis=0).round().astype(int), *corners.max(axis=0).round().astype(int)]


def make(path, cars=4, seed=0):
    """Writes the video and, next to it, where every plate is in every frame."""
    rng, noise = random.Random(seed), np.random.default_rng(seed)
    road = draw_road(noise)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not out.isOpened():
        raise SystemExit(f"Cannot write {path}")
    grain = noise.normal(0, 7, (8, H, W, 3)).astype(np.int16)
    fleet = []
    for i in range(cars):
        text = random_plate(rng)
        colour = rng.choice([(170, 30, 30), (225, 225, 225), (60, 60, 66), (190, 150, 50), (40, 110, 80)])
        fleet.append((text, *draw_car(text, colour), 1 if i % 2 else -1, rng.uniform(-4, 4)))
    with open(path.with_name(path.stem + "_truth.csv"), "w", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(TRUTH)
        for n in range((cars - 1) * GAP + FRAMES):
            frame = road.copy()
            for i, (text, car, box, lane, tilt) in enumerate(fleet):
                age = n - i * GAP
                if 0 <= age < FRAMES:
                    table.writerow([n, text, *place(car, box, frame, age, lane, tilt)])
            # What a cheap camera adds: a little motion blur and noise.
            frame = cv2.blur(frame, (1, rng.choice([1, 3, 5])))
            out.write(cv2.add(frame, grain[n % 8], dtype=cv2.CV_8U))
    out.release()
    return [car[0] for car in fleet]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cars", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("demo.mp4"))
    a = p.parse_args()
    if a.cars < 1:
        p.error("--cars must be at least 1")
    sys.stdout.reconfigure(encoding="utf-8")  # Git Bash on Windows cannot print 宁 without this
    print(f"{a.out}: {', '.join(make(a.out, a.cars, a.seed))}")
