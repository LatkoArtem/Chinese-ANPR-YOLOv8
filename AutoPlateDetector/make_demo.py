"""Draws a short road video with invented licence plates, so that the project can be tried
without showing anybody's car.

    python make_demo.py                              demo.mp4 and demo_truth.csv, 4 cars
    python make_demo.py --cars 40 --seed 1 --out many.mp4
    python make_demo.py --out demo.webm              for a browser, which does not play the MPEG-4 of demo.mp4
    python make_demo.py --look street                the same road at dusk, drawn in more detail, for the web page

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
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from video_demo import ALPHANUM, HERE, PROVINCES, video_writer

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


def paint(picture, shape, top, bottom, blur=0):
    """Fills a polygon or a (left, top, right, bottom, radius) box with a colour that changes from top to bottom."""
    box = not isinstance(shape[0], tuple)
    xs, ys = (shape[0:4:2], shape[1:4:2]) if box else zip(*shape)
    margin = int(blur * 3) + 2
    x0, y0 = max(0, int(min(xs)) - margin), max(0, int(min(ys)) - margin)
    x1, y1 = min(picture.width, int(max(xs)) + margin), min(picture.height, int(max(ys)) + margin)
    if x1 <= x0 or y1 <= y0:
        return
    mask = Image.new("L", (x1 - x0, y1 - y0))
    d = ImageDraw.Draw(mask)
    if box:
        d.rounded_rectangle((shape[0] - x0, shape[1] - y0, shape[2] - x0, shape[3] - y0), shape[4], fill=255)
    else:
        d.polygon([(x - x0, y - y0) for x, y in shape], fill=255)
    if blur:
        mask = mask.filter(ImageFilter.GaussianBlur(blur))
    share = np.clip((np.arange(y0, y1) - min(ys)) / max(1, max(ys) - min(ys)), 0, 1)[:, None, None]
    colours = np.float32(top) * (1 - share) + np.float32(bottom) * share
    layer = Image.fromarray(np.broadcast_to(colours, (y1 - y0, x1 - x0, 3)).astype(np.uint8)).convert("RGBA")
    layer.putalpha(mask)
    picture.alpha_composite(layer, (x0, y0))


def draw_street_car(text, colour):
    """The same car as draw_car(), with light and shadow. Same size, same place for the plate."""
    k = 2  # drawn twice as large, then made smaller, so that the edges are smooth
    car = Image.new("RGBA", (CAR_W * k, CAR_H * k))
    scaled = lambda points: [(x * k, y * k) for x, y in points]
    mirrored = lambda points: scaled([(CAR_W - x, y) for x, y in points])
    shade = lambda f: tuple(int(min(255, c * f + max(0, f - 1) * 60)) for c in colour)
    box5 = lambda *v: tuple(x * k for x in v)
    paint(car, box5(20, 668, 880, 712, 22), (0, 0, 0), (0, 0, 0), 9 * k)
    for left in (70, 706):
        paint(car, box5(left, 560, left + 124, 712, 26), (16, 16, 18), (34, 34, 38))
    roof = [(222, 34), (300, 14), (600, 14), (678, 34), (812, 262), (88, 262)]
    paint(car, scaled(roof), shade(1.15), shade(0.6))
    glass = [(238, 50), (662, 50), (764, 250), (136, 250)]
    paint(car, scaled(glass), (24, 30, 38), (66, 80, 94))
    paint(car, scaled([(300, 50), (430, 50), (330, 250), (170, 250)]), (52, 62, 74), (104, 120, 134), 6 * k)  # the sky on the glass
    for x in (300, 520):
        paint(car, box5(x, 150, x + 84, 262, 26), (18, 21, 26), (30, 35, 42), 2 * k)  # seats
    for side in (scaled, mirrored):
        paint(car, side([(60, 196), (112, 184), (128, 226), (72, 238)]), shade(0.95), shade(0.5))  # mirrors
    paint(car, box5(34, 246, 866, 648, 54), shade(1.05), shade(0.42))
    paint(car, scaled([(96, 250), (804, 250), (850, 322), (50, 322)]), shade(1.35), shade(0.95), 3 * k)  # bonnet
    for side in (scaled, mirrored):
        paint(car, side([(250, 252), (262, 252), (214, 320), (198, 320)]), shade(0.8), shade(0.7), 2 * k)
    paint(car, box5(240, 338, 660, 428, 16), (12, 12, 14), (30, 31, 35))
    for y in range(352, 422, 14):
        paint(car, box5(254, y, 646, y + 4, 2), (120, 123, 130), (70, 72, 78))
    for side in (scaled, mirrored):
        paint(car, side([(58, 344), (214, 336), (228, 392), (196, 414), (78, 408)]), (38, 42, 48), (74, 80, 88))
        paint(car, side([(82, 356), (150, 351), (150, 392), (92, 396)]), (255, 250, 232), (214, 210, 196), 3 * k)
        paint(car, side([(64, 346), (212, 338), (213, 345), (66, 353)]), (255, 255, 250), (240, 240, 236), k)
        paint(car, side([(86, 540), (196, 532), (206, 574), (104, 586)]), (18, 18, 20), (36, 36, 40))
        paint(car, side([(110, 550), (152, 547), (154, 566), (116, 569)]), (236, 228, 200), (170, 164, 146), 2 * k)
    paint(car, box5(228, 556, 672, 618, 22), (14, 14, 16), (32, 33, 36))
    paint(car, box5(60, 628, 840, 650, 10), (22, 22, 24), (12, 12, 14))
    box = (320, 455, 580, 455 + 260 * PLATE_H // PLATE_W)
    paint(car, box5(box[0] - 7, box[1] - 6, box[2] + 7, box[3] + 6, 6), (18, 18, 20), (30, 30, 32))
    car.paste(draw_plate(text).resize(((box[2] - box[0]) * k, (box[3] - box[1]) * k), Image.LANCZOS), (box[0] * k, box[1] * k))
    return cv2.cvtColor(np.array(car.resize((CAR_W, CAR_H), Image.LANCZOS)), cv2.COLOR_RGBA2BGRA), box


def draw_street(noise):
    """The road at dusk: sky, houses, trees, asphalt that is lighter where cars drive, lines and a kerb."""
    k, dice = 2, random.Random(4)
    road = Image.new("RGBA", (W * k, H * k), (0, 0, 0, 255))
    shape = lambda points: [(x * k, y * k) for x, y in points]
    paint(road, shape([(0, 0), (W, 0), (W, HORIZON + 4), (0, HORIZON + 4)]), (96, 118, 148), (236, 206, 178))
    x = -20
    while x < W:
        wide, high = dice.randint(50, 130), dice.randint(40, 150)
        tone = dice.randint(-8, 8)
        paint(road, shape([(x, HORIZON - high), (x + wide, HORIZON - high), (x + wide, HORIZON), (x, HORIZON)]),
              (118 + tone, 122 + tone, 134 + tone), (164 + tone, 154 + tone, 148 + tone), 1.5 * k)
        for wx in range(x + 8, x + wide - 8, 13):
            for wy in range(HORIZON - high + 10, HORIZON - 30, 16):
                if dice.random() < 0.3:
                    paint(road, shape([(wx, wy), (wx + 6, wy), (wx + 6, wy + 8), (wx, wy + 8)]), (250, 222, 160), (240, 204, 140), k)
        x += wide + dice.randint(-10, 30)
    for i in range(70):
        x, r = dice.randint(-20, W + 20), dice.randint(14, 34)
        if abs(x - W / 2) > 150:
            paint(road, (x * k - r * k, (HORIZON - r) * k, x * k + r * k, (HORIZON + 8) * k, r * k), (74, 92, 74), (42, 58, 48), 3 * k)
    far, near = W // 2, W * 1.25
    paint(road, shape([(0, HORIZON), (W, HORIZON), (W, H), (0, H)]), (88, 100, 82), (58, 72, 56))
    paint(road, shape([(far - 116, HORIZON), (far + 116, HORIZON), (far + near, H), (far - near, H)]), (132, 128, 126), (62, 63, 68))
    for side in (-1, 1):
        paint(road, shape([(far + side * 34, HORIZON), (far + side * 82, HORIZON), (far + side * 720, H), (far + side * 250, H)]),
              (142, 138, 135), (74, 75, 80), 8 * k)  # worn lighter under the wheels
        paint(road, shape([(far + side * 112, HORIZON), (far + side * 116, HORIZON), (far + side * near, H), (far + side * near * 0.965, H)]),
              (196, 194, 190), (168, 168, 170))
    for n in range(12):
        a, b = 0.012 * 1.55 ** n, 0.012 * 1.55 ** n * 1.24
        if b < 1.2:
            y1, y2 = (HORIZON + (H - HORIZON) * v for v in (a, b))
            paint(road, shape([(far - 9 * a - 1, y1), (far + 9 * a + 1, y1), (far + 9 * b + 1, y2), (far - 9 * b - 1, y2)]), (222, 220, 214), (214, 213, 210), k / 2)
    road = np.asarray(road.convert("RGB").resize((W, H), Image.LANCZOS))[..., ::-1].astype(np.float32)
    grit = cv2.GaussianBlur(noise.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.1) * 14
    grit[:HORIZON] = 0
    y, x = np.mgrid[-1:1:H * 1j, -1:1:W * 1j]
    return np.clip((road + grit[..., None]) * (1 - 0.16 * (x * x + y * y))[..., None], 0, 255).astype(np.uint8)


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


LOOKS = {"plain": (draw_road, draw_car, 7), "street": (draw_street, draw_street_car, 4)}


def make(path, cars=4, seed=0, look="plain"):
    """Writes the video and, next to it, where every plate is in every frame."""
    rng, noise = random.Random(seed), np.random.default_rng(seed)
    make_road, make_car, dust = LOOKS[look]
    road = make_road(noise)
    out = video_writer(path, FPS, (W, H))
    grain = noise.normal(0, dust, (8, H, W, 3)).astype(np.int16)
    fleet = []
    for i in range(cars):
        text = random_plate(rng)
        colour = rng.choice([(170, 30, 30), (225, 225, 225), (60, 60, 66), (190, 150, 50), (40, 110, 80)])
        fleet.append((text, *make_car(text, colour), 1 if i % 2 else -1, rng.uniform(-4, 4)))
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
    p.add_argument("--look", choices=LOOKS, default="plain")
    p.add_argument("--out", type=Path, default=Path("demo.mp4"))
    a = p.parse_args()
    if a.cars < 1:
        p.error("--cars must be at least 1")
    sys.stdout.reconfigure(encoding="utf-8")  # Git Bash on Windows cannot print 宁 without this
    print(f"{a.out}: {', '.join(make(a.out, a.cars, a.seed, a.look))}")
