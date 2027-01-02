"""Measures plate reading on the real photos that reader_data.py has set aside, next to EasyOCR.

    python evaluate_reader.py data boxes      the detector on every photo (minutes on a graphics card)
    python evaluate_reader.py data easyocr    the old reader on the same boxes
    python evaluate_reader.py data own        the new reader
    python evaluate_reader.py data browser --browser detector.onnx     the compressed detector on a part of the photos
    python evaluate_reader.py data small --browser detector.onnx       how small a plate it still finds, at once and part by part
    python evaluate_reader.py data video      both readers on the drawn video with 26 cars
    python evaluate_reader.py data table      results/reader/*.csv and the numbers of the web page, demo/results.json

A photo counts as read only when every character is right. "whole chain" uses the box of the detector, and a photo
where it has found nothing counts as a mistake. "true box" uses the box from the file name.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from plate_reader import PROVINCES, PlateReader
from reader_data import hashed, parse
from score import overlap

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results/reader"
PARTS = {"base": "usual photos", "db": "too dark, bright or uneven", "blur": "blurred by a shaking camera", "fn": "far away or close",
         "rotate": "turned by 20 to 50 degrees", "tilt": "tilted both ways", "weather": "rain, snow or fog", "challenge": "the hardest ones",
         "green": "green plates, eight characters", "provinces": "up to 40 from every province but 皖"}


class Photos:
    def __init__(self, data, key):
        meta = np.load(data / f"{key}.npz")
        self.starts, self.part, self.names = meta["starts"], meta["part"], [str(n) for n in meta["name"]]
        self.bytes = np.memmap(data / f"{key}.bin", np.uint8, "r")
        self.truth = [parse(n) for n in self.names]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return cv2.imdecode(self.bytes[self.starts[i]:self.starts[i + 1]], cv2.IMREAD_COLOR)


def interval(right, n):
    """Wilson's 95% interval for a share, in percent."""
    if not n:
        return 0.0, 0.0
    z, p = 1.96, right / n
    middle, half = (p + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return 100 * max(0, middle - half), 100 * min(1, middle + half)


def for_browser_detector(photo):
    """What forDetector() in demo/anpr.js does: 640 pixels on the long side, grey around up to a multiple of 32."""
    height, width = photo.shape[:2]
    scale = 640 / max(width, height)
    w, h = int(width * scale + 0.5), int(height * scale + 0.5)
    small = np.asarray(Image.fromarray(photo[..., ::-1]).resize((w, h), Image.BILINEAR), np.float32) / 255
    full = np.full((-(-h // 32) * 32, -(-w // 32) * 32, 3), np.float32(114 / 255), np.float32)
    left, top = (full.shape[1] - w) // 2, (full.shape[0] - h) // 2
    full[top:top + h, left:left + w] = small
    return full.transpose(2, 0, 1)[None], left, top, scale


def find_boxes(photos, path, weights):
    from video_demo import load_detector

    model, found = load_detector(weights), np.zeros((len(photos), 5), np.float32)
    for i in range(0, len(photos), 16):
        for j, result in enumerate(model.predict([photos[k] for k in range(i, min(i + 16, len(photos)))], imgsz=640, conf=0.05, verbose=False)):
            if len(result.boxes):  # CCPD has one plate on a photo, so the surest box is the answer
                best = int(result.boxes.conf.argmax())
                found[i + j] = [*result.boxes.xyxy[best].tolist(), float(result.boxes.conf[best])]
        if i % 1600 == 0:
            print(f"  {i} of {len(photos)}", flush=True)
    np.save(path, found)


def read_with_easyocr(photos, boxes, path):
    from video_demo import easyocr_readers, ocr_plate

    readers, done = easyocr_readers(), path.read_text("utf-8").splitlines() if path.is_file() else []
    with open(path, "a", encoding="utf-8") as f:
        for i in range(len(done), len(photos)):
            photo, (true_box, _, text), line = photos[i], photos.truth[i], []
            for box in (boxes[i, :4].astype(int).tolist(), true_box):
                ok = box[2] - box[0] > 7 and box[3] - box[1] > 2
                line.append(ocr_plate(readers, photo, box, 2, len(text)) if ok else "")
            f.write("\t".join(line) + "\n")
            if i % 1000 == 0:
                print(f"  {i} of {len(photos)}", flush=True)


def read_with_own(photos, boxes, path, weights):
    reader, lines, began = PlateReader(weights), [], time.time()
    for i in range(len(photos)):
        photo = Image.fromarray(cv2.cvtColor(photos[i], cv2.COLOR_BGR2RGB))
        found = reader(photo, [boxes[i, :4].tolist(), photos.truth[i][0]])
        line = []
        for got in found:
            text, sure, _ = got or ("", [0], None)
            line += [text, f"{min(sure):.4f}"]
        lines.append("\t".join(line))
        if i % 2000 == 0:
            print(f"  {i} of {len(photos)}, {time.time() - began:.0f} s", flush=True)
    path.write_text("\n".join(lines) + "\n", "utf-8")


def some_of(photos, each=100):
    return [i for part in dict.fromkeys(photos.part) if part != "provinces" for i in np.flatnonzero(photos.part == part)[:each]]


def find_boxes_as_browser(photos, path, weights):
    """The detector as the web page runs it: 8-bit weights and pictures prepared by for_browser_detector()."""
    import onnxruntime

    session, found = onnxruntime.InferenceSession(str(weights), providers=["CPUExecutionProvider"]), np.zeros((len(photos), 5), np.float32)
    for n, i in enumerate(some_of(photos)):
        image, left, top, scale = for_browser_detector(photos[i])
        out = session.run(None, {"images": image})[0][0]
        x, y, w, h, sure = out[:, out[4].argmax()]
        if sure >= 0.05:
            found[i] = [*(np.array([x - w / 2 - left, y - h / 2 - top, x + w / 2 - left, y + h / 2 - top]) / scale), sure]
        if n % 100 == 0:
            print(f"  {n}", flush=True)
    np.save(path, found)


def closer(width, height):
    """closer() in demo/anpr.js: the parts of a photo, 2 x 2 and then 4 x 4, that the page looks at when it has found nothing at once."""
    levels = []
    for n in (2, 4):
        share = 1 / (n - (n - 1) * 0.25)
        w, h = math.ceil(width * share), math.ceil(height * share)
        if max(w, h) < 640:
            break
        at = lambda i, size, part: int(i * (size - part) / (n - 1) + 0.5)
        levels.append([(at(k % n, width, w), at(k // n, height, h), w, h) for k in range(n * n)])
    return levels


def measure_small(photos, weights, each=25):
    """Lays photos on a grey picture 4:3 so that the plate takes a given share of its longer side, at a random place, and looks for the plate."""
    import onnxruntime

    session = onnxruntime.InferenceSession(str(weights), providers=["CPUExecutionProvider"])

    def find(picture):
        image, left, top, scale = for_browser_detector(picture)
        out = session.run(None, {"images": image})[0][0]
        x, y, w, h, _ = out[:, out[4] >= 0.4]
        return (np.array([x - w / 2 - left, y - h / 2 - top, x + w / 2 - left, y + h / 2 - top]) / scale).T

    def find_closer(picture):
        height, width = picture.shape[:2]
        for parts in closer(width, height):
            found = [box + [left, top, left, top] for left, top, w, h in parts for box in find(picture[top:top + h, left:left + w])
                     if (box[0] > 2 or not left) and (box[1] > 2 or not top) and (box[2] < w - 2 or left + w >= width) and (box[3] < h - 2 or top + h >= height)]
            if found:
                return found
        return []

    some, lines = some_of(photos, each), []
    for share in (8, 10, 18):
        rng, right = np.random.default_rng(share), []
        for i in some:
            photo, box = photos[i], np.array(photos.truth[i][0])
            scale = min(1, 3200 / share / (box[2] - box[0]))  # the page makes larger photos smaller
            if scale < 1:
                photo, box = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), box * scale
            plate_width, plate_height = box[2:] - box[:2]
            width, height = round(plate_width * share), round(plate_width * share * 3 / 4)
            x, y = rng.integers(0, int(width - plate_width)), rng.integers(0, int(height - plate_height))
            move = np.array([x, y] * 2) - np.tile(box[:2], 2)
            picture = cv2.warpAffine(photo, np.float32([[1, 0, move[0]], [0, 1, move[1]]]), (width, height), borderValue=(105, 105, 105))
            found, seen = find(picture), lambda boxes: any(overlap(b, box + move) >= 0.5 for b in boxes)
            right.append((seen(found), seen(found if len(found) else find_closer(picture))))
        lines.append([f"1/{share}", len(some)])
        for n in np.sum(right, 0).tolist():
            lines[-1] += [n, *(f"{p:.1f}" for p in (100 * n / len(some), *interval(n, len(some))))]
        print(lines[-1], flush=True)
    with open(OUT / "small.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["plate, share of the longer side", "photos", *(f"{how}{unit}" for how in ("found at once", "found with the search by parts") for unit in ("", ", %", ", from", ", to"))])
        table.writerows(lines)


def compare_detectors(photos, original, browser):
    some = some_of(photos)
    with open(OUT / "detector.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["detector", "photos", "found, overlap from 0.5, %", "found, overlap from 0.7, %", "mean overlap"])
        for title, boxes in (("8-bit weights, onnxruntime", browser), ("last.pt", original)):
            met = np.array([overlap(boxes[i, :4], photos.truth[i][0]) for i in some])
            table.writerow([title, len(some), *(f"{100 * (met >= level).mean():.1f}" for level in (0.5, 0.7)), f"{met.mean():.3f}"])


def measure_video(data):
    """Draws many.mp4 (26 cars, seed 2), the video that both readers are compared on, and reads it with both."""
    import make_demo
    import video_demo
    from score import score

    video, lines = data / "many.mp4", []
    if not video.is_file():
        make_demo.make(video, 26, 2)
    for name, make in (("new", video_demo.OwnReader), ("EasyOCR", video_demo.OldReader)):
        reader, table = make(), data / f"many_{name}.csv"
        model, began = video_demo.load_detector(HERE / "last.pt"), time.time()
        video_demo.process(video, data / f"many_{name}.mp4", table, model, reader)
        took, s = time.time() - began, score(data / "many_truth.csv", table)
        frames = 1 + max(int(row["frame"]) for row in csv.DictReader(open(data / "many_truth.csv", encoding="utf-8")))
        lines.append([name, s["plates"], s["seen"], s["one"], s["voted"], s["final"], s["often"], s["province"], s["rest"], f"{frames / took:.1f}"])
        print(lines[-1], flush=True)
    with open(OUT / "video.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["reader", "cars", "views", "right on a single frame", "right after the vote, frame by frame", "cars right at the end",
                        "cars right if the most frequent text wins", "provinces right at the end", "the rest right at the end", "frames a second"])
        table.writerows(lines)


def tables(photos, boxes, data, key):
    old = [line.split("\t") for line in (data / f"{key}_easyocr.tsv").read_text("utf-8").splitlines()]
    new = [line.split("\t") for line in (data / f"{key}_own.tsv").read_text("utf-8").splitlines()]
    texts = [t[2] for t in photos.truth]
    met = np.array([overlap(b[:4], t[0]) >= 0.5 for b, t in zip(boxes, photos.truth)])
    right = {"new, whole chain": np.array([a[0] == t for a, t in zip(new, texts)]) & met,
             "EasyOCR, whole chain": np.array([a[0] == t for a, t in zip(old, texts)]) & met,
             "new, true box": np.array([a[2] == t for a, t in zip(new, texts)]),
             "EasyOCR, true box": np.array([a[1] == t for a, t in zip(old, texts)]),
             # The province is the hardest character for EasyOCR, so here is the chain with it forgiven.
             "new, without the province": np.array([a[0][1:] == t[1:] for a, t in zip(new, texts)]) & met,
             "EasyOCR, without the province": np.array([a[0][1:] == t[1:] for a, t in zip(old, texts)]) & met,
             # It often takes the edge of the plate for one more character, and ocr_plate() keeps the end of the line, so the letters move by one.
             "EasyOCR, moved letters forgiven": np.array([a[0] == t or len(a[0]) == len(t) and a[0][0] == t[0] and a[0][1:-1] == t[2:]
                                                          for a, t in zip(old, texts)]) & met}
    part, province = np.array(photos.part), np.array([t[0] for t in texts])
    groups = [(p, part == p) for p in PARTS]
    groups.insert(8, ("all blue", ~np.isin(part, ["green", "provinces"])))
    blue = part != "green"
    by_province = [(p, blue & (province == p)) for p in PROVINCES if (blue & (province == p)).any()] + [("all but 皖", blue & (province != "皖"))]

    def write(path, first, groups):
        lines = []
        with open(path, "w", newline="", encoding="utf-8") as f:
            table = csv.writer(f)
            table.writerow([first, "photos", "found by the detector, %", *(f"{k}{unit}" for k in right for unit in (", %", ", from", ", to"))])
            for name, mask in groups:
                n = int(mask.sum())
                shares = [[round(v, 1) for v in (100 * r[mask].mean(), *interval(int(r[mask].sum()), n))] for r in right.values()]
                table.writerow([name, n, f"{100 * met[mask].mean():.1f}", *(v for share in shares for v in share)])
                print(f"{name:>10} {n:6}  found {100 * met[mask].mean():5.1f}  " + "  ".join(f"{k} {s[0]:5.1f}" for k, s in zip(right, shares)))
                lines.append({first: name, "photos": n, "chain": {"own": shares[0], "old": shares[1]}, "true": {"own": shares[2], "old": shares[3]}})
        return lines

    if key == "dev":
        return write(data / "photos_dev.csv", "part", groups[:-1])
    compare_detectors(photos, boxes, np.load(data / f"{key}_browser.npy"))
    # One line for every photo, so that all the shares can be counted again. The plates themselves are not written down.
    with open(OUT / "answers.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["part", "sha256_of_file_name", "province", "found by the detector", *right])
        table.writerows([part[i], hashed(name), province[i], *(int(c[i]) for c in (met, *right.values()))] for i, name in enumerate(photos.names))
    page = {"photos": write(OUT / "photos.csv", "part", groups), "provinces": write(OUT / "provinces.csv", "province", by_province)}
    (new_video, old_video), (small, full) = (list(csv.reader(open(OUT / f"{name}.csv", encoding="utf-8")))[1:] for name in ("video", "detector"))
    page["video"] = {"cars": int(new_video[1]), "seen": int(new_video[2]), **{k: {"frame": int(v[3]), "track": int(v[5])}
                                                                             for k, v in (("own", new_video), ("easyocr", old_video))}}
    page["detector"] = {"photos": int(small[1]), "browser": float(small[2]), "original": float(full[2])}
    (HERE.parent / "demo/results.json").write_text(json.dumps(page, ensure_ascii=False, separators=(",", ":")), "utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("steps", nargs="+", choices=["boxes", "easyocr", "own", "browser", "small", "video", "table"])
    p.add_argument("--set", default="test", choices=["test", "dev"], help="dev is for choosing settings")
    p.add_argument("--detector", type=Path, default=HERE / "last.pt")
    p.add_argument("--browser", type=Path, help="detector.onnx, made by shrink.py")
    p.add_argument("--reader", type=Path, default=HERE / "reader.onnx")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    photos, at = Photos(a.data, a.set), a.data / f"{a.set}_boxes.npy"
    OUT.mkdir(parents=True, exist_ok=True)
    if "boxes" in a.steps:
        find_boxes(photos, at, a.detector)
    if "browser" in a.steps:
        find_boxes_as_browser(photos, a.data / f"{a.set}_browser.npy", a.browser)
    if "small" in a.steps:
        measure_small(photos, a.browser)
    if not at.is_file():
        return
    boxes = np.load(at)
    if "easyocr" in a.steps:
        read_with_easyocr(photos, boxes, a.data / f"{a.set}_easyocr.tsv")
    if "own" in a.steps:
        read_with_own(photos, boxes, a.data / f"{a.set}_own.tsv", a.reader)
    if "video" in a.steps:
        measure_video(a.data)
    if "table" in a.steps:
        tables(photos, boxes, a.data, a.set)


if __name__ == "__main__":
    main()
