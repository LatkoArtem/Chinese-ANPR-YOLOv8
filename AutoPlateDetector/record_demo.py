"""Records the example of the web page: draws the video, runs the detector, the tracker and both readers on it, and
writes demo/example/ with the frames and everything that was read. Needs last.pt; takes a few minutes.

    python record_demo.py
"""
import csv
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
from PIL import Image

import make_demo
import video_demo
from plate_reader import HERE
from score import overlap, rows

OUT = HERE.parent / "demo/example"
CARS, SEED = 5, 4


def note_corners(reader):
    """The four corners that the reader has found, for the page to draw: {(frame, box): corners}."""
    found = {}

    def read_and_note(frame, boxes):
        answers = reader.reader(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), boxes)
        for box, answer in zip(boxes, answers):
            if answer:
                found[tuple(box), answer[0]] = [round(float(v), 1) for v in answer[2].reshape(-1)]
        return [a and a[:2] for a in answers]

    reader.read = read_and_note
    return found


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        video = Path(folder) / "street.mp4"
        texts = make_demo.make(video, CARS, SEED, "street")
        tables = {}
        for name, reader in (("own", video_demo.OwnReader()), ("easyocr", video_demo.OldReader())):
            if name == "own":
                corners = note_corners(reader)
            video_demo.process(video, Path(folder) / f"{name}.mp4", Path(folder) / f"{name}.csv",
                               video_demo.load_detector(HERE / "last.pt"), reader)
            with open(Path(folder) / f"{name}.csv", newline="", encoding="utf-8") as f:
                tables[name] = list(csv.DictReader(f))
        truth = defaultdict(list)
        for frame, box, row in rows(video.with_name("street_truth.csv")):
            truth[frame].append((box, row["plate"]))
        cap, n = cv2.VideoCapture(str(video)), 0
        while (got := cap.read())[0]:
            Image.fromarray(cv2.cvtColor(got[1], cv2.COLOR_BGR2RGB)).save(OUT / f"{n:03}.webp", quality=62, method=6)
            n += 1
        fps, size = cap.get(cv2.CAP_PROP_FPS), [make_demo.W, make_demo.H]
        cap.release()
    assert [(r["frame"], r["track"]) for r in tables["own"]] == [(r["frame"], r["track"]) for r in tables["easyocr"]]
    tracks = {}
    for own, old in zip(tables["own"], tables["easyocr"]):
        frame, box = int(own["frame"]), [int(own[k]) for k in ("x1", "y1", "x2", "y2")]
        plate = max(truth[frame], key=lambda t: overlap(t[0], box))[1]
        track = tracks.setdefault(own["track"], {"id": len(tracks) + 1, "drawn": plate, "seen": []})
        track["seen"].append([frame, box, corners[tuple(box), own["reading"]], own["reading"],
                              [float(p) for p in own["sure"].split()], old["reading"], old["voted"]])
    with open(OUT / "example.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"size": size, "fps": fps, "frames": n, "tracks": list(tracks.values())}, f, ensure_ascii=False, separators=(",", ":"))
    weight = sum(p.stat().st_size for p in OUT.iterdir()) / 1e6
    print(f"{n} frames, {len(tracks)} plates of {', '.join(texts)}, {weight:.1f} MB")


if __name__ == "__main__":
    main()
