"""Finds licence plates in a video, follows each one from frame to frame and reads it.

    python video_demo.py demo.mp4                     a video file
    python video_demo.py https://www.youtube.com/...  a link, downloaded with yt-dlp
    python video_demo.py demo.mp4 --reader easyocr    the old reader, to compare
    python video_demo.py demo.mp4 --webm              the result as WebM, which a browser can play

Writes output/<name>_plates.mp4 with the plates drawn on it and output/<name>_plates.csv
with every reading. The detector is last.pt, the reader is reader.onnx.
"""
import argparse
import csv
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mode

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from plate_reader import ALPHANUM, HERE, PROVINCES, PlateReader
from plate_reader import vote as vote_by_character

CONF_THRESHOLD = 0.4
IMGSZ = (736, 1184)
MINI_W, MINI_H = 200, 50
STABILIZE_FRAMES = 5  # number of frames for the majority vote of EasyOCR
PLATE_LENGTH = 7      # province, letter, five letters or digits (EasyOCR only)
PROVINCE_PART = 0.17  # the province takes this part of the plate, counted from the left
UNKNOWN = "?"         # shown instead of a province that was not read

FIELDS = ["frame", "track", "x1", "y1", "x2", "y2", "reading", "voted", "sure"]


def vote(readings):
    """The most frequent province with the most frequent letters and digits: two models read them, so
    they are counted apart. Readings that lack some of the six letters and digits do not count for these."""
    provinces = [r[0] for r in readings if r[0] != UNKNOWN]
    rests = [r[1:] for r in readings if len(r) == PLATE_LENGTH]
    return (mode(provinces) if provinces else UNKNOWN) + mode(rests) if rests else ""


def get_plate_crop(frame, box, pad=0, right=1):
    """The plate with a margin around it, or only the left part of it."""
    x1, y1, x2, y2 = box
    x2 = x1 + round((x2 - x1) * right)
    return frame[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]


def read_line(reader, image, allowed, upscale):
    if upscale != 1:
        image = cv2.resize(image, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = image.shape
    found = reader.recognize(image, horizontal_list=[[0, width, 0, height]], free_list=[], allowlist=allowed)
    return "".join(text for _, text, _ in found).replace(" ", "")


def ocr_plate(readers, frame, box, upscale, length=PLATE_LENGTH):
    """The Chinese model reads the first character, the English one the letters and digits."""
    chinese, english = readers
    province = read_line(chinese, get_plate_crop(frame, box, right=PROVINCE_PART), PROVINCES, upscale)[:1]
    # The English model turns the province into some letters first, so the end of the line is taken.
    rest = read_line(english, get_plate_crop(frame, box, pad=2), ALPHANUM, upscale)[1 - length:]
    return (province or UNKNOWN) + rest


def easyocr_readers():
    import easyocr
    import torch

    # The plate is already found, so EasyOCR's own text detector is not needed. On the CPU it would also
    # shrink its models to 8 bits, and then they read worse than on a GPU.
    return [easyocr.Reader(languages, gpu=torch.cuda.is_available(), detector=False, quantize=False, verbose=False)
            for languages in (["ch_sim", "en"], ["en"])]


class OldReader:
    """EasyOCR and a vote over the last five frames, as the project did before it had a reader of its own."""

    def __init__(self, readers=None, upscale=2):
        self.readers, self.upscale = readers or easyocr_readers(), upscale

    def read(self, frame, boxes):
        return [(ocr_plate(self.readers, frame, box, self.upscale), []) if get_plate_crop(frame, box, right=PROVINCE_PART).size
                else None for box in boxes]

    def vote(self, readings, last=STABILIZE_FRAMES):
        return vote([text for text, _ in readings[-last:]])


class OwnReader:
    """reader.onnx and a vote over all frames of the plate, character by character."""

    def __init__(self, reader=None):
        self.reader = reader or PlateReader()

    def read(self, frame, boxes):
        return [found and found[:2] for found in self.reader(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), boxes)]

    def vote(self, readings, last=0):
        return vote_by_character(readings[-last:])[0]


def video_writer(path, fps, size):
    """MPEG-4, which is quick to write but does not open in a browser, or VP8 for a path that ends with .webm.
    OpenCV cannot write H.264 on every system."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*("VP80" if path.suffix == ".webm" else "mp4v")), fps, size)
    if not out.isOpened():
        sys.exit(f"Cannot write {path}")
    return out


def draw_plate(frame, box, crop, text, font):
    """Green box, and above it the enlarged plate with the text that was read."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    sign = Image.new("RGB", (MINI_W, MINI_H * 2), "white")
    sign.paste(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).resize((MINI_W, MINI_H)), (0, MINI_H))
    draw = ImageDraw.Draw(sign)
    draw.text(((MINI_W - draw.textlength(text, font=font)) / 2, 1), text, font=font, fill="black")
    # Keep the sign inside the frame when the plate is close to an edge.
    top = y1 - MINI_H * 2 - 5 if y1 >= MINI_H * 2 + 5 else y2 + 5
    top, left = max(0, min(top, height - MINI_H * 2)), max(0, min(x1, width - MINI_W))
    if height >= MINI_H * 2 and width >= MINI_W:
        frame[top:top + MINI_H * 2, left:left + MINI_W] = cv2.cvtColor(np.array(sign), cv2.COLOR_RGB2BGR)


def process(video, out_video, out_csv, model, reader):
    """Runs detection, tracking, reading and voting. Returns {track id: all its readings (text, sure)}."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Cannot open {video} as a video")
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = video_writer(out_video, cap.get(cv2.CAP_PROP_FPS) or 25, size)
    font = ImageFont.truetype(str(HERE / "fonts/NotoSansSC-Bold-plates.otf"), 32)
    everything = defaultdict(list)
    total, n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0
    try:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            table = csv.writer(f)
            table.writerow(FIELDS)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                boxes = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False,
                                    conf=CONF_THRESHOLD, imgsz=IMGSZ)[0].boxes
                annotated = frame.copy()
                # A plate seen for the first time gets its id one frame later.
                ids = [] if boxes.id is None else boxes.id.int().tolist()
                places = boxes.xyxy.int().tolist() if ids else []
                for track, box, reading in zip(ids, places, reader.read(frame, places) if ids else []):
                    if not reading:
                        continue  # the box has no area
                    everything[track].append(reading)
                    voted = reader.vote(everything[track])
                    table.writerow([n, track, *box, reading[0], voted, " ".join(f"{p:.3f}" for p in reading[1])])
                    draw_plate(annotated, box, get_plate_crop(frame, box, 10), voted, font)
                out.write(annotated)
                n += 1
                if n % 20 == 0:
                    print(f"  frame {n} of {total}", flush=True)
    finally:
        cap.release()
        out.release()
    if not n:
        sys.exit(f"No frames in {video}")
    return everything


def download(url, folder):
    import yt_dlp

    # Sorted, not filtered by height: for a link to a video file yt-dlp does not know the height.
    # Two such links can end with the same file name, so an earlier download is never reused.
    options = {"format": "bestvideo/best", "format_sort": ["height:720"], "outtmpl": str(folder / "%(id)s.%(ext)s"),
               "overwrites": True, "continuedl": False, "noplaylist": True, "quiet": True}
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            return Path(ydl.prepare_filename(ydl.extract_info(url)))
    except yt_dlp.utils.DownloadError as e:
        sys.exit(f"The video was not downloaded: {e}")


def load_detector(weights):
    if not weights.is_file():
        sys.exit(f"No weights at {weights}")
    if weights.stat().st_size < 1000:
        sys.exit(f"{weights.name} is only a Git LFS pointer. Install Git LFS and run: git lfs pull")
    from ultralytics import YOLO

    return YOLO(weights)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", help="path to a video file or a link")
    p.add_argument("--weights", type=Path, default=HERE / "last.pt")
    p.add_argument("--reader", choices=["own", "easyocr"], default="own", help="easyocr is the old one (default own)")
    p.add_argument("--upscale", type=float, default=2, help="for easyocr: enlarge a plate this many times (default 2)")
    p.add_argument("--out", type=Path, default=Path("output"), help="folder for the results (default output)")
    p.add_argument("--webm", action="store_true", help="write the video as WebM: slower, but a browser can play it")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Git Bash on Windows cannot print 宁 without this
    if a.upscale <= 0:
        p.error("--upscale must be above 0")
    is_link = re.match(r"https?://", a.video)
    if not is_link and not Path(a.video).is_file():
        sys.exit(f"No such file: {a.video}")
    model = load_detector(a.weights)
    a.out.mkdir(parents=True, exist_ok=True)
    video = download(a.video, a.out) if is_link else Path(a.video)

    import torch

    print(f"Running on {torch.cuda.get_device_name() if torch.cuda.is_available() else 'the CPU'}")
    reader = OwnReader() if a.reader == "own" else OldReader(upscale=a.upscale)
    out_video, out_csv = (a.out / f"{video.stem}_plates{ext}" for ext in (".webm" if a.webm else ".mp4", ".csv"))
    start = time.time()
    tracks = process(video, out_video, out_csv, model, reader)
    print(f"Done in {time.time() - start:.0f} s")
    for track, readings in tracks.items():
        best = reader.vote(readings, last=0)
        same = sum(text == best for text, _ in readings)
        print(f"  plate {track}: {best or 'not read'}, read the same on {same} of {len(readings)} frames")
    if not tracks:
        print("  no plates found")
    print(f"Video: {out_video}\nEvery reading: {out_csv}")


if __name__ == "__main__":
    main()
