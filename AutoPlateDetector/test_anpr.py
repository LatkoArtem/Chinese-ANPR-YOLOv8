"""Run with: python -m pytest

The detector's network and EasyOCR are replaced with stand-ins, so no weights are needed.
Everything around them is real: the video files, ByteTrack, cropping, voting, the tables.
"""
import ast
import csv
import json
import os
import subprocess
import sys
import threading
from collections import Counter
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import ImageFont

import make_demo
import video_demo
from score import overlap, score
from video_demo import ALPHANUM, HERE, PROVINCES, ocr_plate, vote

NOTEBOOK = json.loads((HERE / "autoplate-detector.ipynb").read_text("utf-8"))
CELLS = ["".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"] == "code"]


def cell(start):
    return next(c for c in CELLS if start in c)


# --- The notebook: CCPD file names become YOLO labels -----------------------------------

@pytest.fixture(scope="module")
def notebook():
    """The notebook's own functions and character maps."""
    names = {}
    exec(cell("def parse_ccpd_filename"), names)
    exec(cell("def yolo_bbox_normalized"), names)
    for node in ast.parse(cell("PROVINCE_MAP = [")).body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("PROVINCE_MAP", "LETTER_SERIAL_MAP"):
            names[node.targets[0].id] = ast.literal_eval(node.value)
    return names


def test_character_maps_follow_the_dataset(notebook):
    # The order documented in https://github.com/detectRecog/CCPD, first and thirteenth were swapped here.
    assert "".join(notebook["PROVINCE_MAP"]) == "皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新" == PROVINCES
    assert "".join(notebook["LETTER_SERIAL_MAP"]) == "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789" == ALPHANUM


def test_file_name_becomes_a_label(notebook, tmp_path):
    name = "01-90_90-180,290_540,580-540,580_180,570_190,290_530,300-12_23_24_25_26_27_28-1-1.jpg"
    (tmp_path / name).touch()
    (tmp_path / "train.txt").write_text(f"{name}\nmissing.jpg\n")
    notebook["process_split"](tmp_path / "train.txt", tmp_path, tmp_path / "labels", tmp_path / "plates.csv",
                              notebook["PROVINCE_MAP"], notebook["LETTER_SERIAL_MAP"])
    # The box is 360 x 290 pixels, centre 360, 435, on a photo of 720 x 1160.
    assert (tmp_path / "labels" / name.replace(".jpg", ".txt")).read_text() == "0 0.500000 0.375000 0.500000 0.250000\n"
    with open(tmp_path / "plates.csv", newline="", encoding="utf-8") as f:
        assert list(csv.reader(f)) == [["filename", "plate_text"], [name, "京Z01234"]]
    assert len(list((tmp_path / "labels").iterdir())) == 1


# --- Text -------------------------------------------------------------------------------

class Says:
    """Stands in for one EasyOCR model and always answers the same."""

    def __init__(self, *parts):
        self.parts = parts

    def recognize(self, image, horizontal_list, free_list, allowlist):
        assert image.ndim == 2 and horizontal_list == [[0, image.shape[1], 0, image.shape[0]]]
        return [([], text, 0.9) for text in self.parts]


@pytest.mark.parametrize("chinese, english, plate", [
    (["宁"], ["Z20F65"], "宁Z20F65"),
    (["宁"], ["Z 20", "F65"], "宁Z20F65"),
    (["宁"], ["7JZ20F65"], "宁Z20F65"),   # the English model has taken 宁 for 7J
    (["宁青"], ["Z20F65"], "宁Z20F65"),
    ([], ["Z20F65"], "?Z20F65"),
    (["宁"], ["Z20"], "宁Z20"),
    ([], [], "?"),
])
def test_two_models_make_one_reading(chinese, english, plate):
    frame = np.zeros((100, 200, 3), np.uint8)
    assert ocr_plate((Says(*chinese), Says(*english)), frame, (10, 10, 110, 42), 2) == plate


def test_vote():
    assert vote(["宁Z20F65", "宁Z2AF65", "宁Z20F65"]) == "宁Z20F65"
    assert vote(["青Z20F65", "宁Z20F65", "宁220F6S"]) == "宁Z20F65", "the province is voted for on its own"
    assert vote(["宁Z20", "宁Z20", "宁Z20F65"]) == "宁Z20F65", "an incomplete reading does not count"
    assert vote(["?Z20F65", "?Z20F65", "宁Z20F65"]) == "宁Z20F65", "one read province beats two unread"
    assert vote(["?Z20F65"]) == "?Z20F65"
    assert vote(["宁", "宁Z2", "青Z20F65"]) == "宁Z20F65", "a province counts even if the rest was cut"
    assert vote(["?", "宁Z"]) == vote([]) == ""


def test_font_and_ocr_know_every_character():
    from easyocr.config import recognition_models

    font = ImageFont.truetype(str(HERE / "fonts/NotoSansSC-Bold-plates.otf"), 40)
    missing = bytes(font.getmask("\u4e00"))
    charset = recognition_models["gen2"]["zh_sim_g2"]["characters"]
    for char in PROVINCES + ALPHANUM:
        assert bytes(font.getmask(char)) != missing, char
        assert char in charset, char
    assert bytes(font.getmask(video_demo.UNKNOWN)) != missing


# --- The whole video --------------------------------------------------------------------

BLUES = {(200, 40, 20): "宁Z20F65", (170, 120, 20): "青Y7K310"}  # colour of the test plate -> its text


def detector():
    """A real YOLO object with an untrained network. Its boxes are replaced with the coloured
    rectangles of the test video before ByteTrack sees them, in another order on every second frame."""
    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes

    turn = count()

    def coloured_boxes(predictor):
        for result in predictor.results:
            found = []
            for colour in list(BLUES)[::(-1) ** next(turn)]:
                near = (np.abs(result.orig_img.astype(int) - colour).max(axis=2) < 40).astype(np.uint8)
                spots = cv2.findContours(near, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                if not spots:
                    continue  # this plate has left the video
                x, y, w, h = cv2.boundingRect(max(spots, key=cv2.contourArea))
                found.append([x, y, x + w, y + h, 0.9, 0])
            result.boxes = Boxes(torch.tensor(found, dtype=torch.float32).reshape(-1, 6), result.orig_shape)

    model = YOLO("yolov8n.yaml", task="detect")
    model.add_callback("on_predict_postprocess_end", coloured_boxes)  # runs before the tracker's own callback
    return model


class Model:
    """Stands in for an EasyOCR model: knows the plate by its colour and misreads every third look."""

    def __init__(self, part):
        self.part, self.looks, self.sizes = part, Counter(), []

    def recognize(self, image, horizontal_list, free_list, allowlist):
        assert allowlist == (PROVINCES if self.part == slice(0, 1) else ALPHANUM)
        self.sizes.append(image.shape)
        grey = {cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2GRAY)[0, 0]: text for c, text in BLUES.items()}
        text = min(grey.items(), key=lambda g: abs(int(np.median(image)) - int(g[0])))[1]
        self.looks[text] += 1
        answer = text[self.part]
        if self.looks[text] % 3 == 0:
            answer = answer[:-1] + allowlist[self.looks[text] % 24]
        return [([], answer, 0.9)]


def write_video(path, frames=24, size=(640, 360)):
    """Two plates that move in every frame. The first one is gone halfway, so the other becomes the only box."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.5, size)
    for n in range(frames):
        frame = np.full((size[1], size[0], 3), 90, np.uint8)
        for i, colour in enumerate(BLUES):
            if i == 0 and n >= frames / 2:
                continue
            x, y = 60 + 300 * i + 3 * n, 150 + 2 * n
            cv2.rectangle(frame, (x, y), (x + 90, y + 30), colour, -1)
        out.write(frame)
    out.release()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    write_video(folder / "in.mp4")
    models = Model(slice(0, 1)), Model(slice(1, 7))
    drawn, draw_plate = [], video_demo.draw_plate

    def draw_and_note(frame, box, crop, text, font):
        drawn.append([*map(str, box), text])
        draw_plate(frame, box, crop, text, font)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(video_demo, "draw_plate", draw_and_note)
        tracks = video_demo.process(folder / "in.mp4", folder / "out.mp4", folder / "out.csv", detector(),
                                    video_demo.OldReader(models))
    with open(folder / "out.csv", newline="", encoding="utf-8") as f:
        return folder, tracks, list(csv.DictReader(f)), models, drawn


def test_a_moving_plate_keeps_its_number(run):
    _, tracks, rows, *_ = run
    assert sorted(len(readings) for readings in tracks.values()) == [12, 24]
    for track in tracks:
        lefts = [int(r["x1"]) for r in rows if int(r["track"]) == track]
        assert lefts[-1] - lefts[0] > 25, "the plate has moved, the number is the same"


def test_readings_of_two_plates_do_not_mix(run):
    _, tracks, rows, *_ = run
    # The stand-in for EasyOCR misreads only the province and the last character. The five between them name the plate.
    seen = {track: {text[1:6] for text, _ in readings} for track, readings in tracks.items()}
    assert sorted(seen.values(), key=min) == [{"Y7K31"}, {"Z20F6"}]
    assert all({r["voted"][1:6]} == seen[int(r["track"])] for r in rows)


def test_voting_removes_single_misreadings(run):
    _, tracks, rows, *_ = run
    assert {vote([text for text, _ in readings]) for readings in tracks.values()} == set(BLUES.values())
    wrong = [r for r in rows if r["reading"] not in BLUES.values()]
    assert len(wrong) == 12
    # From the third frame on five readings hold at most two mistakes, and they differ.
    assert all(r["voted"] in BLUES.values() for r in rows if int(r["frame"]) >= 2)


def test_plate_is_enlarged_before_ocr(run):
    # The plate is 90 x 30 pixels. The English model gets all of it with a margin of 2, the Chinese one its
    # left 17%, both twice as large.
    chinese, english = (np.median(model.sizes, axis=0) for model in run[3])
    assert abs(english[0] - 68) <= 6 and abs(english[1] - 188) <= 8
    assert abs(chinese[0] - 60) <= 6 and abs(chinese[1] - 31) <= 3


def test_result_is_a_video_with_the_plates_drawn(run):
    folder = run[0]
    cap = cv2.VideoCapture(str(folder / "out.mp4"))
    assert (cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)) == (24, 12.5)
    for _ in range(20):
        ok, frame = cap.read()
    source = cv2.VideoCapture(str(folder / "in.mp4"))
    for _ in range(20):
        ok, before = source.read()
    white = lambda f: (f.min(axis=2) > 230).sum()
    assert white(before) == 0 and white(frame) > 5000


def test_the_voted_text_is_what_gets_drawn(run):
    _, _, rows, _, drawn = run
    assert drawn == [[r[k] for k in ("x1", "y1", "x2", "y2", "voted")] for r in rows]
    assert any(r["voted"] != r["reading"] for r in rows)


def test_plate_gets_a_box_a_text_and_an_enlarged_copy():
    font = ImageFont.truetype(str(HERE / "fonts/NotoSansSC-Bold-plates.otf"), 32)
    frame, blue = np.full((360, 640, 3), 90, np.uint8), (200, 40, 20)
    video_demo.draw_plate(frame, (300, 200, 400, 230), np.full((30, 100, 3), blue, np.uint8), "宁Z20F65", font)
    for x, y in ((300, 200), (400, 230), (350, 200), (350, 230), (300, 215), (400, 215)):
        assert tuple(frame[y, x]) == (0, 255, 0), "the box is green"
    text, copy = frame[95:145, 300:500], frame[145:195, 300:500]
    black = (text.max(axis=2) < 60).nonzero()
    assert len(black[0]) > 1000 and np.ptp(black[1]) > 100, "seven characters, black on white"
    assert (copy == blue).all()


@pytest.mark.parametrize("box", [(0, 0, 60, 20), (580, 340, 639, 359), (300, 90, 400, 120)])
def test_sign_stays_inside_the_frame(box):
    frame = np.zeros((360, 640, 3), np.uint8)
    font = ImageFont.truetype(str(HERE / "fonts/NotoSansSC-Bold-plates.otf"), 32)
    video_demo.draw_plate(frame, box, np.zeros((20, 60, 3), np.uint8), "宁Z20F65", font)
    assert (frame.min(axis=2) > 230).sum() > 5000


# --- Mistakes a user can make -----------------------------------------------------------

def test_weights_that_are_only_a_pointer(tmp_path):
    (tmp_path / "last.pt").write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(SystemExit, match="git lfs pull"):
        video_demo.load_detector(tmp_path / "last.pt")
    with pytest.raises(SystemExit, match="No weights"):
        video_demo.load_detector(tmp_path / "other.pt")


def test_file_that_is_not_a_video(tmp_path):
    (tmp_path / "text.mp4").write_text("hello")
    with pytest.raises(SystemExit, match="Cannot open"):
        video_demo.process(tmp_path / "text.mp4", tmp_path / "o.mp4", tmp_path / "o.csv", None, None)


@pytest.fixture
def site(tmp_path):
    """A folder that a local web server shows, and its address."""
    (tmp_path / "site").mkdir()
    handler = partial(SimpleHTTPRequestHandler, directory=tmp_path / "site")
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield tmp_path / "site", f"http://127.0.0.1:{server.server_port}"
        server.shutdown()


def test_link_to_a_video_file(site, tmp_path):
    folder, address = site
    for frames in (3, 5):  # the second video has the same name and must not be taken for the first
        write_video(folder / "road.mp4", frames)
        got = video_demo.download(f"{address}/road.mp4", tmp_path)
        assert got.read_bytes() == (folder / "road.mp4").read_bytes()
    with pytest.raises(SystemExit, match="not downloaded"):
        video_demo.download(f"{address}/nothing.mp4", tmp_path)


def test_link_to_a_page_takes_720p(site, tmp_path):
    folder, address = site
    for height in (360, 720, 1080):
        write_video(folder / f"{height}.mp4", size=(height * 16 // 9, height), frames=2)
    (folder / "page.html").write_text("<title>Road</title><video>" + "".join(
        f'<source src="{h}.mp4" type="video/mp4" label="{h}p">' for h in (360, 720, 1080)) + "</video>")
    got = video_demo.download(f"{address}/page.html", tmp_path)
    assert got.read_bytes() == (folder / "720.mp4").read_bytes()


# --- The demo and its score -------------------------------------------------------------

def test_demo_truth_matches_the_picture(tmp_path):
    plates = make_demo.make(tmp_path / "demo.mp4", cars=2, seed=3)
    assert len(set(plates)) == 2 and all(len(p) == 7 and p[1] in "WYZ" for p in plates)
    cap = cv2.VideoCapture(str(tmp_path / "demo.mp4"))
    frames = []
    while (got := cap.read())[0]:
        frames.append(got[1])
    truth = list(csv.DictReader(open(tmp_path / "demo_truth.csv", encoding="utf-8")))
    assert len(frames) == 75 and len(truth) == 100
    for row in truth[::7]:
        x1, y1, x2, y2 = (int(row[k]) for k in ("x1", "y1", "x2", "y2"))
        blue, green, red = np.median(frames[int(row["frame"])][y1:y2, x1:x2], axis=(0, 1))
        assert blue > red + 60, row


def test_video_for_a_browser(tmp_path, monkeypatch):
    """Chrome does not play the MPEG-4 that OpenCV writes into an .mp4, so a .webm has VP8 inside."""
    monkeypatch.setattr(make_demo, "FRAMES", 3)
    for name, codec in (("demo.webm", "VP80"), ("demo.mp4", "FMP4")):
        make_demo.make(tmp_path / name, cars=1)
        cap = cv2.VideoCapture(str(tmp_path / name))
        assert int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode().upper() == codec and cap.read()[0]


def test_same_seed_gives_the_same_plates(tmp_path):
    a, b, c = (make_demo.make(tmp_path / f"{i}.mp4", cars=1, seed=s) for i, s in enumerate((5, 5, 6)))
    assert a == b != c


def test_demo_prints_chinese_on_any_console(tmp_path):
    done = subprocess.run([sys.executable, HERE / "make_demo.py", "--cars", "1"], cwd=tmp_path, capture_output=True,
                          env={**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1251"})
    assert done.returncode == 0, done.stderr.decode()
    assert done.stdout.decode("utf-8")[10:17] == make_demo.make(tmp_path / "again.mp4", cars=1)[0]


def test_score(tmp_path):
    truth, readings = tmp_path / "t.csv", tmp_path / "r.csv"
    truth.write_text("frame,plate,x1,y1,x2,y2\n" + "".join(f"{n},宁Z20F65,10,10,50,30\n" for n in range(4))
                     + "9,青Y7K310,10,10,50,30\n", "utf-8")
    readings.write_text("frame,track,x1,y1,x2,y2,reading,voted\n"
                        "0,1,11,10,50,30,宁Z20F65,宁Z20F65\n"
                        "1,1,11,10,50,30,宁Z2,宁Z20F65\n"
                        "2,1,11,10,50,30,宁Z20F66,宁Z20F66\n"
                        "2,2,200,10,250,30,宁Z20F65,宁Z20F65\n"
                        "9,3,10,10,50,30,青Y7K31Q,青Y7K31Q\n", "utf-8")
    assert score(truth, readings) == {"views": 5, "seen": 4, "extra": 1, "one": 1, "voted": 2, "plates": 2, "final": 1, "often": 1,
                                      "province": 2, "rest": 1}
    assert overlap((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert overlap((0, 0, 10, 10), (20, 20, 30, 30)) == 0
