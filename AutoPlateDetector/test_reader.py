"""Run with: python -m pytest        The JavaScript parts need Node.

The plate reader: the data split, the training step, the exported network, and the browser code against the Python code.
All plates here are invented.
"""
import csv
import json
import random
import re
import subprocess
from collections import Counter, defaultdict

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

import evaluate_reader
import make_demo
import reader_data
import train_reader
from plate_reader import ALPHANUM, CHARS, HEIGHT, HERE, PROVINCES, WIDTH, PlateReader, cut_plate, decode, vote

DEMO = HERE.parent / "demo"


def javascript(code, data):
    """Runs a function of demo/anpr.js in Node on `data` and returns its answer."""
    code = ("import * as anpr from './anpr.js'\nlet text = ''\nfor await (const part of process.stdin) text += part\n"
            "const data = JSON.parse(text)\n" + code)
    run = subprocess.run(["node", "--input-type=module", "-e", code], input=json.dumps(data), cwd=DEMO, capture_output=True,
                         text=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def drawn(text, size=(640, 360), corners=((200, 150), (400, 160), (396, 226), (196, 214))):
    """A photo with an invented plate, and its box."""
    picture = np.full((size[1], size[0], 3), (92, 96, 104), np.uint8)
    plate = np.asarray(make_demo.draw_plate(text))
    move = cv2.getPerspectiveTransform(np.float32([(0, 0), (440, 0), (440, 140), (0, 140)]), np.float32(corners))
    layer = cv2.warpPerspective(cv2.GaussianBlur(plate, (0, 0), 1), move, size)
    mask = cv2.warpPerspective(np.full(plate.shape[:2], 255, np.uint8), move, size)[..., None] / 255
    x, y = np.transpose(corners)
    return Image.fromarray((picture * (1 - mask) + layer * mask).astype(np.uint8)), (min(x), min(y), max(x), max(y))


# --- The same steps in Python and in the browser ----------------------------------------

def test_browser_cuts_out_the_same_pixels():
    rng = np.random.default_rng(1)
    photo = cv2.GaussianBlur(rng.integers(0, 256, (90, 140, 3), np.uint8), (0, 0), 1.2)
    rgba = np.dstack([photo, np.full(photo.shape[:2], 255, np.uint8)])
    # Inside, over the edge on both sides, much smaller than the input, larger than it, and without area.
    cases = [(20.3, 11.7, 90.2, 40.9), (-5, -3, 60, 30), (100, 60, 150, 95), (50, 50, 61, 54), (0, 0, 140, 90), (30, 30, 30, 40)]
    got = javascript("""
      const picture = { data: data.rgba, width: 140, height: 90 }
      console.log(JSON.stringify(data.cases.map(box => { const cut = anpr.cutPlate(picture, box); return cut && { box: cut.box, pixels: [...cut.pixels] } })))""",
                     {"rgba": rgba.reshape(-1).tolist(), "cases": cases})
    for box, there in zip(cases, got):
        here = cut_plate(Image.fromarray(photo), box)
        if here is None:
            assert there is None
            continue
        assert there["box"] == pytest.approx(here[1])
        np.testing.assert_array_equal(np.reshape(there["pixels"], (HEIGHT, WIDTH, 3)), here[0])


def test_browser_prepares_the_photo_for_the_detector_in_the_same_way():
    rng = np.random.default_rng(2)
    for width, height in ((150, 71), (71, 150)):
        photo = rng.integers(0, 256, (height, width, 3), np.uint8)
        here, left, top, scale = evaluate_reader.for_browser_detector(photo[..., ::-1])
        there = javascript("""
          const r = anpr.forDetector(data)
          console.log(JSON.stringify({ ...r, input: [...r.input] }))""",
                           {"data": np.dstack([photo, photo[..., :1]]).reshape(-1).tolist(), "width": width, "height": height})
        assert (there["left"], there["top"], there["scale"]) == (left, top, pytest.approx(scale))
        np.testing.assert_allclose(np.reshape(there["input"], here.shape), here, atol=1e-7)


def answers(rng, n):
    scores = rng.normal(size=(n, 8, len(CHARS))) * 3
    scores[:, 7, 0] += 6 * (np.arange(n) % 3 > 0)  # most of them are blue plates
    return np.exp(scores) / np.exp(scores).sum(-1, keepdims=True)


def test_browser_decodes_and_votes_in_the_same_way():
    many = answers(np.random.default_rng(3), 12)
    got = javascript("""
      const read = data.map(p => anpr.decode(p.flat()))
      const steps = read.map((_, i) => anpr.vote(read.slice(0, i + 1)))
      console.log(JSON.stringify({ chars: anpr.CHARS, read, steps }))""", many.tolist())
    assert got["chars"] == CHARS == "-" + PROVINCES + ALPHANUM
    here = [decode(p) for p in many]
    assert {len(text) for text, _ in here} == {7, 8}
    for i, (text, sure) in enumerate(here):
        assert got["read"][i]["text"] == text and got["read"][i]["sure"] == pytest.approx(sure)
        voted, shares = vote(here[:i + 1])
        assert got["steps"][i]["text"] == voted
        assert [place[0]["share"] for place in got["steps"][i]["places"]] == pytest.approx(shares)


def test_browser_boxes_and_tracks():
    raw = np.zeros((5, 5))
    raw[:, 0] = 100, 50, 60, 20, 0.9
    raw[:, 1] = 102, 51, 60, 20, 0.7   # the same plate once more
    raw[:, 2] = 300, 80, 40, 16, 0.6
    raw[:, 3] = 200, 80, 40, 16, 0.3   # not sure enough
    raw[:, 4] = 2, 50, 20, 20, 0.5     # sticks out of the picture
    got = javascript("""
      const found = anpr.boxes(data.raw.flat(), 5, { left: 0, top: 10, scale: 0.5 }, { width: 1000, height: 400 })
      const tracker = new anpr.Tracker(3), path = data.path.map(list => tracker.update(list))
      console.log(JSON.stringify({ found, path }))""",
                     {"raw": raw.tolist(),
                      # Two plates cross the picture towards each other, one is hidden for two frames, and a third comes later.
                      "path": [[box for k, box in enumerate(([20 + 30 * n, 50, 80 + 30 * n, 70], [500 - 30 * n, 90, 560 - 30 * n, 110], [40, 300, 100, 320]))
                                if not (k == 0 and n in (4, 5)) and not (k == 2 and n < 7)][::(-1) ** n] for n in range(10)]})
    assert [f["box"] for f in got["found"]] == [[140, 60, 260, 100], [560, 124, 640, 156], [0, 60, 24, 100]]
    first = [ids[::(-1) ** n] for n, ids in enumerate(got["path"])]
    assert first == [[1, 2]] * 4 + [[2]] * 2 + [[1, 2]] + [[1, 2, 3]] * 3


def test_browser_searches_a_large_photo_part_by_part():
    got = javascript("""
      const levels = anpr.closer(data.width, data.height), picture = { width: data.width, height: data.height }, [w, h] = [data.plate, data.plate / 3]
      // Plates of this size all over the photo. Each part sees what falls into it, cut at its edges, as the detector would.
      const missed = levels.map(parts => {
        let lost = 0, seen = 0
        for (let y = 0; y + h <= data.height; y += 41) for (let x = 0; x + w <= data.width; x += 37) {
          const found = parts.flatMap(part => {
            const [left, top, pw, ph] = part, box = [Math.max(0, x - left), Math.max(0, y - top), Math.min(pw, x + w - left), Math.min(ph, y + h - top)]
            if (box[2] - box[0] < 4 || box[3] - box[1] < 4) return []
            return anpr.inPlace([{ box, corners: [box[0], box[1], box[2], box[1], box[2], box[3], box[0], box[3]], text: 'a', sure: [0.9] }], part, picture)
          })
          const plates = anpr.once(found); seen++
          if (plates.length !== 1 || [x, y, x + w, y + h].some((v, i) => Math.abs(plates[0].box[i] - v) > 1e-6) || plates[0].corners[4] !== plates[0].box[2]) lost++
        }
        return [lost, seen]
      })
      console.log(JSON.stringify({ missed, parts: levels.map(l => l.length), small: anpr.closer(1000, 600).length, tall: anpr.closer(900, 3200).length,
        inside: levels.flat().every(([x, y, pw, ph]) => x >= 0 && y >= 0 && x + pw <= data.width && y + ph <= data.height && pw >= 640) }))""",
                     {"width": 3200, "height": 2400, "plate": 150})
    assert got["parts"] == [4, 16] and got["inside"] and got["small"] == 0 and got["tall"] == 2
    for lost, seen in got["missed"]:
        assert seen > 1000 and lost == 0, "every plate is whole in some part, and comes out once"


def test_search_by_parts_stops_goes_on_and_keeps_what_it_has():
    """The first search ends with the level that has found something. "Look for them" goes through the rest and adds only what is new."""
    got = javascript("""
      const plate = (x, text, sure = 0.9) => ({ box: [x, 50, x + 40, 64], text, sure: [sure] })
      const run = async (levels, before, all, until = Infinity) => {
        const told = []
        const answer = await anpr.partByPart(levels, before, all, async (part, done, total) => {
          if (done >= until) return
          told.push([done, total])
          return { near: [plate(100, 'near', 0.8)], same: [plate(102, 'near again', 0.99)], small: [plate(400, 'small')], small2: [plate(401, 'small', 0.95)] }[part[0]] ?? []
        })
        return { told, left: answer.left.length, plates: answer.plates.map(p => [p.text, p.sure[0]]) }
      }
      const levels = [[['near'], ['']], [['same'], ['small'], ['small2'], ['']]]
      const near = [plate(100, 'near', 0.8)]
      console.log(JSON.stringify({ first: await run(levels, [], false), rest: await run(levels.slice(1), near, true), all: await run(levels, [], true),
        nothing: await run([[[''], ['']], [['']]], [], false), stopped: await run(levels, [], true, 4) }))""", 0)
    assert got["first"] == {"told": [[0, 6], [1, 6]], "left": 1, "plates": [["near", 0.8]]}
    assert got["rest"] == {"told": [[i, 4] for i in range(4)], "left": 0, "plates": [["near", 0.8], ["small", 0.95]]}, "what was read stays"
    assert got["all"]["told"] == [[i, 6] for i in range(6)] and got["all"]["plates"] == got["rest"]["plates"], "one count for all the levels"
    assert got["nothing"] == {"told": [[i, 3] for i in range(3)], "left": 0, "plates": []}
    assert got["stopped"]["left"] == 1 and got["stopped"]["plates"] == [["near", 0.8], ["small", 0.9]], "a stopped level can be searched again"


def test_networks_read_one_picture_at_a_time():
    """Two runs at once locked each other, and the page waited forever when another file was chosen in the middle of a video."""
    got = javascript("""
      const log = [], read = anpr.inTurn(async i => { log.push(`${i} in`); await new Promise(done => setTimeout(done, 20 - 9 * i)); log.push(`${i} out`) })
      await Promise.all([0, 1, 2].map(read))
      console.log(JSON.stringify(log))""", 0)
    assert got == [f"{i} {way}" for i in range(3) for way in ("in", "out")]
    assert "onmessage = inTurn(" in (DEMO / "worker.js").read_text("utf-8")


def test_picture_that_did_not_come_is_asked_for_again():
    got = javascript("""
      const asked = [], lost = new Set([3, 5])
      const picture = anpr.gallery(async i => { asked.push(i); if (lost.has(i)) throw new Error('no connection'); return i }, 10, 4)
      const get = i => picture(i).catch(() => 'lost'), first = [await get(1), await get(5)]
      await new Promise(setImmediate)
      lost.clear()
      console.log(JSON.stringify({ first, again: [await get(3), await get(5), await get(4)], times: asked.filter(i => i === 4).length }))""", 0)
    assert got == {"first": [1, "lost"], "again": [3, 5, 4], "times": 1}


def test_small_plates_are_measured_on_the_same_parts_as_on_the_page():
    sizes = [(3200, 2400), (1801, 1351), (2400, 1800), (900, 3200), (1120, 630), (1000, 600)]
    there = javascript("console.log(JSON.stringify(data.map(size => anpr.closer(...size))))", sizes)
    assert [[[list(part) for part in level] for level in evaluate_reader.closer(*size)] for size in sizes] == there
    assert [len(levels) for levels in there] == [2, 1, 2, 2, 1, 0]


def test_page_has_a_text_for_everything_it_says():
    page = (DEMO / "app.js").read_text("utf-8")
    said = {*re.findall(r"\bt\.(\w+)", page), *re.findall(r"notice\('\w+', '(\w+)'", page), *re.findall(r"data-(?:t|label)=\"(\w+)\"", (DEMO / "index.html").read_text("utf-8"))}
    assert len(said) > 60 and not said - set(javascript("console.log(JSON.stringify(Object.keys((await import('./text.js')).TEXT.en)))", 0))


def test_page_names_every_province_in_both_languages():
    got = javascript("""
      const { PROVINCES, TEXT } = await import('./text.js')
      const keys = (a, b) => Object.keys(a).filter(k => !(k in b) || typeof a[k] !== typeof b[k])
      console.log(JSON.stringify({ names: Object.entries(PROVINCES), odd: [...keys(TEXT.en, TEXT.uk), ...keys(TEXT.uk, TEXT.en)] }))""", 0)
    assert "".join(k for k, _ in got["names"]) == PROVINCES and not got["odd"]
    assert all(len(set(n[k] for _, n in got["names"])) == len(PROVINCES) for k in (0, 1))


def test_page_opens_where_the_vote_corrects_the_network():
    """app.js opens the example on its 35th frame with the second plate, and says that there the vote was needed."""
    page = (DEMO / "app.js").read_text("utf-8")
    assert "frame: 34" in page and "s.track = s.tracks[1]" in page and "example/034.webp" in (DEMO / "index.html").read_text("utf-8")
    track = json.loads((DEMO / "example/example.json").read_text("utf-8"))["tracks"][1]
    seen = [(s[3], s[4]) for s in track["seen"] if s[0] <= 34]
    assert seen[-1][0] != track["drawn"] and vote(seen)[0] == track["drawn"]


# --- Reading ----------------------------------------------------------------------------

def test_vote_counts_every_character_by_how_sure_it_was():
    sure = [0.9] * 8
    assert vote([("宁Z20F65", sure), ("宁Z2AF65", [0.3] * 8), ("宁Z2AF65", [0.4] * 8)])[0] == "宁Z20F65"
    text, shares = vote([("宁Z20F65", [1] * 8), ("青Z20F65", [0.5] * 8), ("青Y20F65", [1] * 8)])
    assert text == "青Z20F65" and shares[0] == pytest.approx(0.6)
    assert vote([("宁ZD20F65", [1] * 8), ("宁Z20F65", [0.2] * 8)])[0] == "宁ZD20F65", "a green plate has eight characters"
    assert vote([("宁Z20F65", [0.9] * 8), ("宁Z20F655", [0.9] * 7 + [0.4])])[0] == "宁Z20F65"


@pytest.fixture(scope="module")
def reader():
    return PlateReader(threads=2)


def test_the_shipped_network_reads_drawn_plates(reader):
    rng = random.Random(9)
    texts = [make_demo.random_plate(rng) for _ in range(30)]
    right = [reader(*[f(v) for f, v in zip((lambda p: p, lambda b: [b]), drawn(t))])[0][0] == t for t in texts]
    assert sum(right) >= 24


def test_corners_and_empty_boxes(reader):
    corners = ((200, 150), (400, 190), (396, 256), (196, 214))
    photo, box = drawn("宁Z20F65", corners=corners)
    found = reader(photo, [box, (5, 5, 5, 9)])
    assert found[1] is None and np.abs(found[0][2] - corners).max() < 9
    assert reader(photo, []) == [] and len(found[0][1]) == 8


def test_onnx_gives_the_same_answer_as_torch(tmp_path):
    torch.manual_seed(4)
    model = train_reader.Reader()
    torch.nn.init.normal_(model.corner.weight, std=0.002)
    train_reader.export(model, tmp_path / "r.onnx")
    photos = torch.rand(3, HEIGHT, WIDTH, 3) * 255
    with torch.no_grad():
        want = [t.numpy() for t in train_reader.Answer(model.eval())(photos)]
    session = PlateReader(tmp_path / "r.onnx").session
    for n in (1, 3):
        for here, there in zip(want, session.run(None, {"plates": photos[:n].numpy()})):
            np.testing.assert_allclose(there, here[:n], atol=2e-3)
    assert (tmp_path / "r.onnx").stat().st_size < 5e6 and (HERE / "reader.onnx").stat().st_size < 5e6


def test_only_possible_characters_come_out():
    with torch.no_grad():
        p = train_reader.Answer(train_reader.Reader().eval())(torch.rand(2, HEIGHT, WIDTH, 3) * 255)[0].numpy()
    assert p[:, 0, [0, *range(32, 66)]].max() < 1e-6 and p[:, 1, [*range(32), *range(56, 66)]].max() < 1e-6
    assert p[:, 2:7, :32].max() < 1e-6 and p[:, 7, 0].min() > 1e-4


# --- Data and training ------------------------------------------------------------------

def name(text, i, corners=((480, 540), (280, 530), (290, 470), (490, 480))):
    """An invented photo name in the format of CCPD."""
    alphabet = reader_data.LETTERS + "0123456789"
    code = [PROVINCES.index(text[0]), reader_data.LETTERS.index(text[1]), *(alphabet.index(c) for c in text[2:])]
    x, y = np.transpose(corners)
    return (f"{i}-90_90-{min(x)}&{min(y)}_{max(x)}&{max(y)}-" + "_".join(f"{a}&{b}" for a, b in corners) + "-"
            + "_".join(map(str, code)) + "-1-1.jpg")


def test_no_plate_is_in_training_and_in_the_test(monkeypatch):
    monkeypatch.setattr(reader_data, "TEST", 30)
    monkeypatch.setattr(reader_data, "DEV", 10)
    monkeypatch.setattr(reader_data, "PER_PROVINCE", 2)
    rng, i = random.Random(5), iter(range(10 ** 6))
    plates = [make_demo.random_plate(rng) for _ in range(150)] + ["皖A" + "".join(rng.choices(ALPHANUM, k=5)) for _ in range(300)]
    some = lambda n: [name(rng.choice(plates), next(i)) for _ in range(n)]
    photos = {part: {n: (0, 0) for n in some(200)} for part in (*reader_data.HARD, "weather")}
    base = some(900)
    photos["base"] = {n: (0, 0) for n in base}
    lists = {"train.txt": [f"ccpd_base/{n}" for n in base[:600]], "val.txt": [f"ccpd_base/{n}" for n in base[600:]],
             "test.txt": [f"ccpd_{part}/{n}" for part in reader_data.HARD for n in photos[part]]}
    green = defaultdict(list, train=[name("皖AD20F65", next(i)), name("沪AD55555", next(i))],
                        test=[name("沪AD55555", next(i)) for _ in range(30)] + [name(f"沪AD5555{k}", next(i)) for k in range(5) for _ in range(9)])
    out, text, _ = reader_data.split({"photos": photos, "lists": lists}, green)
    seen = {k: {text[n] for _, n in v} for k, v in out.items()}
    assert not seen["train"] & (seen["test"] | seen["dev"]) and not seen["test"] & seen["dev"]
    assert seen["train"] and all(n in base[:600] or part == "green" for part, n in out["train"])
    assert [sum(p == part for p, _ in out["test"]) for part in ("base", "blur", "weather", "green")] == [30] * 4
    assert all(text[n][0] != "皖" for p, n in out["test"] if p == "provinces")


def test_a_short_training_goes_on_from_where_it_stopped(tmp_path, monkeypatch, capsys):
    rng, crops, devs = random.Random(6), [], []
    for i in range(24):
        text = make_demo.random_plate(rng) if i % 4 else "皖A" + "".join(rng.choices(ALPHANUM, k=5))
        photo, _ = drawn(text, (720, 700), ((290, 470), (490, 480), (480, 540), (280, 530)))
        data = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR))[1].tobytes()
        crops.append(reader_data.cut((data, name(text, i))))
        devs.append((data, {"part": "base", "name": name(text, i)}))
    reader_data.write_blob(tmp_path / "train", crops)
    reader_data.write_blob(tmp_path / "dev", devs)
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    (fonts / "one.ttf").write_bytes((HERE / "fonts/NotoSansSC-Bold-plates.otf").read_bytes())

    pictures = train_reader.Pictures(tmp_path, fonts)
    x, corners, codes = pictures.batch(64, 1)
    assert x.shape == (64, HEIGHT, WIDTH, 3) and x.std((1, 2, 3)).min() > 5
    assert codes[:, 0].min() >= 1 and codes[:, 0].max() <= 31 and (codes[:, 7] > 0).any()
    assert np.array_equal(pictures.batch(64, 1)[0], x), "the same seed gives the same pictures"
    assert -0.3 < corners.min() and corners.max() < 1.3

    for steps, want in ((2, "from step 0 of 2"), (3, "from step 2 of 3")):
        monkeypatch.setattr("sys.argv", ["train_reader.py", str(tmp_path), "--fonts", str(fonts), "--run", str(tmp_path / "run"),
                                         "--steps", str(steps), "--batch", "4", "--threads", "1"])
        train_reader.main()
        assert want in capsys.readouterr().out
    assert torch.load(tmp_path / "run/state.pt", weights_only=True)["step"] == 3
    assert (tmp_path / "run/reader.onnx").is_file()


def test_interval():
    low, high = evaluate_reader.interval(900, 1000)
    assert low == pytest.approx(87.99, abs=0.02) and high == pytest.approx(91.71, abs=0.02)
    assert evaluate_reader.interval(0, 0) == (0, 0) and evaluate_reader.interval(1000, 1000)[1] == 100


def test_published_numbers_can_be_counted_again():
    """photos.csv, the web page and the README say what answers.csv adds up to, on the photos set aside before training."""
    root = HERE.parent
    rows = lambda name: list(csv.DictReader((root / "results/reader" / name).open(encoding="utf-8")))
    answers, table, page = rows("answers.csv"), rows("photos.csv"), json.loads((root / "demo/results.json").read_text("utf-8"))
    assert [a["sha256_of_file_name"] for a in answers] == [p["sha256_of_file_name"] for p in rows("test_photos.csv")]
    readme = (root / "README.md").read_text("utf-8")
    for line, shown in zip(table, page["photos"], strict=True):
        part = line["part"]
        mine = [a for a in answers if a["part"] == part or part == "all blue" and a["part"] not in ("green", "provinces")]
        assert len(mine) == int(line["photos"]) == shown["photos"]
        for name, place, reader in (("new, whole chain", "chain", "own"), ("EasyOCR, whole chain", "chain", "old"),
                                    ("new, true box", "true", "own"), ("EasyOCR, true box", "true", "old")):
            share = 100 * sum(int(a[name]) for a in mine) / len(mine)
            assert abs(share - float(line[f"{name}, %"])) < 0.051 and abs(share - shown[place][reader][0]) < 0.051
            if place == "chain":
                assert f"{float(line[f'{name}, %']):.1f}%" in readme
    # What the README and the page say about the letters of EasyOCR that move by one place, and about photos that CCPD holds twice.
    tab, blue = (root / "demo/accuracy.js").read_text("utf-8"), [a for a in answers if a["part"] not in ("green", "provinces")]
    forgiven = 100 * sum(int(a["EasyOCR, moved letters forgiven"]) for a in blue) / len(blue)
    assert f"{forgiven:.1f}% of the blue plates" in readme and f"{forgiven:.1f}% of the blue plates" in tab and f"{forgiven:.1f}%".replace(".", ",") in tab
    times = Counter(a["sha256_of_file_name"] for a in answers)
    assert (len(times), sum(n > 1 for n in times.values())) == (9909, 106) and "9,909 different" in readme and "106 of" in tab
    share = lambda some: sum(int(a["new, whole chain"]) for a in some) / len(some)
    assert abs(share({a["sha256_of_file_name"]: a for a in blue}.values()) - share(blue)) < 0.001
    small = {line["plate, share of the longer side"]: line for line in rows("small.csv")}
    assert {line["photos"] for line in small.values()} == {"225"} and "[On 225 set-aside photos]" in readme
    for share, where in (("1/8", "found {}% of the plates that take an eighth"), ("1/10", "{}% at a tenth"), ("1/18", "{}% at an eighteenth")):
        assert where.format(round(float(small[share]["found at once, %"]))) in readme
    assert f"{float(small['1/18']['found with the search by parts, %']):.0f}% even at an eighteenth" in readme
    drawn = [(s[5], t["drawn"]) for t in json.loads((root / "demo/example/example.json").read_text("utf-8"))["tracks"] for s in t["seen"]]
    assert f"{sum(old != right and old[1:-1] == right[2:] for old, right in drawn)} of {len(drawn)} readings" in readme
