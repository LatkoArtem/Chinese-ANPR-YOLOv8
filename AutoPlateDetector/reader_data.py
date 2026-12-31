"""Turns the CCPD archives into training files for the plate reader, and sets the test photos aside first.

    python reader_data.py CCPD2019.tar CCPD2020.zip --out data

Everything a photo is labelled with is in its file name: the box, the four corners and the text of the plate
(https://github.com/detectRecog/CCPD, MIT). CCPD2019.tar.xz has to be unpacked to a plain .tar once (26 GB),
then the photos are read from it without unpacking them to disk.

Order matters. The test photos are drawn from the parts that CCPD names for testing, then the photos for
choosing settings, and only then the training list. Every training photo of a plate that is also in one of the first two is dropped.
"""
import argparse
import csv
import hashlib
import random
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from plate_reader import CHARS, PROVINCES

HERE = Path(__file__).resolve().parent
SEED = 2026
TEST, DEV, PER_PROVINCE = 1000, 250, 40   # photos from every part of CCPD; and from every province but 皖
HARD = "blur challenge db fn rotate tilt".split()  # split/test.txt names these; weather is in no list
CROP, AROUND = 288, 0.35                  # a stored crop: the plate and 35% around it, at most 288 pixels wide
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def parse(name):
    """The box, the corners (left top, right top, right bottom, left bottom) and the characters of a photo."""
    area, tilt, box, corners, plate, *_ = name.rsplit("/", 1)[-1][:-4].split("-")
    box = [int(v) for point in box.split("_") for v in point.split("&")]
    rb, lb, lt, rt = ([int(v) for v in point.split("&")] for point in corners.split("_"))
    code = [int(v) for v in plate.split("_")]
    if code[0] > 30 or code[1] > 23 or max(code[2:]) > 33 or len(code) not in (7, 8):
        return None  # police and trainee plates, or a missing character: there are none to learn from
    text = PROVINCES[code[0]] + LETTERS[code[1]] + "".join((LETTERS + "0123456789")[c] for c in code[2:])
    return box, [lt, rt, rb, lb], text


def index_tar(path):
    """{folder: {file name: (offset, size)}} and the official lists."""
    cache = path.with_suffix(".index.npy")
    if cache.is_file():
        return np.load(cache, allow_pickle=True).item()
    photos, lists = defaultdict(dict), {}
    with tarfile.open(path) as tar:
        for m in tar:
            if not m.isfile():
                continue
            folder, name = m.name.split("/")[-2:]
            if name.endswith(".jpg"):
                photos[folder.replace("ccpd_", "")][name] = (m.offset_data, m.size)
            elif folder == "splits":
                lists[name] = tar.extractfile(m).read().decode().split()
    found = {"photos": dict(photos), "lists": lists}
    np.save(cache, found, allow_pickle=True)
    return found


def split(found, green):
    """Which photo goes where: {"test": [(part, name)], "dev": ..., "train": ...}. Nothing here looks at a picture."""
    rng, photos = random.Random(SEED), found["photos"]
    named = lambda key: {n.rsplit("/", 1)[-1] for n in found["lists"][key]}
    test_list, train_list, val_list = named("test.txt"), named("train.txt"), named("val.txt")
    pools = {part: sorted(n for n in photos[part] if n in test_list) for part in HARD}
    pools["base"] = sorted(n for n in photos["base"] if n in val_list and n not in train_list)
    pools["weather"] = sorted(photos["weather"])
    pools["green"] = sorted(n for n in green["test"])
    text = {n: p[2] for pool in [*pools.values(), photos["base"], *green.values()] for n in pool if (p := parse(n))}
    out, used = {"test": [], "dev": [], "train": []}, set()
    for part, pool in pools.items():
        for n in rng.sample([n for n in pool if n in text], TEST):
            out["test"].append((part, n))
    # A separate look at the rare provinces: 皖 has more than nine photos of ten, so a common sample hides them.
    by_province, taken = defaultdict(list), {n for _, n in out["test"]}
    for part, pool in pools.items():
        if part != "green":
            for n in pool:
                if n in text and n not in taken and text[n][0] != "皖":
                    by_province[text[n][0]].append((part, n))
    for province in PROVINCES:
        some = by_province[province]
        out["test"] += [("provinces", n) for _, n in rng.sample(some, min(PER_PROVINCE, len(some)))]
    taken = {n for _, n in out["test"]}
    used = {text[n] for n in taken}
    for part, pool in pools.items():
        rest = [n for n in pool if n in text and n not in taken and text[n] not in used]
        out["dev"] += [(part, n) for n in rng.sample(rest, min(DEV, len(rest)))]
    known = used | {text[n] for _, n in out["dev"]}
    out["train"] = [("base", n) for n in sorted(train_list) if n in photos["base"] and n in text and text[n] not in known]
    before = sum(n in text for n in train_list), len(green["train"])
    out["train"] += [("green", n) for n in sorted(green["train"]) if n in text and text[n] not in known]
    kept = Counter(part for part, _ in out["train"])
    print(f"train: {kept['base']} of {before[0]} photos from CCPD's own training list, {kept['green']} of {before[1]} green ones; "
          "the others show a plate that is in the test or in the photos for choosing settings")
    where = {n: (folder, *place) for folder, names in photos.items() for n, place in names.items()}
    return out, text, where


def hashed(name):
    """The name of a photo holds the text of the plate, so lists of photos keep only this."""
    return hashlib.sha256(name.encode()).hexdigest()[:20]


def write_blob(path, items):
    """Many small files in one: path.bin with the bytes one after another, path.npz with where each begins."""
    starts, extra = [0], defaultdict(list)
    with open(path.with_suffix(".bin"), "wb") as f:
        for i, (data, row) in enumerate(items):
            f.write(data)
            starts.append(starts[-1] + len(data))
            for k, v in row.items():
                extra[k].append(v)
            if i % 10000 == 9999:
                print(f"  {path.name}: {i + 1}", flush=True)
    np.savez(path.with_suffix(".npz"), starts=np.array(starts, np.int64), **{k: np.array(v) for k, v in extra.items()})


def cut(job):
    """One training crop as JPEG bytes, with the corners of the plate on it."""
    data, name = job
    (x1, y1, x2, y2), corners, text = parse(name)
    photo = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        return None
    w, h = x2 - x1, y2 - y1
    x1, x2 = max(0, int(x1 - AROUND * w)), int(x2 + AROUND * w)
    y1, y2 = max(0, int(y1 - AROUND * h)), int(y2 + AROUND * h)
    crop = photo[y1:y2, x1:x2]
    if min(crop.shape[:2]) < 8:
        return None
    scale = min(1, CROP / crop.shape[1], CROP / crop.shape[0])
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    corners = (np.float32(corners) - (x1, y1)) * scale
    code = [CHARS.index(c) for c in text] + [0] * (8 - len(text))
    return cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(), {"corners": corners, "code": code}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tar", type=Path)
    p.add_argument("green", type=Path)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--limit", type=int, help="only this many training photos, to try the script")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    a.out.mkdir(parents=True, exist_ok=True)
    found, archive = index_tar(a.tar), zipfile.ZipFile(a.green)
    print("photos:", {k: len(v) for k, v in found["photos"].items()}, "lists:", {k: len(v) for k, v in found["lists"].items()})
    green, inside = defaultdict(list), {}
    for path in archive.namelist():
        if path.endswith(".jpg"):
            folder, name = path.split("/")[-2:]
            green[folder].append(name)
            inside[name] = path
    parts, text, where = split(found, green)

    with open(HERE.parent / "results/reader/test_photos.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["part", "sha256_of_file_name"])
        table.writerows((part, hashed(n)) for part, n in parts["test"])
    for name in parts:
        texts = {text[n] for _, n in parts[name]}
        print(f"{name}: {len(parts[name])} photos, {len(texts)} plates,", dict(Counter(part for part, _ in parts[name])))
        print("   ", dict(Counter(text[n][0] for _, n in parts[name]).most_common()))
    tests, devs, trains = ({text[n] for _, n in parts[k]} for k in ("test", "dev", "train"))
    assert not trains & tests and not trains & devs and not devs & tests

    source = open(a.tar, "rb")

    def read(name):
        if name in inside:
            return archive.read(inside[name])
        _, offset, size = where[name]
        source.seek(offset)
        return source.read(size)

    for key in ("test", "dev"):  # whole photos: the detector has to find the plate on them
        write_blob(a.out / key, ((read(n), {"part": part, "name": n}) for part, n in parts[key]))
    train = sorted(parts["train"], key=lambda item: where.get(item[1], ("", 0))[1])[:a.limit]
    with ThreadPoolExecutor(4) as pool:
        def crops():
            for i in range(0, len(train), 256):  # a few at a time, so that the photos do not pile up in memory
                jobs = [(read(n), n) for _, n in train[i:i + 256]]
                yield from (c for c in pool.map(cut, jobs) if c)
        write_blob(a.out / "train", crops())


if __name__ == "__main__":
    main()
