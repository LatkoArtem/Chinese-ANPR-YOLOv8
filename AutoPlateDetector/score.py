"""Compares the readings of video_demo.py with the plates that make_demo.py has drawn.

    python score.py demo_truth.csv output/demo_plates.csv
"""
import argparse
import csv
from collections import defaultdict

from plate_reader import vote as vote_by_character
from video_demo import vote


def overlap(a, b):
    """Intersection over union of two boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            yield int(row["frame"]), [int(row[k]) for k in ("x1", "y1", "x2", "y2")], row


def score(truth_csv, readings_csv):
    truth = defaultdict(list)
    for frame, box, row in rows(truth_csv):
        truth[frame].append((box, row["plate"]))
    plates = {plate for boxes in truth.values() for _, plate in boxes}
    seen, one, voted, extra, by_plate = 0, 0, 0, 0, defaultdict(list)
    for frame, box, row in rows(readings_csv):
        best = max(truth[frame], key=lambda t: overlap(t[0], box), default=None)
        if not best or overlap(best[0], box) < 0.5:
            extra += 1
            continue
        seen += 1
        one += row["reading"] == best[1]
        voted += row["voted"] == best[1]
        by_plate[best[1]].append((row["reading"], [float(p) for p in (row.get("sure") or "").split()]))
    # The new reader says how sure it is of every character, and its vote uses that. EasyOCR's does not.
    often = [(vote([text for text, _ in readings]), plate) for plate, readings in by_plate.items()]
    final = [(vote_by_character(readings)[0] if readings[0][1] else text, plate)
             for (text, plate), readings in zip(often, by_plate.values())]
    return {"views": sum(map(len, truth.values())), "seen": seen, "extra": extra, "one": one, "voted": voted,
            "plates": len(plates), "final": sum(read == plate for read, plate in final), "often": sum(read == plate for read, plate in often),
            "province": sum(read[:1] == plate[0] for read, plate in final),
            "rest": sum(read[1:] == plate[1:] for read, plate in final)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("truth")
    p.add_argument("readings")
    a = p.parse_args()
    s = score(a.truth, a.readings)
    part = lambda n, of: f"{n} of {of}" + (f" ({100 * n / of:.1f}%)" if of else "")
    print(f"plates found, frame by frame:            {part(s['seen'], s['views'])}")
    print(f"boxes where there is no plate:           {s['extra']}")
    print(f"read right from a single frame:          {part(s['one'], s['seen'])}")
    print(f"right after the vote, frame by frame:    {part(s['voted'], s['seen'])}")
    print(f"right after a vote over the whole track: {part(s['final'], s['plates'])}")
    print(f"  if the most frequent text had won:     {part(s['often'], s['plates'])}")
    print(f"  the province:                          {part(s['province'], s['plates'])}")
    print(f"  the six letters and digits:            {part(s['rest'], s['plates'])}")
