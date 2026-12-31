"""Trains the plate reader on crops from reader_data.py and writes reader.onnx.

    python train_reader.py data --fonts fonts-for-training --run runs/reader --minutes 55

The same command continues from where it stopped, until --steps is reached. The state is saved every eight minutes.

The network gets the box of the detector, 192 x 96 pixels. A small part of it finds the four corners of the
plate, the plate is straightened by them inside the network, and the rest reads eight places at once: the
province, the letter, and five or six characters. Blue plates leave the eighth place empty.
"""
import argparse
import math
import queue
import random
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch import nn

from plate_reader import ALPHANUM, CHARS, HEIGHT, MARGIN, PROVINCES, WIDTH, cut_plate
from shrink import shrink

FLAT_W, FLAT_H = 160, 48  # the straightened plate
BLUE, GREEN = 7, 8


# --- The network ------------------------------------------------------------------------

def conv(a, b, stride=1, size=3):
    return nn.Sequential(nn.Conv2d(a, b, size, stride, size // 2, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Residual(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.body = nn.Sequential(conv(n, n), nn.Conv2d(n, n, 3, 1, 1, bias=False), nn.BatchNorm2d(n))

    def forward(self, x):
        return F.relu(x + self.body(x))


class Mixer(nn.Module):
    """One transformer layer, written out so that it is exported to ONNX as plain matrix products."""

    def __init__(self, n, heads=4):
        super().__init__()
        self.heads, self.q, self.kv, self.out = heads, nn.Linear(n, n), nn.Linear(n, 2 * n), nn.Linear(n, n)
        self.before, self.after = nn.LayerNorm(n), nn.LayerNorm(n)
        self.think = nn.Sequential(nn.Linear(n, 2 * n), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * n, n))

    def forward(self, x, look_at=None):
        y = self.before(x)
        source = y if look_at is None else look_at
        n, a, c = y.shape
        split = lambda t: t.reshape(n, t.shape[1], self.heads, c // self.heads).transpose(1, 2)
        q, (k, v) = split(self.q(y)), map(split, self.kv(source).chunk(2, dim=-1))
        weights = (q @ k.transpose(-1, -2) / math.sqrt(c // self.heads)).softmax(-1)
        x = x + self.out((weights @ v).transpose(1, 2).reshape(n, a, c))
        return x + self.think(self.after(x))


class Reader(nn.Module):
    def __init__(self, n=144):
        super().__init__()
        self.corner_eye = nn.Sequential(conv(3, 16, 2), conv(16, 32, 2), conv(32, 48), conv(48, 64, 2), conv(64, 64),
                                        nn.Flatten(), nn.Linear(64 * 12 * 6, 64), nn.ReLU(inplace=True))
        self.corner = nn.Linear(64, 8)
        nn.init.zeros_(self.corner.weight)
        a, b = MARGIN, 1 - MARGIN
        self.corner.bias.data = torch.tensor([a, a, b, a, b, b, a, b])
        self.eye = nn.Sequential(conv(3, 32, 2), conv(32, 64), Residual(64), conv(64, 96, 2), Residual(96),
                                 conv(96, 128, (2, 1)), Residual(128), nn.Conv2d(128, n, (6, 1), bias=False), nn.BatchNorm2d(n))
        self.place = nn.Parameter(torch.randn(1, 40, n) * 0.02)
        self.ask = nn.Parameter(torch.randn(1, 8, n) * 0.02)
        self.mix, self.pick = nn.ModuleList([Mixer(n), Mixer(n)]), nn.ModuleList([Mixer(n), Mixer(n)])
        self.norm, self.drop, self.name = nn.LayerNorm(n), nn.Dropout(0.1), nn.Linear(n, len(CHARS))
        v, u = torch.meshgrid(torch.linspace(-0.08, 1.08, FLAT_H), torch.linspace(-0.03, 1.03, FLAT_W), indexing="ij")
        self.register_buffer("u", u.reshape(1, -1), persistent=False)
        self.register_buffer("v", v.reshape(1, -1), persistent=False)
        # What may stand where: a province first, then a letter, then letters or digits, and at the end maybe nothing.
        allowed = torch.zeros(8, len(CHARS))
        allowed[0, 1:32] = allowed[1, 32:56] = allowed[2:, 32:] = allowed[7, 0] = 1
        self.register_buffer("never", (allowed - 1) * 1e4, persistent=False)

    def straighten(self, x, corners):
        """The plate seen from the front: the projection that takes a unit square to the four corners."""
        x0, y0, x1, y1, x2, y2, x3, y3 = corners.float().reshape(-1, 8).split(1, dim=1)
        ax, ay, bx, by = x1 - x2, y1 - y2, x3 - x2, y3 - y2
        sx, sy = x0 - x1 + x2 - x3, y0 - y1 + y2 - y3
        area = ax * by - ay * bx
        g, h = (sx * by - sy * bx) / area, (ax * sy - ay * sx) / area
        down = g * self.u + h * self.v + 1
        px = ((x1 - x0 + g * x1) * self.u + (x3 - x0 + h * x3) * self.v + x0) / down
        py = ((y1 - y0 + g * y1) * self.u + (y3 - y0 + h * y3) * self.v + y0) / down
        grid = torch.stack([px * 2 - 1, py * 2 - 1], dim=-1).reshape(-1, FLAT_H, FLAT_W, 2)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    def forward(self, plates, given=None, known=None):
        """`plates`: N x 96 x 192 x 3, from 0 to 255. In training `given` holds corners to straighten by,
        instead of the found ones, where `known` is true."""
        x = plates.permute(0, 3, 1, 2) / 127.5 - 1
        corners = self.corner(self.corner_eye(F.avg_pool2d(x, 2))).float()
        use = corners if given is None else torch.where(known, given.reshape(-1, 8), corners.detach())
        flat = self.straighten(x.float(), use)
        y = self.eye(flat).squeeze(2).transpose(1, 2) + self.place
        for layer in self.mix:
            y = layer(y)
        z = self.ask.expand(y.shape[0], -1, -1)
        for layer in self.pick:
            z = layer(z, y)
        return self.name(self.drop(self.norm(z))).float() + self.never, corners.reshape(-1, 4, 2)


class Answer(nn.Module):
    """What is exported: probabilities instead of raw scores."""

    def __init__(self, reader):
        super().__init__()
        self.reader = reader

    def forward(self, plates):
        scores, corners = self.reader(plates)
        return scores.softmax(-1), corners


# --- Training pictures ------------------------------------------------------------------

# Where the characters are on a plate, in millimetres (GA 36): blue 440 x 140, green 480 x 140.
BLUE_X = [15.5, 72.5, 151.5, 208.5, 265.5, 322.5, 379.5]
GREEN_X = [15.5, 69.5, 161.5, 213.5, 265.5, 317.5, 369.5, 421.5]
UNIT = np.float32([(0, 0), (1, 0), (1, 1), (0, 1)])


def glyphs(folder):
    """White characters on black, 45 x 90, from every font that has them: {character: [picture]}."""
    found = {c: [] for c in PROVINCES + ALPHANUM}
    for path in sorted(Path(folder).glob("*.ttf")):
        from fontTools.ttLib import TTFont

        known = TTFont(path, lazy=True).getBestCmap()
        font = ImageFont.truetype(str(path), 150)
        try:
            font.set_variation_by_axes([{b"Weight": 700, b"Width": 75}.get(a["name"], a["default"]) for a in font.get_variation_axes()])
        except OSError:
            pass  # not a variable font
        for char in found:
            if ord(char) in known:
                big = Image.new("L", (400, 400))
                ImageDraw.Draw(big).text((100, 80), char, font=font, fill=255)
                big = big.crop(big.getbbox())
                width = 45 if big.width > big.height * 0.32 else 16
                cell = Image.new("L", (45, 90))
                cell.paste(big.resize((width, 90), Image.LANCZOS), ((45 - width) // 2, 0))
                found[char].append(np.asarray(cell))
    missing = [c for c, pictures in found.items() if not pictures]
    if missing:
        sys.exit(f"No font has {''.join(missing)}")
    return found


def paste(picture, layer, cover):
    """`layer` over `picture` where `cover`, 0..255, says so."""
    cover = cv2.multiply(cover, 1 / 255, dtype=cv2.CV_32F)
    return cv2.blendLinear(layer, picture, cover, 1 - cover)


class Pictures:
    """Makes training pictures: real plates, real plates with characters of other real plates, and drawn ones."""

    def __init__(self, data, fonts):
        meta = np.load(data / "train.npz")
        self.starts, self.corners, self.code = meta["starts"], meta["corners"].astype(np.float32), meta["code"].astype(np.int64)
        # Read piece by piece: a memory map of this file would take a gigabyte of the working memory.
        self.file, self.one_at_a_time = open(data / "train.bin", "rb"), threading.Lock()
        self.glyphs = glyphs(fonts)
        self.blue = self.code[:, 7] == 0
        province = self.code[:, 0]
        self.by_char = [{c: np.flatnonzero(self.blue & (self.code[:, place] == c)) for c in np.unique(self.code[self.blue, place])}
                        for place in range(2)]
        # Rare provinces and green plates come up more often than they are met, but not as often as 皖.
        count = np.bincount(province, minlength=32)
        weight = np.minimum(30, (count[1] / count[province]) ** 0.6) * np.where(self.blue, 1, 4)
        self.cumulative = np.cumsum(weight / weight.sum())

    def photo(self, i):
        with self.one_at_a_time:
            self.file.seek(self.starts[i])
            data = self.file.read(self.starts[i + 1] - self.starts[i])
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR_RGB)

    def view(self, corners, rng):
        """How the camera could have seen the plate. Returns the projection to the input of the network."""
        kind = rng.random()
        angle = rng.gauss(0, 5) if kind < 0.5 else rng.uniform(-22, 22) if kind < 0.8 else rng.uniform(-50, 50)
        lean = rng.gauss(0, 0.08) if rng.random() < 0.6 else rng.uniform(-0.6, 0.6)
        a, stretch = math.radians(angle), math.exp(rng.gauss(0, 0.12))
        turn = np.float32([(math.cos(a), -math.sin(a)), (math.sin(a), math.cos(a))]) @ np.float32([(1, lean), (0, stretch)])
        seen = corners @ turn.T
        size = np.ptp(seen, axis=0)
        seen = np.float32(seen + np.float32([rng.gauss(0, 0.025) for _ in range(8)]).reshape(4, 2) * size)
        # The detector does not draw the box exactly around the plate.
        slip = 0.025 if rng.random() < 0.8 else 0.07
        low, high = seen.min(0), seen.max(0)
        size = high - low
        low, high = (edge + size * np.float32([rng.gauss(0, slip), rng.gauss(0, slip)]) for edge in (low, high))
        size = high - low
        low, size = low - MARGIN * size, size * (1 + 2 * MARGIN)
        seen = np.float32((seen - low) / size)
        return cv2.getPerspectiveTransform(corners, seen * np.float32([WIDTH, HEIGHT])), seen

    def borrow(self, picture, move, i, place, rng):
        """Puts a character of another real plate over the one in this place (0 or 1)."""
        pool = self.by_char[place]
        common = 1 if place == 0 else 32
        char = common if rng.random() < 0.3 else rng.choice(list(pool))
        j = int(rng.choice(pool[char]))
        other = self.photo(j)
        left = (BLUE_X[place] - 5) / 440, (BLUE_X[place] + 50) / 440
        cell = np.float32([(left[0], 0.12), (left[1], 0.12), (left[1], 0.88), (left[0], 0.88)])
        to = lambda corners, points: cv2.perspectiveTransform(points[None], cv2.getPerspectiveTransform(UNIT, corners))[0]
        mine, theirs = to(self.corners[i], cell), to(self.corners[j], cell)
        small = np.float32([(0, 0), (20, 0), (20, 36), (0, 36)])
        here, there = (cv2.warpPerspective(p, cv2.getPerspectiveTransform(q, small), (20, 36)).reshape(-1, 3).astype(np.float32)
                       for p, q in ((self.photo(i), mine), (other, theirs)))
        gain = np.clip((here.std(0) + 3) / (there.std(0) + 3), 0.2, 4)
        levels = np.arange(256, dtype=np.float32)[:, None]
        other = cv2.LUT(other, np.clip((levels - there.mean(0)) * gain + here.mean(0), 0, 255).astype(np.uint8)[:, None])
        goal = cv2.perspectiveTransform(mine[None], move)[0]
        layer = cv2.warpPerspective(other, cv2.getPerspectiveTransform(theirs, np.float32(goal)), (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.fillConvexPoly(mask, np.int32(goal * 16), 255, cv2.LINE_AA, 4)
        return paste(picture, layer, cv2.blur(mask, (3, 3))), int(char)

    def draw(self, picture, seen, i, rng):
        """Draws a plate over the real one, in the light of the photo."""
        green = rng.random() < 0.3
        text = rng.choice(PROVINCES) + rng.choice(ALPHANUM[:24]) + "".join(rng.choice(ALPHANUM) for _ in range(6 if green else 5))
        if green:
            text = text[:2] + rng.choice("DF" * 4 + ALPHANUM[:24]) + text[3:]
        width, xs = (480, GREEN_X) if green else (440, BLUE_X)
        mask = np.zeros((140, width), np.uint8)
        for char, x in zip(text, xs):
            glyph = rng.choice(self.glyphs[char])
            x = int(x)
            mask[25:115, x:x + 45] = glyph
        if rng.random() < 0.4:
            mask = (cv2.dilate if rng.random() < 0.5 else cv2.erode)(mask, np.ones((3, 3), np.uint8))
        if not green:
            cv2.circle(mask, (134, 70), 5, 255, -1)
        if rng.random() < 0.7:
            cv2.rectangle(mask, (5, 5), (width - 6, 134), 255, 2)
        width //= 2
        mask = cv2.resize(mask, (width, 70), interpolation=cv2.INTER_AREA)
        flat = cv2.warpPerspective(picture, cv2.getPerspectiveTransform(np.float32(seen * (WIDTH, HEIGHT)), UNIT * np.float32([44, 14])), (44, 14))
        flat = flat.astype(np.float32)
        light = float(np.percentile(flat.max(-1), 95)) + 5
        if green:
            fade = np.linspace(rng.uniform(0.7, 1), rng.uniform(0.3, 0.6), 70, dtype=np.float32)[:, None, None]
            back = light * (fade * np.float32([0.9, 1, 0.95]) + (1 - fade) * np.float32([0.25, 0.8, 0.45]))
            back, ink = np.broadcast_to(back, (70, width, 3)), np.float32([1, 1, 1]) * light * rng.uniform(0.02, 0.3)
        else:
            base = np.float32([rng.uniform(0, 0.3), rng.uniform(0.15, 0.5), rng.uniform(0.5, 0.95)])
            back, ink = np.broadcast_to(base * light, (70, width, 3)), np.float32([1, 1, 1]) * light
        shade = cv2.resize(cv2.blur(flat.mean(-1), (15, 9)), (width, 70))[..., None]
        shade = shade / (shade.mean() + 1)
        alpha = mask[..., None].astype(np.float32) / 255
        plate = np.clip((back * (1 - alpha) + ink * alpha) * (0.5 + 0.5 * shade), 0, 255).astype(np.uint8)
        move = cv2.getPerspectiveTransform(UNIT * np.float32([width, 70]), np.float32(seen * (WIDTH, HEIGHT)))
        plate = cv2.GaussianBlur(plate, (0, 0), rng.uniform(0.3, 1))
        layer = cv2.warpPerspective(plate, move, (WIDTH, HEIGHT))
        cover = cv2.warpPerspective(np.full((70, width), 255, np.uint8), move, (WIDTH, HEIGHT))
        return paste(picture, layer, cover), [CHARS.index(c) for c in text] + [0] * (8 - len(text))

    def spoil(self, picture, rng):
        """Low resolution, motion, bad focus and JPEG."""
        if rng.random() < 0.5:
            k = math.exp(rng.uniform(math.log(0.17), math.log(0.8)))
            small = cv2.resize(picture, (max(24, int(WIDTH * k)), max(12, int(HEIGHT * k))), interpolation=cv2.INTER_AREA)
            if rng.random() < 0.3:
                small = cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 85)])[1], cv2.IMREAD_COLOR)
            picture = cv2.resize(small, (WIDTH, HEIGHT), interpolation=rng.choice((cv2.INTER_LINEAR, cv2.INTER_CUBIC)))
        if rng.random() < 0.25:
            n = rng.choice((5, 7, 9, 11, 15))
            kernel, a = np.zeros((n, n), np.float32), rng.uniform(0, math.pi)
            c, d = n // 2, np.array((math.cos(a), math.sin(a))) * (n // 2)
            cv2.line(kernel, (round(c - d[0]), round(c - d[1])), (round(c + d[0]), round(c + d[1])), 1.0)
            picture = cv2.filter2D(picture, -1, kernel / kernel.sum())
        if rng.random() < 0.25:
            picture = cv2.GaussianBlur(picture, (0, 0), rng.uniform(0.5, 3.5))
        return picture

    def one(self, rng):
        i = min(int(np.searchsorted(self.cumulative, rng.random())), len(self.code) - 1)
        move, seen = self.view(self.corners[i], rng)
        code = self.code[i].copy()
        picture = cv2.warpPerspective(self.photo(i), move, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        kind = rng.random()
        if kind < 0.15:
            picture, code = self.draw(picture, seen, i, rng)
        elif kind < 0.45 and self.blue[i]:
            for place in (0, 1) if rng.random() < 0.5 else (0,):
                picture, code[place] = self.borrow(picture, move, i, place, rng)
        return self.spoil(picture, rng), seen, code

    def batch(self, n, seed):
        rng = random.Random(seed)
        pictures, corners, codes = zip(*(self.one(rng) for _ in range(n)))
        return np.stack(pictures), np.stack(corners), np.stack(codes)


def light(x):
    """Dark and bright photos, colours and noise, on the graphics card. x: from 0 to 255."""
    n, one = x.shape[0], lambda: torch.randn(x.shape[0], 1, 1, 1, device=x.device)
    x = x / 255
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * torch.exp(one() * 0.3) + mean
    x = x.clamp(0, 1) ** torch.exp(one() * 0.35)
    gain = torch.where(torch.rand(n, 1, 1, 1, device=x.device) < 0.2, torch.exp(one() * 0.9), torch.exp(one() * 0.25))
    x = x * gain * (1 + torch.randn(n, 1, 1, 3, device=x.device) * 0.07)
    noise = torch.rand(n, 1, 1, 1, device=x.device) ** 3 * 0.12
    return (x + torch.randn_like(x) * noise).clamp(0, 1) * 255


# --- Training ---------------------------------------------------------------------------

def dev_set(data):
    """Whole photos for choosing settings, cut by their true boxes exactly as the program will do it."""
    cache = data / "dev_cuts.npz"
    if not cache.is_file():
        from reader_data import parse

        meta, blob, cuts, codes = np.load(data / "dev.npz"), np.memmap(data / "dev.bin", np.uint8, "r"), [], []
        for name, a, b in zip(meta["name"], meta["starts"], meta["starts"][1:]):
            box, _, text = parse(str(name))
            photo = Image.fromarray(cv2.imdecode(blob[a:b], cv2.IMREAD_COLOR_RGB))
            cuts.append(cut_plate(photo, box)[0])
            codes.append([CHARS.index(c) for c in text] + [0] * (8 - len(text)))
        np.savez(cache, cuts=np.stack(cuts), codes=np.array(codes), part=meta["part"])
    got = np.load(cache)
    return got["cuts"], got["codes"], got["part"]


@torch.no_grad()
def check(model, dev, device):
    model.eval()
    cuts, codes, part = dev
    right = np.concatenate([(model(torch.from_numpy(cuts[i:i + 256]).to(device).float())[0].argmax(-1).cpu().numpy() == codes[i:i + 256])
                            for i in range(0, len(cuts), 256)])
    whole = right.all(1)
    model.train()
    return whole.mean(), {str(p): round(100 * float(whole[part == p].mean()), 1) for p in dict.fromkeys(part)}, 100 * right[codes[:, 0] != 1, 0].mean()


def export(model, path):
    model, full = Answer(model).cpu().eval(), path.with_suffix(".full.onnx")
    torch.onnx.export(model, (torch.rand(2, HEIGHT, WIDTH, 3) * 255,), str(full), input_names=["plates"],
                      output_names=["characters", "corners"], dynamic_axes={k: {0: "n"} for k in ("plates", "characters", "corners")},
                      opset_version=17, dynamo=False)
    shrink(full, path, 16)
    full.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("--fonts", type=Path, required=True, help="a folder with .ttf files for the drawn plates")
    p.add_argument("--run", type=Path, default=Path("runs/reader"))
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--minutes", type=float, default=55, help="stop after this long; run the command again to go on")
    p.add_argument("--threads", type=int, default=4, help="how many threads make pictures")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    began, device = time.time(), "cuda" if torch.cuda.is_available() else "cpu"
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = True
    a.run.mkdir(parents=True, exist_ok=True)

    model = Reader().to(device)
    average = Reader().to(device)
    average.load_state_dict(model.state_dict())
    decay = [w for w in model.parameters() if w.ndim > 1]
    rest = [w for w in model.parameters() if w.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.03}, {"params": rest, "weight_decay": 0}], lr=a.lr)
    scaler = torch.amp.GradScaler(device)
    step, state = 0, a.run / "state.pt"
    if state.is_file():
        saved = torch.load(state, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"]), average.load_state_dict(saved["average"])
        optimizer.load_state_dict(saved["optimizer"]), scaler.load_state_dict(saved["scaler"])
        step = saved["step"]
    print(f"{sum(w.numel() for w in model.parameters()):,} parameters, from step {step} of {a.steps}, {device}", flush=True)

    def save():
        torch.save({"model": model.state_dict(), "average": average.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "step": step}, state.with_suffix(".new"))
        state.with_suffix(".new").replace(state)

    def measure():
        whole, parts, province = check(average, dev, device)
        line = f"{step}\t{time.time() - began:.0f}\t{total[0] / max(1, count):.4f}\t{total[1] / max(1, count):.5f}\t{100 * whole:.2f}\t{province:.1f}\t{parts}"
        print(line, flush=True)
        with open(a.run / "log.tsv", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    dev, pictures = dev_set(a.data), Pictures(a.data, a.fonts)
    ready, next_seed, lock, stop = queue.Queue(8), iter(range(step, a.steps)), threading.Lock(), threading.Event()

    def work():
        while not stop.is_set():
            with lock:
                seed = next(next_seed, None)
            if seed is None:
                return
            made = pictures.batch(a.batch, seed)
            while not stop.is_set():
                try:
                    ready.put(made, timeout=1)
                    break
                except queue.Full:
                    pass

    for _ in range(a.threads):
        threading.Thread(target=work, daemon=True).start()
    total, count, saved_at, shown, older = [0.0, 0.0], 0, time.time(), time.time(), deque()
    while step < a.steps and time.time() - began < a.minutes * 60:
        # The processor makes pictures slower than the graphics card learns from them, so each batch is used twice,
        # a few steps apart and in another light.
        made = older.popleft() if step % 2 and len(older) > 4 else ready.get(timeout=300)
        if step % 2 == 0:
            older.append(made)
        x, corners, codes = (torch.from_numpy(t).to(device, non_blocking=True) for t in made)
        rate = a.lr * min(1, (step + 1) / 1000) * (0.5 + 0.5 * math.cos(math.pi * step / a.steps)) + 1e-6
        for group in optimizer.param_groups:
            group["lr"] = rate
        x, corners = light(x.float()), corners.float()
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            # At first the reader gets the true corners, a bit shaken, or it would learn from badly straightened plates.
            known = torch.rand(len(x), 1, device=device) < max(0.25, 1 - step / (0.15 * a.steps))
            scores, seen = model(x, corners + torch.randn_like(corners) * 0.012, known)
            text_loss = F.cross_entropy(scores.reshape(-1, len(CHARS)), codes.reshape(-1))
            corner_loss = F.smooth_l1_loss(seen, corners, beta=0.02)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(text_loss + 10 * corner_loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        with torch.no_grad():
            keep = min(0.999, (step + 1) / (step + 20))
            for slow, fast in zip(average.state_dict().values(), model.state_dict().values()):
                slow.lerp_(fast, 1 - keep) if slow.is_floating_point() else slow.copy_(fast)
        count += 1
        if step % 50 == 0:
            total[0] += text_loss.item() * 50
            total[1] += corner_loss.item() * 50
        if step % 100 == 0 and time.time() - shown > 60:
            print(f"  step {step}, {time.time() - shown:.0f} s, pictures waiting {ready.qsize()}, loss {text_loss.item():.3f} {corner_loss.item():.5f}", flush=True)
            shown = time.time()
        if step % 1000 == 0:
            measure()
            total, count = [0.0, 0.0], 0
        if time.time() - saved_at > 480:
            save()
            saved_at = time.time()
    stop.set()
    save()
    measure()
    export(average, a.run / "reader.onnx")
    print(f"{a.run / 'reader.onnx'}: {(a.run / 'reader.onnx').stat().st_size / 1e6:.2f} MB, step {step} of {a.steps}")


if __name__ == "__main__":
    main()
