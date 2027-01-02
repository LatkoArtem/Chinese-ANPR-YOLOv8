"""Reads one plate: the box from the detector goes in, the characters with their probabilities come out.

The network is reader.onnx, trained by train_reader.py. It finds the four corners of the plate inside the box,
straightens the plate and reads it. demo/anpr.js does the same steps in the browser, and test_reader.py
compares the two.
"""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROVINCES = "皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新"
# There is no I and no O on Chinese plates: they look like 1 and 0.
ALPHANUM = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
CHARS = "-" + PROVINCES + ALPHANUM  # "-" in the eighth place means a blue plate, which has seven characters
WIDTH, HEIGHT, MARGIN = 192, 96, 0.08  # the input of the network and how much of the photo around the box it sees


def cut_plate(image, box):
    """The box with a small margin, resized to the input of the network. `image` is a Pillow image."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
    box = max(0, x1 - dx), max(0, y1 - dy), min(image.width, x2 + dx), min(image.height, y2 + dy)
    if box[2] - box[0] < 1 or box[3] - box[1] < 1:
        return None
    return np.asarray(image.resize((WIDTH, HEIGHT), Image.BILINEAR, box=box)), box


def decode(probabilities):
    """(text, how sure of each of the eight places) for one plate, from an array of 8 places by 66 characters.
    A blue plate has seven characters, and its eighth number says how sure the network is that there is no eighth."""
    best = probabilities.argmax(axis=1)
    return "".join(CHARS[i] for i in best).rstrip("-"), [float(p) for p in probabilities.max(axis=1)]


def vote(readings):
    """One plate from many readings (text, sure) of it. In every place each reading votes for its character, and
    the vote weighs as much as the reading was sure. Returns the text and the share of the votes that each place got."""
    text, shares = "", []
    for place in range(8):
        weight = {}
        for chars, sure in readings:
            char = chars[place] if place < len(chars) else "-"
            weight[char] = weight.get(char, 0) + sure[place]
        best = max(weight, key=weight.get)
        text += best
        shares.append(weight[best] / (sum(weight.values()) or 1))
    return text.rstrip("-"), shares


class PlateReader:
    def __init__(self, weights=HERE / "reader.onnx", threads=0):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])

    def __call__(self, image, boxes):
        """(text, sure, corners on the image) for every box; None where the box has no area."""
        found, cuts = [None] * len(boxes), []
        for i, box in enumerate(boxes):
            if cut := cut_plate(image, box):
                cuts.append((i, *cut))
        if cuts:
            batch = np.stack([pixels for _, pixels, _ in cuts]).astype(np.float32)
            probabilities, corners = self.session.run(None, {"plates": batch})
            for (i, _, (x1, y1, x2, y2)), p, c in zip(cuts, probabilities, corners):
                found[i] = *decode(p), c * (x2 - x1, y2 - y1) + (x1, y1)
        return found
