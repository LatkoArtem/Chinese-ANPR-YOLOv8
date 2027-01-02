"""Makes ONNX files smaller to download. The network still calculates with 32-bit numbers: only the stored weights
are shorter, and onnxruntime turns them back when it opens the file.

    python shrink.py last.pt detector.onnx     the detector for the browser: 104 MB become 26

train_reader.py uses the same function for reader.onnx, with 16-bit weights.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def shrink(source, target, bits):
    """16: half precision. 8: whole numbers from -127 to 127 with a scale of its own for every output channel."""
    model = onnx.load(source)
    graph, unpack = model.graph, []
    for weights in list(graph.initializer):
        full = numpy_helper.to_array(weights)
        if full.dtype != np.float32 or full.size < 512:
            continue
        name = weights.name
        graph.initializer.remove(weights)
        if bits == 16:
            graph.initializer.append(numpy_helper.from_array(full.astype(np.float16), name + "_short"))
            unpack.append(helper.make_node("Cast", [name + "_short"], [name], to=TensorProto.FLOAT))
            continue
        scale = np.abs(full).reshape(len(full), -1).max(1).reshape(-1, *[1] * (full.ndim - 1)) / 127
        scale[scale == 0] = 1
        graph.initializer.append(numpy_helper.from_array(np.round(full / scale).astype(np.int8), name + "_short"))
        graph.initializer.append(numpy_helper.from_array(scale.astype(np.float32), name + "_scale"))
        unpack += [helper.make_node("Cast", [name + "_short"], [name + "_float"], to=TensorProto.FLOAT),
                   helper.make_node("Mul", [name + "_float", name + "_scale"], [name])]
    nodes = [*unpack, *graph.node]
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, target)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    from video_demo import load_detector

    full = Path(load_detector(a.weights).export(format="onnx", imgsz=640, dynamic=True, simplify=True, opset=17))
    shrink(full, a.out, 8)
    print(f"{full.name} {full.stat().st_size / 1e6:.1f} MB, {a.out} {a.out.stat().st_size / 1e6:.1f} MB")
    full.unlink()


if __name__ == "__main__":
    main()
