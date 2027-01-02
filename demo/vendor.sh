#!/bin/bash
# Puts next to the page what is not in git there: onnxruntime-web, the two networks and the picture for links to the page.
#   bash demo/vendor.sh                    the detector is taken from the release
#   DETECTOR=detector.onnx bash demo/vendor.sh     or from a file made by AutoPlateDetector/shrink.py
set -euo pipefail
cd "$(dirname "$0")"
VERSION=1.31.1
SUM=5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw==
RELEASE=https://github.com/LatkoArtem/Chinese-ANPR-YOLOv8/releases/download/browser-detector-1/detector.onnx
DETECTOR_SUM=6db68fe5f6721d9b4c0b35eeb4f1ad410872c9beccbf08640a9d7623b94ddef9
mkdir -p ort models
if [ ! -f ort/ort-wasm-simd-threaded.wasm ]; then
  curl -fsSL --retry 3 "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-$VERSION.tgz" -o ort/package.tgz
  [ "$(openssl dgst -sha512 -binary ort/package.tgz | base64 -w0)" = "$SUM" ] || { echo "onnxruntime-web: wrong checksum"; rm ort/package.tgz; exit 1; }
  for f in dist/ort.wasm.min.mjs dist/ort.webgpu.min.mjs dist/ort-wasm-simd-threaded.{mjs,wasm} dist/ort-wasm-simd-threaded.asyncify.{mjs,wasm}; do
    tar -xzf ort/package.tgz --strip-components=2 -C ort "package/$f"
  done
  rm ort/package.tgz
fi
cp ../AutoPlateDetector/{reader.onnx,WEIGHTS.txt,AGPL-3.0.txt} models/
cp ../assets/social.jpg .
if [ -n "${DETECTOR:-}" ]; then cp "$DETECTOR" models/detector.onnx
elif [ ! -f models/detector.onnx ]; then
  if curl -fsSL --retry 3 "$RELEASE" -o models/detector.onnx; then
    echo "$DETECTOR_SUM  models/detector.onnx" | sha256sum -c - || { rm models/detector.onnx; exit 1; }
  else
    rm -f models/detector.onnx
    echo "The release has no detector yet: the example works, reading own files does not."
  fi
fi
ls -l ort models
