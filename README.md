# Chinese ANPR — License Plate Detection & Recognition (YOLOv8 + EasyOCR)

End-to-end automatic number plate recognition for Chinese license plates: dataset preparation from CCPD, YOLOv8 detector training, OCR reading, and a real-time video inference pipeline with text stabilization.

**Results:** mAP50–95 = **0.95** (validation) / **0.87** (test)

---

## Problem

Reading license plates from video is not a single model — it is a pipeline, and each stage fails differently. The detector must find small, skewed, motion-blurred plates. The OCR must read low-resolution crops. And because a plate appears across many consecutive frames, a per-frame prediction is noisy: the same plate can be read three different ways in three frames.

This project builds the full pipeline and addresses each of those failure modes explicitly.

## Approach

**1. Dataset preparation (CCPD)**

The CCPD dataset encodes annotations inside the *filenames* rather than in label files — bounding box coordinates, tilt angles, and plate characters are all packed into the filename string. Wrote a parser that decodes these filenames and converts the bounding boxes into normalized YOLO format (`class x_center y_center width height`), then splits the result into train/val/test.

**2. Detection — YOLOv8**

Trained a YOLOv8 detector on the converted dataset for single-class plate detection. Evaluated with mAP50–95 rather than mAP50 alone, since localization precision directly affects OCR quality downstream — a loose box includes background that confuses the reader.

**3. Recognition — EasyOCR**

Detected regions are cropped and passed to EasyOCR. Because plate crops from video are often small, added **pre-OCR upscaling** to the crop before recognition, which measurably improved character accuracy on distant plates.

**4. Post-processing — text stabilization**

This is where per-frame predictions become a usable result:

- **Frame-by-frame tracking** associates detections across consecutive frames so that readings belong to the same physical plate.
- **A rolling `deque` of recent readings** per tracked plate accumulates predictions over a window.
- **Majority voting** over that window selects the final string, so a single misread frame does not corrupt the output.
- **Text normalization** cleans OCR artifacts (character confusions, spurious symbols) before the result is emitted.

## Pipeline

```
CCPD filenames → parser → YOLO-format labels
                              ↓
                     YOLOv8 detector training
                              ↓
Video frames → detection → crop → upscale → EasyOCR
                              ↓
              tracking → deque buffer → majority vote → normalization
                              ↓
                        stabilized plate text
```

## Tech Stack

Python · YOLOv8 (Ultralytics) · EasyOCR · OpenCV · Pandas · Matplotlib · yt-dlp

## Running It

1. Download the CCPD dataset.
2. Run the dataset preparation step to convert filenames into YOLO-format labels.
3. Train the detector (or load trained weights).
4. Run the inference notebook against a video file or stream.

Requires: `ultralytics`, `easyocr`, `opencv-python`, `pandas`, `yt-dlp`

## What I'd Do Next

- Replace EasyOCR with a plate-specific recognition head trained on CCPD characters — general-purpose OCR is the weakest link in the pipeline.
- Add perspective correction (unwarping tilted plates) before OCR; CCPD includes tilt annotations that currently go unused.
- Export the detector to ONNX/TensorRT for real-time throughput on edge hardware.
