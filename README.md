<p>
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.webp">
  <img src="assets/header-motion.webp" alt="Chinese ANPR: a cratered planet in rows of light with a viewfinder on it, drawn with the project's own code" width="100%">
</picture>
</p>

Automatic number plate recognition (ANPR) for Chinese plates: finds each plate in a video, follows it from frame to frame and reads it. I trained the detector, YOLOv8, on 100,000 photos from [CCPD](https://github.com/detectRecog/CCPD), a public dataset of parked cars in China. The tracker, ByteTrack, and the reader, EasyOCR, are ready-made. The project shows the whole path, from raw photos to text on a video, to anyone who wants to build something similar.

| **0.869** | **0.993** | **7 of 26** |
|---|---|---|
| mAP50-95 of the detector on 100,579 test photos, 0.948 on validation | mAP50 on the same test photos | made-up plates read correctly in a computer-drawn test video |

mAP runs from 0 to 1, higher is better. mAP50 accepts a box that overlaps the true one by half. mAP50-95 averages ten overlap thresholds, from 50% up to 95%, so it also shows how tight the boxes are. Both numbers are saved outputs of [the notebook](AutoPlateDetector/autoplate-detector.ipynb), which was run on Kaggle. The third one is from [results/demo.txt](results/demo.txt). It shows that the whole chain works, not how well it reads real plates: that has [not been measured yet](#what-it-does-not-do-yet).

<img src="assets/screens/plates.webp" alt="Two drawn cars on a road. Each plate has a green box, above it a white strip with the text that was read, and under the strip an enlarged copy of the plate. The texts are 吉ZKVGEX for the yellow car and 浙ZP8JUJ for the red one, the same as on the plates" width="100%">

A frame of the result. The cars and the plates are drawn by [make_demo.py](AutoPlateDetector/make_demo.py), so nobody's car is shown. The green box is where the detector found the plate, the white strip is what was read, and under the strip is the same plate, enlarged. Both readings on this frame are right, which is not the rule, as the numbers below show.

<img src="assets/divider.webp" alt="" width="100%">

## How it works

```mermaid
flowchart LR
  A["Frame"]:::warm --> B["Detector<br/>YOLOv8m"]:::soft --> C["Tracker<br/>ByteTrack"]:::soft --> D["Reader<br/>EasyOCR"]:::soft --> E["Vote<br/>last 5 readings"]:::cool
  E ~~~ F[" "]:::gap ~~~ G[" "]:::gap
  classDef warm fill:#0C0F18,stroke:#FF4A1C,color:#F4F6FF
  classDef soft fill:#0C0F18,stroke:#FFB35C,color:#F4F6FF
  classDef cool fill:#0C0F18,stroke:#2F6BFF,color:#F4F6FF
  classDef gap fill:none,stroke:none
```

1. **Detector.** Finds every plate on the frame.
2. **Tracker.** Gives each plate a number and keeps it while the plate moves, so that readings of one car stay together.
3. **Reader.** Two EasyOCR models read the plate. The Chinese one gets only the left 17% of the plate, where the province is. The English one reads the six letters and digits. Both may answer only with characters that exist on plates: 31 provinces, 10 digits and 24 letters, without I and O.
4. **Vote.** One frame is often misread, so the script takes a vote over the last five readings of the plate. The province and the six letters and digits are voted on separately, because two models read them, so the text on the video can join parts of different readings. A reading with missing characters does not count for the letters and digits. When the video ends, the script prints the same vote over all readings of each plate.

## The detector works well, the reading does not yet

A longer drawn video has 26 cars and 1,300 views of their plates. The plates are 56 to 204 pixels wide.

| What was measured | Right |
|---|---|
| Plate found and tracked on a frame | 1,275 of 1,300, 98.1% |
| Whole plate read from a single frame | 88 of 1,275, 6.9% |
| Whole plate after a vote over five frames | 129 of 1,275, 10.1% |
| Whole plate after a vote over all its frames | 7 of 26, 26.9% |

The 25 missed views are the first frame of every car but the first one: the tracker shows a new plate from its second frame on. The detector alone finds the plate on all 25.

Tracking and voting help: a vote over the whole track is right about four times as often as a single frame. But EasyOCR is a general text reader, not one made for plates. In the final vote the province is right for 15 plates of 26 and the six letters and digits for 14, and only 7 have both. It reads Z as 2, mixes up 5 and S, and takes one province for another.

All of this is in [results/demo.txt](results/demo.txt), with the commands. Drawn plates are not real ones, so on a real road the numbers will differ.

## The test photos are harder than the training ones

| | Validation | Test |
|---|---|---|
| Photos | 99,996 | 100,579 |
| mAP50 | 0.995 | 0.993 |
| mAP50-95 | 0.948 | 0.869 |

The validation photos come from the same part of CCPD as the training ones. The test photos are [other parts of it](https://github.com/detectRecog/CCPD): blurred, tilted, rotated, too dark or bright, far away or close. The detector still finds nearly every plate there, with precision 0.995 and recall 0.997, but its boxes are less tight. The test list names 141,982 photos, and 100,579 of them were measured. The notebook does not show why the others are missing.

Training stopped after 11 of the 50 planned epochs, 14.6 hours. By then the validation mAP50-95 was growing by only about 0.0002 per epoch. `last.pt` in this repository is the model after epoch 11, the one that both columns describe.

## Run it

You need Python 3.12 and [Git LFS](https://git-lfs.com), which downloads the weights (104 MB).

```bash
git lfs install
git clone https://github.com/LatkoArtem/Chinese-ANPR-YOLOv8
cd Chinese-ANPR-YOLOv8/AutoPlateDetector
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python make_demo.py
python video_demo.py demo.mp4
python score.py demo_truth.csv output/demo_plates.csv
```

`make_demo.py` draws a six-second video with four cars. `video_demo.py` writes `output/demo_plates.mp4` with the plates marked and `output/demo_plates.csv` with every reading. `score.py` compares them with the plates that were drawn. The first run also downloads two EasyOCR models, 37 MB.

The demo took 45 seconds on a laptop with an RTX 3050 and from 5 to 34 minutes on its CPU, depending on what else was running. The final readings were the same, see [results/demo.txt](results/demo.txt). On Windows `pip` installs PyTorch for the CPU only. For an NVIDIA card run this before the line with `requirements.txt`:

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

Your own video, as a file or a link:

```bash
python video_demo.py my_video.mp4
python video_demo.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

A link can lead to a page with one video, such as YouTube, or to the video file itself. It is downloaded with [yt-dlp](https://github.com/yt-dlp/yt-dlp). For YouTube it warns when there is no JavaScript runtime such as Deno, and then some videos may fail.

## Train it again

[autoplate-detector.ipynb](AutoPlateDetector/autoplate-detector.ipynb) is the original notebook. It turns CCPD file names, which hold the coordinates and the text of the plate, into YOLO labels, trains YOLOv8m and measures it. Open it on Kaggle with the dataset [ccpd-preprocess](https://www.kaggle.com/datasets/binh234/ccpd-preprocess) (26 GB) and a GPU. The training cell continues from saved weights. To start from zero, take `YOLO("yolov8m.pt")` from the comment above it and remove `resume=True`.

## Tests

```bash
python -m pytest
```

The tests need no weights: the detector's network and EasyOCR are replaced with stand-ins. The rest is real. They run the notebook's own label code on an invented file name, follow two moving plates, one of which leaves halfway, through a video with ByteTrack, download a video from a local web server, and check the vote, what is drawn on the video and the score. GitHub Actions runs them on every pull request.

With the real models, the drawn videos above were measured. A street video from YouTube, the one in the notebook, was checked by eye only. Its plates belong to real people, so nothing from it is shown here. A blue plate seen straight on was read right, tilted and green ones mostly were not, and words on a shop sign were taken for a plate. Training from zero was not repeated.

## What it does not do yet

- Reads most plates with at least one mistake. A province that was not read is shown as `?`. The next step is a small reader trained on the characters of CCPD plates instead of EasyOCR.
- Has not been measured on real plates. CCPD file names also hold the text of the plate, and the notebook already cuts plates out of the test photos together with it, 4,997 in the saved run. So this is the next thing to measure, but it needs the 26 GB dataset.
- Reads tilted plates as they are. CCPD gives the four corners of each plate, so they could be straightened first.
- Knows only plates with seven characters. Green plates of electric cars have eight, and one gets lost.
- Is slow: the plates are read one by one. Six seconds of video took 45 seconds on an RTX 3050 and about 5 minutes at best on the CPU of the same laptop.
- Keeps the number of a plate only while the detector sees it. After a long gap the same car gets a new number.

## License

My code is under [MIT](LICENSE). It runs on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is under AGPL-3.0, and the weights in `last.pt` carry the same licence, so a product built on them has to follow it or buy another licence from Ultralytics. The font is a part of Noto Sans SC under the [SIL Open Font License](AutoPlateDetector/fonts/OFL.txt).
