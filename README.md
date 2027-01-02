<p>
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.webp">
  <img src="assets/header-motion.webp" alt="Chinese ANPR: a cratered planet in rows of light with a viewfinder on it, drawn with the project's own code" width="100%">
</picture>
</p>

Automatic number plate recognition (ANPR) for Chinese plates: finds each plate in a video, follows it from frame to frame, reads it on every frame and lets the frames vote. Both networks are trained on [CCPD](https://github.com/detectRecog/CCPD), a public dataset of parked cars in China: the detector, YOLOv8, on 100,000 photos, and a reader of 4 MB on plates cut out of the same photos. The tracker, ByteTrack, is ready-made.

**[Try it in the browser](https://latkoartem.github.io/Chinese-ANPR-YOLOv8/)**. It opens on a drawn video, on a frame where the reader is wrong and the vote corrects it, and shows how sure the reader is of every character and how the votes add up. Your own photo or video is read there too, and it never leaves your computer.

<a href="https://latkoartem.github.io/Chinese-ANPR-YOLOv8/"><img src="assets/screens/demo.webp" alt="The web page. On the left, a drawn road with two cars, their plates in boxes with the text above them, and a table with every plate and every frame of it, blue where it was read right. On the right, one plate cut out and straightened. On this frame the network misread its first character, in red, and the votes of 9 frames give the right one. Below is the answer of EasyOCR, which is wrong" width="100%"></a>

| **95.4%** | **3.1%** | **26 of 26** |
|---|---|---|
| of 8,000 set-aside real photos are read with no mistake at all | with EasyOCR, the ready-made reader this project used before | cars in a drawn test video end with the right plate, 7 with EasyOCR |

<img src="assets/divider.webp" alt="" width="100%">

## How it works

```mermaid
flowchart LR
  A["Frame"]:::warm --> B["Detector<br/>YOLOv8m"]:::soft --> C["Tracker<br/>ByteTrack"]:::soft --> D["Reader<br/>own, 4 MB"]:::soft --> E["Vote<br/>all frames"]:::cool
  E ~~~ F[" "]:::gap ~~~ G[" "]:::gap
  classDef warm fill:#0C0F18,stroke:#FF4A1C,color:#F4F6FF
  classDef soft fill:#0C0F18,stroke:#FFB35C,color:#F4F6FF
  classDef cool fill:#0C0F18,stroke:#2F6BFF,color:#F4F6FF
  classDef gap fill:none,stroke:none
```

1. **Detector.** Finds every plate on the frame.
2. **Tracker.** Gives each plate a number and keeps it while the plate moves, so that readings of one car stay together.
3. **Reader.** Finds the four corners of the plate, straightens it by them and reads all characters at once, seven on a blue plate and eight on a green one. It answers only with what exists on plates: 31 provinces, 10 digits and 24 letters, without I and O, each only where it may stand. Every character comes with a probability.
4. **Vote.** Each frame votes for every character with as much weight as it is sure of it. One blurred frame then changes little.

## Its own reader against EasyOCR

The same photos, the same boxes from the detector. A photo counts only when every character is right. In brackets is the 95% interval.

| Photos | Count | Own reader | EasyOCR | Difference, points |
|---|---|---|---|---|
| usual photos | 1,000 | 99.9% (99.4 to 100.0) | 9.8% (8.1 to 11.8) | +90.1 |
| too dark, too bright or uneven light | 1,000 | 87.2% (85.0 to 89.1) | 1.7% (1.1 to 2.7) | +85.5 |
| blurred by a shaking camera | 1,000 | 92.9% (91.1 to 94.3) | 0.0% (0.0 to 0.4) | +92.9 |
| far away or close | 1,000 | 95.2% (93.7 to 96.4) | 1.0% (0.5 to 1.8) | +94.2 |
| turned by 20 to 50 degrees | 1,000 | 98.6% (97.7 to 99.2) | 0.0% (0.0 to 0.4) | +98.6 |
| tilted both ways | 1,000 | 97.8% (96.7 to 98.5) | 0.2% (0.1 to 0.7) | +97.6 |
| rain, snow or fog | 1,000 | 98.3% (97.3 to 98.9) | 11.5% (9.7 to 13.6) | +86.8 |
| the hardest, several troubles at once | 1,000 | 93.5% (91.8 to 94.9) | 0.7% (0.3 to 1.4) | +92.8 |
| **all eight parts** | 8,000 | **95.4%** (94.9 to 95.9) | **3.1%** (2.8 to 3.5) | +92.3 |
| green plates, eight characters | 1,000 | 90.7% (88.7 to 92.3) | 7.9% (6.4 to 9.7) | +82.8 |
| other provinces, up to 40 photos from each | 1,017 | 98.6% (97.7 to 99.2) | 6.1% (4.8 to 7.7) | +92.5 |

The photos are from the parts of CCPD that were kept out of training, and none of their plates was in the training photos on any other photo either. The list was [fixed before training](results/reader/test_photos.csv) and measured once. Settings were chosen on 2,250 other photos.

- The detector misses 21 of the 8,000 blue plates and 34 of the 1,000 green ones, and these count as mistakes of both readers. Reading alone, with the box marked in CCPD, gives 94.9% and 3.9% on the blue plates, 93.8% and 11.5% on the green ones.
- EasyOCR is a ready-made tool for any text, it was not trained for plates. It was told how many characters each plate has. The Chinese character of the province is the hardest for it. With the province left out it reads 8.6% of the blue plates, the reader of this project 96.3%.
- EasyOCR often takes the right edge of a plate for one more character. This program keeps the end of the line, so then every letter moves by one place and counts as wrong: YG16KF becomes G16KFJ. If such readings are forgiven, it gets 4.6% of the blue plates instead of 3.1%. In the example of the web page this happens on 91 of 246 readings.
- More than nine plates of ten in CCPD come from one province, 皖. On its 7,231 blue plates in the test the reader of this project gets 95.2%, on the 1,786 from all other provinces 98.3%. To learn the rare ones, the first characters of real plates were swapped in training and some plates were drawn from scratch.
- Some answers in CCPD are wrong: on a few photos the name of the file says 皖 and the plate shows another province. They were left as they are and count as mistakes.
- CCPD keeps some photos in several of its parts. The 10,017 lines of the test are 9,909 different photos, and 106 of them are counted two or three times. Counted once each, they change the share on the blue plates of the eight parts by less than a tenth of a point.

All numbers: [by part](results/reader/photos.csv), [by province](results/reader/provinces.csv), and [the answer for every photo](results/reader/answers.csv), right or wrong, to count them again. The plates themselves are not written there.

## A drawn video, frame by frame

Photos cannot show how frames add up, so a longer video with 26 cars is drawn by [make_demo.py](AutoPlateDetector/make_demo.py). Its plates are 56 to 204 pixels wide, and their typeface was kept out of training. Each car is in the picture for 50 frames, 1,300 views together. The tracker starts to follow 25 of the cars only on their second frame, so 1,275 readings are counted.

| Whole plate right | Own reader | EasyOCR |
|---|---|---|
| on a single frame | 1,183 of 1,275, 92.8% | 88 of 1,275, 6.9% |
| after the vote, frame by frame | 1,252 of 1,275, 98.2% | 129 of 1,275, 10.1% |
| at the end of the track | **26 of 26** | **7 of 26** |
| frames a second, on an RTX 3050 laptop | 8.5 | 3.6 |

EasyOCR votes here as it did before: the most frequent text of the last five frames. Commands and outputs are in [results/demo.txt](results/demo.txt).

## The detector

| | Validation | Test |
|---|---|---|
| Photos | 99,996 | 100,579 |
| mAP50 | 0.995 | 0.993 |
| mAP50-95 | 0.948 | 0.869 |

mAP runs from 0 to 1, higher is better. mAP50 accepts a box that overlaps the true one by half. mAP50-95 averages ten overlap thresholds, from 50% up to 95%, so it also shows how tight the boxes are. Both are saved outputs of [the notebook](AutoPlateDetector/autoplate-detector.ipynb), which was run on Kaggle.

The validation photos come from the same part of CCPD as the training ones. The test photos are [other parts of it](https://github.com/detectRecog/CCPD): blurred, tilted, rotated, too dark or bright, far away or close. The detector still finds nearly every plate there, with precision 0.995 and recall 0.997, but its boxes are less tight. The test list names 141,982 photos, and 100,579 of them were measured. The notebook does not show why the others are missing. Training stopped after 11 of the 50 planned epochs, 14.6 hours. `last.pt` is the model after epoch 11, the one that both columns describe.

The web page gets the same detector with its weights stored in 8 bits, 26 MB instead of 104. On 900 of the test photos it finds 99.0% of the plates, the original 99.0%.

## Run it

You need Python 3.12 and [Git LFS](https://git-lfs.com), which downloads the weights of the detector (104 MB). The weights of the reader are in the repository.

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

`make_demo.py` draws a six-second video with four cars. `video_demo.py` writes `output/demo_plates.mp4` with the plates marked and `output/demo_plates.csv` with every reading. `score.py` compares them with the plates that were drawn.

Both videos are MPEG-4, quick to write, but browsers do not play it. For a video that the web page opens, ask for WebM. Writing it takes longer, and OpenCV prints a line about the tag VP80, but the file is fine. An MP4 from elsewhere has to have H.264 inside, `ffmpeg -i demo.mp4 demo.webm` converts any other.

```bash
python make_demo.py --out demo.webm
python video_demo.py demo.mp4 --webm
```

On a laptop with an RTX 3050 the six seconds take 17 seconds, with EasyOCR they took 45. Without the graphics card they took a little over three minutes, with EasyOCR from five to thirty-four, depending on what else was running.

On Windows `pip` installs PyTorch for the CPU only. For an NVIDIA card run this before the line with `requirements.txt`:

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

Your own video, as a file or a link:

```bash
python video_demo.py my_video.mp4
python video_demo.py "https://www.youtube.com/watch?v=VIDEO_ID"
python video_demo.py my_video.mp4 --reader easyocr
```

A link can lead to a page with one video, such as YouTube, or to the video file itself. It is downloaded with [yt-dlp](https://github.com/yt-dlp/yt-dlp). For YouTube it warns when there is no JavaScript runtime such as Deno, and then some videos may fail. The last line reads with EasyOCR, as the project did before, and downloads its two models, 37 MB.

The web page needs no build. `demo/vendor.sh` puts the runtime and the weights next to it, after that any web server will do:

```bash
bash demo/vendor.sh
python -m http.server -d demo
```

## Train it again

**The detector.** [autoplate-detector.ipynb](AutoPlateDetector/autoplate-detector.ipynb) is the original notebook. It turns CCPD file names, which hold the coordinates and the text of the plate, into YOLO labels, trains YOLOv8m and measures it. Open it on Kaggle with the dataset [ccpd-preprocess](https://www.kaggle.com/datasets/binh234/ccpd-preprocess) (26 GB) and a GPU. The training cell continues from saved weights. To start from zero, take `YOLO("yolov8m.pt")` from the comment above it and remove `resume=True`.

**The reader.** Take CCPD2019 and CCPD2020 from the [CCPD page](https://github.com/detectRecog/CCPD), 14 GB together, and a folder of open fonts with Chinese characters for the drawn plates.

```bash
python reader_data.py CCPD2019.tar CCPD2020.zip --out data
python train_reader.py data --fonts fonts --run runs/reader
python shrink.py last.pt detector.onnx
python evaluate_reader.py data boxes easyocr own browser small video table --browser detector.onnx
```

`reader_data.py` sets the test photos aside first and only then cuts plates for training. `evaluate_reader.py` writes the tables above and the numbers of the web page. Training of the version in the repository took 1 hour 48 minutes on a laptop with an RTX 3050, 4 GB: 20,000 steps of 256 pictures, almost 1.9 million weights. Stopped halfway, the same command goes on from the last saved state.

## Tests

```bash
python -m pytest
```

The tests need no weights of the detector: its network and EasyOCR are replaced with stand-ins. The rest is real. They run the notebook's own label code on an invented file name, follow two moving plates through a video with ByteTrack, download a video from a local web server, and check the votes and the score. One test counts the published shares again from the answer for every photo. For the reader they compare the ONNX file with PyTorch, and the browser's JavaScript with Python: the cut plate must be the same to the last pixel. GitHub Actions runs them on every pull request.

## What it does not do yet

- Reads only blue plates with seven characters and green ones with eight. Yellow plates of trucks, white, black and two-line plates were not in the training.
- CCPD was photographed by hand around parked cars, mostly in one city. On a road camera or in dense traffic the numbers will differ, and they were not measured there. The drawn videos show how the frames add up, not how well real traffic is read.
- Tibet, 藏, has no photo in the test, and Jilin 吉 20, Guangxi 桂 30, Hainan 琼 9, Qinghai 青 11, Ningxia 宁 5, Xinjiang 新 28 have few, so nothing certain can be said about them.
- The detector has seen no green plates in training, so it misses more of them than blue ones.
- In the browser a frame of a video takes about a third of a second on the built-in graphics of the laptop it was measured on, and 3 to 5 seconds without a graphics card, almost all of it in the detector. A video is read there at eight frames a second and for fifteen seconds at most. A large photo where nothing is found is looked at 21 times, and without a graphics card that takes over a minute. The page shows how long is left, and it can be stopped.
- The page shrinks a picture to 640 pixels on its longer side before the detector sees it, so small plates get lost. [On 225 set-aside photos](results/reader/small.csv), laid at a random place on a larger grey picture, the detector found 93% of the plates that take an eighth of the longer side, 85% at a tenth and 27% at an eighteenth. When nothing is found on a photo, the page looks again part by part, and then it is 99% even at an eighteenth. When some plates are found at once, smaller ones may be missed, and a button under the list looks for them. A video is not searched like that, so film the car from close by.
- The page follows plates in a simpler way than ByteTrack. Cars that overlap may swap their numbers.
- Keeps the number of a plate only while the detector sees it. After a long gap the same car gets a new number.

## License

My code is under [MIT](LICENSE), and so is [CCPD](https://github.com/detectRecog/CCPD). The program runs on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is under [AGPL-3.0](AutoPlateDetector/AGPL-3.0.txt), and the weights of the detector, `last.pt` here and `detector.onnx` on the web page, carry the same licence. A product built on them has to follow it or buy another licence from Ultralytics. The reader, `reader.onnx`, does not use Ultralytics and is under MIT. The same is written [next to the weights](AutoPlateDetector/WEIGHTS.txt). The page contains [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) under MIT, and IBM Plex and a part of Noto Sans SC under the [SIL Open Font License](AutoPlateDetector/fonts/OFL.txt).
