# Chinese License Plate Detector with YOLOv8 & EasyOCR

This project demonstrates the full development cycle of an Automatic License Plate Recognition (ANPR) system for Chinese license plates. It uses **YOLOv8** for license plate detection and **EasyOCR** for text recognition on them.

The detection model was trained on the [CCPD (Chinese City Parking Dataset, ECCV)](https://www.kaggle.com/datasets/binh234/ccpd-preprocess) dataset.

---

## 🚀 Key Features

- **Model Training:** The `autoplate-detector.ipynb` notebook contains the complete code for downloading, processing, and annotating data from CCPD into YOLO format.
- **Training:** Demonstrates training the YOLOv8 model on the prepared dataset and analyzing the results (mAP, loss).
- **Detection and OCR on Video:** The `video_demo.py` script (which you can create from the last cells of the notebook) processes video:
  - Downloads a video (e.g., from YouTube).
  - Uses the trained `last.pt` model for license plate detection in each frame.
  - Crops the detected plates.
  - Uses `easyocr` for character recognition.
  - Stabilizes the OCR result by selecting the most frequent option over the last 5 frames.
  - Creates a final video visualizing the detection and recognized text.

---

## 📊 Training Results

The model was trained for 11 epochs (as seen in the notebook) and achieved high metrics on the validation and test sets:

- **Validation (val):** `mAP50-95` = 0.948
- **Test (test):** `mAP50-95` = 0.869

![Box Loss](image-1.png)
![mAP Plot](image-2.png)

---

## 🚀 Demo Result

Here is a sample of the final video output (`china_plates_final.mp4`) showing the real-time detection and OCR pipeline in action.

_(Note: GitHub READMEs do not embed .mp4 files. The best way to show your video is to convert it to a **GIF**, add it to your repository, and link it like this.)_

![Video Demo]()

---

## 🛠️ Installation and Setup

### 1. Environment Setup

1.  **Clone the repository:**

    ```bash
    git clone [https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git)
    cd YOUR_REPOSITORY_NAME
    ```

2.  **Create a virtual environment (recommended):**

    ```bash
    python -m venv venv
    source venv/bin/activate  # for Linux/macOS
    venv\Scripts\activate     # for Windows
    ```

3.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

4.  **Install fonts (for the video demo):**
    (For correct display of Chinese characters in `video_demo.py`)
    ```bash
    sudo apt-get update
    sudo apt-get install -y fonts-noto-cjk
    ```
    _If you are on Windows, just download the `NotoSansCJK-Regular.ttc` font and change the `font_path` in the script._

### 2. Running the Video Demo

To run the video processing, you will need the trained model.

1.  Download the `last.pt` weights file (if you haven't already added it to the repo).
2.  Ensure the model path (`MODEL_PATH`) in `video_demo.py` is set correctly.
3.  Run the script:
    ```bash
    python video_demo.py
    ```
    The script will automatically download a test video from YouTube, process it, and save the result to `output/china_plates_final.mp4`.

### 3. Training (Optional)

If you want to train the model yourself, open and run `autoplate-detector.ipynb`. You will need to download the CCPD dataset (e.g., from [Kaggle](https://www.kaggle.com/datasets/binh234/ccpd-preprocess)).

---

## 📦 Technologies Used

- **[Ultralytics YOLOv8](https://ultralytics.com/)**: For object detection.
- **[EasyOCR](https://github.com/JaidedAI/EasyOCR)**: For text recognition (Chinese + English).
- **OpenCV**: For image and video processing.
- **Pandas & Matplotlib**: For analyzing training results.
