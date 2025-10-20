import cv2
import numpy as np
import os
import re
import yt_dlp
from collections import deque, Counter
from ultralytics import YOLO
import easyocr
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from pathlib import Path

# --- 1. Download video 720p ---

print("🎬 Downloading test video from YouTube...")
url = "https://www.youtube.com/watch?v=HO2kucIk8cY"
output_folder = "output"
os.makedirs(output_folder, exist_ok=True)
output_name = "china_road.%(ext)s"

ydl_opts = {
    'format': 'bestvideo[height<=720]',
    'outtmpl': os.path.join(output_folder, output_name),
    'noplaylist': True,
    'quiet': True,
}

try:
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
except Exception as e:
    print(f"Error downloading video: {e}")
    exit()

# Determine the actual downloaded path (could be .webm or .mp4)
video_path_local = os.path.join(output_folder, "china_road.webm")
if not os.path.exists(video_path_local):
     video_path_local = os.path.join(output_folder, "china_road.mp4")

if not os.path.exists(video_path_local):
    print(f"Error: Video was not downloaded. Check URL and yt-dlp.")
    exit()

print(f"✅ Video downloaded to: {video_path_local}")


# --- 2. Video Processing (from Cell 17) ---

# --- Paths ---
VIDEO_PATH = video_path_local
OUTPUT_PATH = os.path.join(output_folder, "china_plates_final.mp4")
MODEL_PATH = "last.pt"

# --- Parameters ---
CONF_THRESHOLD = 0.4
MINI_W, MINI_H = 200, 50
STABILIZE_FRAMES = 5  # number of frames for majority vote

# --- Initialization ---
print("Loading YOLO and EasyOCR models...")
model = YOLO(MODEL_PATH)
reader = easyocr.Reader(['ch_sim','en'], gpu=True)

# --- Video ---
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Unable to open video file {VIDEO_PATH}")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width,height))

# --- Font (with error handling) ---
try:
    # Path for Linux (installed via apt-get)
    font_path = "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"
    font = ImageFont.truetype(font_path, 32)
except IOError:
    try:
        # Attempt to find font on Windows
        font_path = "C:\\Windows\\Fonts\\simsun.ttc" # Or another CJK font
        font = ImageFont.truetype(font_path, 32)
    except IOError:
        print(f"Error: CJK Font not found. Using default font.")
        print("For correct display of hieroglyphs, install 'fonts-noto-cjk' (Linux) or provide access to a CJK font.")
        font = ImageFont.load_default()

# --- Helper functions (from Cell 17 and 5) ---

# Added lists from Cell 7 for parse_ccpd_filename (not directly used in video_demo, but good for completeness if needed elsewhere)
PROVINCE_MAP = [
    "京","沪","津","渝","冀","晋","蒙","辽","吉","黑",
    "苏","浙","皖","闽","赣","鲁","豫","鄂","湘","粤",
    "桂","琼","川","贵","云","藏","陕","甘","青","宁",
    "新"
]

LETTER_SERIAL_MAP = [
    "A","B","C","D","E","F","G","H","J","K",
    "L","M","N","P","Q","R","S","T","U","V",
    "W","X","Y","Z",
    "0","1","2","3","4","5","6","7","8","9"
]

# The parse_ccpd_filename function (from Cell 5) is NOT needed for video_demo.py
# as it's only processing video, not parsing CCPD filenames for training/annotation.

def cleanup_plate_text(raw_text):
    if not raw_text: return ""
    text = raw_text.upper().replace(':','').replace(' ','').replace('I','1').replace('O','0')
    chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
    first_chinese = chinese_chars[0] if chinese_chars else ""
    alphanum = "".join(re.findall(r'[A-Z0-9]', text))[:6]
    return f"{first_chinese}{alphanum}"

def get_plate_crop(frame, box, pad=10):
    x1, y1, x2, y2 = map(int, box)
    return frame[max(0,y1-pad):min(height,y2+pad), max(0,x1-pad):min(width,x2+pad)]

def ocr_plate(plate_crop):
    h, w = plate_crop.shape[:2]
    if h == 0 or w == 0:
        return ""
    # --- Upscaling via resize as ESRGAN surrogate ---
    plate_up = cv2.resize(plate_crop, (w*2,h*2), interpolation=cv2.INTER_CUBIC)
    res = reader.readtext(plate_up)
    if res:
        full_text = "".join([r[-2] for r in res])
        return cleanup_plate_text(full_text)
    return ""

# --- Dictionary for stabilization ---
plate_history = {}  # key=box_id, value=deque(maxlen=STABILIZE_FRAMES)

frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
process_count = min(3600, frame_count)
print(f"🎬 Processing up to {process_count} frames (out of {frame_count} available)...")

try:
    for _ in tqdm(range(process_count), desc="Processing frames"):
        ret, frame = cap.read()
        if not ret:
            print("Error reading frame or end of video.")
            break
        annotated = frame.copy()

        results = model(frame, verbose=False, conf=CONF_THRESHOLD, imgsz=(736,1184))

        for box in results[0].boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(annotated,(x1,y1),(x2,y2),(0,255,0),2)

            plate_crop = get_plate_crop(frame, box)
            if plate_crop.size == 0: continue # Check if crop is empty

            plate_text = ocr_plate(plate_crop)

            # --- Frame-by-frame stabilization ---
            box_id = f"{x1}_{y1}_{x2}_{y2}"
            if box_id not in plate_history:
                plate_history[box_id] = deque(maxlen=STABILIZE_FRAMES)

            plate_history[box_id].append(plate_text)

            if not plate_history[box_id]:
                stabilized_text = ""
            else:
                stabilized_text = Counter(plate_history[box_id]).most_common(1)[0][0]

            # --- Mini-sign overlay ---
            mini_plate = cv2.resize(cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB),(MINI_W,MINI_H), interpolation=cv2.INTER_NEAREST)
            text_bg = np.full((MINI_H, MINI_W, 3), 255, dtype=np.uint8)
            combined_mini = np.vstack([text_bg, mini_plate])
            pil_img = Image.fromarray(combined_mini)
            draw = ImageDraw.Draw(pil_img)

            try:
                tw = draw.textlength(stabilized_text, font=font)
            except AttributeError: # Fallback for older PIL versions
                tw, _ = draw.textsize(stabilized_text, font=font)

            draw.text(((MINI_W-tw)/2,5), stabilized_text, font=font, fill=(0,0,0))

            combined_mini = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

            top_y = max(0, y1 - combined_mini.shape[0]-5)
            left_x = max(0, x1)
            ph, pw = combined_mini.shape[:2]

            if left_x+pw < width and top_y+ph < height:
                annotated[top_y:top_y+ph, left_x:left_x+pw] = combined_mini

        out.write(annotated)

finally:
    cap.release()
    out.release()
    print(f"✅ Done! Saved to: {OUTPUT_PATH}")