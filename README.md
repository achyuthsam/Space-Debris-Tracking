## Setup

### 1. Create a virtual environment

```bash
python3 -m venv .venv
```

### 2. Activate the environment

**macOS / Linux:**
```bash
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
.venv\Scripts\activate.bat
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install opencv-python numpy ultralytics
```

## Run (YOLO)

```bash
python live_webcam.py --detector yolo --weights best.pt
```
Ensure 'best.pt' is present in the project directory before running (contains trained weights read by YOLO for detection).

## Run (OpenCV)

```bash
python live_webcam.py --source 0 --detector color --hsv-low 0,0,0 --hsv-high 179,255,60 --no-tune
```
(The HSV threshold arguments are optional and specify the colour range for black-object detection. The --no-tune argument disables interactive HSV sliders. Remove it if you want to adjust the thresholds while running.)

The program supports **two** detection modes:

1) OpenCV
2) YOLOv8 (Deep learning model)

## OpenCV
A computer-vision library. HSV color sliders are adjusted to ensure objects of a single color are detected (Cannot reliably detect complex multi-colored models). Computationally lightweight and detects visible contours of objects matching the selected color range (typically captures almost all geometry in ideal conditions).

## YOLOv8
A deep-learning model which is trained on images of the debris. Bounding boxes are created around detected objects, hence it may include parts of the background (ex: hands) as it doesn't capture the entire geometry. With enough training this becomes less of an issue. Requires more computational resources than OpenCV color detection in the current implementation.

## Velocity prediction
Currently experiences high latency in testing, which may be due to the usage of a 30 FPS laptop webcam limiting capture frequency, image processing, or model inference.

### Demos

## Debris tracking demo on pre-generated video (OpenCV)
https://github.com/user-attachments/assets/7d034642-f9a3-4c08-a014-17d5d985c6a4

## Debris tracking demo on live webcam feed (webcam capped to 30 FPS) (YOLOv8)
https://github.com/user-attachments/assets/3b1a3a1a-3209-469d-8d34-928377394a23

(Note that OpenCV also works on webcam feed, but would require, for example, a completely white background to reliably capture only black objects)

For any webcam testing, the YOLOv8 model currently only recognizes black, round objects as debris (was only trained on this object so far).

(For webcam testing, the YOLOv8 model currently recognises only black, round objects as debris, as it has been trained on a limited dataset containing this object type.)

(In the live demo, the model briefly detects my shirt as debris. This is a limitation of the demo training dataset (less training undergone for testing purposes), which has limited variation. Training with a more diverse dataset based on the final debris models should improve detection reliability.)