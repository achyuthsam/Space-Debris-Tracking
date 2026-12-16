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

## Run (OpenCV)

```bash
python live_webcam.py --source 0 --detector color --hsv-low 0,0,0 --hsv-high 179,255,60 --no-tune
```
(The '--hsv-low 0,0,0 --hsv-high 179,255,60 --no-tune' section is optional, automatically configuring HSV sliders to detect black. HSV sliders can be adjusted after running as well.)

There are 2 modes in running the program:
    1) OpenCV
    2) YOLOv8 (Deep learning model)

## OpenCV
A computer-vision library. HSV color sliders are adjusted to ensure objects of a single color are detected (Cannot reliably detect complex multi-colored models). Most performant and captures almost the entire object's (debris) geometry.

## YOLOv8
A Deep-Learning model which is trained on images of the debris. Bounding boxes are created around the object, hence it may include parts of background (Ex: hands) as it doesn't capture the entire geometry. With enough training this becomes less of an issue. Lower performance option (at the moment) due to its complexity.

## Velocity prediction
Currently experiences high latency in testing, which may be due to the usage of a 30fps laptop webcam.

### Demos

## Debris tracking demo on pre-generated video (OpenCV)
https://github.com/user-attachments/assets/7d034642-f9a3-4c08-a014-17d5d985c6a4

## Debris tracking demo on live webcam feed (webcam capped to 30fps) (YOLOv8)
https://github.com/user-attachments/assets/3b1a3a1a-3209-469d-8d34-928377394a23

(Note that OpenCV also works on webcam feed, but would require, for example, a completely white background to reliably capture only black objects)
