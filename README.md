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

## Run

```bash
python live_webcam.py --detector yolo --weights best.pt
```
## Debris tracking demo on pre-generated video (OpenCV)
https://github.com/user-attachments/assets/7d034642-f9a3-4c08-a014-17d5d985c6a4

## Debris tracking demo on live webcam feed (YOLOv8)
https://github.com/user-attachments/assets/3b1a3a1a-3209-469d-8d34-928377394a23

(Note that OpenCV also works on webcam feed, but would require, for example, a completely white background to reliably capture only black objects)
