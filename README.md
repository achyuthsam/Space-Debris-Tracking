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

https://github.com/achyuthsam/Space-Debris-Tracking/issues/1#issue-7031705821