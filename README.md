# OMLET Debris Tracker

Live webcam debris detection, Kalman velocity tracking, rightmost-edge targeting, and laser lead-aiming.

## Setup
python3 -m venv .venv
source .venv/bin/activate
python -m pip install opencv-python numpy ultralytics

## Run
python live_webcam.py --detector yolo --weights best.pt
