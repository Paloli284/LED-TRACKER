# LED-Tracker
Python + OpenCV program that detects five green LED blobs in a video, marks the center LED in red, marks outer LEDs in blue, and flags frames where fewer than 5 LEDs are visible.

## Setup
python3 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt

python tracker.py

