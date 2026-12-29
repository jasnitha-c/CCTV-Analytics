# CCTV Analytics with YOLO

A computer-vision pipeline that detects and tracks people in video using YOLO, then turns the detections into numbers:

- **Unique people** seen in the video
- **Line crossings**: how many people walk across a virtual line, in each direction (for example entering vs leaving)
- **Dwell time**: how long each person stays inside a zone such as a queue or waiting area, plus the peak number of people in the zone

> Demo version built to show the approach. It contains **no client footage or company code**. Bring your own short test video.

## Run the web app
```
pip install -r requirements.txt
streamlit run app.py
```
Open the link it prints (usually http://localhost:8501), upload a short video, and press **Run analytics**. The first run downloads the small YOLO model (`yolov8n.pt`), so it needs internet and takes a little longer.

## Or use the command line
```
python analyze_video.py input.mp4
python analyze_video.py input.mp4 --conf 0.4 --line-y 0.6 --output result.mp4
```
This prints the summary, saves an annotated video and writes `dwell_times.csv`.

## How it works
1. YOLO detects people in each frame (class "person").
2. ByteTrack gives each person a stable ID across frames.
3. The point where the person's feet touch the floor (bottom-centre of the box) is checked against the counting line and the zone polygon.
4. Counters and timers are updated every frame, and the results are drawn on the video.

The counting logic is in `analytics.py` and has no YOLO dependency, so it is easy to test: `python test_analytics.py`.

## Limitations
- The counting line and zone are set by simple sliders and defaults, so adjust them for each camera view.
- Crowded scenes, heavy occlusion and poor lighting reduce accuracy.
- Processing runs on CPU by default, so long videos are slow. Try the first 20 seconds first.

## Tech stack
Python, YOLO (Ultralytics), ByteTrack, OpenCV, Streamlit, pandas, NumPy
