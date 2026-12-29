"""CCTV video analytics with YOLO detection + tracking.

Counts unique people, counts line crossings (in/out), and measures how long
people stay in a zone (for example a queue or waiting area).

Usage:
    python analyze_video.py input.mp4
    python analyze_video.py input.mp4 --conf 0.4 --line-y 0.6 --output result.mp4
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from analytics import LineCounter, ZoneDwell


def yolo_tracker(model_name="yolov8n.pt", conf=0.3):
    """Return a function frame -> [(track_id, (x1, y1, x2, y2)), ...] for people only."""
    from ultralytics import YOLO  # imported here so the app page loads fast

    model = YOLO(model_name)  # downloads the small model on first use

    def track(frame):
        result = model.track(frame, persist=True, classes=[0], conf=conf,
                             tracker="bytetrack.yaml", verbose=False)[0]
        if result.boxes is None or result.boxes.id is None:
            return []
        ids = result.boxes.id.int().cpu().tolist()
        boxes = result.boxes.xyxy.cpu().numpy()
        return [(i, tuple(b)) for i, b in zip(ids, boxes)]

    return track


def analyze(video_path, output_path=None, tracker_fn=None, conf=0.3, line_y=0.5,
            zone=(0.25, 0.25, 0.75, 0.95), max_frames=None, progress=None):
    """Run the analytics. tracker_fn can be swapped for testing without YOLO."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames:
        total = min(total, max_frames) if total else max_frames

    tracker_fn = tracker_fn or yolo_tracker(conf=conf)
    ly = int(h * line_y)
    line = LineCounter((0, ly), (w, ly))
    x1, y1, x2, y2 = zone
    polygon = [(int(w * x1), int(h * y1)), (int(w * x2), int(h * y1)),
               (int(w * x2), int(h * y2)), (int(w * x1), int(h * y2))]
    dwell = ZoneDwell(polygon, fps)

    writer = None
    if output_path:
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    unique_ids, people_per_second, sample_frames = set(), [], []
    sample_at = {int(total * f) for f in (0.25, 0.5, 0.75)} if total else set()
    frame_idx, current_second = 0, []

    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and frame_idx >= max_frames):
            break
        tracks = tracker_fn(frame)
        points = {}
        for track_id, (bx1, by1, bx2, by2) in tracks:
            foot = ((bx1 + bx2) / 2, by2)  # bottom-centre of the box = where feet touch the floor
            points[track_id] = foot
            unique_ids.add(track_id)
            line.update(track_id, foot, frame_idx)
        inside = set(dwell.update_frame(points))

        # draw overlay
        cv2.line(frame, (0, ly), (w, ly), (0, 255, 255), 2)
        cv2.polylines(frame, [np.array(polygon)], True, (255, 160, 0), 2)
        for track_id, (bx1, by1, bx2, by2) in tracks:
            colour = (0, 200, 0) if track_id in inside else (0, 120, 255)
            cv2.rectangle(frame, (int(bx1), int(by1)), (int(bx2), int(by2)), colour, 2)
            cv2.putText(frame, f"ID {track_id}", (int(bx1), int(by1) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
        label = f"In: {line.count_in}  Out: {line.count_out}  In zone: {len(inside)}  Unique: {len(unique_ids)}"
        cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
        cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)

        if writer:
            writer.write(frame)
        if frame_idx in sample_at:
            sample_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        current_second.append(len(tracks))
        if len(current_second) >= round(fps):
            people_per_second.append(int(np.mean(current_second)))
            current_second = []
        frame_idx += 1
        if progress and total:
            progress(min(frame_idx / total, 1.0))

    cap.release()
    if writer:
        writer.release()

    summary = {
        "frames_processed": frame_idx,
        "video_seconds": round(frame_idx / fps, 1),
        "unique_people": len(unique_ids),
        "crossed_line_in": line.count_in,
        "crossed_line_out": line.count_out,
        **dwell.summary(),
    }
    per_person = pd.DataFrame(
        [{"track_id": i, "seconds_in_zone": round(s, 1)} for i, s in dwell.dwell_seconds().items()]
    )
    return summary, per_person, people_per_second, sample_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("video", help="path to a video file")
    parser.add_argument("--output", default="output_analytics.mp4", help="annotated video to save")
    parser.add_argument("--conf", type=float, default=0.3, help="detection confidence (0-1)")
    parser.add_argument("--line-y", type=float, default=0.5, help="counting line height (0 top, 1 bottom)")
    parser.add_argument("--max-frames", type=int, default=None, help="stop early (for quick tests)")
    args = parser.parse_args()

    if not Path(args.video).exists():
        sys.exit(f"Video not found: {args.video}")
    summary, per_person, _, _ = analyze(args.video, args.output, conf=args.conf,
                                        line_y=args.line_y, max_frames=args.max_frames,
                                        progress=lambda p: print(f"\r{p:.0%}", end="", flush=True))
    print()
    for key, value in summary.items():
        print(f"{key:>22}: {value}")
    per_person.to_csv("dwell_times.csv", index=False)
    print(f"Saved annotated video to {args.output} and dwell_times.csv")


if __name__ == "__main__":
    main()
