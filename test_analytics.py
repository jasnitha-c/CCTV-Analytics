"""Tests that run without YOLO: python -m pytest   (or: python test_analytics.py)"""
import tempfile
from pathlib import Path

import cv2
import numpy as np

from analytics import LineCounter, ZoneDwell, point_in_polygon
from analyze_video import analyze


def test_line_counter_counts_both_directions():
    line = LineCounter((0, 100), (200, 100), cooldown_frames=1)
    for frame, y in enumerate([60, 80, 120, 140]):   # person 1 walks down
        line.update(1, (50, y), frame)
    for frame, y in enumerate([140, 120, 80, 60]):   # person 2 walks up
        line.update(2, (150, y), frame)
    assert (line.count_in, line.count_out) == (1, 1)


def test_zone_dwell_and_polygon():
    square = [(0, 0), (100, 0), (100, 100), (0, 100)]
    assert point_in_polygon((50, 50), square) and not point_in_polygon((150, 50), square)
    zone = ZoneDwell(square, fps=10)
    for _ in range(30):
        zone.update_frame({1: (50, 50), 2: (500, 500)})
    assert zone.dwell_seconds() == {1: 3.0}
    assert zone.summary()["peak_people_in_zone"] == 1


def test_full_pipeline_with_fake_tracker():
    """Make a video, feed fake detections of one person walking across the line."""
    with tempfile.TemporaryDirectory() as d:
        video, out = Path(d, "in.mp4"), Path(d, "out.mp4")
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
        for _ in range(40):
            writer.write(np.zeros((240, 320, 3), np.uint8))
        writer.release()
        step = {"i": 0}

        def fake_tracker(frame):
            y = 40 + step["i"] * 4          # feet move from y=40 down to y=196
            step["i"] += 1
            return [(7, (150, y - 80, 170, y))]

        summary, per_person, _, _ = analyze(video, out, tracker_fn=fake_tracker)
        assert summary["unique_people"] == 1
        assert summary["crossed_line_in"] == 1 and summary["crossed_line_out"] == 0
        assert summary["frames_processed"] == 40 and out.exists()


if __name__ == "__main__":
    test_line_counter_counts_both_directions()
    test_zone_dwell_and_polygon()
    test_full_pipeline_with_fake_tracker()
    print("all tests passed")
