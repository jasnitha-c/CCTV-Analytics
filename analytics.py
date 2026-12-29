"""Pure analytics logic: line crossing, zone dwell time. No YOLO or OpenCV needed here."""
from collections import defaultdict


def side_of_line(point, a, b):
    """Positive on one side of the line a->b, negative on the other."""
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def point_in_polygon(point, polygon):
    """Ray-casting test: is the point inside the polygon [(x, y), ...]?"""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


class LineCounter:
    """Counts people crossing a virtual line, in each direction."""

    def __init__(self, a, b, cooldown_frames=15):
        self.a, self.b = a, b
        self.cooldown = cooldown_frames
        self.last_side = {}
        self.last_cross = {}
        self.count_in = 0   # crossed from negative to positive side
        self.count_out = 0  # crossed from positive to negative side

    def update(self, track_id, point, frame_idx):
        side = side_of_line(point, self.a, self.b)
        prev = self.last_side.get(track_id)
        if prev is not None and prev * side < 0:
            if frame_idx - self.last_cross.get(track_id, -10**9) >= self.cooldown:
                if side > 0:
                    self.count_in += 1
                else:
                    self.count_out += 1
                self.last_cross[track_id] = frame_idx
        if side != 0:
            self.last_side[track_id] = side


class ZoneDwell:
    """Tracks how long each person stays inside a polygon zone (e.g. a queue area)."""

    def __init__(self, polygon, fps):
        self.polygon = polygon
        self.fps = fps
        self.frames_inside = defaultdict(int)
        self.peak_occupancy = 0

    def update_frame(self, points_by_id):
        """points_by_id: {track_id: (x, y)} for one frame. Returns ids currently inside."""
        inside = [i for i, p in points_by_id.items() if point_in_polygon(p, self.polygon)]
        for i in inside:
            self.frames_inside[i] += 1
        self.peak_occupancy = max(self.peak_occupancy, len(inside))
        return inside

    def dwell_seconds(self):
        return {i: f / self.fps for i, f in self.frames_inside.items()}

    def summary(self):
        times = list(self.dwell_seconds().values())
        return {
            "people_seen_in_zone": len(times),
            "avg_dwell_seconds": round(sum(times) / len(times), 1) if times else 0.0,
            "max_dwell_seconds": round(max(times), 1) if times else 0.0,
            "peak_people_in_zone": self.peak_occupancy,
        }
