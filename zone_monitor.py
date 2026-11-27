"""Restricted-zone and tripwire geometry helpers."""

import cv2
import numpy as np


def zone_bounds(width, height, normalized=(0.30, 0.25, 0.70, 0.75)):
    a, b, c, d = normalized
    return (int(width*a), int(height*b), int(width*c), int(height*d))


def inside_bounds(point, bounds) -> bool:
    x1, y1, x2, y2 = bounds
    return x1 <= point[0] <= x2 and y1 <= point[1] <= y2


def _side(a, b, point) -> float:
    return (b[0]-a[0])*(point[1]-a[1]) - (b[1]-a[1])*(point[0]-a[0])


def crosses_line(previous, current, line) -> bool:
    """True when the movement from ``previous`` to ``current`` crosses the segment."""
    a, b = line
    before, after = _side(a, b, previous), _side(a, b, current)
    if before == 0 or before * after > 0:
        return False
    return _side(previous, current, a) * _side(previous, current, b) <= 0


def draw_zone(frame, bounds, active=False):
    x1, y1, x2, y2 = bounds
    color = (0, 80, 255) if active else (0, 215, 255)
    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
    cv2.putText(frame, 'RESTRICTED ZONE' + (' | ACTIVITY' if active else ''),
                (x1, max(22, y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return frame


def draw_line(frame, line):
    a, b = (tuple(np.int32(p).tolist()) for p in line)
    cv2.line(frame, a, b, (255, 120, 0), 2)
    cv2.putText(frame, 'TRIPWIRE', (a[0]+4, max(18, a[1]-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 2)
    return frame
