"""Multi-object trackers: a centroid baseline and a motion + appearance tracker."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from detection import Detection, iou


@dataclass
class _Track:
    track_id: int
    group: str
    center: tuple[float, float]
    size: tuple[float, float]
    velocity: tuple[float, float] = (0.0, 0.0)
    appearance: np.ndarray | None = None
    missed_frames: int = 0

    def predicted_center(self) -> tuple[float, float]:
        steps = self.missed_frames + 1
        return (self.center[0] + self.velocity[0] * steps, self.center[1] + self.velocity[1] * steps)

    def predicted_box(self) -> tuple[float, float, float, float]:
        cx, cy = self.predicted_center()
        w, h = self.size
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


class CentroidTracker:
    """Baseline: associate detections by group and nearest bounding-box centre.

    IDs are temporary and can change after occlusion or long gaps.
    """

    def __init__(self, max_distance: float = 90.0, max_missed_frames: int = 20) -> None:
        self.max_distance = max_distance
        self.max_missed_frames = max_missed_frames
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}
        self.seen_track_ids: set[int] = set()

    def _candidates(self, detections, features) -> list[tuple[float, int, int]]:
        """Return (cost, detection_index, track_id) for every allowed pairing."""
        pairs = []
        for index, item in enumerate(detections):
            cx, cy = item.center
            for track_id, track in self._tracks.items():
                if track.group != item.group:
                    continue
                distance = hypot(cx - track.center[0], cy - track.center[1])
                if distance <= self.max_distance:
                    pairs.append((distance, index, track_id))
        return pairs

    def _features(self, detections, frame) -> list[np.ndarray | None]:
        return [None] * len(detections)

    def update(self, detections: list[Detection], frame=None) -> list[Detection]:
        """Return detections annotated with IDs, in the input order."""
        features = self._features(detections, frame)
        unmatched_tracks = set(self._tracks)
        assignments: dict[int, int] = {}
        for _, index, track_id in sorted(self._candidates(detections, features)):
            if index in assignments or track_id not in unmatched_tracks:
                continue
            assignments[index] = track_id
            unmatched_tracks.remove(track_id)

        for track_id in unmatched_tracks:
            self._tracks[track_id].missed_frames += 1
            if self._tracks[track_id].missed_frames > self.max_missed_frames:
                del self._tracks[track_id]

        tracked: list[Detection] = []
        for index, item in enumerate(detections):
            size = (item.x2 - item.x1, item.y2 - item.y1)
            track_id = assignments.get(index)
            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
                self._tracks[track_id] = _Track(track_id, item.group, item.center, size, appearance=features[index])
            else:
                self._update_track(self._tracks[track_id], item.center, size, features[index])
            self.seen_track_ids.add(track_id)
            tracked.append(item.with_track(track_id))
        return tracked

    def _update_track(self, track: _Track, center, size, feature) -> None:
        steps = track.missed_frames + 1
        observed = ((center[0] - track.center[0]) / steps, (center[1] - track.center[1]) / steps)
        track.velocity = (0.6 * track.velocity[0] + 0.4 * observed[0], 0.6 * track.velocity[1] + 0.4 * observed[1])
        track.center, track.size, track.missed_frames = center, size, 0
        if feature is not None:
            if track.appearance is None:
                track.appearance = feature
            else:
                track.appearance = 0.8 * track.appearance + 0.2 * feature


class MotionAppearanceTracker(CentroidTracker):
    """Constant-velocity prediction plus colour-histogram appearance matching.

    It follows the Deep SORT idea of combining motion and appearance, but uses a
    hand-crafted colour descriptor and greedy matching rather than a learned
    re-identification network and a Kalman filter. It is not Deep SORT.
    """

    def __init__(self, max_distance: float = 90.0, max_missed_frames: int = 45, appearance_weight: float = 0.35) -> None:
        super().__init__(max_distance, max_missed_frames)
        self.appearance_weight = appearance_weight

    def _features(self, detections, frame) -> list[np.ndarray | None]:
        if frame is None:
            return [None] * len(detections)
        height, width = frame.shape[:2]
        features: list[np.ndarray | None] = []
        for item in detections:
            x1, y1 = max(0, item.x1), max(0, item.y1)
            x2, y2 = min(width, item.x2), min(height, item.y2)
            if x2 - x1 < 4 or y2 - y1 < 4:
                features.append(None)
                continue
            hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
            histogram = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
            total = float(histogram.sum())
            features.append(np.sqrt(histogram / total) if total else None)
        return features

    def _candidates(self, detections, features) -> list[tuple[float, int, int]]:
        pairs = []
        for index, item in enumerate(detections):
            cx, cy = item.center
            for track_id, track in self._tracks.items():
                if track.group != item.group:
                    continue
                px, py = track.predicted_center()
                distance = hypot(cx - px, cy - py)
                overlap = iou(item.box, track.predicted_box())
                # The search gate grows with object size and, slowly, with the gap length.
                gate = min(self.max_distance, 1.5 * max(track.size) + 20) * (1 + 0.05 * min(track.missed_frames, 20))
                if distance > gate and overlap < 0.1:
                    continue
                motion_cost = 0.5 * min(distance / gate, 1.0) + 0.5 * (1 - overlap)
                feature = features[index]
                if feature is None or track.appearance is None:
                    cost = motion_cost
                else:
                    similarity = float(np.dot(feature, track.appearance) / (np.linalg.norm(track.appearance) or 1.0))
                    cost = (1 - self.appearance_weight) * motion_cost + self.appearance_weight * (1 - similarity)
                if cost <= 0.75:
                    # Prefer recently seen tracks when costs are close.
                    pairs.append((cost + 0.002 * track.missed_frames, index, track_id))
        return pairs


TRACKERS = {"motion": MotionAppearanceTracker, "centroid": CentroidTracker}
