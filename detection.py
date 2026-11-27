"""YOLO inference adapter. This module deliberately has no UI code."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from classes import MILITARY_GROUPS, PEOPLE_GROUPS, group_for, normalise_label


@dataclass(frozen=True)
class Detection:
    """One frame-level object detection in pixel coordinates."""

    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    track_id: int | None = None
    group: str = ""

    def __post_init__(self) -> None:
        if not self.group:
            object.__setattr__(self, "group", group_for(self.class_name) or "other")

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bottom-centre of the box, the best simple estimate of ground position."""
        return ((self.x1 + self.x2) / 2, float(self.y2))

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def with_track(self, track_id: int) -> "Detection":
        return replace(self, track_id=track_id)


def iou(a, b) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def weapon_near(person: Detection, detections: list[Detection]) -> bool:
    """True when a weapon box is centred on or very close to this person."""
    margin_x = 0.25 * (person.x2 - person.x1)
    margin_y = 0.10 * (person.y2 - person.y1)
    return any(
        other.group == "weapon"
        and person.x1 - margin_x <= other.center[0] <= person.x2 + margin_x
        and person.y1 - margin_y <= other.center[1] <= person.y2 + margin_y
        for other in detections
    )


def _family(group: str) -> str:
    """Groups that can describe the same physical object share a family."""
    if group in PEOPLE_GROUPS:
        return "people"
    if group in {"vehicle", "military_vehicle"}:
        return "ground_vehicle"
    if group in {"aircraft", "military_aircraft"}:
        return "air"
    if group in {"vessel", "military_vessel"}:
        return "water"
    return group


# Hand-set defaults, not validated on a labelled set.
MILITARY_CONFIDENCE = 0.6  # weaker military and weapon detections are discarded
MILITARY_OVERRIDE = 0.75  # from here a military label replaces a more confident general one


def suppress_duplicates(detections: list[Detection], threshold: float = 0.55) -> list[Detection]:
    """Non-maximum suppression used to merge tiles and multiple models.

    When labels cover the same object, the more confident one is kept, except that
    a strongly confident military label takes priority over a general one.
    """
    ranked = sorted(
        detections,
        key=lambda d: (d.group in MILITARY_GROUPS and d.confidence >= MILITARY_OVERRIDE, d.confidence),
        reverse=True,
    )
    kept: list[Detection] = []
    for item in ranked:
        if all(_family(item.group) != _family(other.group) or iou(item.box, other.box) < threshold for other in kept):
            kept.append(item)
    return kept


def tile_windows(width: int, height: int, tile: int, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """Overlapping windows that cover the whole frame."""
    def starts(length: int) -> list[int]:
        if length <= tile:
            return [0]
        step = max(1, int(tile * (1 - overlap)))
        values = list(range(0, length - tile, step))
        values.append(length - tile)
        return values

    return [(x, y, min(x + tile, width), min(y + tile, height)) for y in starts(height) for x in starts(width)]


class DetectionEngine:
    """Lazy loader for one or more YOLO weight files with MPS/CUDA and CPU fallback.

    The first weight file is the general model. Extra files (for example a model
    fine-tuned on military vehicles) are run on the same frame and merged.
    """

    def __init__(self, weights: str | list[str] = "yolo11n.pt", image_size: int = 640, tile_size: int = 0,
                 military_confidence: float = MILITARY_CONFIDENCE) -> None:
        self.weights = [weights] if isinstance(weights, str) else list(weights)
        self.image_size = image_size
        self.tile_size = tile_size
        self.military_confidence = military_confidence
        self._models: list = []
        self.device = "cpu"

    def load(self) -> str:
        """Load model weights, downloading the official pretrained file if needed."""
        if self._models:
            return self.device
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Missing dependencies. Run: pip install -r requirements.txt") from exc

        models = []
        for path in self.weights:
            # Only the official base weights may be fetched automatically.
            if path != "yolo11n.pt" and not Path(path).is_file():
                raise RuntimeError(f"Weight file not found: {path}")
            try:
                models.append(YOLO(path))
            except Exception as exc:
                raise RuntimeError(f"Could not load weights '{path}'. Details: {exc}") from exc
        self._models = models

        if torch.cuda.is_available():
            self.device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self.device = "mps"
        return self.device

    @property
    def available_labels(self) -> list[str]:
        self.load()
        return sorted({normalise_label(str(name)) for model in self._models for name in model.names.values()})

    def _infer(self, model, images: list, confidence: float):
        options = {"source": images, "conf": confidence, "imgsz": self.image_size, "max_det": 1000, "verbose": False}
        try:
            return model.predict(device=self.device, **options)
        except Exception as exc:
            if self.device == "cpu":
                raise RuntimeError(f"YOLO inference failed: {exc}") from exc
            # Some PyTorch builds lack an accelerator operator. Retry safely on CPU.
            self.device = "cpu"
            try:
                return model.predict(device="cpu", **options)
            except Exception as fallback_exc:
                raise RuntimeError(f"YOLO inference failed: {fallback_exc}") from fallback_exc

    def predict(self, frame, confidence_threshold: float) -> list[Detection]:
        """Run inference and return detections whose labels belong to a monitored group."""
        self.load()
        height, width = frame.shape[:2]
        windows = [(0, 0, width, height)]
        if self.tile_size and max(width, height) > self.tile_size:
            # Full frame keeps large objects; tiles recover small ones.
            windows += tile_windows(width, height, self.tile_size)
        crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in windows]

        detections: list[Detection] = []
        for model in self._models:
            for (offset_x, offset_y, _, _), result in zip(windows, self._infer(model, crops, confidence_threshold)):
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    label = normalise_label(str(result.names[int(box.cls.item())]))
                    confidence = float(box.conf.item())
                    group = group_for(label)
                    if group is None or confidence < confidence_threshold:
                        continue
                    # A low general threshold (as used for evaluation curves) is left alone.
                    if group in MILITARY_GROUPS and confidence_threshold >= 0.05 and confidence < self.military_confidence:
                        continue
                    x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
                    detections.append(Detection(label, confidence, x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y, group=group))
        if len(windows) > 1 or len(self._models) > 1:
            return suppress_duplicates(detections)
        return detections
