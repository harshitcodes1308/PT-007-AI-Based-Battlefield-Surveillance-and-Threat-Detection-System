"""Video pipeline and export services, independent of the Streamlit UI."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable, Protocol

import cv2
import pandas as pd

from behaviour import BehaviourAnalyzer, BehaviourConfig
from detection import Detection
from threat import PRIORITY_LEVELS, assess, should_alert
from tracking import TRACKERS
from video_source import Preprocessor, VideoSource
from zone_monitor import draw_line, draw_zone, inside_bounds, zone_bounds

DETECTION_COLUMNS = ["timestamp_seconds", "frame_index", "class", "group", "confidence", "x1", "y1", "x2", "y2", "track_id"]
EVENT_COLUMNS = ["event_id", "timestamp_seconds", "frame_index", "event_type", "object_class", "track_id",
                 "category", "priority", "score", "reasons", "review_status", "job_id", "snapshot_path"]
PRIORITY_COLORS = {"low": (80, 220, 110), "medium": (0, 215, 255), "high": (0, 130, 255), "critical": (40, 40, 235)}


PROJECT_ROOT = Path(__file__).resolve().parent


class Detector(Protocol):
    def predict(self, frame, confidence_threshold: float) -> list[Detection]: ...


@dataclass
class AnalysisSettings:
    confidence_threshold: float = 0.4
    monitor_zone: bool = True
    zone: tuple[float, float, float, float] = (0.30, 0.25, 0.70, 0.75)  # fractions of the frame
    line: tuple[float, float, float, float] | None = None  # x1, y1, x2, y2 as fractions
    tracker: str = "motion"
    enhance_contrast: bool = False
    denoise: bool = False
    behaviour: BehaviourConfig = field(default_factory=BehaviourConfig)  # zone/line are filled per video
    max_frames: int | None = None
    max_seconds: float | None = None  # recommended for live sources


@dataclass
class ProcessingResult:
    annotated_video: Path
    csv_file: Path
    events_csv: Path
    total_frames: int
    processed_frames: int
    frame_level_detections: int
    fps: float
    codec: str
    browser_compatible: bool
    event_count: int = 0
    processing_fps: float = 0.0
    unique_tracked_objects: int = 0
    events_by_class: dict[str, int] = field(default_factory=dict)
    events_by_priority: dict[str, int] = field(default_factory=dict)


ProgressCallback = Callable[[int, int, object, Counter, list], None]


def _open_writer(path: Path, fps: float, size: tuple[int, int]):
    """Prefer H.264, then an MP4 fallback that remains downloadable."""
    for codec in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError("OpenCV could not create an MP4 writer on this system.")


def annotate_frame(frame, detections: list[Detection], priorities: dict[int, str] | None = None):
    """Draw boxes coloured by the highest priority raised for each track."""
    annotated = frame.copy()
    priorities = priorities or {}
    for item in detections:
        priority = priorities.get(item.track_id)
        color = PRIORITY_COLORS[priority or "low"]
        cv2.rectangle(annotated, (item.x1, item.y1), (item.x2, item.y2), color, 3 if priority in {"high", "critical"} else 2)
        id_text = f" ID {item.track_id}" if item.track_id is not None else ""
        flag = f" [{priority.upper()}]" if priority and priority != "low" else ""
        label = f"{item.class_name}{id_text} {item.confidence * 100:.0f}%{flag}"
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        text_y = max(item.y1, height + 6)
        cv2.rectangle(annotated, (item.x1, text_y - height - 6), (item.x1 + width + 6, text_y), color, -1)
        cv2.putText(annotated, label, (item.x1 + 3, text_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 20, 24), 1, cv2.LINE_AA)
    return annotated


def save_event_snapshot(annotated_frame, snapshot_dir: Path, event_type: str, track_id: int, frame_index: int) -> Path | None:
    """Save an annotated frame as a JPEG snapshot. Returns its path, or None on failure."""
    try:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = snapshot_dir / f"{event_type}_track_{track_id}_frame_{frame_index}.jpg"
        return path if cv2.imwrite(str(path), annotated_frame) else None
    except (OSError, cv2.error):
        return None


def _stored_path(path: Path) -> str:
    """Repository-relative when possible, so the database survives moving the project."""
    resolved = path.resolve()
    if resolved.is_relative_to(PROJECT_ROOT):
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    return str(resolved)


def summarise_output(output_dir: Path) -> dict:
    """Summarise a finished or interrupted run from the files it wrote."""
    def table(name: str) -> pd.DataFrame:
        path = Path(output_dir) / name
        try:
            return pd.read_csv(path) if path.is_file() and path.stat().st_size else pd.DataFrame()
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            return pd.DataFrame()

    detections, events = table("detections.csv"), table("events.csv")
    return {
        "detections": len(detections),
        "tracked": int(detections["track_id"].nunique()) if "track_id" in detections else 0,
        "events": len(events),
        "by_priority": events["priority"].value_counts().to_dict() if "priority" in events else {},
    }


class VideoProcessor:
    def __init__(self, detector: Detector) -> None:
        self.detector = detector

    def process(
        self,
        source,
        output_dir: Path,
        settings: AnalysisSettings | None = None,
        progress_callback: ProgressCallback | None = None,
        event_store=None,
        job_id: str = "",
        snapshot_dir: Path | None = None,
    ) -> ProcessingResult:
        settings = settings or AnalysisSettings()
        video = VideoSource(source)
        width, height, fps = video.width, video.height, video.fps
        output_dir.mkdir(parents=True, exist_ok=True)
        if snapshot_dir is None:
            # Stored events keep their images outside the temporary job folder.
            snapshot_dir = (PROJECT_ROOT / "data" / "event_snapshots" / job_id
                            if event_store and job_id else output_dir / "snapshots")
        video_path = output_dir / "annotated.mp4"
        csv_path = output_dir / "detections.csv"
        events_path = output_dir / "events.csv"
        try:
            writer, codec = _open_writer(video_path, fps, (width, height))
        except RuntimeError:
            video.release()
            raise

        bounds = zone_bounds(width, height, settings.zone) if settings.monitor_zone else None
        line = None
        if settings.line:
            a, b, c, d = settings.line
            line = ((a * width, b * height), (c * width, d * height))
        config = BehaviourConfig(**{**settings.behaviour.__dict__, "zone": bounds, "line": line})
        analyzer = BehaviourAnalyzer(config)
        tracker = TRACKERS[settings.tracker](max_distance=max(width, height) * 0.12)
        preprocess = Preprocessor(settings.enhance_contrast, settings.denoise)

        rows: list[dict] = []
        events: list[dict] = []
        priorities: dict[int, str] = {}
        start_time = perf_counter()
        frame_index = 0
        try:
            while True:
                if settings.max_frames is not None and frame_index >= settings.max_frames:
                    break
                elapsed = perf_counter() - start_time
                if settings.max_seconds is not None and elapsed >= settings.max_seconds:
                    break
                ok, frame = video.read()
                if not ok:
                    break
                # A live feed drops or buffers frames, so wall-clock time is the honest clock.
                now = elapsed if video.is_live else frame_index / fps
                enhanced = preprocess(frame)
                detections = tracker.update(self.detector.predict(enhanced, settings.confidence_threshold), enhanced)

                raised = []
                for observation in analyzer.update(detections, now):
                    assessment = assess(observation, detections)
                    if not should_alert(assessment):
                        continue
                    item = observation.detection
                    current = priorities.get(item.track_id, "low")
                    priorities[item.track_id] = max(current, assessment.priority, key=PRIORITY_LEVELS.index)
                    raised.append({
                        "timestamp_seconds": round(now, 3), "frame_index": frame_index,
                        "event_type": observation.behaviour, "object_class": item.class_name,
                        "track_id": item.track_id, "category": assessment.category,
                        "priority": assessment.priority, "score": assessment.score,
                        "reasons": assessment.reasons, "review_status": "pending", "job_id": job_id,
                    })

                # Boxes go on the original frame so exports show the source footage.
                annotated = annotate_frame(frame, detections, priorities)
                if bounds:
                    draw_zone(annotated, bounds, any(inside_bounds(d.foot_point, bounds) for d in detections))
                if line:
                    draw_line(annotated, line)
                writer.write(annotated)

                for event in raised:
                    is_new = True
                    if event_store:
                        event["event_id"], is_new = event_store.add(event)
                    event["snapshot_path"] = ""
                    if is_new:
                        saved = save_event_snapshot(annotated, snapshot_dir, event["event_type"], event["track_id"], frame_index)
                        if saved is not None:
                            event["snapshot_path"] = _stored_path(saved)
                            if event_store:
                                event_store.set_snapshot_path(event["event_id"], event["snapshot_path"])
                    events.append(event)

                for item in detections:
                    rows.append({
                        "timestamp_seconds": round(now, 3), "frame_index": frame_index,
                        "class": item.class_name, "group": item.group, "confidence": round(item.confidence, 4),
                        "x1": item.x1, "y1": item.y1, "x2": item.x2, "y2": item.y2, "track_id": item.track_id,
                    })
                frame_index += 1
                if progress_callback and (raised or frame_index % 3 == 0 or frame_index == video.total_frames):
                    progress_callback(frame_index, video.total_frames, annotated, Counter(d.class_name for d in detections), raised)
        finally:
            # Also runs when a live session is stopped, so partial results are kept.
            video.release()
            writer.release()
            pd.DataFrame(events, columns=EVENT_COLUMNS).to_csv(events_path, index=False)
            pd.DataFrame(rows, columns=DETECTION_COLUMNS).to_csv(csv_path, index=False)

        elapsed = max(perf_counter() - start_time, 1e-9)
        return ProcessingResult(
            video_path, csv_path, events_path, video.total_frames, frame_index, len(rows), fps, codec,
            codec in {"avc1", "H264"}, len(events), frame_index / elapsed, len(tracker.seen_track_ids),
            dict(Counter(e["object_class"] for e in events)), dict(Counter(e["priority"] for e in events)),
        )
