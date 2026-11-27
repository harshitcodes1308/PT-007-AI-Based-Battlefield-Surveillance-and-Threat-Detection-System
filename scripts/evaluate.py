"""Measure detection accuracy, tracking quality and speed on a VisDrone MOT sequence.

One sequence:
  python scripts/evaluate.py --frames <sequences/NAME> --annotations <annotations/NAME.txt>

Every sequence in a split, with pooled results:
  python scripts/evaluate.py --frames <sequences> --annotations <annotations> --output results/baseline
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from detection import DetectionEngine
from evaluation import detection_metrics, load_visdrone, tracking_metrics
from tracking import TRACKERS


def iter_frames(path: Path):
    """Yield (frame number starting at 1, image) from an image folder or a video."""
    if path.is_dir():
        images = sorted(p for p in path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for image_path in images:
            yield int(image_path.stem), cv2.imread(str(image_path))
        return
    capture = cv2.VideoCapture(str(path))
    number = 1
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        yield number, frame
        number += 1
    capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=Path, required=True, help="Image folder, video file, or folder of sequence folders")
    parser.add_argument("--annotations", type=Path, required=True, help="VisDrone MOT annotation file, or folder of them")
    parser.add_argument("--weights", nargs="+", default=["yolo11n.pt"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tile", type=int, default=0, help="Tile size in pixels; 0 disables tiling")
    parser.add_argument("--confidence", type=float, default=0.35, help="Operating threshold for precision, recall and tracking")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation"))
    args = parser.parse_args()

    if args.annotations.is_dir():
        sequences = [(args.frames / a.stem, a) for a in sorted(args.annotations.glob("*.txt"))]
        missing = [str(folder) for folder, _ in sequences if not folder.is_dir()]
        if missing or not sequences:
            raise SystemExit(f"No annotation files, or missing sequence folders: {missing}")
    else:
        sequences = [(args.frames, args.annotations)]

    engine = DetectionEngine(args.weights, args.imgsz, args.tile)
    engine.load()
    truth, ignored, predictions = {}, {}, {}
    tracked = {name: {} for name in TRACKERS}
    tracker_seconds = {name: 0.0 for name in TRACKERS}
    operating_seconds, frames = 0.0, []

    for sequence_index, (frame_path, annotation_path) in enumerate(sequences):
        sequence_truth, sequence_ignored = load_visdrone(annotation_path)
        # Offsets keep frame numbers and ground-truth IDs unique across sequences.
        offset = sequence_index * 1_000_000
        trackers, count = {}, 0
        print(f"Sequence {sequence_index + 1}/{len(sequences)}: {frame_path.name}")
        for number, image in iter_frames(frame_path):
            if args.max_frames and count >= args.max_frames:
                break
            if image is None:
                raise SystemExit(f"Could not read frame {number} of {frame_path}")
            if not trackers:  # fresh trackers for every sequence
                reach = max(image.shape[:2]) * 0.12
                trackers = {name: kind(max_distance=reach) for name, kind in TRACKERS.items()}
                engine.predict(image, args.confidence)  # warm-up, not timed
            # Timed pass at the operating threshold: this is the speed the application sees.
            start = perf_counter()
            operating = engine.predict(image, args.confidence)
            operating_seconds += perf_counter() - start
            key = offset + number
            # Second, untimed pass at a very low threshold for the precision-recall curve.
            predictions[key] = engine.predict(image, 0.001)
            for name, tracker in trackers.items():
                start = perf_counter()
                output = tracker.update(operating, image)
                tracker_seconds[name] += perf_counter() - start
                tracked[name][key] = [d.with_track(offset + d.track_id) for d in output]
            truth[key] = [(offset + i, label, box) for i, label, box in sequence_truth.get(number, [])]
            ignored[key] = sequence_ignored.get(number, [])
            frames.append(key)
            count += 1
            if count % 25 == 0:
                print(f"  {count} frames done")

    if not frames:
        raise SystemExit("No frames found.")
    if not any(truth.get(f) for f in frames):
        raise SystemExit("The annotation file has no scored objects for these frames.")

    report = {
        "settings": {"sequences": [folder.name for folder, _ in sequences], "frames": str(args.frames), "weights": args.weights, "imgsz": args.imgsz, "tile": args.tile,
                     "confidence": args.confidence, "frame_count": len(frames), "device": engine.device,
                     "machine": f"{platform.system()} {platform.machine()}"},
        "detection": detection_metrics(predictions, truth, ignored, frames, args.confidence),
        "speed": {"detection_ms_per_frame": 1000 * operating_seconds / len(frames),
                  "detection_fps": len(frames) / operating_seconds},
        "tracking": {},
    }
    for name in TRACKERS:
        metrics = tracking_metrics(tracked[name], truth, ignored, frames)
        metrics["tracker_ms_per_frame"] = 1000 * tracker_seconds[name] / len(frames)
        metrics["pipeline_fps"] = len(frames) / (operating_seconds + tracker_seconds[name])
        report["tracking"][name] = metrics

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2))
    per_class = pd.DataFrame(report["detection"]["per_class"]).T
    per_class.to_csv(args.output / "detection_per_class.csv", index_label="class")
    pd.DataFrame(report["tracking"]).T.to_csv(args.output / "tracking.csv", index_label="tracker")
    summary = {k: v for k, v in report["detection"].items() if k != "per_class"}
    print("\nDetection:", {k: round(v, 4) for k, v in summary.items()})
    print(per_class.round(4).to_string())
    print("\nTracking:\n" + pd.DataFrame(report["tracking"]).T.round(4).to_string())
    print(f"\nSpeed: {report['speed']['detection_fps']:.1f} detection FPS on {engine.device}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
