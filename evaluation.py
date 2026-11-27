"""Detection and tracking metrics against VisDrone MOT-format ground truth.

This is a project implementation, not the official VisDrone toolkit: matching is
greedy, and only the classes listed in EVAL_CLASSES are scored.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from classes import normalise_label
from detection import Detection, iou

# VisDrone category id -> evaluation class. Other ids are treated as ignored regions.
VISDRONE_CATEGORIES = {1: "person", 2: "person", 3: "bicycle", 4: "car", 5: "car", 6: "truck", 9: "bus", 10: "motorcycle"}
PREDICTION_ALIASES = {"person": "person", "people": "person", "pedestrian": "person", "bicycle": "bicycle", "car": "car",
                      "van": "car", "truck": "truck", "bus": "bus", "motorcycle": "motorcycle", "motor": "motorcycle"}
EVAL_CLASSES = tuple(dict.fromkeys(VISDRONE_CATEGORIES.values()))
IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * step, 2) for step in range(10))


def eval_class(item: Detection) -> str | None:
    return PREDICTION_ALIASES.get(normalise_label(item.class_name))


def load_visdrone(path: Path):
    """Return ({frame: [(track_id, class, box)]}, {frame: [ignored boxes]}); frames start at 1."""
    truth, ignored = defaultdict(list), defaultdict(list)
    for line in Path(path).read_text().splitlines():
        values = [v for v in line.strip().split(",") if v != ""]
        if len(values) < 8:
            continue
        frame, track_id, left, top, width, height, score, category = (int(float(v)) for v in values[:8])
        box = (left, top, left + width, top + height)
        label = VISDRONE_CATEGORIES.get(category)
        if label is None or score == 0:
            ignored[frame].append(box)
        else:
            truth[frame].append((track_id, label, box))
    return truth, ignored


def _covered(box, regions) -> bool:
    """True when more than half of the box lies inside one ignored region."""
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1)
    for region in regions:
        width = min(box[2], region[2]) - max(box[0], region[0])
        height = min(box[3], region[3]) - max(box[1], region[1])
        if width > 0 and height > 0 and width * height / area > 0.5:
            return True
    return False


def _match(predictions: list[Detection], truths: list, threshold: float):
    """Greedy matching by confidence. Returns {prediction index: (truth index, IoU)}."""
    matches, used = {}, set()
    for index in sorted(range(len(predictions)), key=lambda i: -predictions[i].confidence):
        label = eval_class(predictions[index])
        best, best_iou = None, threshold
        for truth_index, (_, truth_label, box) in enumerate(truths):
            if truth_index in used or truth_label != label:
                continue
            overlap = iou(predictions[index].box, box)
            if overlap >= best_iou:
                best, best_iou = truth_index, overlap
        if best is not None:
            matches[index] = (best, best_iou)
            used.add(best)
    return matches


def _average_precision(scored: list[tuple[float, bool]], positives: int) -> float:
    """101-point interpolated average precision."""
    if positives == 0 or not scored:
        return 0.0
    hits = np.array([hit for _, hit in sorted(scored, key=lambda item: -item[0])], dtype=float)
    true_positives = np.cumsum(hits)
    recall = true_positives / positives
    precision = true_positives / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0, 1, 101)
    indices = np.searchsorted(recall, points, side="left")
    return float(np.mean([envelope[i] if i < len(envelope) else 0.0 for i in indices]))


def detection_metrics(predictions: dict, truth: dict, ignored: dict, frames: list[int], operating_confidence: float) -> dict:
    """Per-class precision/recall at the operating threshold plus AP50 and AP50-95."""
    positives = defaultdict(int)
    scored = {t: defaultdict(list) for t in IOU_THRESHOLDS}
    counts = defaultdict(lambda: [0, 0])  # class -> [true positives, false positives]
    for frame in frames:
        truths = truth.get(frame, [])
        for _, label, _ in truths:
            positives[label] += 1
        usable = [p for p in predictions.get(frame, []) if eval_class(p)]
        for threshold in IOU_THRESHOLDS:
            matches = _match(usable, truths, threshold)
            for index, item in enumerate(usable):
                hit = index in matches
                if not hit and _covered(item.box, ignored.get(frame, [])):
                    continue
                scored[threshold][eval_class(item)].append((item.confidence, hit))
                # Greedy matching runs in confidence order, so filtering afterwards is equivalent.
                if threshold == 0.5 and item.confidence >= operating_confidence:
                    counts[eval_class(item)][0 if hit else 1] += 1

    per_class = {}
    for label in EVAL_CLASSES:
        if not positives[label]:
            continue
        tp, fp = counts[label]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / positives[label]
        ap = [_average_precision(scored[t][label], positives[label]) for t in IOU_THRESHOLDS]
        per_class[label] = {
            "ground_truth": positives[label], "true_positives": tp, "false_positives": fp,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "ap50": ap[0], "ap50_95": float(np.mean(ap)),
        }
    tp = sum(v["true_positives"] for v in per_class.values())
    fp = sum(counts[label][1] for label in counts)
    total = sum(v["ground_truth"] for v in per_class.values())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / total if total else 0.0
    return {
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "map50": float(np.mean([v["ap50"] for v in per_class.values()])) if per_class else 0.0,
        "map50_95": float(np.mean([v["ap50_95"] for v in per_class.values()])) if per_class else 0.0,
        "per_class": per_class,
    }


def tracking_metrics(tracked: dict, truth: dict, ignored: dict, frames: list[int]) -> dict:
    """CLEAR-MOT counts: MOTA, MOTP (mean IoU) and identity switches."""
    last_match: dict[int, int] = {}
    misses = false_positives = switches = total = matched = 0
    overlap_sum = 0.0
    for frame in frames:
        truths = truth.get(frame, [])
        total += len(truths)
        usable = [p for p in tracked.get(frame, []) if eval_class(p)]
        pairs: dict[int, tuple[int, float]] = {}
        taken: set[int] = set()
        # Keep last frame's correspondences while they still overlap, as CLEAR-MOT requires.
        for truth_index, (truth_id, label, box) in enumerate(truths):
            for index, item in enumerate(usable):
                if index not in taken and item.track_id == last_match.get(truth_id) and eval_class(item) == label:
                    overlap = iou(item.box, box)
                    if overlap >= 0.5:
                        pairs[index] = (truth_index, overlap)
                        taken.add(index)
                        break
        done = {truth_index for truth_index, _ in pairs.values()}
        rest_predictions = [i for i in range(len(usable)) if i not in taken]
        rest_truths = [i for i in range(len(truths)) if i not in done]
        extra = _match([usable[i] for i in rest_predictions], [truths[i] for i in rest_truths], 0.5)
        for local, (truth_local, overlap) in extra.items():
            pairs[rest_predictions[local]] = (rest_truths[truth_local], overlap)

        for index, (truth_index, overlap) in pairs.items():
            truth_id, track_id = truths[truth_index][0], usable[index].track_id
            if truth_id in last_match and last_match[truth_id] != track_id:
                switches += 1
            last_match[truth_id] = track_id
            overlap_sum += overlap
        matched += len(pairs)
        misses += len(truths) - len(pairs)
        false_positives += sum(1 for i, item in enumerate(usable) if i not in pairs and not _covered(item.box, ignored.get(frame, [])))
    return {
        "mota": 1 - (misses + false_positives + switches) / total if total else 0.0,
        "motp_iou": overlap_sum / matched if matched else 0.0,
        "id_switches": switches, "misses": misses, "false_positives": false_positives, "ground_truth": total,
    }
