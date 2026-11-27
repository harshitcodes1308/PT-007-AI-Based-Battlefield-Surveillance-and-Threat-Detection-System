"""Check a YOLO-format dataset, split it into train/val/test and write data.yaml.

Example:
  python scripts/prepare_dataset.py --images <folder> --labels <folder> \
      --names tank drone people soldier --output datasets/military

--names must be in the dataset's own class-id order (id 0 first).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = (("train", 0.7), ("val", 0.2), ("test", 0.1))


def label_classes(path: Path, class_count: int) -> list[int]:
    found = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        values = line.split()
        class_id = int(float(values[0]))  # some exports write ids as 3.0
        if len(values) != 5 or not 0 <= class_id < class_count or not all(0 <= float(v) <= 1 for v in values[1:]):
            raise SystemExit(f"Invalid YOLO label line in {path}: {line}")
        found.append(class_id)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Output folder is not empty: {args.output}")

    labels = {p.stem: p for p in args.labels.rglob("*.txt")}
    pairs, seen, unlabelled, duplicates = [], set(), 0, 0
    for image in sorted(p for p in args.images.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES):
        if image.stem not in labels:
            unlabelled += 1
            continue
        # Identical files in two splits would inflate the test score.
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        pairs.append((image, labels[image.stem]))
    if len(pairs) < 10:
        raise SystemExit(f"Only {len(pairs)} labelled images found.")
    if len({image.stem for image, _ in pairs}) != len(pairs):
        raise SystemExit("Two images share a file name. Rename them so every name is unique.")

    random.Random(args.seed).shuffle(pairs)
    start, summary = 0, {}
    for index, (split, share) in enumerate(SPLITS):
        end = len(pairs) if index == len(SPLITS) - 1 else start + round(len(pairs) * share)
        counts: Counter = Counter()
        for folder in ("images", "labels"):
            (args.output / folder / split).mkdir(parents=True, exist_ok=True)
        for image, label in pairs[start:end]:
            counts.update(label_classes(label, len(args.names)))
            shutil.copy2(image, args.output / "images" / split / image.name)
            shutil.copy2(label, args.output / "labels" / split / label.name)
        summary[split] = {"images": end - start, "instances": {name: counts[i] for i, name in enumerate(args.names)}}
        start = end

    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(args.names))
    (args.output / "data.yaml").write_text(
        f"path: {args.output.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    report = {"seed": args.seed, "skipped_without_label": unlabelled, "skipped_exact_duplicates": duplicates, "splits": summary}
    (args.output / "split_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
