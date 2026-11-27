"""Fine-tune YOLO11n on a labelled dataset and install the result in models/.

Example:
  python scripts/train.py --data <dataset/data.yaml> --name military --epochs 80
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classes import group_for


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="Ultralytics dataset YAML (train, val, names)")
    parser.add_argument("--name", required=True, help="Output model name, for example military")
    parser.add_argument("--weights", default=str(ROOT / "yolo11n.pt"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", help="cpu, mps, or a CUDA index such as 0")
    args = parser.parse_args()

    import torch
    import ultralytics
    import yaml
    from ultralytics import YOLO

    names = yaml.safe_load(args.data.read_text())["names"]
    names = list(names.values()) if isinstance(names, dict) else names
    unknown = [name for name in names if group_for(str(name)) is None]
    if unknown:
        raise SystemExit(f"Add these dataset labels to LABEL_GROUPS in classes.py first: {unknown}")

    device = args.device or ("0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = YOLO(args.weights)
    model.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=device, project=str(ROOT / "runs"), name=args.name, seed=0)
    destination = ROOT / "models" / f"{args.name}.pt"
    destination.parent.mkdir(exist_ok=True)
    shutil.copy2(model.trainer.best, destination)

    test = YOLO(str(destination))
    split = "test" if yaml.safe_load(args.data.read_text()).get("test") else "val"
    metrics = test.val(data=str(args.data.resolve()), split=split, imgsz=args.imgsz, device=device,
                       project=str(ROOT / "runs"), name=f"{args.name}_{split}")
    record = {
        "data": str(args.data), "base_weights": Path(args.weights).name, "epochs": args.epochs, "imgsz": args.imgsz,
        "batch": args.batch, "device": device, "seed": 0, "split": split,
        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
        "per_class_map50_95": {test.names[int(c)]: float(metrics.box.maps[int(c)]) for c in metrics.box.ap_class_index},
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
    }
    (Path(metrics.save_dir) / "test_metrics.json").write_text(json.dumps(record, indent=2))
    print(f"\nSaved {destination}")
    print(f"{split} split: precision {metrics.box.mp:.4f}, recall {metrics.box.mr:.4f}, "
          f"mAP50 {metrics.box.map50:.4f}, mAP50-95 {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
