# Datasets, training and paper evidence

Dataset pages were checked on 26 November 2026. Recheck licence and contents when you download.

## What was actually trained

The project's military model was fine-tuned on
[AMAD-5](https://www.kaggle.com/datasets/rupankarmajumdar/amad-5-aerial-military-asset-detection-dataset)
(CC BY 4.0) with [the Colab notebook](../notebooks/train_military.ipynb). Training stopped after 27 of 30
scheduled epochs. On the test split of 2,431 images: precision 0.854, recall 0.692, mAP50 0.759,
mAP50-95 0.570. Soldiers were weakest (recall 0.420). The dataset mixes aerial and ground-level images, and
the model produced false military labels on civilian road video.

The weights are not stored in Git. Place `military.pt` in `models/`.
The sections below were written before training and list other options.

## 1. Datasets

| Use | Dataset | What the page states | Cautions |
| --- | --- | --- | --- |
| Evaluation (required) | [VisDrone MOT valset](https://github.com/VisDrone/VisDrone-Dataset), Task 4, 1.48 GB | Drone video with boxes and track IDs | No licence text on the GitHub page. [A mirror](https://huggingface.co/datasets/Voxel51/visdrone-mot) gives two different CC licences, one non-commercial, and says AISKYEYE holds copyright. Use academically and cite. |
| Aerial fine-tuning | VisDrone DET (downloaded by Ultralytics on first training run) | 6,471 train, 548 val, 1,610 test-dev images | Same terms as above |
| Military objects | [Multi-Class UAV Military Object Detection](https://data.mendeley.com/datasets/9z7yrcrpjk/1), DOI 10.17632/9z7yrcrpjk.1 | CC BY 4.0; 7,985 images; tank, drone, people, soldier; YOLO format | Soldier images are partly synthetic (GTA5). Compiled partly from Roboflow and Kaggle sources. Includes augmentation. |
| Weapons (optional) | [OD-WeaponDetection](https://github.com/ari-dasci/OD-WeaponDetection) | Pistol and knife detection sets | Licence not confirmed; read its licence file first. No rifle class confirmed. Ground-level images are unlikely to transfer well to aerial views. |

A [12-class Kaggle military set](https://www.kaggle.com/datasets/rawsi18/military-assets-dataset-12-classes-yolo8-format)
may add vehicles and artillery, but its page could not be read, so its licence and classes are unverified.

Put downloads under `datasets/` (ignored by Git).

Citation for VisDrone: Zhu et al., "Detection and Tracking Meet Drones Challenge", IEEE TPAMI, vol. 44, no. 11.

## 2. Training

Train on a GPU (Google Colab or Kaggle). Make the upload kit on your Mac:

```bash
zip -r colab_kit.zip classes.py scripts yolo11n.pt
```

In Colab choose Runtime, Change runtime type, GPU. Upload `colab_kit.zip` and the dataset zip to
Google Drive, then run these cells. Saving inside Drive keeps results if the session ends.

```python
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/surveillance
%cd /content/drive/MyDrive/surveillance
!unzip -o -q ../colab_kit.zip
!pip install -q ultralytics
```

### Military model

Unzip the dataset to `/content/military_raw`. **Before training**, open its `data.yaml` or
`classes.txt` to get the class order, and view a few labelled images to confirm each ID.
The order below is an assumption.

```python
!python scripts/prepare_dataset.py --images /content/military_raw --labels /content/military_raw \
    --names tank drone people soldier --output /content/military
!python scripts/train.py --data /content/military/data.yaml --name military --epochs 80 --device 0
```

- If the download already has train, val and test folders, use those and write a `data.yaml` for them.
- The script removes only byte-identical images. Augmented copies or neighbouring video frames can
  still land in different splits and inflate scores. Check file names and group related images.
- If memory runs out, add `--batch 8`.

### Aerial model

```python
import pathlib, ultralytics
cfg = pathlib.Path(ultralytics.__file__).parent / "cfg/datasets/VisDrone.yaml"
!python scripts/train.py --data {cfg} --name visdrone --epochs 80 --device 0
```

Copy `models/military.pt` and `models/visdrone.pt` into `models/` on your Mac.
The dashboard lists them automatically.

If a session stops early, resume with:

```python
from ultralytics import YOLO
YOLO("runs/military/weights/last.pt").train(resume=True)
```

A resumed run does not execute the final test step. Run validation on the test split afterwards.

### Improving a weak model

Change one thing at a time and compare on **val**. Use test only for the final figure.

1. Look at `confusion_matrix.png` and per-class scores to find the weak class.
2. Fix wrong labels and add real images for that class.
3. Try `--imgsz 960` for small objects.
4. Try more epochs if val mAP is still rising in `results.png`.
5. Try `--weights yolo11s.pt` (larger and slower).

## 3. Evaluation on your Mac

Run all four, with `SEQ=datasets/VisDrone2019-MOT-val/sequences` and
`ANN=datasets/VisDrone2019-MOT-val/annotations` replaced by your paths:

```bash
python scripts/evaluate.py --frames SEQ --annotations ANN --output results/base_640
```

```bash
python scripts/evaluate.py --frames SEQ --annotations ANN --imgsz 1280 --output results/base_1280
```

```bash
python scripts/evaluate.py --frames SEQ --annotations ANN --tile 640 --output results/base_tiled
```

```bash
python scripts/evaluate.py --frames SEQ --annotations ANN --weights models/visdrone.pt --output results/visdrone_640
```

Each run scores both trackers. Keep the machine plugged in and idle so speeds are comparable.
Do not choose the confidence threshold by trying values on the data you report.

## 4. What to save for the paper

`datasets/`, `models/`, `runs/` and `results/` are not stored in Git. Back them up to Drive.

| Save | Where it comes from | Paper use |
| --- | --- | --- |
| Dataset name, link, DOI, licence, download date | You | Experimental setup |
| `split_summary.json` | prepare_dataset.py | Split and class counts table |
| `args.yaml`, `results.csv`, `results.png` | `runs/NAME/` | Training settings and curves |
| `test_metrics.json` | `runs/NAME_test/` | Detection results table |
| Confusion matrix and PR curve images | `runs/NAME_test/` | Figures |
| `best.pt` and `last.pt` | `runs/NAME/weights/` | Reproducibility |
| `metrics.json` and both CSV files | `results/*/` | Comparison tables for detection, tracking, speed |
| GPU type, training time, Mac model, library versions (`pip freeze`) | You | Setup |
| Screenshots: dashboard, event snapshot, review queue | App | Figures |
| Success and failure frames | Annotated videos | Discussion |
| Reviewed event CSV from each reviewer | Review queue | Alert review table |
| Git commit ID used for each experiment | `git rev-parse HEAD` | Reproducibility |

### Alert review study

1. Write the rule for "confirm" before looking at events, for example: the stated behaviour is visibly true in the clip.
2. Analyse several clips, then copy `data/events.sqlite` once for each reviewer, so each decides independently:

```bash
mkdir -p review_a && cp data/events.sqlite review_a/
```

```bash
SURVEIL_DATA_DIR=review_a streamlit run app.py
```

3. Review at least 100 events each, then download the event CSV.
4. Report the confirmed share per event type and how often reviewers agreed.

This measures whether raised alerts were correct. It does not measure missed events.

## 5. Claims to avoid

- Accuracy figures from a dataset do not show battlefield performance.
- The threat scores are hand-set and unvalidated.
- Do not claim weapon detection unless a weapon model was trained and tested.
- Report synthetic data use, and negative results such as a tracker that did not improve.
