<div align="center">

# PT-007

### AI-Based Battlefield Surveillance and Threat Detection System

**A college major project for object detection, tracking, behaviour analysis and rule-based threat categorisation of recorded or live video, with human review.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-11n-00FFFF?logo=yolo&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Video%20Pipeline-5C3EE8?logo=opencv&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Event%20History-003B57?logo=sqlite&logoColor=white)

> Academic proof of concept. Categories and priorities are hand-set rules for an operator to verify. The system does not establish hostility, estimate threat probability, control hardware, or act on its own.

</div>

---

## What it does

| Capability | Implementation |
| --- | --- |
| Input | Uploaded MP4/MOV/AVI, local camera, or network stream (RTSP, HTTP) |
| Preprocessing | Optional CLAHE contrast enhancement and noise reduction |
| Detection | YOLO11n, optional extra weights, larger inference size, tiled inference |
| Tracking | Motion + colour-appearance tracker (our simpler stand-in for Deep SORT), or a centroid baseline |
| Behaviour | Zone entry, prolonged presence, tripwire crossing, loitering, rapid movement, group gathering, weapon beside a person |
| Categorisation | `routine`, `suspicious_activity`, `intrusion`, `military_presence`, `armed_threat_indicator` |
| Priority | `low`, `medium`, `high`, `critical`, with written reasons |
| Review | Confirm, dismiss or acknowledge; event snapshots; SQLite history |
| Export | Annotated MP4, detection CSV, event CSV |
| Event snapshots | Annotated frames saved per event and shown in a gallery |
| Evaluation | Precision, recall, AP, MOTA, MOTP, ID switches and speed on VisDrone annotations |

```mermaid
flowchart LR
    A[File, camera or stream] --> B[Preprocessing]
    B --> C[YOLO detection]
    C --> D[Tracking]
    D --> E[Behaviour rules]
    E --> F[Threat categorisation]
    F --> G[(SQLite and snapshots)]
    G --> H[Operator review]
```

## Screenshots

| | |
| --- | --- |
| ![Analyse view](docs/images/dashboard-analyse.png) | ![Review view](docs/images/dashboard-review.png) |
| Analyse: live frame, counts and latest alerts | Review: confirm or dismiss events with snapshot and reasons |
| ![Snapshots view](docs/images/dashboard-snapshots.png) | ![Annotated frame](docs/images/annotated-frame.png) |
| Snapshots gallery | Annotated frame with zone, tripwire, IDs and priority |

The test clips are civilian footage derived from VisDrone.

## Architecture

![Architecture](docs/images/architecture.png)

## Event snapshot gallery

Each new stored event saves its annotated frame under `data/event_snapshots/<job_id>/`. The dashboard shows the
newest snapshots for the selected video job, with details and per-image download. They survive restarts. A snapshot
is a model-generated observation that needs human review.

## Setup and run

Developed and tested with Python 3.14, Ultralytics 8.4, OpenCV 5.0 and Streamlit 1.66.

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

Camera access on macOS requires allowing the terminal under System Settings, Privacy & Security, Camera.

The dashboard has three views: **Analyse** (run a video, camera or stream, with a Stop button that keeps partial
results), **Review** (confirm or dismiss events, with snapshots) and **Snapshots** (gallery). The flat dark theme is set
in `.streamlit/config.toml`.

## Which objects can be detected

The bundled `yolo11n.pt` is pretrained on COCO. With it the system monitors people, road vehicles, trains, aircraft, boats, knives and bags.

It has **no tank, military vehicle, soldier or firearm classes**. Those require trained weights placed in `models/`; the dashboard picks them up automatically. Labels are mapped to groups in [classes.py](classes.py).

### The military model we trained

We fine-tuned YOLO11n on [AMAD-5](https://www.kaggle.com/datasets/rupankarmajumdar/amad-5-aerial-military-asset-detection-dataset)
(CC BY 4.0; classes `military_tank`, `military_vehicle`, `civilian`, `soldier`, `civilian_vehicle`) on a Tesla T4 in Google Colab,
using the notebook in [notebooks/train_military.ipynb](notebooks/train_military.ipynb). Training was scheduled for **30 epochs** (batch 16,
input 640, MuSGD optimiser chosen automatically, seed 0) but the free Colab session was interrupted during epoch 28, so we kept the
best checkpoint, **epoch 27**, after about 3.9 hours. The weights (`military.pt`) are not stored in Git: put your copy in `models/`.

Results on the AMAD-5 **test split** (2,431 images, 3,622 boxes):

| Class | Boxes | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- |
| Military tank | 818 | 0.795 | 0.845 | 0.842 | 0.545 |
| Military vehicle | 858 | 0.863 | 0.592 | 0.720 | 0.481 |
| Civilian | 64 | 0.708 | 0.609 | 0.721 | 0.538 |
| Soldier | 634 | 0.911 | 0.420 | 0.523 | 0.353 |
| Civilian vehicle | 1,248 | 0.992 | 0.995 | 0.989 | 0.931 |
| **All classes** | 3,622 | **0.854** | **0.692** | **0.759** | **0.570** |

Soldiers are the weakest class. Civilian vehicles score highest, but the test pictures of them are mostly easy close-up photos; without that
class mAP50 is 0.702. AMAD-5 mixes drone and ground photographs and contains augmented images, so these numbers describe that dataset, not field footage.

![Training curves](docs/images/training-curves.png)
![Confusion matrix](docs/images/confusion-matrix.png)

### False military labels, and the fix

Run alone on civilian road video, the fine-tuned model labelled ordinary cars as military (54.9% of detections on a highway clip, 59.5% at a junction).
Our first rule for combining it with the general model made this worse (22.9% and 44.5%). The current rule gives military labels a stricter
threshold and lets them override a general label only at high confidence, which brought the shares down to **1.6% and 1.0%**, at some cost in recall
(tank recall 0.85 to 0.69 at a 0.60 threshold). The values 0.60 and 0.75 are hand-set and were checked on the same recordings, so they are not independently validated.

### Training another model

To train your own, prepare a labelled dataset in Ultralytics format with a `data.yaml`, then run:

```bash
python scripts/train.py --data datasets/military/data.yaml --name military --epochs 30
```

Check each dataset's licence, and report test-split metrics for any model you use. Military and weapon labels need a separate, stricter confidence (default 0.60). When two models label the same object, the more confident label is kept, unless the military one reaches 0.75. These values are hand-set; the fine-tuned military model has produced false military detections on civilian road footage.

## Tracking

Deep SORT adds a learned re-identification network and a Kalman filter. We did not use it. Our `MotionAppearanceTracker` borrows the same idea of
combining motion and appearance, but with a constant-velocity prediction, a hue and saturation colour histogram and greedy matching. It keeps a lost
track for 45 frames; the centroid baseline keeps one for 20. IDs are labels inside one video only. On a 450-frame clip the motion + appearance tracker
produced fewer IDs than the centroid tracker (41 against 52 with both models), but without tracking ground truth we cannot say whether that means better tracking.

## Behaviour rules

A rule applies only after a track has been seen in five frames, except line crossing, and fires at most once per track.

| Rule | Default |
| --- | --- |
| Zone entry | Foot point inside the marked rectangle |
| Prolonged presence | Inside the zone for 5 s |
| Line crossing | Path crosses the tripwire |
| Loitering | Stays within 1.5 box sizes for 10 s |
| Rapid movement | 3 box sizes per second |
| Group gathering | 4 people within 1.5 body heights |
| Weapon carried | A weapon box on or beside a person |

## Threat categorisation

Each behaviour is scored as object group score + behaviour score + context bonuses (inside zone, weapon beside person), capped at 100. Priority is `critical` from 75, `high` from 50, `medium` from 30, otherwise `low`. The values in [threat.py](threat.py) are project assumptions and have not been validated. Routine low-priority sightings raise no event.

## Evaluation

Download a VisDrone multi-object tracking split, then run for each sequence:

```bash
python scripts/evaluate.py --frames datasets/VisDrone/sequences/NAME --annotations datasets/VisDrone/annotations/NAME.txt --output results/NAME
```

Repeat with `--imgsz 1280` or `--tile 640` to compare settings. This is a project implementation with greedy matching over six classes (person, bicycle, car, truck, bus, motorcycle), not the official VisDrone toolkit, so do not compare its numbers with leaderboard results.

See [docs/TRAINING_AND_PAPER.md](docs/TRAINING_AND_PAPER.md) for datasets, training and what to record.

## Speed

Measured on an Apple M4 laptop with MPS, a 450-frame 1344 x 756 clip at 30 FPS, median of three runs:

| Detector | Tracker | Frames per second |
| --- | --- | --- |
| General | Centroid | 30.3 |
| General | Motion + appearance | 29.5 |
| Both | Centroid | 18.9 |
| Both | Motion + appearance | 19.5 |

## Testing

```bash
python -m unittest tests/test_modules.py
```

```bash
python tests/smoke_test.py
```

```bash
python tests/test_snapshot_gallery.py
```

There are 17 unit tests, one end-to-end smoke test and 7 snapshot gallery tests, all on synthetic data. They check the behaviour of the code, not real-world accuracy.

## Project structure

```text
app.py               Streamlit dashboard
video_source.py      File, camera, stream input and preprocessing
detection.py         YOLO adapter, tiling, duplicate suppression
classes.py           Label-to-group vocabulary
tracking.py          Centroid and motion + appearance trackers
zone_monitor.py      Zone and tripwire geometry
behaviour.py         Behaviour rules
threat.py            Threat categorisation and priority
video_processor.py   Pipeline and exports
event_store.py       SQLite persistence and review states
evaluation.py        Detection and tracking metrics
scripts/             train.py, prepare_dataset.py, evaluate.py
notebooks/           Colab training notebook
docs/                Screenshots and the training guide
tests/               Unit, smoke and snapshot gallery tests
```

## Known limitations

- Loitering and speed rules use image coordinates, so a moving drone camera distorts them.
- The motion + appearance tracker is not Deep SORT: it has no learned re-identification network or Kalman filter. IDs can still change.
- Weapon association is box proximity and cannot show that a person is holding the item. No weapon detector was trained; the only weapon class in the general model is the knife, and the weapon rule was tested only on synthetic input.
- The military model was trained for 27 of 30 scheduled epochs. Soldier recall is 0.420, and recall on real military drone footage is unknown.
- Tracking accuracy and identity switches were not measured.
- Alert scores and priorities are hand-set and no user study has validated them.
- On live sources, slow processing can cause lag or dropped frames, and the saved video may play at a different speed.
- The base model can miss small aerial objects.
- Busy scenes can produce many events.

## Academic note

This repository is an educational prototype for a college major project. Demonstrations so far use civilian aerial footage. Screenshots in `docs/images/` show the current dashboard. A research paper has been written from this project but is not part of the repository.

## Contributors

Developed as a B.Tech major project at **IILM University, Greater Noida**.

Team: Harshit Singh, Aryan Kumar Dubey, Anushree Singh and Hiya.  
Guide: Dr. Kirti Shukla, School of Computer Science and Engineering.

## License

Add the license selected by the project team before public distribution. Ultralytics and all third-party packages remain subject to their own licenses.

---

<div align="center">

**PT-007 turns video into structured evidence for human review.**

</div>
