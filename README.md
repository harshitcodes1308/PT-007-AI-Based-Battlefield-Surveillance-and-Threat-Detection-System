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
| Tracking | Motion + colour-appearance tracker, or the centroid baseline |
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

To train such a model, prepare a labelled dataset in Ultralytics format with a `data.yaml`, then run:

```bash
python scripts/train.py --data datasets/military/data.yaml --name military --epochs 80
```

Check each dataset's licence, and report test-split metrics for any model you use. Military and weapon labels need a separate, stricter confidence (default 0.60). When two models label the same object, the more confident label is kept, unless the military one reaches 0.75. These values are hand-set; the fine-tuned military model has produced false military detections on civilian road footage.

## Threat categorisation

Each behaviour is scored as object group score + behaviour score + context bonuses (inside zone, weapon beside person), capped at 100. Priority is `critical` from 75, `high` from 50, `medium` from 30, otherwise `low`. The values in [threat.py](threat.py) are project assumptions and have not been validated. Routine low-priority sightings raise no event.

## Evaluation

Download a VisDrone multi-object tracking split, then run for each sequence:

```bash
python scripts/evaluate.py --frames datasets/VisDrone/sequences/NAME --annotations datasets/VisDrone/annotations/NAME.txt --output results/NAME
```

Repeat with `--imgsz 1280` or `--tile 640` to compare settings. This is a project implementation with greedy matching over six classes (person, bicycle, car, truck, bus, motorcycle), not the official VisDrone toolkit, so do not compare its numbers with leaderboard results.

See [docs/TRAINING_AND_PAPER.md](docs/TRAINING_AND_PAPER.md) for datasets, training and what to record.

## Testing

```bash
python -m unittest tests/test_modules.py
```

```bash
python tests/smoke_test.py
```

The tests use synthetic data. They check behaviour of the code, not real-world accuracy.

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
scripts/             evaluate.py and train.py
tests/               Unit and smoke tests
```

## Known limitations

- Loitering and speed rules use image coordinates, so a moving drone camera distorts them.
- The motion + appearance tracker is not Deep SORT: it has no learned re-identification network or Kalman filter. IDs can still change.
- Whether it beats the centroid baseline must be measured; it is not assumed.
- Weapon association is box proximity and cannot show that a person is holding the item.
- On live sources, slow processing can cause lag or dropped frames, and the saved video may play at a different speed.
- The base model can miss small aerial objects.
- Busy scenes can produce many events.

## Academic note

This repository is an educational prototype for a college major project. Demonstrations so far use civilian aerial footage. Screenshots in `docs/images/` show the first version of the dashboard.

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
