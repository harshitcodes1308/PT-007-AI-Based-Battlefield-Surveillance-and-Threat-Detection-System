"""Streamlit monitoring dashboard."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from behaviour import BehaviourConfig
from detection import MILITARY_CONFIDENCE, DetectionEngine
from event_store import EventStore
from threat import PRIORITY_LEVELS
from tracking import TRACKERS
from video_processor import AnalysisSettings, VideoProcessor

ROOT = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("SURVEIL_RUNTIME_DIR", ROOT / "runtime"))
DATA_DIR = Path(os.environ.get("SURVEIL_DATA_DIR", ROOT / "data"))
MODELS_DIR = ROOT / "models"
EVENT_DATABASE = DATA_DIR / "events.sqlite"
TITLE = "AI-Based Battlefield Surveillance and Threat Detection System"
GALLERY_LIMIT = 20


@st.cache_resource(show_spinner=False)
def load_engine(weights: tuple[str, ...], image_size: int, tile_size: int) -> DetectionEngine:
    engine = DetectionEngine(list(weights), image_size, tile_size)
    engine.load()
    return engine


def render_review_queue(store: EventStore) -> str | None:
    """Render durable history on every run, including application startup."""
    st.subheader("Operator review queue")
    a, b, c = st.columns(3)
    job = a.selectbox("Video job", ["All", *store.job_ids()], key="filter_job")
    status = b.selectbox("Review status", ["All", "pending", "confirmed", "dismissed", "acknowledged"], key="filter_status")
    priority = c.selectbox("Priority", ["All", *reversed(PRIORITY_LEVELS)], key="filter_priority")
    filters = [None if value == "All" else value for value in (job, status, priority)]
    records = store.list(*filters)
    if not records:
        st.info("No events match these filters.")
        return filters[0]

    table = pd.DataFrame(records)
    # Highest priority first, newest first within a priority.
    table["_rank"] = table["priority"].map({name: rank for rank, name in enumerate(PRIORITY_LEVELS)}).fillna(-1)
    table = table.sort_values(["_rank", "id"], ascending=False).drop(columns="_rank")
    visible = ["id", "priority", "category", "event_type", "object_class", "track_id",
               "video_timestamp_seconds", "review_status", "reasons", "job_id", "created_at"]
    selection = st.dataframe(table[visible], hide_index=True, width="stretch", on_select="rerun",
                             selection_mode="multi-row", key="event_table")
    chosen = table.iloc[[row for row in selection.selection.rows if row < len(table)]]
    st.caption("Select rows to view their snapshot and record a decision.")

    ids = [int(value) for value in chosen["id"]]
    buttons = st.columns(4)
    for column, (label, new_status) in zip(buttons, (("Confirm selected", "confirmed"), ("Dismiss selected", "dismissed"))):
        if column.button(label, disabled=not ids, key=f"set_{new_status}"):
            store.set_status(ids, new_status)
            st.rerun()
    pending = [int(value) for value in table.loc[table["review_status"] == "pending", "id"]]
    if buttons[2].button("Acknowledge all pending shown", disabled=not pending, key="ack_all"):
        store.acknowledge(pending)
        st.rerun()
    buttons[3].download_button("Download shown events", table[visible].to_csv(index=False).encode("utf-8"),
                               "event_history.csv", "text/csv", key="download_history")

    for _, event in chosen.head(3).iterrows():
        st.markdown(f"**Event {event['id']}** · {event['priority'] or 'unrated'} · {event['reasons'] or event['event_type']}")
        snapshot = event["snapshot_path"]
        if snapshot and (ROOT / snapshot).is_file():
            st.image(str(ROOT / snapshot), width="stretch")
        else:
            st.caption("No snapshot is stored for this event.")

    reviewed = [r for r in records if r["review_status"] in {"confirmed", "dismissed"}]
    if reviewed:
        confirmed = sum(r["review_status"] == "confirmed" for r in reviewed)
        st.metric("Operator-confirmed share of decided events", f"{confirmed / len(reviewed):.0%}",
                  help=f"{confirmed} confirmed out of {len(reviewed)} confirmed or dismissed events shown.")
    st.caption("Categories and priorities come from hand-set rules. They are not verified threats or identity claims.")
    return filters[0]


def render_snapshot_gallery(store: EventStore, root: Path, job_id: str | None = None) -> None:
    """Show event snapshots for the selected video job, newest first."""
    st.subheader("Event Snapshot Gallery")
    snapshot_events = [e for e in store.list(job_id) if e["snapshot_path"]]
    if not snapshot_events:
        st.info("No event snapshots available yet. Run an analysis to generate them.")
        return
    shown = snapshot_events[:GALLERY_LIMIT]
    if len(snapshot_events) > len(shown):
        st.caption(f"Showing the newest {len(shown)} of {len(snapshot_events)} snapshots. Filter by video job to narrow them.")
    columns = st.columns(2)
    for index, event in enumerate(shown):
        with columns[index % 2]:
            path = root / event["snapshot_path"]
            st.markdown(f"**#{event['id']} · {event['event_type'].replace('_', ' ').title()}**")
            st.caption(
                f"Class: {event['object_class']} · Track ID: {event['track_id']} · "
                f"Time: {event['video_timestamp_seconds']:.2f}s · Status: {event['review_status']}"
            )
            if path.is_file():
                try:
                    st.image(str(path), width="stretch")
                    st.download_button(f"Download snapshot #{event['id']}", path.read_bytes(), file_name=path.name,
                                       mime="image/jpeg", key=f"dl_snap_{event['id']}")
                except Exception as exc:
                    st.warning(f"Could not load snapshot #{event['id']}: {exc}")
            else:
                st.warning(f"Snapshot file not found: {event['snapshot_path']}")
            st.divider()
    st.caption("Snapshots are model-generated observations and require human review before any operational use.")


st.set_page_config(page_title="Battlefield Surveillance", page_icon="◉", layout="wide")
st.markdown("""<style>
  .stApp { background: #0b1117; color: #d9e4ec; }
  [data-testid='stMetric'] { background: #121e27; border: 1px solid #243845; border-radius: 8px; padding: 12px; }
  h1 { color: #5eead4; }
</style>""", unsafe_allow_html=True)
st.title(TITLE)
st.caption("Academic prototype for recorded or live video. A human operator makes every decision.")

store = EventStore(EVENT_DATABASE)
store.migrate_from(RUNTIME / "events.sqlite")

with st.sidebar:
    st.header("Mission controls")
    source_type = st.radio("Video source", ["Upload file", "Camera", "Network stream"])
    upload, live_source, max_seconds = None, None, None
    if source_type == "Upload file":
        upload = st.file_uploader("Footage", type=["mp4", "mov", "avi"])
    else:
        if source_type == "Camera":
            live_source = str(st.number_input("Camera index", 0, 10, 0))
        else:
            live_source = st.text_input("Stream address", placeholder="rtsp://host:554/stream").strip()
        max_seconds = st.slider("Session length (seconds)", 10, 600, 60, 10)

    with st.expander("Detection", expanded=True):
        extra = sorted(str(p.relative_to(ROOT)) for p in MODELS_DIR.glob("*.pt")) if MODELS_DIR.is_dir() else []
        weights = st.multiselect("Model weights", ["yolo11n.pt", *extra], default=["yolo11n.pt", *extra],
                                 help="Put extra trained weights, such as a military-object model, in models/.")
        if not extra:
            st.caption("The base model has no tank, soldier or firearm classes. Add trained weights to models/.")
        threshold = st.slider("Confidence threshold", 0.10, 0.95, 0.35, 0.05)
        military_confidence = st.slider("Military and weapon confidence", 0.10, 0.95, MILITARY_CONFIDENCE, 0.05,
                                        help="Stricter threshold for military and weapon labels. Higher means fewer false alarms and more misses.")
        image_size = st.select_slider("Inference size", [640, 960, 1280], 640)
        tiled = st.checkbox("Tiled inference for small objects (slower)")
        enhance = st.checkbox("Enhance contrast")
        denoise = st.checkbox("Reduce noise")
        tracker_name = st.selectbox("Tracker", list(TRACKERS), format_func={"motion": "Motion + appearance", "centroid": "Centroid (baseline)"}.get)

    with st.expander("Zone and tripwire", expanded=True):
        monitor_zone = st.checkbox("Restricted zone", value=True)
        zone_x = st.slider("Zone horizontal range (%)", 0, 100, (30, 70))
        zone_y = st.slider("Zone vertical range (%)", 0, 100, (25, 75))
        use_line = st.checkbox("Tripwire line")
        line_x = st.slider("Line ends, horizontal (%)", 0, 100, (10, 90), disabled=not use_line)
        line_y = st.slider("Line height (%)", 0, 100, 60, disabled=not use_line)

    with st.expander("Behaviour rules"):
        prolonged = st.slider("Prolonged presence after (seconds)", 1.0, 30.0, 5.0, 0.5)
        loiter = st.slider("Loitering after (seconds, 0 = off)", 0, 60, 10)
        rapid = st.slider("Rapid movement (object sizes per second, 0 = off)", 0.0, 10.0, 3.0, 0.5)
        group_size = st.slider("Group gathering size (0 = off)", 0, 15, 4)
        st.caption("Loitering and speed assume a steady camera.")

frame_slot = st.empty()
progress_slot = st.empty()
info_slot = st.empty()
alert_slot = st.empty()

ready = bool(upload) if source_type == "Upload file" else bool(live_source)
if not ready:
    frame_slot.info("Choose a video source in the sidebar to begin.")
elif st.button("Start analysis", type="primary", disabled=not weights):
    try:
        job_dir = RUNTIME / uuid.uuid4().hex
        job_dir.mkdir(parents=True, exist_ok=True)
        if upload:
            data = upload.getvalue()
            source = job_dir / f"upload{Path(upload.name).suffix.lower()}"
            source.write_bytes(data)
        else:
            source = live_source
            st.caption("Use the Stop button at the top right to end early. Partial results are saved.")
        with st.spinner("Loading models…"):
            paths = tuple(w if w == "yolo11n.pt" else str(ROOT / w) for w in weights)
            engine = load_engine(paths, image_size, 640 if tiled else 0)
        engine.military_confidence = military_confidence
        bar = progress_slot.progress(0, text="Preparing video…")
        recent: list[dict] = []

        def update(current, total, annotated, counts, raised):
            frame_slot.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Frame {current} · {engine.device.upper()}", width="stretch")
            if total:
                bar.progress(min(current / max(total, current), 1.0), text=f"Frame {current} of {total}")
            else:
                bar.progress(0, text=f"Live: {current} frames processed")
            info_slot.markdown("**In this frame:** " + (" · ".join(f"{n}: {c}" for n, c in sorted(counts.items())) or "nothing monitored"))
            if raised:
                recent[:0] = raised
                del recent[5:]
                alert_slot.table(pd.DataFrame(recent)[["timestamp_seconds", "priority", "category", "event_type", "object_class"]])

        settings = AnalysisSettings(
            confidence_threshold=threshold, monitor_zone=monitor_zone,
            zone=(zone_x[0] / 100, zone_y[0] / 100, zone_x[1] / 100, zone_y[1] / 100),
            line=(line_x[0] / 100, line_y / 100, line_x[1] / 100, line_y / 100) if use_line else None,
            tracker=tracker_name, enhance_contrast=enhance, denoise=denoise, max_seconds=max_seconds,
            behaviour=BehaviourConfig(prolonged_seconds=prolonged, loiter_seconds=loiter, rapid_speed=rapid, group_size=group_size),
        )
        result = VideoProcessor(engine).process(source, job_dir, settings, update, store, job_dir.name,
                                                snapshot_dir=DATA_DIR / "event_snapshots" / job_dir.name)
        bar.progress(1.0, text="Analysis complete")
        st.session_state["last_result"] = result
    except (RuntimeError, ValueError) as exc:
        st.error(str(exc))

result = st.session_state.get("last_result")
if result and result.annotated_video.is_file():
    st.subheader("Latest analysis")
    columns = st.columns(4)
    columns[0].metric("Frame-level detections", result.frame_level_detections)
    columns[1].metric("Tracked IDs", result.unique_tracked_objects)
    columns[2].metric("Events", result.event_count)
    columns[3].metric("Processing FPS", f"{result.processing_fps:.1f}", help=f"Source: {result.fps:.1f} FPS")
    st.caption("Events by priority: " + (" · ".join(f"{k}: {v}" for k, v in result.events_by_priority.items()) or "none"))
    if not result.browser_compatible:
        st.warning("H.264 was unavailable, so the browser may not preview the video. Download it instead.")
    st.video(result.annotated_video.read_bytes(), format="video/mp4")
    downloads = st.columns(3)
    downloads[0].download_button("Annotated video", result.annotated_video.read_bytes(), "annotated.mp4", "video/mp4")
    downloads[1].download_button("Detection CSV", result.csv_file.read_bytes(), "detections.csv", "text/csv")
    downloads[2].download_button("Event CSV", result.events_csv.read_bytes(), "events.csv", "text/csv")

selected_job_id = render_review_queue(store)
render_snapshot_gallery(store, ROOT, selected_job_id)
