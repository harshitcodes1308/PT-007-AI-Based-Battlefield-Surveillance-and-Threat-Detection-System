"""Streamlit dashboard: analyse a video, then review the events it raised."""

from __future__ import annotations

import html
import os
import time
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
from video_processor import AnalysisSettings, VideoProcessor, summarise_output

ROOT = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("SURVEIL_RUNTIME_DIR", ROOT / "runtime"))
DATA_DIR = Path(os.environ.get("SURVEIL_DATA_DIR", ROOT / "data"))
MODELS_DIR = ROOT / "models"
EVENT_DATABASE = DATA_DIR / "events.sqlite"
TITLE = "AI-Based Battlefield Surveillance and Threat Detection System"
GALLERY_LIMIT = 24
VIEWS = ("Analyse", "Review", "Snapshots")
STATUSES = ("pending", "confirmed", "dismissed", "acknowledged")
MUTED = "#8B93A1"
PRIORITY_COLOURS = {"critical": "#F0605D", "high": "#F29B4B", "medium": "#E7C65A", "low": MUTED}

STYLE = """
<style>
  #MainMenu, footer { visibility: hidden; }
  header[data-testid="stHeader"] { background: transparent; }
  .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; }
  .app-title { font-size: 1.3rem; font-weight: 600; line-height: 1.3; }
  .app-note { color: #8B93A1; font-size: 0.85rem; margin: 0.2rem 0 1.2rem; }
  [data-testid="stMetric"] { border: 1px solid #2A2F37; border-radius: 4px; padding: 0.65rem 0.85rem; }
  [data-testid="stMetricLabel"] p { color: #8B93A1; font-size: 0.8rem; }
  [data-testid="stMetricValue"] { font-size: 1.45rem; }
  h3 { font-size: 1rem !important; font-weight: 600 !important; }
</style>
"""


@st.cache_resource(show_spinner=False)
def load_engine(weights: tuple[str, ...], image_size: int, tile_size: int) -> DetectionEngine:
    engine = DetectionEngine(list(weights), image_size, tile_size)
    engine.load()
    return engine


def pretty(value) -> str:
    return str(value).replace("_", " ").capitalize() if value else ""


def tag(priority: str) -> str:
    """Priority as flat coloured text."""
    colour = PRIORITY_COLOURS.get(priority, MUTED)
    return f'<span style="color:{colour};font-weight:600">{html.escape(pretty(priority) or "Unrated")}</span>'


def request_run() -> None:
    """Button callback: runs before the page reruns, so the view can be switched safely."""
    st.session_state["run_requested"] = True
    st.session_state["view"] = "Analyse"


def job_labels(store: EventStore) -> dict[str, str]:
    counts: dict[str, int] = {}
    dates: dict[str, str] = {}
    for event in store.list():  # newest first
        counts[event["job_id"]] = counts.get(event["job_id"], 0) + 1
        dates.setdefault(event["job_id"], event["created_at"][:10])
    return {job: f"{job[:6]} · {counts[job]} events · {dates[job]}" for job in store.job_ids()}


# ---------------------------------------------------------------- analyse

def render_latest(job: dict) -> None:
    folder = Path(job["dir"])
    if job["state"] == "running":
        # The run was cut short (Stop button or a changed setting). The interrupted run is still
        # closing its files, so wait for them instead of reading half-written output.
        with st.spinner("Saving partial results"):
            deadline = time.time() + 10
            while not (folder / "detections.csv").is_file() and time.time() < deadline:
                time.sleep(0.2)
        job["state"] = "stopped"
    metrics = job.get("metrics") or summarise_output(folder)
    video, detections, events = folder / "annotated.mp4", folder / "detections.csv", folder / "events.csv"
    if job["state"] == "stopped":
        st.info("This run ended early. The partial results below were saved.")
    columns = st.columns(4)
    columns[0].metric("Detections", f"{metrics['detections']:,}", help="Frame-level boxes, not unique objects.")
    columns[1].metric("Tracked objects", metrics.get("tracked", 0))
    columns[2].metric("Events", metrics["events"])
    columns[3].metric("Speed", f"{metrics['fps']:.1f} FPS" if metrics.get("fps") else "n/a",
                      help=f"Source video: {metrics['source_fps']:.1f} FPS" if metrics.get("source_fps") else None)
    if metrics["by_priority"]:
        st.caption("Events by priority: " + " · ".join(
            f"{p} {metrics['by_priority'][p]}" for p in reversed(PRIORITY_LEVELS) if p in metrics["by_priority"]))
    if job.get("compatible") is False:
        st.warning("H.264 was unavailable, so the browser may not preview this video. Download it instead.")
    if video.is_file() and video.stat().st_size:
        st.video(video.read_bytes(), format="video/mp4")
        downloads = st.columns(3)
        downloads[0].download_button("Annotated video", video.read_bytes(), "annotated.mp4", "video/mp4", width="stretch")
        if detections.is_file():
            downloads[1].download_button("Detections CSV", detections.read_bytes(), "detections.csv", "text/csv", width="stretch")
        if events.is_file():
            downloads[2].download_button("Events CSV", events.read_bytes(), "events.csv", "text/csv", width="stretch")


def run_analysis(store: EventStore, source_kind: str, upload, live_source, weights, settings: AnalysisSettings,
                 military_confidence: float, image_size: int, tiled: bool) -> None:
    job_dir = RUNTIME / uuid.uuid4().hex
    job_dir.mkdir(parents=True, exist_ok=True)
    job = {"dir": str(job_dir), "state": "running", "live": source_kind != "File"}
    st.session_state["job"] = job
    try:
        if upload:
            source = job_dir / f"upload{Path(upload.name).suffix.lower()}"
            source.write_bytes(upload.getvalue())
        else:
            source = live_source
        with st.spinner("Loading models"):
            paths = tuple(w if w == "yolo11n.pt" else str(ROOT / w) for w in weights)
            engine = load_engine(paths, image_size, 640 if tiled else 0)
        engine.military_confidence = military_confidence

        top, stop = st.columns([6, 1])
        status = top.empty()
        # Any click reruns the page, which ends this run. The partial results are then shown.
        stop.button("Stop", key="stop_run", width="stretch")
        bar = st.progress(0.0, text="Starting")
        left, right = st.columns([5, 2])
        frame_slot = left.empty()
        right.caption("In this frame")
        counts_slot = right.empty()
        right.caption("Latest alerts")
        alerts_slot = right.empty()
        status.caption("Live sources end at the session length. Stop ends the run earlier and keeps what was processed." if job["live"]
                       else "Processing the uploaded video. Stop ends the run earlier and keeps what was processed.")
        recent: list[dict] = []

        def update(current, total, annotated, counts, raised):
            frame_slot.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Frame {current} on {engine.device.upper()}", width="stretch")
            if total:
                bar.progress(min(current / max(total, current), 1.0), text=f"Frame {current} of {total}")
            else:
                bar.progress(0.0, text=f"Live: {current} frames")
            counts_slot.markdown("  \n".join(f"{name}: {count}" for name, count in sorted(counts.items())) or "Nothing monitored")
            if raised:
                recent[:0] = raised
                del recent[8:]
                alerts_slot.markdown("".join(
                    f'<div style="margin-bottom:0.55rem;line-height:1.3">'
                    f'<span style="color:{MUTED}">{e["timestamp_seconds"]:.1f} s</span> &nbsp;{tag(e["priority"])}<br>'
                    f'<span style="font-size:0.85rem">{html.escape(pretty(e["event_type"]))} · {html.escape(pretty(e["object_class"]).lower())}</span></div>'
                    for e in recent[:6]), unsafe_allow_html=True)

        result = VideoProcessor(engine).process(source, job_dir, settings, update, store, job_dir.name,
                                                snapshot_dir=DATA_DIR / "event_snapshots" / job_dir.name)
        job.update(state="done", compatible=result.browser_compatible, metrics={
            "detections": result.frame_level_detections, "tracked": result.unique_tracked_objects,
            "events": result.event_count, "by_priority": result.events_by_priority,
            "fps": result.processing_fps, "source_fps": result.fps})
        bar.progress(1.0, text="Done")
        status.empty()
        st.rerun()  # redraw as the finished summary, without the live widgets
    except (RuntimeError, ValueError) as exc:
        job["state"] = "failed"
        st.error(str(exc))


def render_analyse(store: EventStore, **run) -> None:
    if st.session_state.pop("run_requested", False):
        run_analysis(store, **run)
        return
    job = st.session_state.get("job")
    if job and job["state"] != "failed" and Path(job["dir"]).is_dir():
        render_latest(job)
    else:
        with st.container(border=True):
            st.markdown("**No analysis yet**")
            st.caption("Choose a video source in the sidebar and press Start analysis. "
                       "Detected objects, tracks and alerts appear here as the video plays.")


# ----------------------------------------------------------------- review

def render_review(store: EventStore, job_id: str | None) -> None:
    everything = store.list(job_id)
    if not everything:
        with st.container(border=True):
            st.markdown("**No events yet**")
            st.caption("Events appear here after an analysis raises them.")
        return

    counts = {status: sum(e["review_status"] == status for e in everything) for status in STATUSES}
    urgent = sum(e["review_status"] == "pending" and e["priority"] in ("high", "critical") for e in everything)
    summary = st.columns(4)
    summary[0].metric("Pending", counts["pending"])
    summary[1].metric("High or critical pending", urgent)
    summary[2].metric("Confirmed", counts["confirmed"])
    summary[3].metric("Dismissed", counts["dismissed"])

    status_filter, priority_filter, _ = st.columns([1, 1, 2])
    status = status_filter.selectbox("Status", [None, *STATUSES], format_func=lambda v: "All statuses" if v is None else pretty(v),
                                     label_visibility="collapsed", key="filter_status")
    priority = priority_filter.selectbox("Priority", [None, *reversed(PRIORITY_LEVELS)],
                                         format_func=lambda v: "All priorities" if v is None else pretty(v),
                                         label_visibility="collapsed", key="filter_priority")
    records = store.list(job_id, status, priority)
    if not records:
        st.caption("No events match these filters.")
        return

    table = pd.DataFrame(records)
    # Highest priority first, newest first within a priority.
    table["_rank"] = table["priority"].map({name: rank for rank, name in enumerate(PRIORITY_LEVELS)}).fillna(-1)
    table = table.sort_values(["_rank", "id"], ascending=False).drop(columns="_rank").reset_index(drop=True)
    display = table[["id", "priority", "event_type", "object_class", "track_id", "video_timestamp_seconds", "review_status", "reasons"]].copy()
    display["priority"] = display["priority"].map(lambda v: pretty(v) or "Unrated")
    for column in ("event_type", "object_class", "review_status"):
        display[column] = display[column].map(pretty)
    display.columns = ["ID", "Priority", "Event", "Object", "Track", "Time", "Status", "Reasons"]
    styled = display.style.map(lambda v: f"color: {PRIORITY_COLOURS.get(str(v).lower(), MUTED)}; font-weight: 600", subset=["Priority"])

    version = st.session_state.setdefault("table_version", 0)  # a new key clears the row selection
    selection = st.dataframe(
        styled, hide_index=True, width="stretch", height=min(38 + 35 * len(display), 420),
        on_select="rerun", selection_mode="multi-row", key=f"event_table_{version}",
        column_config={"ID": st.column_config.NumberColumn(width="small"), "Track": st.column_config.NumberColumn(width="small"),
                       "Time": st.column_config.NumberColumn(format="%.1f s", width="small"),
                       "Reasons": st.column_config.TextColumn(width="large")})
    chosen = table.iloc[[row for row in selection.selection.rows if row < len(table)]]
    ids = [int(value) for value in chosen["id"]]
    pending = [int(value) for value in table.loc[table["review_status"] == "pending", "id"]]

    actions = st.columns([1, 1, 1.15, 1, 0.6])
    for column, (label, new_status) in zip(actions[:2], (("Confirm", "confirmed"), ("Dismiss", "dismissed"))):
        if column.button(f"{label} selected", disabled=not ids, width="stretch", key=f"set_{new_status}"):
            store.set_status(ids, new_status)
            st.session_state["table_version"] = version + 1
            st.rerun()
    if actions[2].button("Acknowledge pending", disabled=not pending, width="stretch", key="ack_all",
                         help="Marks every pending event in the table as acknowledged."):
        store.acknowledge(pending)
        st.session_state["table_version"] = version + 1
        st.rerun()
    actions[3].download_button("Download CSV", display.to_csv(index=False).encode("utf-8"),
                               "event_history.csv", "text/csv", width="stretch", key="download_history")
    if not ids:
        st.caption("Select rows in the table to see the snapshot and record a decision.")

    for _, event in chosen.head(3).iterrows():
        with st.container(border=True):
            picture, text = st.columns([3, 2])
            path = ROOT / event["snapshot_path"] if event["snapshot_path"] else None
            if path and path.is_file():
                picture.image(str(path), width="stretch")
            else:
                picture.caption("No snapshot stored for this event.")
            text.markdown(
                f"{tag(event['priority'])} &nbsp; **{html.escape(pretty(event['event_type']))}**  \n"
                f"{html.escape(pretty(event['object_class']))} · track {event['track_id']} · {event['video_timestamp_seconds']:.1f} s  \n"
                f"Status: {html.escape(pretty(event['review_status']))}  \n\n"
                f"{html.escape(event['reasons'] or 'No reasons recorded.')}", unsafe_allow_html=True)
    if len(chosen) > 3:
        st.caption(f"Showing 3 of {len(chosen)} selected events. Decisions apply to all {len(chosen)}.")

    decided = counts["confirmed"] + counts["dismissed"]
    if decided:
        st.caption(f"Operator decisions so far: {counts['confirmed']} confirmed, {counts['dismissed']} dismissed "
                   f"({counts['confirmed'] / decided:.0%} confirmed).")
    st.caption("Categories and priorities come from hand-set rules. They are not verified threats or identity claims.")


# -------------------------------------------------------------- snapshots

def render_snapshots(store: EventStore, job_id: str | None) -> None:
    events = [e for e in store.list(job_id) if e["snapshot_path"]]
    if not events:
        with st.container(border=True):
            st.markdown("**No snapshots yet**")
            st.caption("Each new event saves the annotated frame that raised it.")
        return
    if len(events) > GALLERY_LIMIT:
        st.caption(f"Showing the newest {GALLERY_LIMIT} of {len(events)} snapshots. Choose a video above to narrow them.")
    columns = st.columns(3)
    for index, event in enumerate(events[:GALLERY_LIMIT]):
        with columns[index % 3]:
            path = ROOT / event["snapshot_path"]
            if path.is_file():
                st.image(str(path), width="stretch")
                st.caption(f"#{event['id']} · {pretty(event['event_type'])} · {pretty(event['object_class'])} · "
                           f"{event['video_timestamp_seconds']:.1f} s · {pretty(event['review_status'])}")
                st.download_button("Download", path.read_bytes(), file_name=path.name, mime="image/jpeg",
                                   key=f"dl_snap_{event['id']}", width="stretch")
            else:
                st.caption(f"#{event['id']}: file not found ({event['snapshot_path']})")
    st.caption("Snapshots are model-generated observations and need human review before any operational use.")


# ------------------------------------------------------------------- page

st.set_page_config(page_title="Surveillance review", page_icon="◉", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(f'<div class="app-title">{TITLE}</div>'
            '<div class="app-note">Academic prototype for recorded or live video. A human operator makes every decision.</div>',
            unsafe_allow_html=True)

store = EventStore(EVENT_DATABASE)
store.migrate_from(RUNTIME / "events.sqlite")

with st.sidebar:
    st.markdown("### Source")
    source_kind = st.radio("Source", ["File", "Camera", "Stream"], horizontal=True, label_visibility="collapsed")
    upload, live_source, max_seconds = None, None, None
    if source_kind == "File":
        upload = st.file_uploader("Video file", type=["mp4", "mov", "avi"], label_visibility="collapsed")
    else:
        if source_kind == "Camera":
            live_source = str(st.number_input("Camera index", 0, 10, 0))
        else:
            live_source = st.text_input("Stream address", placeholder="rtsp://host:554/stream").strip()
        max_seconds = st.slider("Session length (seconds)", 10, 600, 60, 10)
    ready = bool(upload) if source_kind == "File" else bool(live_source)

    extra = sorted(str(p.relative_to(ROOT)) for p in MODELS_DIR.glob("*.pt")) if MODELS_DIR.is_dir() else []
    with st.expander("Detection"):
        weights = st.multiselect("Model weights", ["yolo11n.pt", *extra], default=["yolo11n.pt", *extra],
                                 help="Put extra trained weights, such as a military-object model, in the models folder.")
        if not extra:
            st.caption("Only the base model is installed. It has no tank, soldier or firearm classes.")
        threshold = st.slider("Confidence", 0.10, 0.95, 0.35, 0.05)
        military_confidence = st.slider("Military and weapon confidence", 0.10, 0.95, MILITARY_CONFIDENCE, 0.05,
                                        help="Stricter threshold for military and weapon labels. Higher means fewer false alarms and more misses.")
        image_size = st.select_slider("Inference size", [640, 960, 1280], 640)
        tiled = st.checkbox("Tiled inference for small objects (slower)")
        enhance = st.checkbox("Enhance contrast")
        denoise = st.checkbox("Reduce noise")
        tracker_name = st.selectbox("Tracker", list(TRACKERS), format_func={"motion": "Motion and appearance", "centroid": "Centroid (baseline)"}.get)

    with st.expander("Zone and tripwire"):
        monitor_zone = st.checkbox("Restricted zone", value=True)
        zone_x = st.slider("Zone left to right (%)", 0, 100, (30, 70))
        zone_y = st.slider("Zone top to bottom (%)", 0, 100, (25, 75))
        use_line = st.checkbox("Tripwire line")
        line_x = st.slider("Line left to right (%)", 0, 100, (10, 90), disabled=not use_line)
        line_y = st.slider("Line height (%)", 0, 100, 60, disabled=not use_line)

    with st.expander("Behaviour rules"):
        prolonged = st.slider("Prolonged presence after (s)", 1.0, 30.0, 5.0, 0.5)
        loiter = st.slider("Loitering after (s, 0 = off)", 0, 60, 10)
        rapid = st.slider("Rapid movement (box sizes per s, 0 = off)", 0.0, 10.0, 3.0, 0.5)
        group_size = st.slider("Group size (0 = off)", 0, 15, 4)
        st.caption("Loitering and speed rules assume a steady camera.")

    st.button("Start analysis", type="primary", width="stretch", disabled=not (ready and weights), on_click=request_run)
    if not ready:
        st.caption("Add a video, camera or stream address to begin.")

settings = AnalysisSettings(
    confidence_threshold=threshold, monitor_zone=monitor_zone,
    zone=(zone_x[0] / 100, zone_y[0] / 100, zone_x[1] / 100, zone_y[1] / 100),
    line=(line_x[0] / 100, line_y / 100, line_x[1] / 100, line_y / 100) if use_line else None,
    tracker=tracker_name, enhance_contrast=enhance, denoise=denoise, max_seconds=max_seconds,
    behaviour=BehaviourConfig(prolonged_seconds=prolonged, loiter_seconds=loiter, rapid_speed=rapid, group_size=group_size),
)

labels = job_labels(store)
st.session_state.setdefault("view", "Analyse")
left, right = st.columns([3, 2])
view = left.segmented_control("View", VIEWS, key="view", label_visibility="collapsed") or "Analyse"
job_id = right.selectbox("Video", [None, *labels], format_func=lambda v: "All videos" if v is None else labels[v],
                         label_visibility="collapsed", key="job_filter")
st.write("")

if view == "Analyse":
    render_analyse(store, source_kind=source_kind, upload=upload, live_source=live_source, weights=weights,
                   settings=settings, military_confidence=military_confidence, image_size=image_size, tiled=tiled)
elif view == "Review":
    render_review(store, job_id)
else:
    render_snapshots(store, job_id)
