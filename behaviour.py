"""Behaviour analysis over tracked objects. Rules are explicit and inspectable."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import hypot

from classes import PEOPLE_GROUPS
from detection import Detection, weapon_near
from zone_monitor import crosses_line, inside_bounds


@dataclass
class BehaviourConfig:
    zone: tuple[int, int, int, int] | None = None  # pixel bounds
    line: tuple[tuple[float, float], tuple[float, float]] | None = None  # pixel points
    prolonged_seconds: float = 5.0
    loiter_seconds: float = 10.0  # 0 disables
    loiter_radius: float = 1.5  # multiples of the object's larger side
    rapid_speed: float = 3.0  # object sizes per second; 0 disables
    group_size: int = 4  # people close together; 0 disables
    group_distance: float = 1.5  # multiples of the average person height
    min_track_frames: int = 5  # ignore brief, likely spurious tracks
    forget_seconds: float = 3.0


@dataclass(frozen=True)
class Observation:
    """A behaviour that was observed for one tracked object."""

    behaviour: str
    detection: Detection
    in_zone: bool
    detail: str


@dataclass
class _State:
    history: deque = field(default_factory=deque)  # (time, x, y)
    frames: int = 0
    last_seen: float = 0.0
    entered_at: float | None = None
    sent: set = field(default_factory=set)


class BehaviourAnalyzer:
    """Turns per-frame tracked detections into one-time behaviour observations.

    Positions are measured in image coordinates. A moving camera shifts every
    object, so loitering and speed rules are only reliable on steady footage.
    """

    def __init__(self, config: BehaviourConfig) -> None:
        self.config = config
        self._states: dict[int, _State] = {}

    def update(self, detections: list[Detection], now: float) -> list[Observation]:
        config = self.config
        observations: list[Observation] = []

        def emit(state: _State, name: str, item: Detection, in_zone: bool, detail: str) -> None:
            if name not in state.sent:
                state.sent.add(name)
                observations.append(Observation(name, item, in_zone, detail))

        confirmed: list[tuple[Detection, _State, bool]] = []
        for item in detections:
            if item.track_id is None:
                continue
            state = self._states.setdefault(item.track_id, _State())
            point = item.foot_point
            previous = state.history[-1] if state.history else None
            state.frames += 1
            state.last_seen = now
            state.history.append((now, *point))
            window = max(config.loiter_seconds, 1.0) + 1.0
            while state.history and now - state.history[0][0] > window:
                state.history.popleft()

            in_zone = config.zone is not None and inside_bounds(point, config.zone)
            if not in_zone:
                state.entered_at = None
            elif state.entered_at is None:
                state.entered_at = now
            # Crossing is checked immediately: it happens only once and may be early.
            if config.line and previous and crosses_line(previous[1:], point, config.line):
                emit(state, "line_crossing", item, in_zone, "Crossed the tripwire")
            if state.frames < config.min_track_frames:
                continue
            confirmed.append((item, state, in_zone))
            size = max(item.x2 - item.x1, item.y2 - item.y1, 1)

            emit(state, "object_present", item, in_zone, "Monitored object visible")
            if item.group in {"person", "soldier"} and weapon_near(item, detections):
                emit(state, "weapon_carried", item, in_zone, "Weapon seen next to this person")
            if in_zone:
                emit(state, "zone_entry", item, True, "Entered the restricted zone")
                if now - state.entered_at >= config.prolonged_seconds:
                    emit(state, "prolonged_presence", item, True,
                         f"Inside the zone for at least {config.prolonged_seconds:g} s")

            if config.loiter_seconds and now - state.history[0][0] >= config.loiter_seconds:
                recent = [p for p in state.history if now - p[0] <= config.loiter_seconds + 1e-6]
                spread = max(hypot(p[1] - point[0], p[2] - point[1]) for p in recent)
                if spread <= config.loiter_radius * size:
                    emit(state, "loitering", item, in_zone,
                         f"Stayed within a small area for about {config.loiter_seconds:g} s")

            if config.rapid_speed:
                # Compare with a sample about one second old to damp box jitter.
                older = next((p for p in reversed(state.history) if now - p[0] >= 1.0 - 1e-6), None)
                if older is not None:
                    speed = hypot(point[0] - older[1], point[1] - older[2]) / (now - older[0]) / size
                    if speed >= config.rapid_speed:
                        emit(state, "rapid_movement", item, in_zone,
                             f"Moved about {speed:.1f} object sizes per second")

        if config.group_size:
            people = [entry for entry in confirmed if entry[0].group in PEOPLE_GROUPS]
            for item, state, in_zone in people:
                height = max(item.y2 - item.y1, 1)
                near = [other for other, _, _ in people
                        if hypot(other.center[0] - item.center[0], other.center[1] - item.center[1])
                        <= config.group_distance * height]
                if len(near) >= config.group_size:
                    ids = {other.track_id for other in near}
                    # One gathering event per cluster, not one per member.
                    if not any("group_gathering" in self._states[i].sent for i in ids):
                        emit(state, "group_gathering", item, in_zone, f"{len(near)} people close together")
                        for other_id in ids:
                            self._states[other_id].sent.add("group_gathering")

        for track_id in [i for i, s in self._states.items() if now - s.last_seen > config.forget_seconds]:
            del self._states[track_id]
        return observations
