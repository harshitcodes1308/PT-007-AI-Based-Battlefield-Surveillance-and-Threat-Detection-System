"""Rule-based threat categorisation. Every result carries its reasons.

The output is a triage suggestion for a human operator, not a verified threat and
not a probability. The scores are hand-set project assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass

from behaviour import Observation
from classes import MILITARY_GROUPS
from detection import Detection, weapon_near

GROUP_SCORES = {
    "weapon": 50, "armed_person": 50, "military_vehicle": 35, "military_aircraft": 35,
    "military_vessel": 35, "soldier": 25, "aircraft": 10, "person": 5, "vehicle": 5,
    "vessel": 5, "carried_item": 0,
}
BEHAVIOUR_SCORES = {
    "object_present": 0, "weapon_carried": 25, "zone_entry": 25, "prolonged_presence": 35, "line_crossing": 30,
    "loitering": 20, "rapid_movement": 15, "group_gathering": 15,
}
ZONE_BONUS = 10  # added to other behaviours that happen inside the zone
ARMED_BONUS = 45
PRIORITY_LEVELS = ("low", "medium", "high", "critical")


@dataclass(frozen=True)
class Assessment:
    category: str
    priority: str
    score: int
    reasons: str


def priority_for(score: int) -> str:
    if score >= 75:
        return "critical"
    if score >= 50:
        return "high"
    if score >= 30:
        return "medium"
    return "low"


def assess(observation: Observation, detections: list[Detection]) -> Assessment:
    item = observation.detection
    group = item.group
    armed = group == "armed_person" or (group in {"person", "soldier"} and weapon_near(item, detections))
    score = GROUP_SCORES.get(group, 0) + BEHAVIOUR_SCORES.get(observation.behaviour, 0)
    reasons = [f"{item.class_name} detected", observation.detail]
    if observation.in_zone and observation.behaviour not in {"object_present", "zone_entry", "prolonged_presence"}:
        score += ZONE_BONUS
        reasons.append("inside the restricted zone")
    if armed and group != "armed_person":
        score += ARMED_BONUS
        reasons.append("weapon detected next to this person")
    score = min(score, 100)

    if armed or group == "weapon":
        category = "armed_threat_indicator"
    elif group in MILITARY_GROUPS:
        category = "military_presence"
    elif observation.behaviour == "line_crossing" or (observation.in_zone and observation.behaviour != "object_present"):
        category = "intrusion"
    elif observation.behaviour in {"loitering", "rapid_movement", "group_gathering"}:
        category = "suspicious_activity"
    else:
        category = "routine"
    return Assessment(category, priority_for(score), score, "; ".join(reasons))


def should_alert(assessment: Assessment) -> bool:
    """Routine, low-priority sightings stay in the detection log and raise no event."""
    return not (assessment.category == "routine" and assessment.priority == "low")
