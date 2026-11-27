"""Class vocabulary: maps raw model labels to the groups the behaviour rules understand."""

from __future__ import annotations

# Raw label (normalised) -> group. COCO labels work with the bundled model. Military
# labels only appear if you add weights that were trained to detect them.
LABEL_GROUPS: dict[str, str] = {
    # people
    "person": "person", "people": "person", "pedestrian": "person", "civilian": "person",
    "soldier": "soldier", "military_personnel": "soldier", "armed_person": "armed_person",
    # ground vehicles
    "bicycle": "vehicle", "car": "vehicle", "van": "vehicle", "motorcycle": "vehicle",
    "motor": "vehicle", "bus": "vehicle", "truck": "vehicle", "train": "vehicle",
    "tricycle": "vehicle", "awning_tricycle": "vehicle", "civilian_vehicle": "vehicle",
    "tank": "military_vehicle", "military_tank": "military_vehicle", "military_vehicle": "military_vehicle",
    "military_truck": "military_vehicle", "apc": "military_vehicle",
    "armored_vehicle": "military_vehicle", "armoured_vehicle": "military_vehicle",
    "artillery": "military_vehicle",
    # air and water
    "airplane": "aircraft", "aircraft": "aircraft", "helicopter": "aircraft",
    "drone": "aircraft", "uav": "aircraft", "military_aircraft": "military_aircraft",
    "fighter_jet": "military_aircraft",
    "boat": "vessel", "ship": "vessel", "warship": "military_vessel",
    "military_vessel": "military_vessel",
    # objects
    "weapon": "weapon", "gun": "weapon", "rifle": "weapon", "pistol": "weapon",
    "handgun": "weapon", "knife": "weapon",
    "backpack": "carried_item", "suitcase": "carried_item", "handbag": "carried_item",
}

ALL_GROUPS = tuple(dict.fromkeys(LABEL_GROUPS.values()))
PEOPLE_GROUPS = {"person", "soldier", "armed_person"}
MILITARY_GROUPS = {"soldier", "armed_person", "military_vehicle", "military_aircraft", "military_vessel", "weapon"}


def normalise_label(label: str) -> str:
    return label.strip().lower().replace("-", "_").replace(" ", "_")


def group_for(label: str) -> str | None:
    """Return the group for a model label, or None when the label is not monitored."""
    return LABEL_GROUPS.get(normalise_label(label))
