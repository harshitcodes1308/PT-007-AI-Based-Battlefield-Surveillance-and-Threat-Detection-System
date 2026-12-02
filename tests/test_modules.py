"""Unit tests for tracking, behaviour, threat rules, storage and metrics. No network needed."""

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from behaviour import BehaviourAnalyzer, BehaviourConfig
from detection import Detection, suppress_duplicates, tile_windows
from evaluation import detection_metrics, load_visdrone, tracking_metrics
from event_store import EventStore
from threat import assess, should_alert
from video_processor import summarise_output
from tracking import CentroidTracker, MotionAppearanceTracker
from zone_monitor import crosses_line


def box(label, x, y, w=20, h=40, track=None, conf=0.9):
    return Detection(label, conf, x, y, x + w, y + h, track)


def run(config, frames, fps=10):
    analyzer = BehaviourAnalyzer(config)
    found = []
    for index, detections in enumerate(frames):
        found += [(o, detections) for o in analyzer.update(detections, index / fps)]
    return found


def names(found):
    return [o.behaviour for o, _ in found]


class Geometry(unittest.TestCase):
    def test_line_crossing_needs_the_segment(self):
        line = ((50, 0), (50, 100))
        self.assertTrue(crosses_line((40, 50), (60, 50), line))
        self.assertFalse(crosses_line((40, 150), (60, 150), line))
        self.assertFalse(crosses_line((10, 50), (20, 50), line))

    def test_tiles_cover_frame_and_duplicates_merge(self):
        windows = tile_windows(1920, 1080, 640)
        self.assertEqual(max(w[2] for w in windows), 1920)
        self.assertEqual(max(w[3] for w in windows), 1080)
        self.assertEqual(len(suppress_duplicates([box("person", 0, 0), box("pedestrian", 1, 1)])), 1)
        self.assertEqual(len(suppress_duplicates([box("person", 0, 0), box("rifle", 1, 1)])), 2)
        strong = suppress_duplicates([box("person", 0, 0, conf=0.9), box("soldier", 1, 1, conf=0.8)])
        self.assertEqual([d.class_name for d in strong], ["soldier"])
        weak = suppress_duplicates([box("car", 0, 0, conf=0.8), box("military_tank", 1, 1, conf=0.65)])
        self.assertEqual([d.class_name for d in weak], ["car"])


class Tracking(unittest.TestCase):
    def test_motion_tracker_keeps_id_through_a_gap(self):
        tracker = MotionAppearanceTracker(max_distance=100)
        ids = []
        for frame in range(30):
            visible = not 10 <= frame < 22
            out = tracker.update([box("person", frame * 8, 50)] if visible else [])
            ids += [d.track_id for d in out]
        self.assertEqual(set(ids), {1})

    def test_appearance_separates_two_neighbours(self):
        image = np.zeros((120, 200, 3), np.uint8)
        image[20:60, 20:40] = (0, 0, 255)
        image[20:60, 44:64] = (255, 0, 0)
        tracker = MotionAppearanceTracker(max_distance=100)
        first = tracker.update([box("person", 20, 20), box("person", 44, 20)], image)
        second = tracker.update([box("person", 44, 20), box("person", 20, 20)], image)
        self.assertEqual([d.track_id for d in second], [first[1].track_id, first[0].track_id])

    def test_groups_are_not_mixed(self):
        tracker = CentroidTracker()
        tracker.update([box("person", 0, 0)])
        self.assertEqual(tracker.update([box("tank", 0, 0)])[0].track_id, 2)


class Behaviour(unittest.TestCase):
    def test_zone_entry_prolonged_and_loitering_once_each(self):
        config = BehaviourConfig(zone=(0, 0, 100, 100), prolonged_seconds=1, loiter_seconds=2, group_size=0)
        found = names(run(config, [[box("person", 10, 10, track=1)]] * 50))
        for name in ("zone_entry", "prolonged_presence", "loitering"):
            self.assertEqual(found.count(name), 1, name)

    def test_brief_detection_is_ignored(self):
        config = BehaviourConfig(zone=(0, 0, 100, 100), min_track_frames=5)
        self.assertEqual(run(config, [[box("person", 10, 10, track=1)]] * 4), [])

    def test_rapid_movement_and_no_false_loitering(self):
        config = BehaviourConfig(loiter_seconds=2, rapid_speed=3)
        found = names(run(config, [[box("person", i * 20, 10, track=1)] for i in range(40)]))
        self.assertIn("rapid_movement", found)
        self.assertNotIn("loitering", found)

    def test_group_gathering_once_per_cluster(self):
        people = [box("person", x, 10, track=i + 1) for i, x in enumerate((0, 20, 40, 60))]
        found = names(run(BehaviourConfig(group_size=4), [people] * 20))
        self.assertEqual(found.count("group_gathering"), 1)


class Threat(unittest.TestCase):
    def first(self, detections, config=None, behaviour="object_present"):
        found = run(config or BehaviourConfig(), [detections] * 10)
        observation = next(o for o, _ in found if o.behaviour == behaviour)
        return assess(observation, detections)

    def test_civilian_sighting_is_routine_and_silent(self):
        result = self.first([box("person", 10, 10, track=1)])
        self.assertEqual((result.category, result.priority), ("routine", "low"))
        self.assertFalse(should_alert(result))

    def test_intrusion(self):
        result = self.first([box("person", 10, 10, track=1)], BehaviourConfig(zone=(0, 0, 100, 100)), "zone_entry")
        self.assertEqual((result.category, result.priority), ("intrusion", "medium"))

    def test_military_vehicle(self):
        result = self.first([box("tank", 10, 10, track=1)])
        self.assertEqual((result.category, result.priority), ("military_presence", "medium"))

    def test_weapon_beside_person_is_critical(self):
        detections = [box("person", 10, 10, track=1), box("rifle", 25, 20, 8, 20, track=2)]
        result = self.first(detections, behaviour="weapon_carried")
        self.assertEqual((result.category, result.priority), ("armed_threat_indicator", "critical"))
        self.assertIn("weapon", result.reasons)


class Storage(unittest.TestCase):
    def test_old_database_is_upgraded_without_losing_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "events.sqlite"
            old = sqlite3.connect(path)
            with old:
                old.execute("CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL, created_at TEXT NOT NULL, video_timestamp_seconds REAL NOT NULL, frame_index INTEGER NOT NULL, track_id INTEGER NOT NULL, object_class TEXT NOT NULL, event_type TEXT NOT NULL, review_status TEXT NOT NULL DEFAULT 'pending')")
                old.execute("INSERT INTO events VALUES (7,'a','t',1.0,2,3,'person','zone_entry','acknowledged')")
            old.close()
            store = EventStore(path)
            row = store.list()[0]
            self.assertEqual((row["id"], row["review_status"], row["priority"]), (7, "acknowledged", ""))
            store.set_status([7], "dismissed")
            self.assertEqual(EventStore(path).list(status="dismissed")[0]["id"], 7)
            with self.assertRaises(ValueError):
                store.set_status([7], "bogus")


class Summary(unittest.TestCase):
    def test_interrupted_run_is_summarised_from_its_files(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            self.assertEqual(summarise_output(folder), {"detections": 0, "tracked": 0, "events": 0, "by_priority": {}})
            (folder / "detections.csv").write_text("frame_index,track_id\n0,1\n1,1\n1,2\n")
            (folder / "events.csv").write_text("event_id,priority\n1,high\n2,medium\n3,high\n")
            (folder / "empty.csv").write_text("")
            self.assertEqual(summarise_output(folder), {"detections": 3, "tracked": 2, "events": 3, "by_priority": {"high": 2, "medium": 1}})


class Metrics(unittest.TestCase):
    def setUp(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "gt.txt"
            lines = [f"{f},1,10,10,20,40,1,1,0,0" for f in (1, 2, 3)]
            lines.append("1,-1,500,500,50,50,0,0,0,0")
            path.write_text("\n".join(lines))
            self.truth, self.ignored = load_visdrone(path)

    def test_perfect_predictions(self):
        predictions = {f: [box("person", 10, 10, track=1)] for f in (1, 2, 3)}
        predictions[1].append(box("person", 505, 505, 10, 10, track=9))  # inside the ignored region
        detection = detection_metrics(predictions, self.truth, self.ignored, [1, 2, 3], 0.35)
        self.assertAlmostEqual(detection["map50_95"], 1.0)
        self.assertEqual((detection["precision"], detection["recall"]), (1.0, 1.0))
        self.assertEqual(tracking_metrics(predictions, self.truth, self.ignored, [1, 2, 3])["mota"], 1.0)

    def test_miss_false_positive_and_switch_are_counted(self):
        predictions = {1: [box("person", 10, 10, track=1)], 2: [box("person", 10, 10, track=2)],
                       3: [box("person", 200, 200, track=2)]}
        tracking = tracking_metrics(predictions, self.truth, self.ignored, [1, 2, 3])
        self.assertEqual((tracking["id_switches"], tracking["misses"], tracking["false_positives"]), (1, 1, 1))
        self.assertAlmostEqual(tracking["mota"], 0.0)
        detection = detection_metrics(predictions, self.truth, self.ignored, [1, 2, 3], 0.35)
        self.assertAlmostEqual(detection["recall"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
