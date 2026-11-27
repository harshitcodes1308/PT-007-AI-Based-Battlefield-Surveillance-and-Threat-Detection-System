"""SQLite persistence for operator-reviewable activity events."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

REVIEW_STATUSES = ("pending", "confirmed", "dismissed", "acknowledged")

# Columns added after the first version; older databases are upgraded in place.
ADDED_COLUMNS = {
    "category": "TEXT NOT NULL DEFAULT ''",
    "priority": "TEXT NOT NULL DEFAULT ''",
    "score": "INTEGER NOT NULL DEFAULT 0",
    "reasons": "TEXT NOT NULL DEFAULT ''",
    "snapshot_path": "TEXT NOT NULL DEFAULT ''",
    "reviewed_at": "TEXT NOT NULL DEFAULT ''",
}
CORE_COLUMNS = ("job_id", "created_at", "video_timestamp_seconds", "frame_index", "track_id", "object_class", "event_type", "review_status")


class EventStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    video_timestamp_seconds REAL NOT NULL,
                    frame_index INTEGER NOT NULL,
                    track_id INTEGER NOT NULL,
                    object_class TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    review_status TEXT NOT NULL DEFAULT 'pending'
                )
            """)
            present = {row[1] for row in connection.execute("PRAGMA table_info(events)")}
            for name, definition in ADDED_COLUMNS.items():
                if name not in present:
                    connection.execute(f"ALTER TABLE events ADD COLUMN {name} {definition}")

    @contextmanager
    def _connect(self):
        """A connection that commits on success and is always closed."""
        connection = sqlite3.connect(self.database_path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _find(connection, event) -> int | None:
        row = connection.execute(
            "SELECT id FROM events WHERE job_id = ? AND frame_index = ? AND track_id = ? AND event_type = ?",
            (event["job_id"], event["frame_index"], event["track_id"], event["event_type"]),
        ).fetchone()
        return None if row is None else int(row[0])

    def migrate_from(self, legacy_database_path: Path) -> int:
        """Copy legacy runtime history into this durable store without deleting it."""
        if not legacy_database_path.exists() or legacy_database_path.resolve() == self.database_path.resolve():
            return 0
        legacy = sqlite3.connect(legacy_database_path)
        try:
            legacy.row_factory = sqlite3.Row
            rows = legacy.execute(f"SELECT {', '.join(CORE_COLUMNS)} FROM events").fetchall()
        except sqlite3.OperationalError:
            return 0
        finally:
            legacy.close()
        copied = 0
        placeholders = ", ".join("?" for _ in CORE_COLUMNS)
        with self._connect() as connection:
            for row in rows:
                if self._find(connection, row) is None:
                    connection.execute(f"INSERT INTO events ({', '.join(CORE_COLUMNS)}) VALUES ({placeholders})", tuple(row))
                    copied += 1
        return copied

    def add(self, event: dict) -> tuple[int, bool]:
        """Insert an event once. Returns (event_id, is_new)."""
        record = {
            "job_id": event["job_id"],
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "video_timestamp_seconds": event["timestamp_seconds"],
            "frame_index": event["frame_index"],
            "track_id": event["track_id"],
            "object_class": event["object_class"],
            "event_type": event["event_type"],
            "review_status": "pending",
            "category": event.get("category", ""),
            "priority": event.get("priority", ""),
            "score": event.get("score", 0),
            "reasons": event.get("reasons", ""),
            "snapshot_path": event.get("snapshot_path") or "",
        }
        with self._connect() as connection:
            existing = self._find(connection, event)
            if existing is not None:
                return existing, False
            cursor = connection.execute(
                f"INSERT INTO events ({', '.join(record)}) VALUES ({', '.join('?' for _ in record)})",
                tuple(record.values()),
            )
            return int(cursor.lastrowid), True

    def set_snapshot_path(self, event_id: int, snapshot_path: str) -> None:
        """Update the snapshot path of an already-inserted event."""
        with self._connect() as connection:
            connection.execute("UPDATE events SET snapshot_path = ? WHERE id = ?", (snapshot_path, event_id))

    def list(self, job_id: str | None = None, status: str | None = None, priority: str | None = None) -> list[dict]:
        clauses, parameters = [], []
        for column, value in (("job_id", job_id), ("review_status", status), ("priority", priority)):
            if value:
                clauses.append(f"{column} = ?")
                parameters.append(value)
        query = "SELECT * FROM events"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id DESC"
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = [dict(row) for row in connection.execute(query, parameters)]
        for row in rows:
            # Databases created by an earlier version may hold NULL here.
            row["snapshot_path"] = row["snapshot_path"] or ""
        return rows

    def set_status(self, event_ids: list[int], status: str) -> None:
        if status not in REVIEW_STATUSES:
            raise ValueError(f"Unknown review status: {status}")
        if not event_ids:
            return
        reviewed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        placeholders = ",".join("?" for _ in event_ids)
        with self._connect() as connection:
            connection.execute(
                f"UPDATE events SET review_status = ?, reviewed_at = ? WHERE id IN ({placeholders})",
                (status, reviewed_at, *event_ids),
            )

    def acknowledge(self, event_ids: list[int]) -> None:
        self.set_status(event_ids, "acknowledged")

    def job_ids(self) -> list[str]:
        with self._connect() as connection:
            return [row[0] for row in connection.execute("SELECT job_id FROM events GROUP BY job_id ORDER BY MAX(id) DESC")]
