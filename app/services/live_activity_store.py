"""
SQLite store for active Live Activity push registrations.

Only active registrations are kept; rows are deleted as soon as the user stops
tracking, the alert ends/cancels, or APNs reports the token invalid (410).
Coordinates are rounded to 2 decimal places on write.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS live_activity_registrations (
    activity_token     TEXT PRIMARY KEY,
    push_to_start_token TEXT,
    kind               TEXT NOT NULL,
    alert_id           TEXT,
    alert_end          TEXT NOT NULL,
    lat                REAL NOT NULL,
    lon                REAL NOT NULL,
    location_name      TEXT,
    temp_unit          TEXT NOT NULL DEFAULT 'F',
    precip_unit        TEXT NOT NULL DEFAULT 'in',
    platform           TEXT NOT NULL DEFAULT 'ios',
    app_version        TEXT,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL,
    last_pushed_at     TEXT,
    last_content_hash  TEXT,
    chain_attempted_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_la_alert_end ON live_activity_registrations (alert_end);
CREATE INDEX IF NOT EXISTS idx_la_pts_token ON live_activity_registrations (push_to_start_token);
CREATE TABLE IF NOT EXISTS ended_live_activity_tokens (
    activity_token TEXT PRIMARY KEY,
    ended_at       TEXT NOT NULL
);
"""


def _round_coord_2(val: float) -> float:
    return round(float(val), 2)


class LiveActivityStore:
    def __init__(self, path: Optional[Path] = None):
        self._path_override = path
        self._lock = threading.Lock()
        self._ready = False

    @property
    def path(self) -> Path:
        return self._path_override or (Path(settings.data_dir) / "live_activities.db")

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        if not self._ready:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(_SCHEMA)
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(live_activity_registrations)").fetchall()
            }
            if "chain_attempted_at" not in cols:
                conn.execute(
                    "ALTER TABLE live_activity_registrations ADD COLUMN chain_attempted_at TEXT"
                )
            self._ready = True
        return conn

    def upsert(
        self,
        *,
        activity_token: str,
        push_to_start_token: Optional[str] = None,
        kind: str = "alert",
        alert_id: Optional[str] = None,
        alert_end: str,
        lat: float,
        lon: float,
        location_name: Optional[str] = None,
        temp_unit: str = "F",
        precip_unit: str = "in",
        platform: str = "ios",
        app_version: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        now_iso = (now or datetime.now(timezone.utc)).isoformat()
        lat2 = _round_coord_2(lat)
        lon2 = _round_coord_2(lon)
        t_unit = "C" if str(temp_unit).upper() == "C" else "F"
        p_unit = "mm" if str(precip_unit).lower() == "mm" else "in"

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT created_at, push_to_start_token FROM live_activity_registrations WHERE activity_token = ?",
                (activity_token,),
            ).fetchone()
            created_at = str(existing["created_at"]) if existing else now_iso
            effective_pts = (
                push_to_start_token
                if push_to_start_token
                else (str(existing["push_to_start_token"]) if existing and existing["push_to_start_token"] else None)
            )
            conn.execute(
                """
                INSERT INTO live_activity_registrations (
                    activity_token, push_to_start_token, kind, alert_id, alert_end,
                    lat, lon, location_name, temp_unit, precip_unit, platform, app_version,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(activity_token) DO UPDATE SET
                    push_to_start_token = COALESCE(excluded.push_to_start_token, live_activity_registrations.push_to_start_token),
                    kind = excluded.kind,
                    alert_id = excluded.alert_id,
                    alert_end = excluded.alert_end,
                    lat = excluded.lat,
                    lon = excluded.lon,
                    location_name = excluded.location_name,
                    temp_unit = excluded.temp_unit,
                    precip_unit = excluded.precip_unit,
                    platform = excluded.platform,
                    app_version = excluded.app_version,
                    updated_at = excluded.updated_at
                """,
                (
                    activity_token,
                    effective_pts,
                    kind,
                    alert_id,
                    alert_end,
                    lat2,
                    lon2,
                    location_name or "Current Location",
                    t_unit,
                    p_unit,
                    platform,
                    app_version,
                    created_at,
                    now_iso,
                ),
            )
        return {
            "activityToken": activity_token,
            "lat": lat2,
            "lon": lon2,
            "createdAt": created_at,
            "updatedAt": now_iso,
        }

    def delete(self, activity_token: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM live_activity_registrations WHERE activity_token = ?",
                (activity_token,),
            )
            return cur.rowcount > 0

    def mark_ended(self, activity_token: str, now: Optional[datetime] = None) -> bool:
        now_dt = now or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        now_iso = now_dt.isoformat()
        cutoff_iso = (now_dt - timedelta(hours=24)).isoformat()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM live_activity_registrations WHERE activity_token = ?",
                (activity_token,),
            )
            conn.execute(
                """
                INSERT INTO ended_live_activity_tokens (activity_token, ended_at)
                VALUES (?, ?)
                ON CONFLICT(activity_token) DO UPDATE SET ended_at = excluded.ended_at
                """,
                (activity_token, now_iso),
            )
            conn.execute(
                "DELETE FROM ended_live_activity_tokens WHERE ended_at < ?",
                (cutoff_iso,),
            )
            return cur.rowcount > 0

    def is_recently_ended(
        self,
        activity_token: str,
        *,
        ttl_seconds: int = 3600,
        now: Optional[datetime] = None,
    ) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT ended_at FROM ended_live_activity_tokens WHERE activity_token = ?",
                (activity_token,),
            ).fetchone()
        if not row:
            return False
        raw = str(row["ended_at"]).replace("Z", "+00:00").replace("z", "+00:00")
        try:
            ended_dt = datetime.fromisoformat(raw)
        except ValueError:
            return False
        if ended_dt.tzinfo is None:
            ended_dt = ended_dt.replace(tzinfo=timezone.utc)
        now_dt = now or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        return (now_dt - ended_dt).total_seconds() <= ttl_seconds

    def mark_chain_attempted(self, activity_token: str, attempted_at: datetime) -> None:
        attempted_iso = attempted_at.isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """UPDATE live_activity_registrations
                   SET chain_attempted_at = ?, updated_at = ?
                   WHERE activity_token = ?""",
                (attempted_iso, attempted_iso, activity_token),
            )

    def list_by_push_to_start_token(
        self,
        push_to_start_token: str,
        *,
        exclude_activity_token: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not push_to_start_token:
            return []
        with self._lock, self._connect() as conn:
            if exclude_activity_token is not None:
                rows = conn.execute(
                    """SELECT * FROM live_activity_registrations
                       WHERE push_to_start_token = ? AND activity_token != ?
                       ORDER BY created_at ASC, activity_token ASC""",
                    (push_to_start_token, exclude_activity_token),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT * FROM live_activity_registrations
                       WHERE push_to_start_token = ?
                       ORDER BY created_at ASC, activity_token ASC""",
                    (push_to_start_token,),
                ).fetchall()
        return [dict(r) for r in rows]

    def has_newer_for_push_to_start_token(
        self,
        push_to_start_token: str,
        *,
        after_created_at: str,
        exclude_activity_token: str,
    ) -> bool:
        if not push_to_start_token:
            return False
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """SELECT 1 FROM live_activity_registrations
                   WHERE push_to_start_token = ? AND activity_token != ? AND created_at > ?
                   LIMIT 1""",
                (push_to_start_token, exclude_activity_token, after_created_at),
            ).fetchone()
        return row is not None

    def clear_push_to_start_token(self, activity_token: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE live_activity_registrations SET push_to_start_token = NULL WHERE activity_token = ?",
                (activity_token,),
            )

    def mark_pushed(
        self,
        activity_token: str,
        *,
        pushed_at: datetime,
        content_hash: str,
        alert_end: Optional[str] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            if alert_end:
                conn.execute(
                    """UPDATE live_activity_registrations
                       SET last_pushed_at = ?, last_content_hash = ?, alert_end = ?, updated_at = ?
                       WHERE activity_token = ?""",
                    (pushed_at.isoformat(), content_hash, alert_end, pushed_at.isoformat(), activity_token),
                )
            else:
                conn.execute(
                    """UPDATE live_activity_registrations
                       SET last_pushed_at = ?, last_content_hash = ?, updated_at = ?
                       WHERE activity_token = ?""",
                    (pushed_at.isoformat(), content_hash, pushed_at.isoformat(), activity_token),
                )

    def list_all(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM live_activity_registrations ORDER BY created_at ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def count(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM live_activity_registrations").fetchone()
        return int(row["n"]) if row else 0


live_activity_store = LiveActivityStore()
