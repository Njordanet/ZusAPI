"""
Permanent, compact log of US weather alerts for the year-end recap.

Every active alert is recorded once per message (about 1 KB each) and stitched into one
event across its updates. Winter events also keep the regional snowfall forecast for their
own window, one row per forecast issue, so the recap can show how the forecast evolved.

Only public alert data is stored: no user locations. Forecast grids are never kept here.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from app.config import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS weather_events (
    alert_id     TEXT PRIMARY KEY,
    series_id    TEXT NOT NULL,          -- first message of the event; updates share it
    event        TEXT NOT NULL,
    message_type TEXT,
    severity     TEXT,
    urgency      TEXT,
    certainty    TEXT,
    sender       TEXT,
    headline     TEXT,
    area_desc    TEXT,
    ugc          TEXT,                   -- JSON list of NWS zone / county codes
    same         TEXT,                   -- JSON list of county FIPS codes
    sent         TEXT,
    onset        TEXT,
    ends         TEXT,
    expires      TEXT,
    bbox         TEXT,                   -- JSON [west, south, east, north] when the alert has a polygon
    first_seen   TEXT NOT NULL,
    last_seen    TEXT NOT NULL,
    year         INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_year_event ON weather_events (year, event);
CREATE INDEX IF NOT EXISTS idx_events_series ON weather_events (series_id);

CREATE TABLE IF NOT EXISTS snowfall_forecasts (
    series_id       TEXT NOT NULL,
    run_tag         TEXT NOT NULL,       -- forecast issue (YYYYMMDDHH)
    alert_id        TEXT,
    window_start    TEXT,
    window_end      TEXT,
    typical_low_in  REAL,
    typical_high_in REAL,
    max_in          REAL,
    recorded_at     TEXT NOT NULL,
    PRIMARY KEY (series_id, run_tag)
);
"""


def _iso_year(*values: Optional[str]) -> int:
    for v in values:
        if v:
            try:
                return datetime.fromisoformat(v.replace("Z", "+00:00")).year
            except ValueError:
                continue
    return datetime.now(timezone.utc).year


def _bbox(geometry: Optional[Dict[str, Any]]) -> Optional[List[float]]:
    if not geometry:
        return None
    coords: List[Sequence[float]] = []

    def walk(node: Any) -> None:
        if isinstance(node, (list, tuple)) and node and isinstance(node[0], (int, float)):
            coords.append(node)  # type: ignore[arg-type]
        elif isinstance(node, (list, tuple)):
            for n in node:
                walk(n)

    walk(geometry.get("coordinates"))
    if not coords:
        return None
    xs = [float(c[0]) for c in coords]
    ys = [float(c[1]) for c in coords]
    return [round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)]


class WeatherEventLog:
    def __init__(self, path: Optional[Path] = None):
        self._path_override = path
        self._lock = threading.Lock()
        self._ready = False

    @property
    def path(self) -> Path:
        return self._path_override or (Path(settings.data_dir) / "weather_events.db")

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        if not self._ready:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(_SCHEMA)
            self._ready = True
        return conn

    # ---- writing ----------------------------------------------------------------------
    def record_alerts(self, features: Iterable[Dict[str, Any]], now: Optional[datetime] = None) -> int:
        """Upsert alert messages; returns how many were new."""
        seen = (now or datetime.now(timezone.utc)).isoformat()
        new = 0
        with self._lock, self._connect() as conn:
            for f in features:
                p = f.get("properties") or {}
                alert_id = str(p.get("id") or f.get("id") or "")
                if not alert_id or not p.get("event"):
                    continue
                exists = conn.execute("SELECT 1 FROM weather_events WHERE alert_id = ?", (alert_id,)).fetchone()
                if exists:
                    conn.execute(
                        "UPDATE weather_events SET last_seen = ?, ends = ?, expires = ?, severity = ? WHERE alert_id = ?",
                        (seen, p.get("ends"), p.get("expires"), p.get("severity"), alert_id),
                    )
                    continue
                series_id = self._series_for(conn, alert_id, p.get("references") or [])
                geocode = p.get("geocode") or {}
                conn.execute(
                    """INSERT INTO weather_events (alert_id, series_id, event, message_type, severity, urgency,
                        certainty, sender, headline, area_desc, ugc, same, sent, onset, ends, expires, bbox,
                        first_seen, last_seen, year)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        alert_id,
                        series_id,
                        p.get("event"),
                        p.get("messageType"),
                        p.get("severity"),
                        p.get("urgency"),
                        p.get("certainty"),
                        p.get("senderName"),
                        (p.get("headline") or "")[:300],
                        (p.get("areaDesc") or "")[:1000],
                        json.dumps(geocode.get("UGC") or []),
                        json.dumps(geocode.get("SAME") or []),
                        p.get("sent"),
                        p.get("onset") or p.get("effective"),
                        p.get("ends"),
                        p.get("expires"),
                        json.dumps(_bbox(f.get("geometry"))) if f.get("geometry") else None,
                        seen,
                        seen,
                        _iso_year(p.get("onset"), p.get("effective"), p.get("sent")),
                    ),
                )
                new += 1
        return new

    @staticmethod
    def _series_for(conn: sqlite3.Connection, alert_id: str, references: List[Dict[str, Any]]) -> str:
        """Updates point back at earlier messages: reuse their event id, else start from the oldest reference."""
        refs = sorted(references, key=lambda r: str(r.get("sent") or ""))
        for ref in refs:
            row = conn.execute(
                "SELECT series_id FROM weather_events WHERE alert_id = ?", (str(ref.get("identifier") or ""),)
            ).fetchone()
            if row:
                return str(row["series_id"])
        if refs and refs[0].get("identifier"):
            return str(refs[0]["identifier"])
        return alert_id

    def series_of(self, alert_id: str) -> Optional[str]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT series_id FROM weather_events WHERE alert_id = ?", (alert_id,)).fetchone()
        return str(row["series_id"]) if row else None

    def has_snowfall(self, series_id: str, run_tag: str) -> bool:
        with self._lock, self._connect() as conn:
            return (
                conn.execute(
                    "SELECT 1 FROM snowfall_forecasts WHERE series_id = ? AND run_tag = ?", (series_id, run_tag)
                ).fetchone()
                is not None
            )

    def record_snowfall(
        self,
        series_id: str,
        run_tag: str,
        alert_id: str,
        window_start: str,
        window_end: str,
        stats: Dict[str, Any],
        now: Optional[datetime] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO snowfall_forecasts
                   (series_id, run_tag, alert_id, window_start, window_end, typical_low_in, typical_high_in,
                    max_in, recorded_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    series_id,
                    run_tag,
                    alert_id,
                    window_start,
                    window_end,
                    stats.get("typicalLowIn"),
                    stats.get("typicalHighIn"),
                    stats.get("maxIn"),
                    (now or datetime.now(timezone.utc)).isoformat(),
                ),
            )

    # ---- reading (recap) -----------------------------------------------------------------
    def recap(self, year: int, fips: Optional[str] = None, ugc: Optional[str] = None) -> Dict[str, Any]:
        """Year summary, nationally or for one county (FIPS) / NWS zone (UGC)."""
        def where(t: str = "") -> str:
            parts = [f"{t}year = ?", f"COALESCE({t}message_type, '') != 'Cancel'"]
            if fips:
                parts.append(f"EXISTS (SELECT 1 FROM json_each({t}same) WHERE value = ?)")
            if ugc:
                parts.append(f"EXISTS (SELECT 1 FROM json_each({t}ugc) WHERE value = ?)")
            return " AND ".join(parts)

        args: List[Any] = [year] + ([fips] if fips else []) + ([ugc] if ugc else [])
        clause = where()
        with self._lock, self._connect() as conn:
            by_event = [
                {"event": r["event"], "count": r["n"]}
                for r in conn.execute(
                    f"""SELECT event, COUNT(DISTINCT series_id) AS n FROM weather_events WHERE {clause}
                        GROUP BY event ORDER BY n DESC, event""",
                    args,
                )
            ]
            first_last = conn.execute(
                f"SELECT MIN(onset) AS first, MAX(COALESCE(ends, expires)) AS last FROM weather_events WHERE {clause}",
                args,
            ).fetchone()
            snow = [
                {
                    "event": r["event"],
                    "onset": r["onset"],
                    "ends": r["ends"],
                    "area": r["area_desc"],
                    "maxIn": r["max_in"],
                    "typicalHighIn": r["typical_high_in"],
                }
                for r in conn.execute(
                    f"""SELECT e.event, MIN(e.onset) AS onset, MAX(COALESCE(e.ends, e.expires)) AS ends,
                               MAX(e.area_desc) AS area_desc, MAX(s.max_in) AS max_in,
                               MAX(s.typical_high_in) AS typical_high_in
                        FROM weather_events e JOIN snowfall_forecasts s ON s.series_id = e.series_id
                        WHERE {where("e.")}
                        GROUP BY e.series_id ORDER BY max_in DESC LIMIT 5""",
                    args,
                )
            ]
        return {
            "year": year,
            "totalEvents": sum(e["count"] for e in by_event),
            "byEvent": by_event,
            "firstAlert": first_last["first"] if first_last else None,
            "lastAlertEnd": first_last["last"] if first_last else None,
            "biggestSnowForecasts": snow,
        }

    def stats(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) AS n, COUNT(DISTINCT series_id) AS s FROM weather_events").fetchone()
            sn = conn.execute("SELECT COUNT(*) AS n FROM snowfall_forecasts").fetchone()
        size = self.path.stat().st_size if self.path.exists() else 0
        return {"messages": n["n"], "events": n["s"], "snowfallForecasts": sn["n"], "dbMb": round(size / 1e6, 2)}


weather_event_log = WeatherEventLog()
