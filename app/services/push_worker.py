import asyncio
import hashlib
import json
import logging
import math
import re
import sqlite3
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import httpx

from app.config import settings
from app.models.notifications import (
    PushSubscriptionRegisterRequest,
    PushSubscriptionResponse,
    NotificationStatsResponse,
)
from app.models.weather import WeatherAlertModel
from app.services.db import db_manager
from app.services.doppler_service import doppler_service
from app.services.http_client import http_pool
from app.services.live_activity_push import (
    APNS_MAX_PAYLOAD_BYTES,
    APNS_PROD_HOST,
    APNS_SANDBOX_HOST,
    INVALID_TOKEN_REASONS,
    ApnsLiveActivityClient,
    ApnsSendResult,
    _redact_token,
)
from app.services.station_service import station_service
from app.services.weather_provider import weather_service

logger = logging.getLogger("zus.push_worker")

# 90-minute storm cooldown window
COOLDOWN_SECONDS = 90 * 60

# 12-hour cooldown window for ambient alerts (freeze, AQI, wind)
AMBIENT_COOLDOWN_SECONDS = 12 * 3600

# Minimum interval (seconds) between cold-cell Tier C weather fetches per 0.05° cell
AMBIENT_REFRESH_INTERVAL = 3600

# Max concurrent direct APNs HTTP/2 alert requests
APNS_CONCURRENCY_LIMIT = 25

# Max age (seconds) for cached WeatherResponse reused by push worker
PUSH_WEATHER_CACHE_MAX_AGE_SECONDS = 30 * 60

# Precipitation sensitivity thresholds
PRECIP_SENSITIVITY_THRESHOLDS = {
    "any": 0.25,       # 0.25 mm/h (~18 dBZ)
    "moderate": 1.5,   # 1.50 mm/h (~30 dBZ)
    "heavy": 6.0,      # 6.00 mm/h (~42 dBZ)
}

PRECIP_DBZ_THRESHOLDS = {
    "any": 18.0,
    "moderate": 30.0,
    "heavy": 42.0,
}


def _find_persistent_onset(rates_60m: List[float], threshold: float = 0.25) -> Optional[int]:
    """
    Requires persistent radar echo (>= 3 of 5 consecutive minutes >= threshold)
    when zus_accuracy_v2 is enabled so single-minute spurious blips do not fire notifications.
    """
    n = len(rates_60m)
    for m_idx in range(1, n):
        if rates_60m[m_idx] < threshold:
            continue
        if not settings.zus_accuracy_v2:
            return m_idx
        win_end = min(n, m_idx + 5)
        if sum(1 for r in rates_60m[m_idx:win_end] if r >= threshold) >= 3:
            return m_idx
    return None


def _is_valid_expo_token(tok: Any) -> bool:
    return bool(
        tok
        and isinstance(tok, str)
        and (tok.startswith("ExponentPushToken[") or tok.startswith("ExpoPushToken["))
    )


def _is_valid_apns_token(tok: Any) -> bool:
    return bool(tok and isinstance(tok, str) and tok.strip())


def _build_collapse_id(prefix: str, suffix: str) -> str:
    candidate = f"{prefix}-{suffix}"
    if len(candidate.encode("utf-8")) <= 64:
        return candidate
    digest = hashlib.sha256(suffix.encode("utf-8")).hexdigest()[:40]
    return f"{prefix}-{digest}"[:64]


class ApnsAlertClient(ApnsLiveActivityClient):
    """Direct APNs HTTP/2 alert sender reusing .p8 ES256 JWT config from ApnsLiveActivityClient."""

    def resolve_host(self, apns_environment: Optional[str] = None) -> str:
        env = (apns_environment or "").strip().lower()
        if env == "sandbox":
            return APNS_SANDBOX_HOST
        if env == "production":
            return APNS_PROD_HOST
        return self.host

    @staticmethod
    def serialize_alert_payload(payload: Dict[str, Any], max_bytes: int = APNS_MAX_PAYLOAD_BYTES) -> bytes:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(raw) <= max_bytes:
            return raw

        working = json.loads(json.dumps(payload))
        aps = working.get("aps") or {}
        alert = aps.get("alert")
        if isinstance(alert, dict) and isinstance(alert.get("body"), str):
            alert["body"] = alert["body"][:120].rstrip() + "…"
            raw = json.dumps(working, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return raw

    async def send_alert(
        self,
        device_token: str,
        payload: Dict[str, Any],
        *,
        priority: int = 10,
        expiration: Optional[int] = None,
        collapse_id: Optional[str] = None,
        apns_environment: Optional[str] = None,
    ) -> ApnsSendResult:
        if not self.is_configured():
            return ApnsSendResult(ok=False, status_code=0, reason="APNsNotConfigured")

        body_bytes = self.serialize_alert_payload(payload)
        if len(body_bytes) > APNS_MAX_PAYLOAD_BYTES:
            logger.warning(
                "APNs alert payload exceeded %d bytes (%d bytes) for token %s",
                APNS_MAX_PAYLOAD_BYTES,
                len(body_bytes),
                _redact_token(device_token),
            )
            return ApnsSendResult(
                ok=False,
                status_code=0,
                reason="PayloadTooLarge",
                payload_bytes=len(body_bytes),
            )

        jwt_token = self.get_auth_jwt()
        host = self.resolve_host(apns_environment)
        url = f"{host}/3/device/{device_token}"
        headers: Dict[str, str] = {
            "authorization": f"bearer {jwt_token}",
            "apns-push-type": "alert",
            "apns-topic": self.bundle_id,
            "apns-priority": str(priority),
            "apns-id": str(uuid.uuid4()),
            "content-type": "application/json",
        }
        if expiration is not None:
            headers["apns-expiration"] = str(int(expiration))
        if collapse_id:
            headers["apns-collapse-id"] = collapse_id[:64]

        client = await self._get_client()
        t0 = time.monotonic()
        try:
            resp = await client.post(url, content=body_bytes, headers=headers)
        except Exception as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            logger.warning(
                "APNs alert error token=%s err=%s: %r (%.0fms)",
                _redact_token(device_token),
                type(exc).__name__,
                exc,
                elapsed_ms,
            )
            if self._transport is None:
                await self.aclose()
            return ApnsSendResult(
                ok=False,
                status_code=0,
                reason=type(exc).__name__,
                payload_bytes=len(body_bytes),
            )

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        reason: Optional[str] = None
        if resp.status_code != 200:
            try:
                reason = resp.json().get("reason")
            except Exception:
                reason = resp.text[:120] if resp.text else None

        invalid = resp.status_code == 410 or (reason in INVALID_TOKEN_REASONS)
        if resp.status_code == 200:
            return ApnsSendResult(ok=True, status_code=200, payload_bytes=len(body_bytes))

        logger.warning(
            "APNs alert status=%d reason=%s token=%s invalid=%s (%.0fms)",
            resp.status_code,
            reason,
            _redact_token(device_token),
            invalid,
            elapsed_ms,
        )
        return ApnsSendResult(
            ok=False,
            status_code=resp.status_code,
            reason=reason,
            invalid_token=invalid,
            payload_bytes=len(body_bytes),
        )


def _format_alert_notification_body(alert: WeatherAlertModel, max_len: int = 180) -> str:
    """Build a concise, informative notification body from the alert description/instruction."""
    raw = (alert.description or "").strip() or (alert.instruction or "").strip()
    if not raw:
        return alert.headline or f"{alert.event} in effect for your area."

    # Clean NWS section markers like "* WHAT..." or "...HAZARDOUS WEATHER..."
    cleaned = re.sub(r"\*\s*([A-Z][A-Z /]+)\.\.\.", r"\1: ", raw)
    cleaned = re.sub(r"\.{3,}", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return alert.headline or f"{alert.event} in effect for your area."

    if len(cleaned) <= max_len:
        return cleaned

    cut = cleaned[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{cut}…"


def quantize_cell(lat: float, lon: float) -> Tuple[float, float]:
    """
    Quantizes geographic coordinates to a 0.05° (~5km) spatial grid cell.
    cell_lat = round(lat * 20) / 20
    cell_lon = round(lon * 20) / 20
    """
    cell_lat = round(lat * 20.0) / 20.0
    cell_lon = round(lon * 20.0) / 20.0
    return round(cell_lat, 4), round(cell_lon, 4)


def is_in_dnd_window(now_utc: datetime, tz_name: str, start_time: str, end_time: str) -> bool:
    """
    Evaluates whether the given UTC timestamp falls within the user's local DND window.
    Supports exact-minute local time and overnight wrap-around (e.g. 22:15 -> 06:45).
    """
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("UTC")

    local_dt = now_utc.astimezone(tz)
    cur_min = local_dt.hour * 60 + local_dt.minute

    try:
        s_parts = [int(p) for p in start_time.strip().split(":")]
        e_parts = [int(p) for p in end_time.strip().split(":")]
        s_min = s_parts[0] * 60 + s_parts[1]
        e_min = e_parts[0] * 60 + e_parts[1]
    except Exception:
        s_min = 22 * 60
        e_min = 7 * 60

    if s_min == e_min:
        return False

    if s_min < e_min:
        # Same-day window (e.g. 13:00 to 15:00)
        return s_min <= cur_min < e_min
    else:
        # Overnight wrap-around window (e.g. 22:15 to 06:45)
        return cur_min >= s_min or cur_min < e_min


def convert_temp_c(temp_c: float, temp_unit: str) -> int:
    """
    Converts temperature in Celsius to integer degrees in either Celsius or Fahrenheit.
    """
    if str(temp_unit).strip().upper() == "C":
        return int(round(temp_c))
    return int(round(temp_c * 9.0 / 5.0 + 32.0))


def check_briefing_due_local_date(
    now_utc: datetime,
    tz_name: str,
    target_hhmm: str,
    window_minutes: int = 20,
) -> Optional[str]:
    """
    Checks if current local time is within [target, target + window_minutes).
    Returns the matching local date string (YYYY-MM-DD) if due, or None if not due.
    Handles midnight wrap-around if target is late evening and evaluated just after midnight.
    """
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("UTC")

    local_dt = now_utc.astimezone(tz)
    cur_min = local_dt.hour * 60 + local_dt.minute

    try:
        parts = str(target_hhmm).strip().split(":")
        h = int(parts[0])
        m = int(parts[1])
        if not (0 <= h <= 23 and 0 <= m <= 59):
            return None
    except Exception:
        return None

    target_min = h * 60 + m
    diff = cur_min - target_min

    if 0 <= diff < window_minutes:
        return local_dt.strftime("%Y-%m-%d")
    elif diff < 0 and (diff + 1440) < window_minutes:
        return (local_dt.date() - timedelta(days=1)).strftime("%Y-%m-%d")

    return None


def _format_forecast_date(dt: Any) -> str:
    """
    Normalizes a datetime or date object to YYYY-MM-DD string.
    """
    if hasattr(dt, "strftime"):
        return dt.strftime("%Y-%m-%d")
    return str(dt)[:10]


def _build_briefing_message(
    wx: Any,
    sub: Dict[str, Any],
    b_type: str,
    due_date: str,
    cell_lat: float,
    cell_lon: float,
) -> Optional[Dict[str, Any]]:
    """
    Builds a structured Expo push notification message payload for morning or evening briefings.
    """
    dev_id = sub["device_id"]
    token = sub.get("expo_push_token")
    city_label = sub.get("city") or "Current Location"
    unit = str(sub.get("temp_unit") or "F").strip().upper()
    if unit not in ("F", "C"):
        unit = "F"

    if b_type == "morning":
        daily_item = next(
            (d for d in wx.daily if _format_forecast_date(d.date) == due_date),
            wx.daily[0] if wx.daily else None,
        )
        if daily_item is not None:
            if _format_forecast_date(daily_item.date) == due_date:
                raw_high = max(daily_item.maxTemperature, wx.current.tempMax)
                raw_low = min(daily_item.minTemperature, wx.current.tempMin)
            else:
                raw_high = daily_item.maxTemperature
                raw_low = daily_item.minTemperature
        else:
            raw_high = wx.current.tempMax
            raw_low = wx.current.tempMin
        high = convert_temp_c(raw_high, unit)
        low = convert_temp_c(raw_low, unit)
        cond_obj = daily_item.condition if daily_item is not None else wx.current.condition
        cond = str(cond_obj.value if hasattr(cond_obj, "value") else cond_obj)
        pop = int(daily_item.precipitationChance or 0) if daily_item is not None else 0
        tail = f"{pop}% chance of precip." if pop >= 30 else "Dry atmospheric conditions."
        title = f"☀️ Morning Briefing • {city_label}"
        body = f"Today: {cond}. High {high}°{unit} / Low {low}°{unit}. {tail}"
        msg_data = {
            "type": "briefing_morning",
            "date": due_date,
            "temp_unit": unit,
            "cell": [cell_lat, cell_lon],
        }
    elif b_type == "evening":
        tomorrow_str = (date.fromisoformat(due_date) + timedelta(days=1)).strftime("%Y-%m-%d")
        next_item = next(
            (d for d in wx.daily if _format_forecast_date(d.date) == tomorrow_str),
            wx.daily[1] if len(wx.daily) > 1 else (wx.daily[0] if wx.daily else None),
        )
        raw_high = next_item.maxTemperature if next_item is not None else wx.current.tempMax
        raw_low = next_item.minTemperature if next_item is not None else wx.current.tempMin
        high = convert_temp_c(raw_high, unit)
        low = convert_temp_c(raw_low, unit)
        cond_obj = next_item.condition if next_item is not None else wx.current.condition
        cond = str(cond_obj.value if hasattr(cond_obj, "value") else cond_obj)
        title = f"🌙 Evening Outlook • {city_label}"
        body = f"Tomorrow's Outlook: {cond}. High {high}°{unit} / Low {low}°{unit}."
        msg_data = {
            "type": "briefing_evening",
            "date": tomorrow_str,
            "temp_unit": unit,
            "cell": [cell_lat, cell_lon],
        }
    else:
        return None

    return {
        "to": token,
        "title": title,
        "body": body,
        "sound": "default",
        "priority": "default",
        "interruptionLevel": "active",
        "channelId": "daily-briefings",
        "data": msg_data,
        "device_id": dev_id,
        "is_severe": False,
        "apns_device_token": sub.get("apns_device_token"),
        "apns_environment": sub.get("apns_environment"),
        "apns_priority": 5,
        "apns_expiration": None,
        "apns_collapse_id": _build_collapse_id("briefing", due_date),
    }


def _lookup_cached_cell_weather(
    cell_lat: float,
    cell_lon: float,
    sub_list: List[Dict[str, Any]],
    now_utc: datetime,
) -> Optional[Any]:
    """
    Returns a fresh (< 30 min) cached WeatherResponse from weather_service._cache
    for this spatial cell or nearby subscriber coordinates without triggering network I/O.
    """
    cache = getattr(weather_service, "_cache", None)
    if not cache:
        return None

    candidate_keys: List[str] = [f"{cell_lat:.2f}:{cell_lon:.2f}"]
    for s in sub_list:
        try:
            sk = f"{float(s['lat']):.2f}:{float(s['lon']):.2f}"
            if sk not in candidate_keys:
                candidate_keys.append(sk)
        except Exception:
            continue

    def _fresh_wx(entry: Any) -> Optional[Any]:
        if not isinstance(entry, dict):
            return None
        cached_at = entry.get("cached_at")
        wx_obj = entry.get("data")
        if not isinstance(cached_at, datetime) or wx_obj is None or not hasattr(wx_obj, "current"):
            return None
        if (now_utc - cached_at).total_seconds() < PUSH_WEATHER_CACHE_MAX_AGE_SECONDS:
            return wx_obj
        return None

    for ck in candidate_keys:
        wx_obj = _fresh_wx(cache.get(ck))
        if wx_obj is not None:
            return wx_obj

    for ck, entry in list(cache.items()):
        if not isinstance(ck, str) or ":" not in ck:
            continue
        try:
            k_lat_s, k_lon_s = ck.split(":", 1)
            if abs(float(k_lat_s) - cell_lat) <= 0.05 and abs(float(k_lon_s) - cell_lon) <= 0.05:
                wx_obj = _fresh_wx(entry)
                if wx_obj is not None:
                    return wx_obj
        except Exception:
            continue

    return None


def _extract_doppler_context(
    cell_lat: float,
    cell_lon: float,
    cached_wx: Optional[Any],
    now_utc: datetime,
) -> Optional[Dict[str, Any]]:
    """
    Builds keyword context for doppler_service.get_point_nowcast from cached
    WeatherResponse or station_service._station_cache when available.
    Returns None if no live cached context exists.
    """
    if cached_wx is not None and getattr(cached_wx, "current", None) is not None:
        cur = cached_wx.current
        return {
            "temp_c": cur.temperature,
            "dewpoint_c": cur.dewPoint,
            "station_wet": bool(cur.localStationWx),
            "station_checked": bool(
                cur.localStationName and (cur.localStationDistanceKm or 99.0) <= 35.0
            ),
            "precip_type": cur.precipType,
        }

    st_cache = getattr(station_service, "_station_cache", None)
    if not st_cache:
        return None

    sector_key = f"{cell_lat:.2f}:{cell_lon:.2f}"
    st_entry = st_cache.get(sector_key)
    if not isinstance(st_entry, dict):
        return None
    cached_at = st_entry.get("cached_at")
    ttl = float(getattr(station_service, "_station_cache_ttl", 300.0))
    if not isinstance(cached_at, datetime) or (now_utc - cached_at).total_seconds() >= ttl:
        return None

    candidates = st_entry.get("candidates") or []
    if not candidates:
        return None

    _, st_comp = station_service._compute_composite_and_readings(
        candidates, cell_lat, cell_lon, 0.0
    )
    if not st_comp:
        return None

    return {
        "temp_c": st_comp.get("temperature_c"),
        "dewpoint_c": st_comp.get("dewpoint_c"),
        "station_wet": bool(st_comp.get("wx_condition") is not None or st_comp.get("wx_string")),
        "station_checked": bool((st_comp.get("closest_distance_km") or 99.0) <= 35.0),
        "precip_type": None,
    }


def _format_wind_speed(speed_kmh: float, wind_unit: str) -> Tuple[int, str]:
    unit = str(wind_unit or "mph").strip().lower()
    if unit == "kmh":
        return int(round(speed_kmh)), "km/h"
    if unit == "kt":
        return int(round(speed_kmh * 0.539957)), "kt"
    if unit == "ms":
        return int(round(speed_kmh / 3.6)), "m/s"
    return int(round(speed_kmh * 0.621371)), "mph"


def _aqi_fallback_category(us_aqi: int) -> str:
    if us_aqi >= 301:
        return "Hazardous"
    if us_aqi >= 201:
        return "Very Unhealthy"
    if us_aqi >= 151:
        return "Unhealthy"
    if us_aqi >= 101:
        return "Unhealthy for Sensitive Groups"
    if us_aqi >= 51:
        return "Moderate"
    return "Good"


class PushWorker:
    """
    Scalable O(1) Spatial Cell Push Notification & Anti-Spam Engine:
    - Quantizes devices into 0.05° (~5km) spatial cells
    - O(1) RAM NEXRAD Doppler 60-min nowcast evaluation per cell
    - Anti-bounce hysteresis state machine (IDLE, APPROACHING, ACTIVE, COOLDOWN) + 90-min cooldown
    - Severe weather (NWS) polygon deduplication & DND breakthrough
    - Daily Briefing & Evening Outlook local-time scheduling with deduplication
    - Batch Expo Push Dispatch (up to 100 per chunk)
    """

    def __init__(self):
        self._db_path = self._resolve_db_path()
        self._lock = asyncio.Lock()
        self._sqlite_lock = threading_lock = None  # thread-safety handled per connection
        self._cell_alerts_cache: Dict[Tuple[float, float], Tuple[float, List[WeatherAlertModel]]] = {}
        self._cell_alert_cache_ttl = 300.0  # 5 minutes
        self._apns_client = ApnsAlertClient()
        self._last_ambient_fetch: Dict[Tuple[float, float], float] = {}

        # Diagnostic counters
        self._last_run_at: Optional[str] = None
        self._last_run_duration_ms: Optional[float] = None
        self._recent_dispatches = 0
        self._recent_briefing_dispatches = 0
        self._recent_suppressed_dnd = 0
        self._recent_suppressed_cooldown = 0
        self._recent_suppressed_severe_active = 0

        self._init_sqlite()

    def _resolve_db_path(self) -> Path:
        try:
            settings.data_dir.mkdir(parents=True, exist_ok=True)
            test_file = settings.data_dir / ".write_test"
            test_file.touch()
            test_file.unlink()
            return settings.data_dir / "push_subscriptions.db"
        except Exception:
            fallback = Path(__file__).resolve().parent.parent.parent / "data"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback / "push_subscriptions.db"

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _init_sqlite(self):
        with self._get_connection() as conn:
            # 1. Device subscriptions table (overwriting coordinates in-place, zero history trail)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS push_subscriptions (
                    device_id TEXT PRIMARY KEY,
                    expo_push_token TEXT,
                    apns_device_token TEXT,
                    apns_environment TEXT,
                    platform TEXT,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    cell_lat REAL NOT NULL,
                    cell_lon REAL NOT NULL,
                    timezone TEXT NOT NULL DEFAULT 'UTC',
                    notifications_enabled INTEGER NOT NULL DEFAULT 1,
                    dnd_enabled INTEGER NOT NULL DEFAULT 0,
                    dnd_start_time TEXT NOT NULL DEFAULT '22:00',
                    dnd_end_time TEXT NOT NULL DEFAULT '07:00',
                    dnd_severe_breakthrough INTEGER NOT NULL DEFAULT 1,
                    precip_alerts_enabled INTEGER NOT NULL DEFAULT 1,
                    precip_sensitivity TEXT NOT NULL DEFAULT 'any',
                    severe_alerts_enabled INTEGER NOT NULL DEFAULT 1,
                    city TEXT NOT NULL DEFAULT 'Current Location',
                    temp_unit TEXT NOT NULL DEFAULT 'F',
                    wind_unit TEXT NOT NULL DEFAULT 'mph',
                    morning_briefing_enabled INTEGER NOT NULL DEFAULT 0,
                    morning_briefing_time TEXT NOT NULL DEFAULT '07:30',
                    evening_outlook_enabled INTEGER NOT NULL DEFAULT 0,
                    evening_outlook_time TEXT NOT NULL DEFAULT '20:00',
                    freeze_alert_enabled INTEGER NOT NULL DEFAULT 1,
                    aqi_alert_enabled INTEGER NOT NULL DEFAULT 1,
                    wind_alert_threshold_mph INTEGER NOT NULL DEFAULT 35,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_push_subs_cell ON push_subscriptions (cell_lat, cell_lon);"
            )

            # Auto-migrate missing columns for existing tables
            existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(push_subscriptions)").fetchall()}
            subscription_columns_to_add = [
                ("city", "TEXT NOT NULL DEFAULT 'Current Location'"),
                ("temp_unit", "TEXT NOT NULL DEFAULT 'F'"),
                ("wind_unit", "TEXT NOT NULL DEFAULT 'mph'"),
                ("morning_briefing_enabled", "INTEGER NOT NULL DEFAULT 0"),
                ("morning_briefing_time", "TEXT NOT NULL DEFAULT '07:30'"),
                ("evening_outlook_enabled", "INTEGER NOT NULL DEFAULT 0"),
                ("evening_outlook_time", "TEXT NOT NULL DEFAULT '20:00'"),
                ("freeze_alert_enabled", "INTEGER NOT NULL DEFAULT 1"),
                ("aqi_alert_enabled", "INTEGER NOT NULL DEFAULT 1"),
                ("wind_alert_threshold_mph", "INTEGER NOT NULL DEFAULT 35"),
                ("apns_device_token", "TEXT"),
                ("apns_environment", "TEXT"),
                ("platform", "TEXT"),
            ]
            for col_name, col_def in subscription_columns_to_add:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE push_subscriptions ADD COLUMN {col_name} {col_def};")

            # 2. Dispatched NWS alerts ledger (for (device_id, alert_id) deduplication)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dispatched_nws_alerts (
                    device_id TEXT NOT NULL,
                    alert_id TEXT NOT NULL,
                    dispatched_at TEXT NOT NULL,
                    PRIMARY KEY (device_id, alert_id)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dispatched_alert_dev ON dispatched_nws_alerts (device_id);"
            )

            # 3. Dispatched briefings ledger (for (device_id, briefing_type, local_date) deduplication)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dispatched_briefings (
                    device_id TEXT NOT NULL,
                    briefing_type TEXT NOT NULL,
                    local_date TEXT NOT NULL,
                    dispatched_at TEXT NOT NULL,
                    PRIMARY KEY (device_id, briefing_type, local_date)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dispatched_briefings_date ON dispatched_briefings (local_date);"
            )

            # 3b. Dispatched ambient alerts ledger (12h cooldown per (device_id, alert_type))
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dispatched_ambient_alerts (
                    device_id TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    dispatched_at TEXT NOT NULL,
                    PRIMARY KEY (device_id, alert_type)
                );
                """
            )

            # 4. Device precipitation notification history (for 90-min cooldown tracking)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS device_precip_history (
                    device_id TEXT PRIMARY KEY,
                    last_precip_notified_at TEXT NOT NULL,
                    last_precip_event TEXT
                );
                """
            )

            # 5. Cell precipitation state machine persistence
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cell_precip_state (
                    cell_key TEXT PRIMARY KEY,
                    state TEXT NOT NULL DEFAULT 'IDLE',
                    state_updated_at TEXT NOT NULL,
                    rain_stopped_at TEXT
                );
                """
            )
            conn.commit()

    async def register_subscription(self, req: PushSubscriptionRegisterRequest) -> PushSubscriptionResponse:
        """
        Registers or updates a client push subscription.
        Quantizes coordinates to 0.05° spatial cell and overwrites in-place.
        """
        cell_lat, cell_lon = quantize_cell(req.lat, req.lon)
        now_iso = datetime.now(timezone.utc).isoformat()
        apns_token = req.apns_device_token.strip() if _is_valid_apns_token(req.apns_device_token) else None

        def _do_upsert():
            with self._get_connection() as conn:
                prev = conn.execute(
                    "SELECT morning_briefing_time, evening_outlook_time FROM push_subscriptions WHERE device_id = ?",
                    (req.device_id,),
                ).fetchone()

                conn.execute(
                    """
                    INSERT INTO push_subscriptions (
                        device_id, expo_push_token, apns_device_token, apns_environment, platform,
                        lat, lon, cell_lat, cell_lon, timezone,
                        notifications_enabled, dnd_enabled, dnd_start_time, dnd_end_time,
                        dnd_severe_breakthrough, precip_alerts_enabled, precip_sensitivity,
                        severe_alerts_enabled, city, temp_unit, wind_unit,
                        morning_briefing_enabled, morning_briefing_time,
                        evening_outlook_enabled, evening_outlook_time,
                        freeze_alert_enabled, aqi_alert_enabled, wind_alert_threshold_mph,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(device_id) DO UPDATE SET
                        expo_push_token = excluded.expo_push_token,
                        apns_device_token = excluded.apns_device_token,
                        apns_environment = excluded.apns_environment,
                        platform = excluded.platform,
                        lat = excluded.lat,
                        lon = excluded.lon,
                        cell_lat = excluded.cell_lat,
                        cell_lon = excluded.cell_lon,
                        timezone = excluded.timezone,
                        notifications_enabled = excluded.notifications_enabled,
                        dnd_enabled = excluded.dnd_enabled,
                        dnd_start_time = excluded.dnd_start_time,
                        dnd_end_time = excluded.dnd_end_time,
                        dnd_severe_breakthrough = excluded.dnd_severe_breakthrough,
                        precip_alerts_enabled = excluded.precip_alerts_enabled,
                        precip_sensitivity = excluded.precip_sensitivity,
                        severe_alerts_enabled = excluded.severe_alerts_enabled,
                        city = excluded.city,
                        temp_unit = excluded.temp_unit,
                        wind_unit = excluded.wind_unit,
                        morning_briefing_enabled = excluded.morning_briefing_enabled,
                        morning_briefing_time = excluded.morning_briefing_time,
                        evening_outlook_enabled = excluded.evening_outlook_enabled,
                        evening_outlook_time = excluded.evening_outlook_time,
                        freeze_alert_enabled = excluded.freeze_alert_enabled,
                        aqi_alert_enabled = excluded.aqi_alert_enabled,
                        wind_alert_threshold_mph = excluded.wind_alert_threshold_mph,
                        updated_at = excluded.updated_at;
                    """,
                    (
                        req.device_id,
                        req.expo_push_token,
                        apns_token,
                        req.apns_environment,
                        req.platform,
                        req.lat,
                        req.lon,
                        cell_lat,
                        cell_lon,
                        req.timezone,
                        1 if req.notifications_enabled else 0,
                        1 if req.dnd_enabled else 0,
                        req.dnd_start_time,
                        req.dnd_end_time,
                        1 if req.dnd_severe_breakthrough else 0,
                        1 if req.precip_alerts_enabled else 0,
                        req.precip_sensitivity,
                        1 if req.severe_alerts_enabled else 0,
                        req.city,
                        req.temp_unit,
                        req.wind_unit,
                        1 if req.morning_briefing_enabled else 0,
                        req.morning_briefing_time,
                        1 if req.evening_outlook_enabled else 0,
                        req.evening_outlook_time,
                        1 if req.freeze_alert_enabled else 0,
                        1 if req.aqi_alert_enabled else 0,
                        req.wind_alert_threshold_mph,
                        now_iso,
                    ),
                )

                if prev is not None:
                    if prev["morning_briefing_time"] != req.morning_briefing_time:
                        conn.execute(
                            "DELETE FROM dispatched_briefings WHERE device_id = ? AND briefing_type = 'morning'",
                            (req.device_id,),
                        )
                    if prev["evening_outlook_time"] != req.evening_outlook_time:
                        conn.execute(
                            "DELETE FROM dispatched_briefings WHERE device_id = ? AND briefing_type = 'evening'",
                            (req.device_id,),
                        )

                conn.commit()

        await asyncio.to_thread(_do_upsert)

        return PushSubscriptionResponse(
            device_id=req.device_id,
            expo_push_token=req.expo_push_token,
            has_apns_token=bool(apns_token),
            lat=req.lat,
            lon=req.lon,
            cell_lat=cell_lat,
            cell_lon=cell_lon,
            timezone=req.timezone,
            notifications_enabled=req.notifications_enabled,
            dnd_enabled=req.dnd_enabled,
            dnd_start_time=req.dnd_start_time,
            dnd_end_time=req.dnd_end_time,
            dnd_severe_breakthrough=req.dnd_severe_breakthrough,
            precip_alerts_enabled=req.precip_alerts_enabled,
            precip_sensitivity=req.precip_sensitivity,
            severe_alerts_enabled=req.severe_alerts_enabled,
            city=req.city,
            temp_unit=req.temp_unit,
            wind_unit=req.wind_unit,
            morning_briefing_enabled=req.morning_briefing_enabled,
            morning_briefing_time=req.morning_briefing_time,
            evening_outlook_enabled=req.evening_outlook_enabled,
            evening_outlook_time=req.evening_outlook_time,
            freeze_alert_enabled=req.freeze_alert_enabled,
            aqi_alert_enabled=req.aqi_alert_enabled,
            wind_alert_threshold_mph=req.wind_alert_threshold_mph,
            server_briefings_supported=(
                _is_valid_expo_token(req.expo_push_token)
                or (bool(apns_token) and self._apns_client.is_configured())
            ),
            updated_at=now_iso,
        )

    async def unregister_subscription(self, device_id: str) -> bool:
        """
        Removes a client device subscription.
        """
        def _do_delete():
            with self._get_connection() as conn:
                cur = conn.execute("DELETE FROM push_subscriptions WHERE device_id = ?", (device_id,))
                conn.commit()
                return cur.rowcount > 0

        return await asyncio.to_thread(_do_delete)

    async def update_subscription_location_if_moved(
        self,
        device_id: str,
        lat: float,
        lon: float,
        city: Optional[str] = None,
    ) -> bool:
        """
        Updates an existing device push subscription's coordinates, 0.05° spatial cell,
        and optional city label in-place ONLY if the device moved into a different spatial cell.
        Never creates a new subscription if device_id is not registered.
        """
        clean_id = (device_id or "").strip()
        if not clean_id:
            return False

        new_cell_lat, new_cell_lon = quantize_cell(lat, lon)
        now_iso = datetime.now(timezone.utc).isoformat()
        incoming_city = (city or "").strip()

        def _do_update() -> bool:
            with self._get_connection() as conn:
                row = conn.execute(
                    "SELECT cell_lat, cell_lon, city FROM push_subscriptions WHERE device_id = ?",
                    (clean_id,),
                ).fetchone()
                if row is None:
                    return False

                same_cell = (
                    abs(float(row["cell_lat"]) - new_cell_lat) < 1e-4
                    and abs(float(row["cell_lon"]) - new_cell_lon) < 1e-4
                )
                if same_cell:
                    return False

                if incoming_city and incoming_city != "Current Location":
                    resolved_city = incoming_city
                else:
                    resolved_city = "Current Location"

                conn.execute(
                    """
                    UPDATE push_subscriptions
                    SET lat = ?, lon = ?, cell_lat = ?, cell_lon = ?, city = ?, updated_at = ?
                    WHERE device_id = ?
                    """,
                    (
                        lat,
                        lon,
                        new_cell_lat,
                        new_cell_lon,
                        resolved_city,
                        now_iso,
                        clean_id,
                    ),
                )
                conn.commit()
                return True

        return await asyncio.to_thread(_do_update)

    async def get_stats(self) -> NotificationStatsResponse:
        """
        Returns real-time diagnostics and subscription statistics.
        """
        def _do_stats():
            with self._get_connection() as conn:
                row_total = conn.execute("SELECT COUNT(*) AS c FROM push_subscriptions").fetchone()
                total = row_total["c"] if row_total else 0

                row_active = conn.execute(
                    """
                    SELECT COUNT(*) AS c FROM push_subscriptions
                    WHERE notifications_enabled = 1
                      AND (
                        (expo_push_token IS NOT NULL AND expo_push_token != '')
                        OR (apns_device_token IS NOT NULL AND apns_device_token != '')
                      )
                    """
                ).fetchone()
                active = row_active["c"] if row_active else 0

                row_cells = conn.execute(
                    """
                    SELECT COUNT(DISTINCT cell_lat || ',' || cell_lon) AS c
                    FROM push_subscriptions
                    WHERE notifications_enabled = 1
                    """
                ).fetchone()
                unique_cells = row_cells["c"] if row_cells else 0

                # Cell states breakdown
                cell_states: Dict[str, int] = {"IDLE": 0, "APPROACHING": 0, "ACTIVE": 0, "COOLDOWN": 0}
                for r in conn.execute("SELECT state, COUNT(*) as c FROM cell_precip_state GROUP BY state"):
                    st = r["state"]
                    if st in cell_states:
                        cell_states[st] = r["c"]

                return total, active, unique_cells, cell_states

        total, active, unique_cells, cell_states = await asyncio.to_thread(_do_stats)

        return NotificationStatsResponse(
            total_subscriptions=total,
            active_subscriptions=active,
            unique_cells=unique_cells,
            cell_states=cell_states,
            last_run_at=self._last_run_at,
            last_run_duration_ms=self._last_run_duration_ms,
            recent_dispatches=self._recent_dispatches,
            recent_briefing_dispatches=self._recent_briefing_dispatches,
            recent_suppressed_dnd=self._recent_suppressed_dnd,
            recent_suppressed_cooldown=self._recent_suppressed_cooldown,
            recent_suppressed_severe_active=self._recent_suppressed_severe_active,
            status="operational",
        )

    async def evaluate_and_dispatch(self) -> Dict[str, Any]:
        """
        Main worker execution cycle:
        1. Query and group all active subscriptions by unique 5km grid cell.
        2. Query in-memory Doppler radar nowcast in O(1) RAM time per cell.
        3. Evaluate anti-bounce hysteresis state machine & 90-min storm cooldown.
        4. Query and cache NWS polygon severe alerts per cell.
        5. Check local DND window & severe breakthrough.
        6. Evaluate local daily morning & evening briefings with deduplication.
        7. Batch dispatch up to 100 push messages at a time via Expo Push API.
        """
        async with self._lock:
            start_t = time.perf_counter()
            now_utc = datetime.now(timezone.utc)
            self._last_run_at = now_utc.isoformat()

            dispatched_count = 0
            briefing_dispatches = 0
            suppressed_dnd = 0
            suppressed_cooldown = 0
            suppressed_severe_active = 0

            # 1. Fetch active subscriptions and group by unique cell
            def _load_subs_and_states():
                nws_cutoff_iso = (now_utc - timedelta(days=14)).isoformat()
                briefings_cutoff_date = (now_utc.date() - timedelta(days=10)).strftime("%Y-%m-%d")
                ambient_cutoff_iso = (now_utc - timedelta(hours=12)).isoformat()

                with self._get_connection() as conn:
                    subs = conn.execute(
                        """
                        SELECT device_id, expo_push_token, apns_device_token, apns_environment, platform,
                               lat, lon, cell_lat, cell_lon,
                               timezone, notifications_enabled, dnd_enabled, dnd_start_time,
                               dnd_end_time, dnd_severe_breakthrough, precip_alerts_enabled,
                               precip_sensitivity, severe_alerts_enabled,
                               city, temp_unit, wind_unit,
                               morning_briefing_enabled, morning_briefing_time,
                               evening_outlook_enabled, evening_outlook_time,
                               freeze_alert_enabled, aqi_alert_enabled, wind_alert_threshold_mph
                        FROM push_subscriptions
                        WHERE notifications_enabled = 1
                          AND (
                            (apns_device_token IS NOT NULL AND apns_device_token != '')
                            OR (
                              expo_push_token IS NOT NULL
                              AND (expo_push_token LIKE 'ExponentPushToken[%' OR expo_push_token LIKE 'ExpoPushToken[%')
                            )
                          )
                        """
                    ).fetchall()

                    # Load cell states
                    c_states = {}
                    for row in conn.execute("SELECT cell_key, state, state_updated_at, rain_stopped_at FROM cell_precip_state"):
                        c_states[row["cell_key"]] = {
                            "state": row["state"],
                            "state_updated_at": row["state_updated_at"],
                            "rain_stopped_at": row["rain_stopped_at"],
                        }

                    # Load device precip history
                    dev_history = {}
                    for row in conn.execute("SELECT device_id, last_precip_notified_at FROM device_precip_history"):
                        dev_history[row["device_id"]] = row["last_precip_notified_at"]

                    # Load dispatched NWS alerts (last 14 days)
                    dispatched_alerts: Set[Tuple[str, str]] = set()
                    for row in conn.execute(
                        "SELECT device_id, alert_id FROM dispatched_nws_alerts WHERE dispatched_at >= ?",
                        (nws_cutoff_iso,),
                    ):
                        dispatched_alerts.add((row["device_id"], row["alert_id"]))

                    # Load dispatched briefings (last 10 days)
                    dispatched_briefings: Set[Tuple[str, str, str]] = set()
                    for row in conn.execute(
                        "SELECT device_id, briefing_type, local_date FROM dispatched_briefings WHERE local_date >= ?",
                        (briefings_cutoff_date,),
                    ):
                        dispatched_briefings.add((row["device_id"], row["briefing_type"], row["local_date"]))

                    # Load dispatched ambient alerts (last 12 hours)
                    dispatched_ambient_map: Dict[Tuple[str, str], str] = {}
                    for row in conn.execute(
                        "SELECT device_id, alert_type, dispatched_at FROM dispatched_ambient_alerts WHERE dispatched_at >= ?",
                        (ambient_cutoff_iso,),
                    ):
                        dispatched_ambient_map[(row["device_id"], row["alert_type"])] = row["dispatched_at"]

                    return (
                        [dict(s) for s in subs],
                        c_states,
                        dev_history,
                        dispatched_alerts,
                        dispatched_briefings,
                        dispatched_ambient_map,
                    )

            (
                raw_subs,
                cell_states_map,
                dev_history_map,
                dispatched_nws_set,
                dispatched_briefings_set,
                dispatched_ambient_map,
            ) = await asyncio.to_thread(_load_subs_and_states)

            if not raw_subs:
                self._last_run_duration_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
                self._recent_briefing_dispatches = 0
                return {
                    "evaluated_cells": 0,
                    "dispatched": 0,
                    "briefing_dispatches": 0,
                    "duration_ms": self._last_run_duration_ms,
                }

            # Group subscriptions by cell
            cells: Dict[Tuple[float, float], List[Dict[str, Any]]] = {}
            for s in raw_subs:
                cell_k = (float(s["cell_lat"]), float(s["cell_lon"]))
                cells.setdefault(cell_k, []).append(s)

            messages_to_dispatch: List[Dict[str, Any]] = []
            updated_cell_states: Dict[str, Tuple[str, str, Optional[str]]] = {}

            # Clean expired cell alert caches (> 5 minutes)
            now_ts = time.time()
            self._cell_alerts_cache = {
                k: v for k, v in self._cell_alerts_cache.items() if (now_ts - v[0]) < self._cell_alert_cache_ttl
            }

            client = http_pool.get_client()
            now_iso = now_utc.isoformat()
            now_epoch = now_utc.timestamp()

            # Prune expired Tier C cold-cell fetch timestamps (> 60 minutes)
            self._last_ambient_fetch = {
                k: ts for k, ts in self._last_ambient_fetch.items()
                if (now_epoch - ts) < AMBIENT_REFRESH_INTERVAL
            }

            # 2. Iterate each unique cell (O(1) Doppler evaluation per cell)
            for (cell_lat, cell_lon), sub_list in cells.items():
                cell_key = f"{cell_lat:.4f},{cell_lon:.4f}"
                curr_cell_info = cell_states_map.get(cell_key, {
                    "state": "IDLE",
                    "state_updated_at": now_iso,
                    "rain_stopped_at": None,
                })
                current_cell_state = curr_cell_info["state"]
                rain_stopped_dt: Optional[datetime] = None
                if curr_cell_info.get("rain_stopped_at"):
                    try:
                        rain_stopped_dt = datetime.fromisoformat(curr_cell_info["rain_stopped_at"])
                    except Exception:
                        rain_stopped_dt = None

                # Reuse fresh cached weather / station context when available (zero extra network calls)
                cached_wx = _lookup_cached_cell_weather(cell_lat, cell_lon, sub_list, now_utc)
                doppler_ctx = _extract_doppler_context(cell_lat, cell_lon, cached_wx, now_utc)

                # Fetch in-memory Doppler radar telemetry in O(1) RAM time
                try:
                    if doppler_ctx:
                        telemetry = await doppler_service.get_point_nowcast(cell_lat, cell_lon, **doppler_ctx)
                    else:
                        telemetry = await doppler_service.get_point_nowcast(cell_lat, cell_lon)
                except Exception as e:
                    logger.warning(f"Failed to query doppler telemetry for cell {cell_key}: {e}")
                    telemetry = None

                rates_60m = telemetry.minuteByMinuteRates if (telemetry and telemetry.minuteByMinuteRates) else [0.0] * 61
                is_raining_now = (telemetry is not None) and ((telemetry.precipRateMmHr >= 0.25) or (telemetry.currentDbz >= 18.0))

                # Fetch & cache active NWS alerts for this cell
                cell_alerts: List[WeatherAlertModel] = []
                if db_manager.is_us_region(cell_lat, cell_lon):
                    if (cell_lat, cell_lon) in self._cell_alerts_cache:
                        cell_alerts = self._cell_alerts_cache[(cell_lat, cell_lon)][1]
                    else:
                        try:
                            cell_alerts = await weather_service._fetch_nws_polygon_alerts(client, cell_lat, cell_lon)
                            self._cell_alerts_cache[(cell_lat, cell_lon)] = (now_ts, cell_alerts)
                        except Exception as e:
                            logger.warning(f"Failed to fetch NWS alerts for cell {cell_key}: {e}")
                            cell_alerts = []

                # Filter severe safety alerts
                severe_alerts = [
                    a for a in cell_alerts
                    if (a.severity in ["Extreme", "Severe"]) or (
                        a.urgency in ["Immediate", "Expected"] and a.severity not in ["Minor", "Unknown"]
                    )
                ]
                cell_has_active_severe = len(severe_alerts) > 0

                # -------------------------------------------------------------
                # Tier A: Next-Hour Precipitation & Hysteresis State Machine
                # -------------------------------------------------------------
                if telemetry is not None:
                    new_state = current_cell_state
                    trigger_precip_onset = False
                    escalation_only = False
                    onset_minute: Optional[int] = None
                    max_upcoming_rate = 0.0

                    if is_raining_now:
                        new_state = "ACTIVE"
                        rain_stopped_dt = None
                    else:
                        if current_cell_state == "ACTIVE":
                            # Rain just stopped; enter 90-minute cooldown
                            new_state = "COOLDOWN"
                            rain_stopped_dt = now_utc
                        elif current_cell_state == "COOLDOWN":
                            if rain_stopped_dt and (now_utc - rain_stopped_dt).total_seconds() >= COOLDOWN_SECONDS:
                                new_state = "IDLE"
                                rain_stopped_dt = None
                            else:
                                new_state = "COOLDOWN"

                        if new_state == "IDLE":
                            onset_minute = _find_persistent_onset(rates_60m, 0.25)
                            if onset_minute is not None:
                                max_upcoming_rate = max(rates_60m[onset_minute:])
                                new_state = "APPROACHING"
                                trigger_precip_onset = True

                        elif new_state == "APPROACHING":
                            if settings.zus_accuracy_v2:
                                onset_minute = _find_persistent_onset(rates_60m, 0.25)
                                if onset_minute is None:
                                    new_state = "IDLE"
                                else:
                                    max_upcoming_rate = max(rates_60m[onset_minute:])
                                    if max_upcoming_rate >= PRECIP_SENSITIVITY_THRESHOLDS["moderate"]:
                                        trigger_precip_onset = True
                                        escalation_only = True
                            else:
                                # If storm has dissipated completely, revert to IDLE
                                any_upcoming = any(r >= 0.25 for r in rates_60m[1:])
                                if not any_upcoming:
                                    new_state = "IDLE"

                    # Persist updated cell state
                    rain_stopped_str = rain_stopped_dt.isoformat() if rain_stopped_dt else None
                    updated_cell_states[cell_key] = (new_state, now_iso, rain_stopped_str)

                    # Anti-bounce rule: suppress Tier A rain onset if Tier B severe alert is active in this cell
                    if trigger_precip_onset and cell_has_active_severe:
                        trigger_precip_onset = False
                        suppressed_severe_active += len(sub_list)

                    # Evaluate subscribers for Tier A onset
                    if trigger_precip_onset and onset_minute is not None:
                        raw_phase = (
                            (
                                getattr(telemetry, "radarPrecipPhase", None)
                                or (doppler_ctx.get("precip_type") if doppler_ctx else None)
                                or ""
                            )
                            .strip()
                            .lower()
                        )
                        if raw_phase == "snow":
                            intensity_label = "Snow"
                        elif raw_phase in ("sleet", "mix", "wintry_mix", "freezing_rain", "ice", "hail"):
                            intensity_label = "Wintry mix"
                        elif max_upcoming_rate >= 6.0:
                            intensity_label = "Heavy rain"
                        elif max_upcoming_rate >= 1.5:
                            intensity_label = "Moderate rain"
                        else:
                            intensity_label = "Light rain"

                        if onset_minute <= 2:
                            precip_body = f"{intensity_label} starting in a couple of minutes."
                        else:
                            precip_body = f"{intensity_label} starting in ~{onset_minute} min."

                        for sub in sub_list:
                            if not sub.get("precip_alerts_enabled", 1):
                                continue

                            # Check subscriber sensitivity threshold
                            sens = sub.get("precip_sensitivity", "any")
                            if escalation_only and sens == "any":
                                continue
                            req_rate = PRECIP_SENSITIVITY_THRESHOLDS.get(sens, 0.25)
                            if max_upcoming_rate < req_rate:
                                continue

                            dev_id = sub["device_id"]

                            # Check DND window (Tier A is ALWAYS suppressed during DND)
                            if sub.get("dnd_enabled"):
                                if is_in_dnd_window(
                                    now_utc,
                                    sub.get("timezone", "UTC"),
                                    sub.get("dnd_start_time", "22:00"),
                                    sub.get("dnd_end_time", "07:00"),
                                ):
                                    suppressed_dnd += 1
                                    continue

                            # Check per-device 90-minute storm cooldown
                            last_notified_str = dev_history_map.get(dev_id)
                            if last_notified_str:
                                try:
                                    last_notified_dt = datetime.fromisoformat(last_notified_str)
                                    if (now_utc - last_notified_dt).total_seconds() < COOLDOWN_SECONDS:
                                        suppressed_cooldown += 1
                                        continue
                                except Exception:
                                    pass

                            # Valid Tier A push message
                            token = sub.get("expo_push_token")
                            messages_to_dispatch.append({
                                "to": token,
                                "title": "Precipitation Alert",
                                "body": precip_body,
                                "sound": "default",
                                "priority": "default",
                                "interruptionLevel": "active",
                                "channelId": "weather-alerts",
                                "data": {
                                    "type": "precip",
                                    "onset_minutes": onset_minute,
                                    "max_rate_mmhr": round(max_upcoming_rate, 2),
                                    "cell": [cell_lat, cell_lon],
                                },
                                "device_id": dev_id,
                                "is_severe": False,
                                "dedup_kind": "precip",
                                "dedup_key": dev_id,
                                "apns_device_token": sub.get("apns_device_token"),
                                "apns_environment": sub.get("apns_environment"),
                                "apns_priority": 10,
                                "apns_expiration": int(now_epoch) + 1800,
                                "apns_collapse_id": _build_collapse_id("precip", cell_key),
                            })
                            dev_history_map[dev_id] = now_iso

                # -------------------------------------------------------------
                # Tier B: Critical & Severe Safety (NWS Warnings)
                # -------------------------------------------------------------
                for alert in severe_alerts:
                    for sub in sub_list:
                        if not sub.get("severe_alerts_enabled", 1):
                            continue

                        dev_id = sub["device_id"]
                        dedup_key = (dev_id, alert.id)
                        if dedup_key in dispatched_nws_set:
                            continue

                        in_dnd = False
                        if sub.get("dnd_enabled"):
                            in_dnd = is_in_dnd_window(
                                now_utc,
                                sub.get("timezone", "UTC"),
                                sub.get("dnd_start_time", "22:00"),
                                sub.get("dnd_end_time", "07:00"),
                            )

                        if in_dnd and not sub.get("dnd_severe_breakthrough", 1):
                            suppressed_dnd += 1
                            continue

                        # Determine interruption level (time-sensitive for both Severe and Extreme)
                        interruption_level = "time-sensitive"
                        token = sub.get("expo_push_token")

                        messages_to_dispatch.append({
                            "to": token,
                            "title": f"⚠️ {alert.event}",
                            "body": _format_alert_notification_body(alert),
                            "sound": "default",
                            "priority": "high",
                            "interruptionLevel": interruption_level,
                            "channelId": "severe-weather",
                            "data": {
                                "type": "severe",
                                "alert_id": alert.id,
                                "event": alert.event,
                                "severity": alert.severity,
                                "urgency": alert.urgency,
                                "url": alert.url,
                                "cell": [cell_lat, cell_lon],
                            },
                            "device_id": dev_id,
                            "is_severe": True,
                            "dedup_kind": "nws",
                            "dedup_key": dedup_key,
                            "apns_device_token": sub.get("apns_device_token"),
                            "apns_environment": sub.get("apns_environment"),
                            "apns_priority": 10,
                            "apns_expiration": int(now_epoch) + 3600,
                            "apns_collapse_id": _build_collapse_id("alert", str(alert.id)),
                        })
                        dispatched_nws_set.add(dedup_key)

                # -------------------------------------------------------------
                # Tier D: Daily Briefings (Morning Briefing & Evening Outlook)
                # -------------------------------------------------------------
                cell_wx: Optional[Any] = cached_wx
                cell_due_briefings: List[Tuple[Dict[str, Any], str, str]] = []
                for sub in sub_list:
                    dev_id = sub["device_id"]
                    tz_name = sub.get("timezone") or "UTC"

                    if sub.get("morning_briefing_enabled"):
                        m_due = check_briefing_due_local_date(
                            now_utc,
                            tz_name,
                            sub.get("morning_briefing_time") or "07:30",
                        )
                        if m_due and (dev_id, "morning", m_due) not in dispatched_briefings_set:
                            if sub.get("dnd_enabled") and is_in_dnd_window(
                                now_utc,
                                tz_name,
                                sub.get("dnd_start_time", "22:00"),
                                sub.get("dnd_end_time", "07:00"),
                            ):
                                suppressed_dnd += 1
                            else:
                                cell_due_briefings.append((sub, "morning", m_due))

                    if sub.get("evening_outlook_enabled"):
                        e_due = check_briefing_due_local_date(
                            now_utc,
                            tz_name,
                            sub.get("evening_outlook_time") or "20:00",
                        )
                        if e_due and (dev_id, "evening", e_due) not in dispatched_briefings_set:
                            if sub.get("dnd_enabled") and is_in_dnd_window(
                                now_utc,
                                tz_name,
                                sub.get("dnd_start_time", "22:00"),
                                sub.get("dnd_end_time", "07:00"),
                            ):
                                suppressed_dnd += 1
                            else:
                                cell_due_briefings.append((sub, "evening", e_due))

                if cell_due_briefings:
                    cell_city = cell_due_briefings[0][0].get("city") or "Current Location"
                    req_lat = round(sum(float(b[0]["lat"]) for b in cell_due_briefings) / len(cell_due_briefings), 4)
                    req_lon = round(sum(float(b[0]["lon"]) for b in cell_due_briefings) / len(cell_due_briefings), 4)
                    try:
                        wx = await weather_service.get_forecast(
                            latitude=req_lat,
                            longitude=req_lon,
                            city_name=cell_city,
                        )
                    except Exception as e:
                        logger.warning(f"Failed to fetch cell forecast for briefing ({req_lat}, {req_lon}): {e}")
                        wx = None

                    if wx is not None:
                        cell_wx = wx
                        self._last_ambient_fetch[(cell_lat, cell_lon)] = now_epoch
                        for sub, b_type, due_date in cell_due_briefings:
                            dev_id = sub["device_id"]
                            msg = _build_briefing_message(wx, sub, b_type, due_date, cell_lat, cell_lon)
                            if msg:
                                msg["dedup_kind"] = "briefing"
                                msg["dedup_key"] = (dev_id, b_type, due_date)
                                messages_to_dispatch.append(msg)
                                dispatched_briefings_set.add((dev_id, b_type, due_date))

                # -------------------------------------------------------------
                # Tier C: Ambient Alerts (Freeze, Air Quality, High Wind)
                # Uses cached (<30m), briefing-resolved, or 60-min cold-cell WeatherResponse.
                # -------------------------------------------------------------
                if settings.zus_accuracy_v3:
                    has_ambient_interest = any(
                        bool(s.get("freeze_alert_enabled", 1))
                        or bool(s.get("aqi_alert_enabled", 1))
                        or (int(s["wind_alert_threshold_mph"]) if s.get("wind_alert_threshold_mph") is not None else 35) > 0
                        for s in sub_list
                    )
                    if has_ambient_interest and cell_wx is None:
                        last_fetch_ts = self._last_ambient_fetch.get((cell_lat, cell_lon))
                        can_refresh_cold_cell = (
                            last_fetch_ts is None
                            or (now_epoch - last_fetch_ts) >= AMBIENT_REFRESH_INTERVAL
                        )
                        if can_refresh_cold_cell and not weather_service.is_open_meteo_cooling_down():
                            self._last_ambient_fetch[(cell_lat, cell_lon)] = now_epoch
                            cell_city = sub_list[0].get("city") or "Current Location"
                            req_lat = round(sum(float(s["lat"]) for s in sub_list) / len(sub_list), 4)
                            req_lon = round(sum(float(s["lon"]) for s in sub_list) / len(sub_list), 4)
                            try:
                                cell_wx = await weather_service.get_forecast(
                                    latitude=req_lat,
                                    longitude=req_lon,
                                    city_name=cell_city,
                                )
                            except Exception as e:
                                logger.warning(f"Failed cold-cell Tier C forecast for ({req_lat}, {req_lon}): {e}")
                                cell_wx = None

                    if has_ambient_interest and cell_wx is not None and getattr(cell_wx, "current", None) is not None:
                        cur_wx = cell_wx.current
                        next_12h_temps = [
                            float(h.temperature)
                            for h in (getattr(cell_wx, "hourly", None) or [])
                            if getattr(h, "temperature", None) is not None
                            and getattr(h, "time", None) is not None
                            and (
                                now_utc - timedelta(minutes=59)
                                <= (h.time.replace(tzinfo=timezone.utc) if h.time.tzinfo is None else h.time)
                                <= now_utc + timedelta(hours=12)
                            )
                        ]
                        min_12h_c: Optional[float] = min(next_12h_temps) if next_12h_temps else None
                        cur_temp_c = float(cur_wx.temperature)
                        cur_aqi = getattr(cur_wx, "usAqi", None)
                        peak_kmh = max(float(cur_wx.windSpeed or 0.0), float(cur_wx.windGust or 0.0))
                        peak_mph = peak_kmh * 0.621371

                        def _ambient_on_cooldown(d_id: str, a_type: str) -> bool:
                            prev_iso = dispatched_ambient_map.get((d_id, a_type))
                            if not prev_iso:
                                return False
                            try:
                                prev_dt = datetime.fromisoformat(prev_iso)
                                return (now_utc - prev_dt).total_seconds() < AMBIENT_COOLDOWN_SECONDS
                            except Exception:
                                return True

                        for sub in sub_list:
                            dev_id = sub["device_id"]
                            token = sub.get("expo_push_token")
                            tz_name = sub.get("timezone") or "UTC"
                            city_label = sub.get("city") or "Current Location"
                            try:
                                local_date = now_utc.astimezone(ZoneInfo(tz_name)).strftime("%Y-%m-%d")
                            except Exception:
                                local_date = now_utc.strftime("%Y-%m-%d")
                            in_dnd = bool(sub.get("dnd_enabled")) and is_in_dnd_window(
                                now_utc,
                                tz_name,
                                sub.get("dnd_start_time", "22:00"),
                                sub.get("dnd_end_time", "07:00"),
                            )

                            # 1. Freeze / Frost Advisory
                            if (
                                sub.get("freeze_alert_enabled", 1)
                                and min_12h_c is not None
                                and min_12h_c <= 0.0
                                and (cur_temp_c > 0.5 or min_12h_c <= -2.0)
                                and not _ambient_on_cooldown(dev_id, "freeze")
                            ):
                                if in_dnd:
                                    suppressed_dnd += 1
                                else:
                                    t_unit = "C" if str(sub.get("temp_unit") or "F").strip().upper() == "C" else "F"
                                    min_disp = convert_temp_c(min_12h_c, t_unit)
                                    messages_to_dispatch.append({
                                        "to": token,
                                        "title": "Freeze Advisory",
                                        "body": f"Temperatures dropping to {min_disp}°{t_unit} over the next 12 hours in {city_label}.",
                                        "sound": "default",
                                        "priority": "default",
                                        "interruptionLevel": "active",
                                        "channelId": "weather-alerts",
                                        "data": {
                                            "type": "ambient_freeze",
                                            "alert_type": "freeze",
                                            "min_temp_c": round(min_12h_c, 1),
                                            "temp_unit": t_unit,
                                            "cell": [cell_lat, cell_lon],
                                        },
                                        "device_id": dev_id,
                                        "is_severe": False,
                                        "dedup_kind": "ambient",
                                        "dedup_key": (dev_id, "freeze"),
                                        "apns_device_token": sub.get("apns_device_token"),
                                        "apns_environment": sub.get("apns_environment"),
                                        "apns_priority": 5,
                                        "apns_expiration": None,
                                        "apns_collapse_id": _build_collapse_id("ambient-freeze", local_date),
                                    })
                                    dispatched_ambient_map[(dev_id, "freeze")] = now_iso

                            # 2. Air Quality Advisory (US AQI >= 101)
                            if (
                                sub.get("aqi_alert_enabled", 1)
                                and cur_aqi is not None
                                and cur_aqi >= 101
                                and not _ambient_on_cooldown(dev_id, "aqi")
                            ):
                                if in_dnd:
                                    suppressed_dnd += 1
                                else:
                                    aqi_int = int(cur_aqi)
                                    aqi_cat = getattr(cur_wx, "aqiCategory", None) or _aqi_fallback_category(aqi_int)
                                    messages_to_dispatch.append({
                                        "to": token,
                                        "title": "Air Quality Advisory",
                                        "body": f"US AQI {aqi_int} — {aqi_cat} in {city_label}.",
                                        "sound": "default",
                                        "priority": "default",
                                        "interruptionLevel": "active",
                                        "channelId": "weather-alerts",
                                        "data": {
                                            "type": "ambient_aqi",
                                            "alert_type": "aqi",
                                            "us_aqi": aqi_int,
                                            "aqi_category": aqi_cat,
                                            "cell": [cell_lat, cell_lon],
                                        },
                                        "device_id": dev_id,
                                        "is_severe": False,
                                        "dedup_kind": "ambient",
                                        "dedup_key": (dev_id, "aqi"),
                                        "apns_device_token": sub.get("apns_device_token"),
                                        "apns_environment": sub.get("apns_environment"),
                                        "apns_priority": 5,
                                        "apns_expiration": None,
                                        "apns_collapse_id": _build_collapse_id("ambient-aqi", local_date),
                                    })
                                    dispatched_ambient_map[(dev_id, "aqi")] = now_iso

                            # 3. High Wind Alert
                            raw_wt = sub.get("wind_alert_threshold_mph")
                            wind_thresh_mph = int(raw_wt) if raw_wt is not None else 35
                            if (
                                wind_thresh_mph > 0
                                and peak_mph >= wind_thresh_mph
                                and not _ambient_on_cooldown(dev_id, "wind")
                            ):
                                if in_dnd:
                                    suppressed_dnd += 1
                                else:
                                    wind_val, wind_unit_label = _format_wind_speed(
                                        peak_kmh, sub.get("wind_unit") or "mph"
                                    )
                                    if (cur_wx.windGust or 0.0) > (cur_wx.windSpeed or 0.0):
                                        wind_body = f"Wind gusts up to {wind_val} {wind_unit_label} in {city_label}."
                                    else:
                                        wind_body = f"Sustained winds of {wind_val} {wind_unit_label} in {city_label}."
                                    messages_to_dispatch.append({
                                        "to": token,
                                        "title": "High Wind Alert",
                                        "body": wind_body,
                                        "sound": "default",
                                        "priority": "default",
                                        "interruptionLevel": "active",
                                        "channelId": "weather-alerts",
                                        "data": {
                                            "type": "ambient_wind",
                                            "alert_type": "wind",
                                            "wind_mph": round(peak_mph, 1),
                                            "wind_unit": sub.get("wind_unit") or "mph",
                                            "cell": [cell_lat, cell_lon],
                                        },
                                        "device_id": dev_id,
                                        "is_severe": False,
                                        "dedup_kind": "ambient",
                                        "dedup_key": (dev_id, "wind"),
                                        "apns_device_token": sub.get("apns_device_token"),
                                        "apns_environment": sub.get("apns_environment"),
                                        "apns_priority": 5,
                                        "apns_expiration": None,
                                        "apns_collapse_id": _build_collapse_id("ambient-wind", local_date),
                                    })
                                    dispatched_ambient_map[(dev_id, "wind")] = now_iso

            # 3. Persist radar hysteresis cell_precip_state immediately before dispatch
            def _persist_cell_states():
                if not updated_cell_states:
                    return
                with self._get_connection() as conn:
                    for c_k, (st, st_up, r_st) in updated_cell_states.items():
                        conn.execute(
                            """
                            INSERT INTO cell_precip_state (cell_key, state, state_updated_at, rain_stopped_at)
                            VALUES (?, ?, ?, ?)
                            ON CONFLICT(cell_key) DO UPDATE SET
                                state = excluded.state,
                                state_updated_at = excluded.state_updated_at,
                                rain_stopped_at = excluded.rain_stopped_at;
                            """,
                            (c_k, st, st_up, r_st),
                        )
                    conn.commit()

            await asyncio.to_thread(_persist_cell_states)

            # 4. Dual-transport dispatch: Direct APNs HTTP/2 preferred when configured, else Expo Push API
            apns_msgs: List[Dict[str, Any]] = []
            real_expo_payloads: List[Dict[str, Any]] = []
            expo_msgs: List[Dict[str, Any]] = []
            apns_configured = self._apns_client.is_configured()

            for msg in messages_to_dispatch:
                apns_tok = msg.get("apns_device_token")
                expo_tok = msg.get("to")
                if apns_configured and _is_valid_apns_token(apns_tok):
                    apns_msgs.append(msg)
                elif _is_valid_expo_token(expo_tok):
                    payload = {
                        "to": expo_tok,
                        "title": msg["title"],
                        "body": msg["body"],
                        "sound": msg["sound"],
                        "priority": msg["priority"],
                        "interruptionLevel": msg["interruptionLevel"],
                        "channelId": msg["channelId"],
                        "data": msg["data"],
                    }
                    real_expo_payloads.append(payload)
                    expo_msgs.append(msg)
                else:
                    logger.warning(
                        "Skipping push message for device_id=%s with no deliverable token",
                        msg.get("device_id"),
                    )

            apns_failed_indices: Set[int] = set()
            if apns_msgs:
                apns_res = await self._dispatch_apns_batch(apns_msgs)
                if apns_res is not None:
                    apns_failed_indices = set(apns_res)

            expo_failed_indices: Set[int] = set()
            if real_expo_payloads:
                dispatch_res = await self._dispatch_expo_batches(client, real_expo_payloads)
                if dispatch_res is not None:
                    expo_failed_indices = set(dispatch_res)

            delivered_msgs: List[Dict[str, Any]] = []
            for idx, msg in enumerate(apns_msgs):
                if idx not in apns_failed_indices:
                    delivered_msgs.append(msg)
            for idx, msg in enumerate(expo_msgs):
                if idx not in expo_failed_indices:
                    delivered_msgs.append(msg)

            dispatched_count = len(delivered_msgs)
            briefing_dispatches = sum(1 for m in delivered_msgs if m.get("dedup_kind") == "briefing")
            ambient_dispatches = sum(1 for m in delivered_msgs if m.get("dedup_kind") == "ambient")

            # 5. Commit dedup ledgers ONLY for messages whose Expo batch did not fail
            delivered_precip: Dict[str, str] = {}
            delivered_nws: List[Tuple[str, str, str]] = []
            delivered_briefings: List[Tuple[str, str, str, str]] = []
            delivered_ambient: List[Tuple[str, str, str]] = []

            for msg in delivered_msgs:
                d_kind = msg.get("dedup_kind")
                d_key = msg.get("dedup_key")
                if not d_kind or d_key is None:
                    continue
                if d_kind == "precip":
                    delivered_precip[str(d_key)] = now_iso
                elif d_kind == "nws":
                    d_id, a_id = d_key
                    delivered_nws.append((d_id, a_id, now_iso))
                elif d_kind == "briefing":
                    d_id, b_type, l_date = d_key
                    delivered_briefings.append((d_id, b_type, l_date, now_iso))
                elif d_kind == "ambient":
                    d_id, a_type = d_key
                    delivered_ambient.append((d_id, a_type, now_iso))

            def _persist_delivered_ledgers():
                with self._get_connection() as conn:
                    for d_id, t_iso in delivered_precip.items():
                        conn.execute(
                            """
                            INSERT INTO device_precip_history (device_id, last_precip_notified_at)
                            VALUES (?, ?)
                            ON CONFLICT(device_id) DO UPDATE SET
                                last_precip_notified_at = excluded.last_precip_notified_at;
                            """,
                            (d_id, t_iso),
                        )

                    for d_id, a_id, t_iso in delivered_nws:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO dispatched_nws_alerts (device_id, alert_id, dispatched_at)
                            VALUES (?, ?, ?);
                            """,
                            (d_id, a_id, t_iso),
                        )

                    for d_id, b_type, l_date, t_iso in delivered_briefings:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO dispatched_briefings (device_id, briefing_type, local_date, dispatched_at)
                            VALUES (?, ?, ?, ?);
                            """,
                            (d_id, b_type, l_date, t_iso),
                        )

                    for d_id, a_type, t_iso in delivered_ambient:
                        conn.execute(
                            """
                            INSERT INTO dispatched_ambient_alerts (device_id, alert_type, dispatched_at)
                            VALUES (?, ?, ?)
                            ON CONFLICT(device_id, alert_type) DO UPDATE SET
                                dispatched_at = excluded.dispatched_at;
                            """,
                            (d_id, a_type, t_iso),
                        )

                    # Prune expired ledger rows
                    cutoff_date = (now_utc.date() - timedelta(days=10)).strftime("%Y-%m-%d")
                    conn.execute("DELETE FROM dispatched_briefings WHERE local_date < ?", (cutoff_date,))
                    ambient_prune_iso = (now_utc - timedelta(days=2)).isoformat()
                    conn.execute("DELETE FROM dispatched_ambient_alerts WHERE dispatched_at < ?", (ambient_prune_iso,))

                    conn.commit()

            await asyncio.to_thread(_persist_delivered_ledgers)

            # 6. Record run statistics
            self._recent_dispatches = dispatched_count
            self._recent_briefing_dispatches = briefing_dispatches
            self._recent_suppressed_dnd = suppressed_dnd
            self._recent_suppressed_cooldown = suppressed_cooldown
            self._recent_suppressed_severe_active = suppressed_severe_active
            self._last_run_duration_ms = round((time.perf_counter() - start_t) * 1000.0, 2)

            return {
                "evaluated_cells": len(cells),
                "dispatched": dispatched_count,
                "briefing_dispatches": briefing_dispatches,
                "ambient_dispatches": ambient_dispatches,
                "suppressed_dnd": suppressed_dnd,
                "suppressed_cooldown": suppressed_cooldown,
                "suppressed_severe_active": suppressed_severe_active,
                "duration_ms": self._last_run_duration_ms,
            }

    def _clear_invalid_apns_tokens(self, device_token_pairs: List[Tuple[str, str]]) -> None:
        if not device_token_pairs:
            return
        with self._get_connection() as conn:
            for dev_id, tok in device_token_pairs:
                conn.execute(
                    "UPDATE push_subscriptions SET apns_device_token = NULL WHERE device_id = ? AND apns_device_token = ?",
                    (dev_id, tok),
                )
            conn.commit()

    def _clear_invalid_expo_tokens(self, tokens: List[str]) -> None:
        if not tokens:
            return
        with self._get_connection() as conn:
            for tok in set(tokens):
                conn.execute(
                    "UPDATE push_subscriptions SET expo_push_token = NULL WHERE expo_push_token = ?",
                    (tok,),
                )
            conn.commit()

    async def _dispatch_apns_batch(self, messages: List[Dict[str, Any]]) -> Set[int]:
        """
        Dispatches alert payloads directly to APNs HTTP/2 with bounded concurrency.
        Returns indices of failed messages; clears invalid APNs tokens on 410 / INVALID_TOKEN_REASONS.
        """
        failed_indices: Set[int] = set()
        invalid_pairs: List[Tuple[str, str]] = []
        sem = asyncio.Semaphore(APNS_CONCURRENCY_LIMIT)

        async def _send_one(idx: int, msg: Dict[str, Any]) -> None:
            token = str(msg.get("apns_device_token") or "").strip()
            if not token:
                failed_indices.add(idx)
                return

            extra_data = {
                k: v for k, v in (msg.get("data") or {}).items() if k != "aps"
            }
            apns_payload: Dict[str, Any] = {
                "aps": {
                    "alert": {
                        "title": msg["title"],
                        "body": msg["body"],
                    },
                    "sound": msg.get("sound") or "default",
                    "interruption-level": msg.get("interruptionLevel") or "active",
                },
                **extra_data,
            }

            async with sem:
                res = await self._apns_client.send_alert(
                    token,
                    apns_payload,
                    priority=int(msg.get("apns_priority") or 10),
                    expiration=msg.get("apns_expiration"),
                    collapse_id=msg.get("apns_collapse_id"),
                    apns_environment=msg.get("apns_environment"),
                )

            if not res.ok:
                failed_indices.add(idx)
                if res.invalid_token and msg.get("device_id"):
                    invalid_pairs.append((str(msg["device_id"]), token))

        await asyncio.gather(*(_send_one(idx, m) for idx, m in enumerate(messages)))

        if invalid_pairs:
            await asyncio.to_thread(self._clear_invalid_apns_tokens, invalid_pairs)

        return failed_indices

    async def _dispatch_expo_batches(
        self, client: httpx.AsyncClient, payloads: List[Dict[str, Any]]
    ) -> Set[int]:
        """
        Dispatches push payloads in batches of up to 100 to Expo Push API.
        Returns the set of payload indices whose batch or individual ticket failed
        so callers can retry safely without committing dedup. Clears DeviceNotRegistered tokens.
        """
        failed_indices: Set[int] = set()
        invalid_expo_tokens: List[str] = []
        expo_headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip, deflate",
            "Content-Type": "application/json",
        }
        for i in range(0, len(payloads), 100):
            chunk = payloads[i : i + 100]
            chunk_indices = range(i, i + len(chunk))
            try:
                try:
                    resp = await client.post(
                        "https://exp.host/--/api/v2/push/send",
                        json=chunk,
                        headers=expo_headers,
                        timeout=10.0,
                    )
                except RuntimeError as loop_err:
                    if "event loop is closed" not in str(loop_err).lower():
                        raise
                    http_pool._client = None
                    client = http_pool.get_client()
                    resp = await client.post(
                        "https://exp.host/--/api/v2/push/send",
                        json=chunk,
                        headers=expo_headers,
                        timeout=10.0,
                    )
                if resp.status_code == 200:
                    try:
                        body = resp.json()
                        tickets = body.get("data") if isinstance(body, dict) else None
                        if isinstance(tickets, dict):
                            tickets = [tickets]
                        if not isinstance(tickets, list):
                            logger.warning("Expo push batch HTTP 200 missing ticket list: %s", resp.text[:200])
                            failed_indices.update(chunk_indices)
                            continue
                        for offset, payload_item in enumerate(chunk):
                            idx = i + offset
                            ticket = tickets[offset] if offset < len(tickets) else None
                            if not isinstance(ticket, dict) or ticket.get("status") != "ok":
                                failed_indices.add(idx)
                                err_code = (
                                    (ticket.get("details") or {}).get("error")
                                    if isinstance(ticket, dict)
                                    else None
                                )
                                if err_code == "DeviceNotRegistered" and payload_item.get("to"):
                                    invalid_expo_tokens.append(str(payload_item["to"]))
                    except Exception as parse_err:
                        logger.warning(f"Failed to parse Expo push ticket response: {parse_err}")
                        failed_indices.update(chunk_indices)
                elif resp.status_code == 429 or resp.status_code >= 500:
                    logger.warning(
                        f"Expo push batch HTTP {resp.status_code} (retryable): {resp.text[:200]}"
                    )
                    failed_indices.update(chunk_indices)
                else:
                    logger.warning(f"Expo push batch HTTP {resp.status_code}: {resp.text[:200]}")
                    failed_indices.update(chunk_indices)
            except Exception as e:
                logger.warning(f"Failed to deliver Expo push batch: {e}")
                failed_indices.update(chunk_indices)

        if invalid_expo_tokens:
            await asyncio.to_thread(self._clear_invalid_expo_tokens, invalid_expo_tokens)

        return failed_indices


push_worker = PushWorker()
