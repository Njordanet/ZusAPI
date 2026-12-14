"""
Live Activity payload and precipitation curve builder for ZüsAPI.

Mirrors `Zus/src/services/liveActivityService.ts` and `Zus/src/utils/weatherFreshness.ts`
so server-pushed APNs updates and Android background refreshes match the app's
client-side Live Activity payloads field-for-field.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

from app.models.weather import WeatherCondition, WeatherResponse

LIVE_ACTIVITY_MAX_WEATHER_AGE_MS = 15 * 60 * 1000
MAX_ALERT_CURVE_MS = 48 * 3_600_000
DEFAULT_NOWCAST_AXIS_LABELS = ["NOW", "15m", "30m", "45m", "60m"]
WEEKDAY_SHORT = ("Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat")

ACCENT_HEX_BY_TONE = {
    "sky": "38BDF8",
    "gold": "FBBF24",
    "crimson": "FB7185",
}

GENERIC_ALERT_EVENT_RE = re.compile(
    r"^(special weather statement|hazardous weather outlook|short term forecast|weather alert|weather advisory|severe weather statement)$",
    re.IGNORECASE,
)

WINTER_WEATHER_BADGES = {
    "BLIZZARD",
    "SNOW SQUALL",
    "ICE STORM",
    "FREEZING RAIN",
    "WINTER STORM",
    "WINTER MIX",
    "SNOW",
}

PRECIP_BEARING_ALERT_BADGES = WINTER_WEATHER_BADGES | {
    "T-STORM",
    "FLASH FLOOD",
    "COASTAL FLOOD",
    "FLOOD",
    "HEAVY RAIN",
    "RAIN",
    "HURRICANE",
    "TROPICAL STORM",
}

_ISO_NAIVE_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?$"
)


def _js_round(value: float) -> int:
    return int(math.floor(float(value) + 0.5))


def _round_half_up(value: float, digits: int) -> float:
    q = Decimal(10) ** (-digits)
    return float(Decimal(repr(float(value))).quantize(q, rounding=ROUND_HALF_UP))


def _convert_temp_value(temp_c: float, unit: str = "F") -> float:
    if str(unit).upper() == "C":
        return float(temp_c)
    return float(temp_c) * 1.8 + 32.0


def _format_precip_rate(mm_hr: float, precip_unit: str = "in") -> str:
    safe = float(mm_hr) if math.isfinite(mm_hr) and mm_hr > 0 else 0.0
    if precip_unit == "in":
        if safe <= 0:
            return "0.00 in/hr"
        in_hr = safe / 25.4
        s = "<0.01" if in_hr < 0.01 else f"{_round_half_up(in_hr, 2):.2f}"
        return f"{s} in/hr"
    if safe <= 0:
        return "0.0 mm/hr"
    s = "<0.1" if safe < 0.1 else f"{_round_half_up(safe, 1):.1f}"
    return f"{s} mm/hr"


def parse_iso_in_location_timezone_ms(
    iso: Optional[str],
    utc_offset_seconds: Optional[int] = None,
) -> float:
    if not iso or not isinstance(iso, str):
        return math.nan
    trimmed = iso.strip()
    if not trimmed:
        return math.nan

    if re.search(r"[zZ]$|[+-]\d{2}:?\d{2}$", trimmed):
        try:
            dt = datetime.fromisoformat(trimmed.replace("Z", "+00:00").replace("z", "+00:00"))
            return dt.timestamp() * 1000.0
        except ValueError:
            return math.nan

    if utc_offset_seconds is not None and math.isfinite(utc_offset_seconds):
        m = _ISO_NAIVE_RE.match(trimmed)
        if m:
            y, mo, d, h, mi = (int(m.group(i)) for i in range(1, 6))
            sec = int(m.group(6)) if m.group(6) else 0
            ms = int((m.group(7) or "0")[:3].ljust(3, "0"))
            dt = datetime(y, mo, d, h, mi, sec, ms * 1000, tzinfo=timezone.utc)
            return dt.timestamp() * 1000.0 - float(utc_offset_seconds) * 1000.0

    try:
        dt = datetime.fromisoformat(trimmed)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp() * 1000.0
    except ValueError:
        return math.nan


def _parse_payload_fetched_at_ms(payload: Optional[Dict[str, Any]]) -> float:
    if not payload:
        return 0.0
    raw = payload.get("fetchedAtIso")
    if not raw or not isinstance(raw, str):
        return 0.0
    ms = parse_iso_in_location_timezone_ms(raw, None)
    return ms if math.isfinite(ms) and ms > 0 else 0.0


def is_offline_weather_payload(payload: Optional[Dict[str, Any]]) -> bool:
    if not payload:
        return False
    return bool(payload.get("isOfflineCache") or payload.get("dataSource") == "Offline Cache")


def is_weather_fresh_for_live_activity(
    weather: Optional[Dict[str, Any]],
    now_ms: Optional[float] = None,
) -> bool:
    if not weather or is_offline_weather_payload(weather):
        return False
    if now_ms is None:
        now_ms = datetime.now(timezone.utc).timestamp() * 1000.0
    fetched_ms = _parse_payload_fetched_at_ms(weather)
    if fetched_ms <= 0 or not math.isfinite(now_ms):
        return False
    age_ms = max(0.0, now_ms - fetched_ms)
    return age_ms <= LIVE_ACTIVITY_MAX_WEATHER_AGE_MS


def format_clock_in_location_tz(
    ms: float,
    utc_offset_seconds: Optional[int] = None,
    *,
    omit_zero_minutes: bool = False,
    compact_weekday: bool = False,
    include_weekday: bool = False,
) -> str:
    offset_sec = int(utc_offset_seconds) if utc_offset_seconds is not None and math.isfinite(utc_offset_seconds) else 0
    shifted = datetime.fromtimestamp((ms / 1000.0) + offset_sec, tz=timezone.utc)
    hours24 = shifted.hour
    minutes = shifted.minute
    # Python weekday(): Mon=0..Sun=6 -> JS getUTCDay(): Sun=0..Sat=6
    js_day_idx = (shifted.weekday() + 1) % 7
    day_str = WEEKDAY_SHORT[js_day_idx]
    hour12 = 12 if hours24 % 12 == 0 else hours24 % 12

    if compact_weekday:
        ampm = "p" if hours24 >= 12 else "a"
        time_str = f"{hour12}{ampm}" if (minutes == 0 and omit_zero_minutes) else f"{hour12}:{minutes:02d}{ampm}"
        return f"{day_str} {time_str}"

    ampm = "PM" if hours24 >= 12 else "AM"
    time_str = f"{hour12} {ampm}" if (minutes == 0 and omit_zero_minutes) else f"{hour12}:{minutes:02d} {ampm}"
    return f"{day_str} {time_str}" if include_weekday else time_str


def format_expiry_clock(
    iso: Optional[str],
    utc_offset_seconds: Optional[int] = None,
    now_ms: Optional[float] = None,
) -> str:
    if now_ms is None:
        now_ms = datetime.now(timezone.utc).timestamp() * 1000.0
    if not iso:
        return "In effect"
    parsed_ms = parse_iso_in_location_timezone_ms(iso, utc_offset_seconds)
    if not math.isfinite(parsed_ms):
        return "In effect"
    if parsed_ms - now_ms >= 24 * 3_600_000:
        return "Until " + format_clock_in_location_tz(
            parsed_ms, utc_offset_seconds, omit_zero_minutes=True, include_weekday=True
        )
    return "Until " + format_clock_in_location_tz(
        parsed_ms, utc_offset_seconds, omit_zero_minutes=False
    )


def _make_weather_meta(
    precip_badge: str,
    compact_badge: str,
    symbol_name: str,
    accent_tone: str,
) -> Dict[str, str]:
    return {
        "precipBadge": precip_badge,
        "compactBadge": compact_badge,
        "symbolName": symbol_name,
        "accentTone": accent_tone,
        "accentHex": ACCENT_HEX_BY_TONE[accent_tone],
    }


def symbol_and_accent_for_phase(phase: Optional[str], max_rate_mm_hr: float = 0.0) -> Dict[str, str]:
    lower = (phase or "").lower()
    if "snow" in lower:
        return _make_weather_meta("SNOW", "Snow", "cloud.snow.fill", "sky")
    if "sleet" in lower or "mix" in lower or "freezing" in lower:
        return _make_weather_meta("WINTRY MIX", "Mix", "cloud.sleet.fill", "sky")
    if "hail" in lower:
        return _make_weather_meta("HAIL", "Hail", "cloud.hail.fill", "gold")
    if max_rate_mm_hr >= 4.0:
        return _make_weather_meta("HEAVY RAIN", "Rain", "cloud.heavyrain.fill", "sky")
    return _make_weather_meta("RAIN", "Rain", "cloud.rain.fill", "sky")


def _meta_from_condition(condition_key: Optional[str]) -> Optional[Dict[str, str]]:
    if condition_key == "snow":
        return _make_weather_meta("SNOW", "Snow", "cloud.snow.fill", "sky")
    if condition_key == "sleet":
        return _make_weather_meta("WINTER MIX", "Mix", "cloud.sleet.fill", "sky")
    if condition_key == "heavyRain":
        return _make_weather_meta("HEAVY RAIN", "Rain", "cloud.heavyrain.fill", "sky")
    if condition_key in ("rain", "drizzle"):
        return _make_weather_meta("RAIN", "Rain", "cloud.rain.fill", "sky")
    if condition_key == "thunderstorm":
        return _make_weather_meta("T-STORM", "Storm", "cloud.bolt.rain.fill", "gold")
    if condition_key == "fog":
        return _make_weather_meta("DENSE FOG", "Fog", "cloud.fog.fill", "sky")
    return None


def _match_weather_text(text: str, is_extreme: bool, is_warning: bool) -> Optional[Dict[str, str]]:
    lower = text.lower()
    if not lower.strip():
        return None
    if "tornado" in lower:
        return _make_weather_meta("TORNADO", "Tornado", "tornado", "crimson" if (is_extreme or is_warning) else "gold")
    if "tsunami" in lower:
        return _make_weather_meta("TSUNAMI", "Tsunami", "water.waves", "crimson" if (is_extreme or is_warning) else "sky")
    if "hurricane" in lower or "typhoon" in lower:
        return _make_weather_meta("HURRICANE", "Storm", "tropicalstorm", "crimson" if (is_extreme or is_warning) else "gold")
    if "tropical storm" in lower:
        return _make_weather_meta("TROPICAL STORM", "Storm", "tropicalstorm", "crimson" if is_extreme else "gold")
    if "blizzard" in lower:
        return _make_weather_meta("BLIZZARD", "Snow", "cloud.snow.fill", "crimson" if is_extreme else "sky")
    if "snow squall" in lower:
        return _make_weather_meta("SNOW SQUALL", "Snow", "cloud.snow.fill", "crimson" if is_extreme else "sky")
    if "ice storm" in lower:
        return _make_weather_meta("ICE STORM", "Ice", "cloud.sleet.fill", "crimson" if is_extreme else "sky")
    if "freezing rain" in lower or "freezing drizzle" in lower or "glaze" in lower:
        return _make_weather_meta("FREEZING RAIN", "Ice", "cloud.sleet.fill", "sky")
    if "winter storm" in lower:
        return _make_weather_meta("WINTER STORM", "Winter", "cloud.snow.fill", "crimson" if is_extreme else "sky")
    if "winter weather" in lower or "wintry" in lower or "sleet" in lower:
        return _make_weather_meta("WINTER MIX", "Winter", "cloud.sleet.fill", "sky")
    if "snow" in lower or "avalanche" in lower:
        return _make_weather_meta("SNOW", "Snow", "cloud.snow.fill", "sky")
    if "thunderstorm" in lower or "lightning" in lower:
        return _make_weather_meta("T-STORM", "Storm", "cloud.bolt.rain.fill", "crimson" if is_extreme else "gold")
    if "flash flood" in lower:
        return _make_weather_meta("FLASH FLOOD", "Flood", "cloud.heavyrain.fill", "crimson" if is_extreme else "sky")
    if "coastal flood" in lower or "lakeshore flood" in lower or "storm surge" in lower:
        return _make_weather_meta("COASTAL FLOOD", "Flood", "water.waves", "crimson" if is_extreme else "sky")
    if "flood" in lower or "hydrologic" in lower or "small stream" in lower:
        return _make_weather_meta("FLOOD", "Flood", "water.waves", "crimson" if is_extreme else "sky")
    if any(k in lower for k in ("high wind", "extreme wind", "wind", "gale", "squall")):
        is_high_wind = ("high" in lower) or ("extreme" in lower) or is_warning
        return _make_weather_meta("HIGH WIND" if is_high_wind else "WIND", "Wind", "wind", "crimson" if is_extreme else "gold")
    if "extreme cold" in lower or "wind chill" in lower or "cold weather" in lower:
        return _make_weather_meta("EXTREME COLD", "Cold", "thermometer.snowflake", "sky")
    if "freeze" in lower:
        return _make_weather_meta("FREEZE", "Freeze", "thermometer.snowflake", "sky")
    if "frost" in lower:
        return _make_weather_meta("FROST", "Frost", "snowflake", "sky")
    if "heat" in lower:
        return _make_weather_meta("HEAT", "Heat", "thermometer.sun.fill", "crimson" if is_extreme else "gold")
    if "red flag" in lower or "fire" in lower:
        return _make_weather_meta("FIRE RISK", "Fire", "flame.fill", "crimson" if is_extreme else "gold")
    if "fog" in lower:
        return _make_weather_meta("DENSE FOG", "Fog", "cloud.fog.fill", "sky")
    if any(k in lower for k in ("air quality", "smoke", "ashfall", "air stagnation")):
        return _make_weather_meta("AIR QUALITY", "Air", "aqi.medium", "gold")
    if "dust" in lower:
        return _make_weather_meta("DUST STORM", "Dust", "wind", "gold")
    if "rain" in lower or "shower" in lower:
        is_heavy = "heavy" in lower
        return _make_weather_meta(
            "HEAVY RAIN" if is_heavy else "RAIN",
            "Rain",
            "cloud.heavyrain.fill" if is_heavy else "cloud.rain.fill",
            "sky",
        )
    return None


def classify_alert_weather(alert: Dict[str, Any], weather: Dict[str, Any]) -> Dict[str, str]:
    event = str(alert.get("event") or "").strip()
    sev = str(alert.get("severity") or "").lower()
    is_extreme = sev == "extreme"
    is_severe_or_warning = (
        is_extreme
        or sev == "severe"
        or bool(re.search(r"\b(?:warning|emergency)\b", event, re.IGNORECASE))
    )

    if event and not GENERIC_ALERT_EVENT_RE.match(event):
        event_match = _match_weather_text(event, is_extreme, is_severe_or_warning)
        if event_match:
            return event_match

    detail_text = f"{alert.get('headline') or ''} {alert.get('description') or ''}"
    detail_match = _match_weather_text(detail_text, is_extreme, is_severe_or_warning)
    if detail_match:
        return detail_match

    nowcast = weather.get("nowcast") or {}
    if nowcast and (nowcast.get("isWet") or nowcast.get("isApproaching")):
        phase_meta = symbol_and_accent_for_phase(
            nowcast.get("radarPrecipPhase") or nowcast.get("precipNoun"),
            float(nowcast.get("maxRateMmHr") or 0.0),
        )
        if is_extreme:
            return _make_weather_meta(phase_meta["precipBadge"], phase_meta["compactBadge"], phase_meta["symbolName"], "crimson")
        return phase_meta

    cond_key = ((weather.get("current") or {}).get("condition") or {}).get("key")
    cond_meta = _meta_from_condition(cond_key)
    if cond_meta:
        if is_extreme:
            return _make_weather_meta(cond_meta["precipBadge"], cond_meta["compactBadge"], cond_meta["symbolName"], "crimson")
        return cond_meta

    return _make_weather_meta(
        "STORM" if is_severe_or_warning else "WEATHER",
        "Storm" if is_severe_or_warning else "Weather",
        "cloud.bolt.fill",
        "crimson" if is_extreme else "gold",
    )


def sanitize_minute_rates(rates: List[float], max_points: int = 48) -> List[float]:
    if not rates:
        return []
    clamped = [_round_half_up(min(1.0, max(0.0, float(v))), 2) if math.isfinite(float(v)) and float(v) > 0 else 0.0 for v in rates]
    if len(clamped) <= max_points:
        return clamped
    out: List[float] = []
    step = len(clamped) / max_points
    for i in range(max_points):
        start = int(math.floor(i * step))
        end = max(start + 1, int(math.floor((i + 1) * step)))
        peak = 0.0
        for j in range(start, min(end, len(clamped))):
            if clamped[j] > peak:
                peak = clamped[j]
        out.append(_round_half_up(min(1.0, max(0.0, peak)), 2))
    return out


def downsample_minute_rates(rates: List[float], buckets: int = 30) -> List[float]:
    if not rates:
        return []
    sl = rates[:60]
    max_rate = max(2.5, *sl)
    out: List[float] = []
    step = len(sl) / buckets
    for i in range(buckets):
        start = int(math.floor(i * step))
        end = max(start + 1, int(math.floor((i + 1) * step)))
        peak = 0.0
        for j in range(start, min(end, len(sl))):
            if sl[j] > peak:
                peak = sl[j]
        out.append(_round_half_up(min(1.0, max(0.0, peak / max_rate)), 2))
    return out


def compute_alert_timeline_progress(
    effective_iso: Optional[str],
    expires_iso: Optional[str],
    now_ms: float,
    utc_offset_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    effective_ms = parse_iso_in_location_timezone_ms(effective_iso, utc_offset_seconds) if effective_iso else math.nan
    expires_ms = parse_iso_in_location_timezone_ms(expires_iso, utc_offset_seconds) if expires_iso else math.nan

    has_valid_effective = math.isfinite(effective_ms)
    has_valid_expires = math.isfinite(expires_ms)

    start_label = (
        "Starts " + format_clock_in_location_tz(effective_ms, utc_offset_seconds, omit_zero_minutes=False)
        if (has_valid_effective and effective_ms > now_ms + 60_000)
        else "Active"
    )

    if has_valid_effective and has_valid_expires and expires_ms > effective_ms:
        raw = (now_ms - effective_ms) / (expires_ms - effective_ms)
        return {
            "progress": _round_half_up(min(0.96, max(0.08, raw)), 3),
            "startLabel": start_label,
        }
    if has_valid_expires and expires_ms > now_ms:
        return {"progress": 0.5, "startLabel": start_label}
    return {"progress": 0.25, "startLabel": start_label}


def is_winter_weather_alert(alert: Dict[str, Any], meta: Dict[str, str]) -> bool:
    if meta.get("precipBadge") in WINTER_WEATHER_BADGES:
        return True
    return bool(
        re.search(
            r"\b(winter|blizzard|snow|ice storm|freezing rain|freezing drizzle|sleet|wintry)\b",
            str(alert.get("event") or ""),
            re.IGNORECASE,
        )
    )


def is_precip_bearing_alert(alert: Dict[str, Any], meta: Dict[str, str]) -> bool:
    return is_winter_weather_alert(alert, meta) or (meta.get("precipBadge") in PRECIP_BEARING_ALERT_BADGES)


def _collect_hourly_timeline(weather: Dict[str, Any]) -> List[Dict[str, Any]]:
    by_time: Dict[float, Dict[str, Any]] = {}
    utc_off = weather.get("utcOffsetSeconds")

    def add_item(item: Dict[str, Any]) -> None:
        iso_time = item.get("isoTime")
        if not iso_time:
            return
        time_ms = parse_iso_in_location_timezone_ms(iso_time, utc_off)
        if not math.isfinite(time_ms):
            return
        raw_mm = max(0.0, float(item.get("precipMm") or 0.0), float(item.get("snowAccumulationCm") or 0.0))
        rate_mm_hr = 0.0 if raw_mm <= 0 else raw_mm
        precip_prob = min(100.0, max(0.0, float(item.get("precipProb") or 0.0)))
        by_time[time_ms] = {
            "timeMs": time_ms,
            "rateMmHr": rate_mm_hr,
            "precipProb": precip_prob,
            "precipType": item.get("precipType"),
        }

    for day in weather.get("daily") or []:
        for item in day.get("hourly") or []:
            add_item(item)
    for item in weather.get("hourly") or []:
        add_item(item)

    return sorted(by_time.values(), key=lambda x: x["timeMs"])


def _interpolate_hourly_sample(points: List[Dict[str, Any]], target_ms: float) -> Tuple[float, float]:
    if not points:
        return 0.0, 0.0
    if target_ms <= points[0]["timeMs"]:
        return points[0]["rateMmHr"], points[0]["precipProb"]
    last = points[-1]
    if target_ms >= last["timeMs"]:
        return last["rateMmHr"], last["precipProb"]

    lo = 0
    hi = len(points) - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if points[mid]["timeMs"] <= target_ms:
            lo = mid
        else:
            hi = mid

    p0 = points[lo]
    p1 = points[hi]
    span = p1["timeMs"] - p0["timeMs"]
    if span <= 0:
        return p0["rateMmHr"], p0["precipProb"]
    t = (target_ms - p0["timeMs"]) / span
    return (
        p0["rateMmHr"] + (p1["rateMmHr"] - p0["rateMmHr"]) * t,
        p0["precipProb"] + (p1["precipProb"] - p0["precipProb"]) * t,
    )


def _sample_nowcast_rate(rates: List[float], offset_min: float, bucket_half_width_min: float) -> float:
    if not rates:
        return 0.0
    if bucket_half_width_min > 0:
        start_idx = max(0, int(math.floor(offset_min - bucket_half_width_min)))
        end_idx = min(len(rates) - 1, int(math.ceil(offset_min + bucket_half_width_min)))
        peak = 0.0
        for i in range(start_idx, end_idx + 1):
            val = float(rates[i] or 0.0)
            if val > peak:
                peak = val
        return max(0.0, peak)
    clamped = min(float(len(rates) - 1), max(0.0, offset_min))
    lo = int(math.floor(clamped))
    hi = min(len(rates) - 1, lo + 1)
    frac = clamped - lo
    r0 = max(0.0, float(rates[lo] or 0.0))
    r1 = max(0.0, float(rates[hi] or 0.0))
    return r0 * (1.0 - frac) + r1 * frac


def _build_alert_time_axis_labels(
    now_ms: float,
    end_ms: float,
    utc_offset_seconds: Optional[int] = None,
) -> List[str]:
    horizon_ms = max(0.0, end_ms - now_ms)
    horizon_min = horizon_ms / 60_000.0

    def round_ms(ms: float, step_min: int) -> float:
        step = step_min * 60_000.0
        return _js_round(ms / step) * step

    use_compact_weekday = horizon_min >= 1200
    end_label = format_clock_in_location_tz(
        end_ms, utc_offset_seconds, omit_zero_minutes=True, compact_weekday=use_compact_weekday
    )

    if horizon_min <= 8:
        return ["NOW", end_label]

    fractions = (0.5,) if horizon_min <= 20 else (0.25, 0.5, 0.75)
    if horizon_min <= 30:
        step_min = 1
    elif horizon_min <= 75:
        step_min = 5
    elif horizon_min < 240:
        step_min = 15
    elif horizon_min < 1200:
        step_min = 30
    else:
        step_min = 60

    labels = ["NOW"]
    for frac in fractions:
        tick_ms = round_ms(now_ms + horizon_ms * frac, step_min)
        label = format_clock_in_location_tz(
            tick_ms, utc_offset_seconds, omit_zero_minutes=True, compact_weekday=use_compact_weekday
        )
        if label != labels[-1] and label != end_label:
            labels.append(label)
    labels.append(end_label)
    return labels


def build_alert_precip_curve(
    weather: Dict[str, Any],
    alert: Dict[str, Any],
    meta: Dict[str, str],
    now_ms: float,
    buckets: int = 30,
) -> Optional[Dict[str, Any]]:
    alert_end_iso = alert.get("ends") or alert.get("expires")
    utc_off = weather.get("utcOffsetSeconds")
    expires_ms = parse_iso_in_location_timezone_ms(alert_end_iso, utc_off)
    if not math.isfinite(expires_ms) or expires_ms <= now_ms + 5 * 60_000:
        return None

    hourly_points = _collect_hourly_timeline(weather)
    nowcast = weather.get("nowcast") or {}
    nowcast_rates = nowcast.get("minuteRates") if isinstance(nowcast.get("minuteRates"), list) else []
    has_radar_rates = len(nowcast_rates) >= 2
    if not hourly_points and not has_radar_rates:
        return None

    radar_has_signal = bool(has_radar_rates and (nowcast.get("isWet") or nowcast.get("isApproaching")))
    use_radar_for_first_hour = bool(
        has_radar_rates and (radar_has_signal or nowcast.get("hasDoppler") is True)
    )

    last_hourly_ms = (
        hourly_points[-1]["timeMs"] + 3_600_000 if hourly_points else now_ms + 3_600_000
    )
    curve_end_ms = min(
        expires_ms,
        now_ms + MAX_ALERT_CURVE_MS,
        max(now_ms + 3_600_000, last_hourly_ms),
    )
    if curve_end_ms <= now_ms + 5 * 60_000:
        return None

    horizon_ms = curve_end_ms - now_ms
    horizon_min = horizon_ms / 60_000.0
    bucket_half_width_min = (horizon_min / max(1, buckets - 1)) * 0.5

    raw_rates: List[float] = []
    max_raw_rate = 0.0
    max_prob = 0.0
    first_wet_sample_ms: Optional[float] = None

    for i in range(buckets):
        sample_ms = now_ms + (i / max(1, buckets - 1)) * horizon_ms
        offset_min = (sample_ms - now_ms) / 60_000.0
        h_rate, h_prob = _interpolate_hourly_sample(hourly_points, sample_ms)

        if use_radar_for_first_hour and offset_min < 60.0:
            radar_rate = _sample_nowcast_rate(
                nowcast_rates,
                offset_min,
                bucket_half_width_min if horizon_min <= 75 else 0.0,
            )
            if offset_min <= 45.0 or not hourly_points:
                raw_rate = radar_rate
            else:
                w = (60.0 - offset_min) / 15.0
                raw_rate = w * radar_rate + (1.0 - w) * h_rate
        else:
            raw_rate = h_rate

        clean_rate = 0.0 if raw_rate <= 0 else raw_rate
        raw_rates.append(clean_rate)
        if clean_rate > max_raw_rate:
            max_raw_rate = clean_rate
        if h_prob > max_prob:
            max_prob = h_prob
        if first_wet_sample_ms is None and clean_rate >= 0.04:
            first_wet_sample_ms = sample_ms

    is_winter = is_winter_weather_alert(alert, meta)
    ceiling = max(2.0 if is_winter else 4.0, max_raw_rate * 1.1)
    gamma = 0.58
    normalized_rates = sanitize_minute_rates(
        [0.0 if r <= 0 else min(1.0, math.pow(r / ceiling, gamma)) for r in raw_rates]
    )

    axis_labels = _build_alert_time_axis_labels(now_ms, curve_end_ms, utc_off)
    end_label = (
        axis_labels[-1]
        if axis_labels
        else format_clock_in_location_tz(curve_end_ms, utc_off, omit_zero_minutes=True)
    )

    start_label = "Now"
    if first_wet_sample_ms is not None:
        wait_min = _js_round((first_wet_sample_ms - now_ms) / 60_000.0)
        if wait_min <= 1:
            start_label = f"{meta['compactBadge']} now"
        elif wait_min < 60:
            start_label = f"{meta['compactBadge']} in {wait_min}m"
        else:
            start_label = f"{meta['compactBadge']} ~{format_clock_in_location_tz(first_wet_sample_ms, utc_off, omit_zero_minutes=True)}"

    return {
        "normalizedRates": normalized_rates,
        "axisLabels": axis_labels,
        "startLabel": start_label,
        "endLabel": end_label,
        "maxRawRate": max_raw_rate,
        "maxProb": max_prob,
    }


def _find_consecutive_dry_stop_index(rates: List[float], from_idx: int, threshold: float = 0.08) -> int:
    for idx in range(max(1, from_idx), len(rates)):
        end = min(len(rates), idx + 3)
        if all((rates[j] or 0.0) < threshold for j in range(idx, end)):
            return idx
    return -1


def align_weather_payload_to_now(payload: Dict[str, Any], now_ms: float) -> Dict[str, Any]:
    if not payload or not math.isfinite(now_ms):
        return payload

    utc_off = payload.get("utcOffsetSeconds")
    hourly = payload.get("hourly") or []
    next_hourly = hourly
    if hourly:
        latest_idx = -1
        for i, item in enumerate(hourly):
            entry_ms = parse_iso_in_location_timezone_ms(item.get("isoTime"), utc_off)
            if not math.isfinite(entry_ms):
                continue
            if entry_ms <= now_ms:
                latest_idx = i
            else:
                break
        target_start = min(latest_idx, len(hourly) - 1) if latest_idx > 0 else 0
        if target_start > 0:
            next_hourly = []
            for idx, item in enumerate(hourly[target_start:]):
                copy_item = dict(item)
                if idx == 0:
                    copy_item["isNow"] = True
                    copy_item["hourLabel"] = "NOW"
                elif copy_item.get("isNow"):
                    copy_item["isNow"] = False
                next_hourly.append(copy_item)

    nowcast = payload.get("nowcast")
    next_nowcast = nowcast
    fetched_ms = _parse_payload_fetched_at_ms(payload)
    elapsed_minutes = max(0, int(math.floor((now_ms - fetched_ms) / 60_000.0))) if fetched_ms > 0 else 0
    if elapsed_minutes > 0 and isinstance(nowcast, dict) and nowcast.get("minuteRates"):
        rates = list(nowcast["minuteRates"])
        if elapsed_minutes >= 60:
            next_nowcast = {
                **nowcast,
                "minuteRates": [0.0] * 61,
                "maxRateMmHr": 0.0,
                "isWet": False,
                "isApproaching": False,
                "headline": (
                    "No precipitation expected in the next hour."
                    if (nowcast.get("isWet") or nowcast.get("isApproaching"))
                    else nowcast.get("headline", "")
                ),
            }
        else:
            shift = elapsed_minutes
            shifted_rates = (
                [0.0] * len(rates)
                if shift >= len(rates)
                else list(rates[shift:]) + [0.0] * shift
            )
            next_max = max(0.0, *shifted_rates) if shifted_rates else 0.0
            next_is_wet = (shifted_rates[0] if shifted_rates else 0.0) >= 0.08
            first_wet = next((i for i, r in enumerate(shifted_rates) if r >= 0.08), -1)
            next_is_approaching = (not next_is_wet) and first_wet > 0

            raw_noun = str(nowcast.get("precipNoun") or "").strip()
            precip_label = raw_noun[:1].upper() + raw_noun[1:] if raw_noun else "Precipitation"
            next_headline = nowcast.get("headline", "")
            if next_is_wet:
                stop_idx = _find_consecutive_dry_stop_index(shifted_rates, 1, 0.08)
                next_headline = (
                    f"{precip_label} continuing for ~{stop_idx} min."
                    if stop_idx > 0
                    else f"{precip_label} continuing for the next hour."
                )
            elif next_is_approaching:
                next_headline = f"{precip_label} starting in ~{first_wet} min."
            elif nowcast.get("isWet") or nowcast.get("isApproaching"):
                next_headline = "No precipitation expected in the next hour."

            next_nowcast = {
                **nowcast,
                "minuteRates": shifted_rates,
                "maxRateMmHr": next_max,
                "isWet": next_is_wet,
                "isApproaching": next_is_approaching,
                "headline": next_headline,
            }

    return {
        **payload,
        "hourly": next_hourly,
        "nowcast": next_nowcast,
    }


def build_live_activity_payload_from_client_weather(
    weather: Dict[str, Any],
    units: Optional[Dict[str, str]] = None,
    now_ms: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    if now_ms is None:
        now_ms = datetime.now(timezone.utc).timestamp() * 1000.0
    if not is_weather_fresh_for_live_activity(weather, now_ms):
        return None

    units = units or {}
    temp_unit = "C" if str(units.get("temp") or "F").upper() == "C" else "F"
    precip_unit = "mm" if str(units.get("precip") or "in").lower() == "mm" else "in"

    aligned = align_weather_payload_to_now(weather, now_ms)
    current = aligned.get("current") or {}
    location = aligned.get("location") or {}
    temp_display = f"{_js_round(_convert_temp_value(float(current.get('tempC') or 0.0), temp_unit))}°"
    location_name = str(location.get("name") or "Current Location")
    utc_off = aligned.get("utcOffsetSeconds")

    loc_lat = _round_half_up(float(location.get("latitude") or 0.0), 2)
    loc_lon = _round_half_up(float(location.get("longitude") or 0.0), 2)

    nowcast = aligned.get("nowcast") or {}
    rates = nowcast.get("minuteRates") if isinstance(nowcast.get("minuteRates"), list) else []
    onset_min = next((i for i, r in enumerate(rates) if float(r) >= 0.12), -1)
    has_active_precip = bool(
        nowcast
        and (nowcast.get("isWet") or nowcast.get("isApproaching"))
        and (nowcast.get("isWet") or onset_min >= 0)
        and any(float(r) >= 0.05 for r in rates)
    )

    alerts = aligned.get("alerts") or []
    if alerts:
        top_alert = alerts[0]
        meta = classify_alert_weather(top_alert, aligned)
        alert_end_iso = top_alert.get("ends") or top_alert.get("expires")
        subtitle = format_expiry_clock(alert_end_iso, utc_off, now_ms)
        timeline = compute_alert_timeline_progress(
            top_alert.get("effective"), alert_end_iso, now_ms, utc_off
        )
        is_winter = is_winter_weather_alert(top_alert, meta)
        is_precip_alert = is_precip_bearing_alert(top_alert, meta)
        event_title = str(top_alert.get("event") or "").strip() or meta["precipBadge"]

        if is_precip_alert:
            alert_curve = build_alert_precip_curve(aligned, top_alert, meta, now_ms, 30)
            if alert_curve and (
                is_winter
                or has_active_precip
                or alert_curve["maxRawRate"] >= 0.04
                or alert_curve["maxProb"] >= 20
            ):
                return {
                    "kind": "alert",
                    "locationName": location_name,
                    "title": event_title,
                    "subtitle": subtitle,
                    "symbolName": meta["symbolName"],
                    "accentHex": meta["accentHex"],
                    "accentTone": meta["accentTone"],
                    "tempDisplay": temp_display,
                    "precipBadge": meta["precipBadge"],
                    "compactBadge": meta["compactBadge"],
                    "progress": timeline["progress"],
                    "minuteRates": sanitize_minute_rates(alert_curve["normalizedRates"]),
                    "timelineStartLabel": alert_curve["startLabel"],
                    "timelineEndLabel": alert_curve["endLabel"],
                    "timelineAxisLabels": alert_curve["axisLabels"],
                    "alertId": top_alert.get("id"),
                    "alertEndIso": alert_end_iso,
                    "lat": loc_lat,
                    "lon": loc_lon,
                    "tempUnit": temp_unit,
                    "precipUnit": precip_unit,
                }

        if has_active_precip and nowcast:
            precip_meta = symbol_and_accent_for_phase(
                nowcast.get("radarPrecipPhase") or nowcast.get("precipNoun"),
                float(nowcast.get("maxRateMmHr") or 0.0),
            )
            start_label = (
                f"{precip_meta['compactBadge']} now"
                if onset_min <= 0
                else f"{precip_meta['compactBadge']} in {onset_min}m"
            )
            return {
                "kind": "alert",
                "locationName": location_name,
                "title": event_title,
                "subtitle": subtitle,
                "symbolName": meta["symbolName"],
                "accentHex": meta["accentHex"],
                "accentTone": meta["accentTone"],
                "tempDisplay": temp_display,
                "precipBadge": meta["precipBadge"],
                "compactBadge": meta["compactBadge"],
                "progress": timeline["progress"],
                "minuteRates": sanitize_minute_rates(downsample_minute_rates(rates, 30)),
                "timelineStartLabel": start_label,
                "timelineEndLabel": "60m",
                "timelineAxisLabels": list(DEFAULT_NOWCAST_AXIS_LABELS),
                "alertId": top_alert.get("id"),
                "alertEndIso": alert_end_iso,
                "lat": loc_lat,
                "lon": loc_lon,
                "tempUnit": temp_unit,
                "precipUnit": precip_unit,
            }

        return {
            "kind": "alert",
            "locationName": location_name,
            "title": event_title,
            "subtitle": subtitle,
            "symbolName": meta["symbolName"],
            "accentHex": meta["accentHex"],
            "accentTone": meta["accentTone"],
            "tempDisplay": temp_display,
            "precipBadge": meta["precipBadge"],
            "compactBadge": meta["compactBadge"],
            "progress": timeline["progress"],
            "minuteRates": [],
            "timelineStartLabel": timeline["startLabel"],
            "timelineEndLabel": subtitle,
            "alertId": top_alert.get("id"),
            "alertEndIso": alert_end_iso,
            "lat": loc_lat,
            "lon": loc_lon,
            "tempUnit": temp_unit,
            "precipUnit": precip_unit,
        }

    has_precip = bool(nowcast and (nowcast.get("isWet") or nowcast.get("isApproaching")))
    if nowcast and has_precip:
        if not nowcast.get("isWet") and onset_min < 0:
            return None
        meta = symbol_and_accent_for_phase(
            nowcast.get("radarPrecipPhase") or nowcast.get("precipNoun"),
            float(nowcast.get("maxRateMmHr") or 0.0),
        )
        peak_str = _format_precip_rate(float(nowcast.get("maxRateMmHr") or 0.0), precip_unit)
        title = str(nowcast.get("headline") or "").strip() or f"{meta['compactBadge']} Nearby"
        if len(title) > 34:
            title = (
                f"{meta['compactBadge']} Now"
                if onset_min <= 0
                else f"{meta['compactBadge']} in {onset_min} min"
            )
        active_minutes = sum(1 for r in rates if float(r) >= 0.12)
        progress = (
            min(1.0, max(0.15, active_minutes / 60.0))
            if onset_min <= 0
            else min(0.95, max(0.1, 1.0 - onset_min / 60.0))
        )
        return {
            "kind": "precip",
            "locationName": location_name,
            "title": title,
            "subtitle": f"Peak {peak_str}" if onset_min <= 0 else f"In {onset_min}m · {peak_str}",
            "symbolName": meta["symbolName"],
            "accentHex": meta["accentHex"],
            "accentTone": meta["accentTone"],
            "tempDisplay": temp_display,
            "precipBadge": meta["precipBadge"],
            "compactBadge": meta["compactBadge"],
            "progress": progress,
            "minuteRates": sanitize_minute_rates(downsample_minute_rates(rates, 30)),
            "timelineStartLabel": "Now" if onset_min <= 0 else f"In {onset_min}m",
            "timelineEndLabel": "60m",
            "timelineAxisLabels": list(DEFAULT_NOWCAST_AXIS_LABELS),
            "alertEndIso": datetime.fromtimestamp((now_ms + 60 * 60_000) / 1000.0, tz=timezone.utc).isoformat(),
            "lat": loc_lat,
            "lon": loc_lon,
            "tempUnit": temp_unit,
            "precipUnit": precip_unit,
        }

    return None


def _condition_to_key_and_wmo(cond: WeatherCondition) -> Tuple[str, int]:
    mapping = {
        WeatherCondition.CLEAR: ("clear", 0),
        WeatherCondition.PARTLY_CLOUDY: ("partlyCloudy", 2),
        WeatherCondition.OVERCAST: ("overcast", 3),
        WeatherCondition.FOGGY: ("fog", 45),
        WeatherCondition.DRIZZLE: ("drizzle", 51),
        WeatherCondition.RAIN: ("rain", 61),
        WeatherCondition.HEAVY_RAIN: ("heavyRain", 65),
        WeatherCondition.SNOW: ("snow", 73),
        WeatherCondition.THUNDERSTORM: ("thunderstorm", 95),
        WeatherCondition.SEVERE_THUNDERSTORM: ("thunderstorm", 99),
    }
    return mapping.get(cond, ("clear", 0))


def weather_response_to_client_weather_dict(
    resp: WeatherResponse,
    location_name: str,
    lat: float,
    lon: float,
    now_ms: Optional[float] = None,
    preferred_alert_id: Optional[str] = None,
) -> Dict[str, Any]:
    cond_key, cond_wmo = _condition_to_key_and_wmo(resp.current.condition)
    if resp.current.observedWeatherCode is not None:
        cond_wmo = int(resp.current.observedWeatherCode)

    doppler = resp.dopplerTelemetry
    rates = list(doppler.minuteRates60m or doppler.minuteByMinuteRates or []) if doppler else []
    max_rate = max((float(r) for r in rates), default=0.0) if rates else 0.0
    is_wet = (float(rates[0]) >= 0.08) if rates else (float(resp.current.precipIntensityMmHr or 0.0) >= 0.12)
    is_approaching = (not is_wet) and any(float(r) >= 0.08 for r in rates)
    precip_noun = (
        (doppler.radarPrecipPhase.lower() if doppler and doppler.radarPrecipPhase else None)
        or (resp.current.precipType.lower() if resp.current.precipType else None)
        or ("snow" if cond_key == "snow" else "rain")
    )

    hourly_list = [
        {
            "isoTime": h.time.isoformat(),
            "precipMm": float(h.precipMm or 0.0),
            "snowAccumulationCm": float(h.snowAccumulationCm or 0.0),
            "precipProb": int(h.precipitationChance or 0),
            "precipType": h.precipType,
        }
        for h in (resp.hourly or [])
    ]

    alerts_list = [
        {
            "id": a.id,
            "event": a.event,
            "headline": a.headline,
            "severity": a.severity,
            "description": a.description,
            "effective": a.effective,
            "onset": a.onset,
            "ends": a.ends,
            "expires": a.expires,
        }
        for a in (resp.alerts or [])
    ]
    if preferred_alert_id and len(alerts_list) > 1:
        alerts_list.sort(key=lambda a: 0 if a.get("id") == preferred_alert_id else 1)

    fetched_iso = resp.generatedAt.isoformat() if resp.generatedAt else datetime.now(timezone.utc).isoformat()
    return {
        "location": {
            "name": location_name or resp.current.cityName or "Current Location",
            "latitude": lat,
            "longitude": lon,
        },
        "fetchedAtIso": fetched_iso,
        "timezone": resp.timezone,
        "utcOffsetSeconds": resp.utcOffsetSeconds,
        "current": {
            "tempC": float(resp.current.temperature),
            "condition": {
                "key": cond_key,
                "wmoCode": cond_wmo,
            },
        },
        "nowcast": {
            "headline": (resp.nowcast.summaryText if resp.nowcast else resp.current.nowcastSummary) or "",
            "isWet": is_wet,
            "isApproaching": is_approaching,
            "maxRateMmHr": max_rate,
            "hasDoppler": bool(doppler.inConusGrid) if doppler else False,
            "radarPrecipPhase": doppler.radarPrecipPhase if doppler else None,
            "precipNoun": precip_noun,
            "minuteRates": rates,
        },
        "hourly": hourly_list,
        "alerts": alerts_list,
    }


def build_live_activity_payload_from_weather_response(
    resp: WeatherResponse,
    location_name: str,
    lat: float,
    lon: float,
    units: Optional[Dict[str, str]] = None,
    now_ms: Optional[float] = None,
    preferred_alert_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    client_weather = weather_response_to_client_weather_dict(
        resp=resp,
        location_name=location_name,
        lat=lat,
        lon=lon,
        now_ms=now_ms,
        preferred_alert_id=preferred_alert_id,
    )
    return build_live_activity_payload_from_client_weather(
        weather=client_weather,
        units=units,
        now_ms=now_ms,
    )


def to_apns_content_state(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Extract only the `ZusWeatherActivityAttributes.ContentState` wire contract fields."""
    return {
        "kind": str(payload.get("kind") or "alert"),
        "title": str(payload.get("title") or "Weather Alert"),
        "subtitle": str(payload.get("subtitle") or ""),
        "symbolName": str(payload.get("symbolName") or "cloud.bolt.fill"),
        "accentHex": str(payload.get("accentHex") or "38BDF8"),
        "accentTone": str(payload.get("accentTone") or "sky"),
        "tempDisplay": str(payload.get("tempDisplay") or "--°"),
        "precipBadge": str(payload.get("precipBadge") or "WEATHER"),
        "compactBadge": str(payload.get("compactBadge") or "Weather"),
        "progress": float(payload.get("progress") or 0.0),
        "minuteRates": sanitize_minute_rates(list(payload.get("minuteRates") or []), max_points=48),
        "timelineStartLabel": str(payload.get("timelineStartLabel") or "Active"),
        "timelineEndLabel": str(payload.get("timelineEndLabel") or ""),
        "timelineAxisLabels": list(payload.get("timelineAxisLabels") or []),
    }
