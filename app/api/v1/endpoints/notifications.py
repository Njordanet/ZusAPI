import asyncio
from fastapi import APIRouter, HTTPException, Query, Body, Request, Response, status
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone, timedelta
import time

from app.models.notifications import (
    PushSubscriptionRegisterRequest,
    PushSubscriptionResponse,
    PushSubscriptionUnregisterRequest,
    PushLocationUpdateRequest,
    NotificationStatsResponse,
)
from app.services.push_worker import push_worker
from app.services.weather_provider import weather_service

router = APIRouter(prefix="/notifications", tags=["Notifications"])

# Lightweight in-memory widget telemetry relay keyed by device / cell / client IP
_WIDGET_SYNC_CACHE: Dict[str, Dict[str, Any]] = {}
_INFLIGHT_WIDGET_REFRESHES: Dict[str, asyncio.Task] = {}
_ACTIVE_WIDGET_CELLS: Dict[str, Dict[str, Any]] = {}

_WIDGET_STALE_REFRESH_MS = 8 * 60 * 1000.0   # 8 minutes
_WIDGET_HARD_STALE_MS = 20 * 60 * 1000.0    # 20 minutes (wait synchronously beyond this)
_WIDGET_MAX_STALE_SERVE_MS = 45 * 60 * 1000.0  # 45 minutes max stale window on refresh failure
_WIDGET_SWR_WAIT_SECONDS = 2.4              # Bounded wait during SWR window so widget timeouts never abort
_WIDGET_ACTIVE_TTL_MS = 24 * 60 * 60 * 1000.0  # 24 hours active warming window
_WIDGET_MAX_WARM_CELLS = 20


def _wmo_to_base_symbol(code: int, is_day: bool) -> str:
    if code == 0:
        return "sun.max" if is_day else "moon.stars"
    if code in (1, 2):
        return "cloud.sun" if is_day else "cloud.moon"
    if code in (3, 45, 48):
        return "cloud"
    if code in (51, 53, 55, 61, 63, 65, 80, 81, 82):
        return "cloud.rain"
    if code in (56, 57, 66, 67, 71, 73, 75, 77, 85, 86):
        return "cloud.snow"
    if code in (95, 96, 99):
        return "cloud.bolt.rain"
    return "cloud.sun" if is_day else "cloud.moon"


def _compute_rain_strings(rates: List[float], precip_type: Optional[str] = None) -> tuple[str, str, str]:
    threshold = 0.12
    first_idx = next((i for i, r in enumerate(rates) if r >= threshold), -1)
    pt = (precip_type or "").lower().strip()
    peak = max((r for r in rates if r >= threshold), default=0.0)
    if pt == "snow":
        noun = "Snow"
        short_noun = "Snow"
    elif pt == "sleet":
        noun = "Wintry mix"
        short_noun = "Wintry mix"
    else:
        short_noun = "Rain"
        if peak >= 6.0:
            noun = "Heavy rain"
        elif peak >= 1.5:
            noun = "Moderate rain"
        else:
            noun = "Light rain"

    if first_idx > 0:
        last_idx = first_idx
        for i in range(first_idx, len(rates)):
            if rates[i] >= threshold:
                last_idx = i
            elif i - first_idx > 3:
                break
        dur = max(5, last_idx - first_idx)
        return (
            f"{short_noun} in {first_idx} min",
            f"{short_noun} starting in {first_idx} min",
            f"{noun} stopping {dur} min later",
        )
    if first_idx == 0:
        stop_idx = next(
            (i for i in range(3, len(rates)) if rates[i] < threshold),
            None,
        )
        if stop_idx is None:
            return (
                f"{noun} (1h+)",
                f"{noun} currently falling",
                "Continuing past 60 min",
            )
        return (
            f"{noun} for {stop_idx} min",
            f"{noun} currently falling",
            f"Stopping in {stop_idx} min",
        )
    return (
        "No precip (1h)",
        "No precipitation expected",
        "Dry conditions for the next hour",
    )


def _loc_cache_key(lat: float, lon: float, unit: str) -> str:
    return f"loc:{lat:.2f}:{lon:.2f}:{unit.upper()}"


def _deg_to_cardinal(deg: int) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int(round((deg % 360) / 45.0)) % 8
    return dirs[max(0, idx)]


def _uv_to_category(uv: int) -> str:
    if uv >= 11:
        return "Extr"
    if uv >= 8:
        return "V.High"
    if uv >= 6:
        return "High"
    if uv >= 3:
        return "Mod"
    return "Low"


def _aqi_to_category(aqi: int) -> str:
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Mod"
    return "Unhealthy"


def _visibility_to_flight_cat(vis_miles: float) -> str:
    if vis_miles > 5.0:
        return "VFR"
    if vis_miles >= 3.0:
        return "MVFR"
    if vis_miles >= 1.0:
        return "IFR"
    return "LIFR"


def _format_solar_time(iso_str: Optional[str], fallback: str) -> str:
    if not iso_str:
        return fallback
    time_part = iso_str.split("T")[1] if "T" in iso_str else iso_str
    parts = time_part.split(":")
    if len(parts) < 2:
        return fallback
    try:
        hh = int(parts[0][:2])
        mm = parts[1][:2]
        h12 = 12 if hh % 12 == 0 else hh % 12
        ampm = "P" if hh >= 12 else "A"
        return f"{h12}:{mm}{ampm}"
    except ValueError:
        return fallback


def _record_active_widget_cell(entry: Dict[str, Any], client_ip: Optional[str] = None) -> None:
    if bool(entry.get("locationRequired")):
        return
    try:
        lat = float(entry["latitude"])
        lon = float(entry["longitude"])
    except (KeyError, TypeError, ValueError):
        return
    unit = str(entry.get("unitSymbol") or "F").upper()
    loc_key = _loc_cache_key(lat, lon, unit)
    now_ms = time.time() * 1000.0
    cell = _ACTIVE_WIDGET_CELLS.get(loc_key)
    if cell is None:
        cell = {
            "seed": dict(entry),
            "last_seen_ms": now_ms,
            "device_ids": set(),
            "client_ips": set(),
        }
        _ACTIVE_WIDGET_CELLS[loc_key] = cell
    else:
        cell["seed"] = {**cell.get("seed", {}), **entry}
        cell["last_seen_ms"] = now_ms

    dev_id = str(entry.get("deviceId") or "").strip()
    if dev_id:
        cell["device_ids"].add(dev_id)
    if client_ip:
        cell["client_ips"].add(client_ip)


def _store_widget_entry(
    entry: Dict[str, Any],
    cache_key: Optional[str] = None,
    client_ip: Optional[str] = None,
) -> None:
    if cache_key:
        _WIDGET_SYNC_CACHE[cache_key] = entry

    dev_id = str(entry.get("deviceId") or "").strip()
    if dev_id:
        _WIDGET_SYNC_CACHE[f"dev:{dev_id}"] = entry

    if client_ip:
        _WIDGET_SYNC_CACHE[client_ip] = entry

    if not bool(entry.get("locationRequired")):
        try:
            p_lat = float(entry["latitude"])
            p_lon = float(entry["longitude"])
            p_unit = str(entry.get("unitSymbol") or "F").upper()
            loc_key = _loc_cache_key(p_lat, p_lon, p_unit)
            _WIDGET_SYNC_CACHE[loc_key] = entry
            _record_active_widget_cell(entry, client_ip=client_ip)
            cell = _ACTIVE_WIDGET_CELLS.get(loc_key)
            if cell:
                for tracked_dev in cell.get("device_ids", ()):
                    _WIDGET_SYNC_CACHE[f"dev:{tracked_dev}"] = entry
                for tracked_ip in cell.get("client_ips", ()):
                    _WIDGET_SYNC_CACHE[tracked_ip] = entry
        except (KeyError, TypeError, ValueError):
            pass

    # Prune if > 500 entries to conserve memory
    while len(_WIDGET_SYNC_CACHE) > 500:
        oldest_key = next(iter(_WIDGET_SYNC_CACHE), None)
        if not oldest_key:
            break
        _WIDGET_SYNC_CACHE.pop(oldest_key, None)


def _get_or_start_widget_refresh(
    seed: Dict[str, Any],
    cache_key: Optional[str] = None,
    client_ip: Optional[str] = None,
) -> asyncio.Task:
    lat = float(seed.get("latitude", 40.7128))
    lon = float(seed.get("longitude", -74.0060))
    unit = str(seed.get("unitSymbol") or "F").upper()
    loc_key = _loc_cache_key(lat, lon, unit)

    existing = _INFLIGHT_WIDGET_REFRESHES.get(loc_key)
    if existing is not None and not existing.done():
        return existing

    async def _run() -> Dict[str, Any]:
        try:
            refreshed = await _refresh_stale_widget_entry(seed)
            _store_widget_entry(refreshed, cache_key=cache_key, client_ip=client_ip)
            return refreshed
        finally:
            if _INFLIGHT_WIDGET_REFRESHES.get(loc_key) is asyncio.current_task():
                _INFLIGHT_WIDGET_REFRESHES.pop(loc_key, None)

    task = asyncio.create_task(_run())
    _INFLIGHT_WIDGET_REFRESHES[loc_key] = task
    return task


async def warm_active_widget_caches() -> Dict[str, int]:
    if weather_service.is_open_meteo_cooling_down():
        return {"refreshed": 0, "skipped": len(_ACTIVE_WIDGET_CELLS)}

    now_ms = time.time() * 1000.0
    expired_keys = [
        k for k, cell in _ACTIVE_WIDGET_CELLS.items()
        if now_ms - float(cell.get("last_seen_ms", 0.0)) > _WIDGET_ACTIVE_TTL_MS
    ]
    for k in expired_keys:
        _ACTIVE_WIDGET_CELLS.pop(k, None)

    sorted_cells = sorted(
        _ACTIVE_WIDGET_CELLS.items(),
        key=lambda item: float(item[1].get("last_seen_ms", 0.0)),
        reverse=True,
    )[:_WIDGET_MAX_WARM_CELLS]

    refreshed_count = 0
    skipped_count = 0
    for loc_key, cell in sorted_cells:
        cached = _WIDGET_SYNC_CACHE.get(loc_key)
        if cached:
            if bool(cached.get("locationRequired")):
                skipped_count += 1
                continue
            ts_ms = float(cached.get("timestampMs") or cached.get("syncedAtMs") or 0.0)
            if now_ms - ts_ms < 25 * 60 * 1000.0:
                skipped_count += 1
                continue

        seed = cell.get("seed")
        if not seed or bool(seed.get("locationRequired")):
            skipped_count += 1
            continue

        try:
            task = _get_or_start_widget_refresh(seed, cache_key=loc_key)
            await asyncio.shield(task)
            refreshed_count += 1
            await asyncio.sleep(1.0)
        except Exception as exc:
            if "429" in str(exc):
                print("⚠️ Widget warmer hit upstream 429 rate limit; pausing remaining cells.")
                break
            print(f"⚠️ Widget warmer failed for {loc_key}: {exc}")

    return {"refreshed": refreshed_count, "skipped": skipped_count}


async def _refresh_stale_widget_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    lat = float(entry.get("latitude", 40.7128))
    lon = float(entry.get("longitude", -74.0060))
    unit = str(entry.get("unitSymbol", "F")).upper()
    loc_name = str(entry.get("locationName") or "Current Location")
    is_imperial = unit == "F"

    def conv(c_val: float) -> int:
        val = c_val if unit == "C" else (c_val * 9.0 / 5.0 + 32.0)
        return int(round(val))

    wx = await weather_service.get_forecast(latitude=lat, longitude=lon, city_name=loc_name)
    cur = wx.current
    tz = timezone(timedelta(seconds=wx.utcOffsetSeconds or 0))
    now_local = datetime.now(tz)
    is_day = cur.isDay if cur.isDay is not None else (6 <= now_local.hour < 20)
    wmo = cur.observedWeatherCode if cur.observedWeatherCode is not None else 0
    cond_label = str(cur.condition.value if hasattr(cur.condition, "value") else cur.condition)

    minute_rates: List[float] = [0.0] * 61
    if wx.dopplerTelemetry and len(wx.dopplerTelemetry.minuteByMinuteRates) >= 61:
        minute_rates = list(wx.dopplerTelemetry.minuteByMinuteRates[:61])

    # Ground-truth clutter suppression matching the mobile app's buildSixtyMinuteNowcast:
    # prevent weak overcast virga / ground clutter (< 20 dBZ, < 0.35 mm/hr) from hijacking dry skies.
    h0 = wx.hourly[0] if wx.hourly else None
    h0_wmo = int(h0.wmoCode) if (h0 and h0.wmoCode is not None) else wmo
    h0_pop = int(h0.precipitationChance or 0) if h0 else 0
    cur_precip = float(cur.precipIntensityMmHr or 0.0)
    cur_dbz = float(wx.dopplerTelemetry.currentDbz or 0.0) if wx.dopplerTelemetry else 0.0
    max_rate = max(minute_rates) if minute_rates else 0.0

    if wmo < 51 and h0_wmo < 51 and cur_precip < 0.12 and cur_dbz < 20.0 and max_rate < 0.35:
        minute_rates = [0.0] * 61
        max_rate = 0.0

    # Downgrade uncorroborated NWP light-drizzle bias under dry overcast cloud decks
    if (
        wmo in (51, 53)
        and cur.localStationWx is None
        and cur_precip < 0.08
        and max_rate < 0.12
        and cur_dbz < 18.0
        and h0_pop < 30
    ):
        wmo = 3
        cond_label = "Overcast"

    cond_sym = _wmo_to_base_symbol(wmo, is_day)

    cur_temp = conv(cur.temperature)
    feels_temp = conv(cur.feelsLike)
    high_temp = conv(cur.tempMax)
    low_temp = conv(cur.tempMin)

    # Extended telemetry computed live from current + hourly + daily
    wind_factor = 0.621371 if is_imperial else 1.0
    wind_spd_kmh = float(cur.windSpeed or 0.0)
    wind_gst_kmh = float(cur.windGust) if cur.windGust is not None else (wind_spd_kmh * 1.45)
    wind_speed = int(round(wind_spd_kmh * wind_factor))
    wind_gusts = int(round(wind_gst_kmh * wind_factor))
    wind_unit = "mph" if is_imperial else "km/h"
    wind_deg = int(round(cur.windDirection or 0))
    wind_cardinal = _deg_to_cardinal(wind_deg)

    uv_index = int(round(cur.uvIndex or 0.0))
    uv_category = _uv_to_category(uv_index)

    us_aqi = int(round(cur.usAqi)) if cur.usAqi is not None else int(entry.get("usAqi") or 28)
    aqi_category = cur.aqiCategory or _aqi_to_category(us_aqi)
    pm25 = round(float(cur.pm25), 1) if cur.pm25 is not None else float(entry.get("pm25") or 6.4)
    humidity_pct = int(round(cur.humidity or 65))
    dew_point = conv(cur.dewPoint if cur.dewPoint is not None else (cur.temperature - 4.0))

    raw_vis = float(cur.visibility if cur.visibility is not None else 16.0)
    vis_km = raw_vis / 1000.0 if raw_vis > 200.0 else raw_vis
    vis_miles = vis_km * 0.621371
    visibility_val = max(1, int(round(vis_miles if is_imperial else vis_km)))
    visibility_unit = "mi" if is_imperial else "km"
    flight_category = _visibility_to_flight_cat(vis_miles)

    press_hpa = float(cur.airPressure or 1013.2)
    pressure_display = f'{press_hpa * 0.02953:.2f}"' if is_imperial else f"{int(round(press_hpa))} hPa"

    # Only activate the 60-minute precipitation curve UI when meaningful rates exist on the curve
    wet_minutes = sum(1 for r in minute_rates if r >= 0.12)
    is_precip_soon = wet_minutes >= 2
    short_rain, start_line, stop_line = _compute_rain_strings(minute_rates, cur.precipType)

    now_utc_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    future_hourly = [
        hr
        for hr in wx.hourly
        if (hr.time.astimezone(timezone.utc) if hr.time.tzinfo else hr.time.replace(tzinfo=timezone.utc)) >= now_utc_hour
    ] or wx.hourly

    peak_uv_label = str(entry.get("peakUvLabel") or "Peak 1PM")
    max_uv_val = -1.0
    for hr in future_hourly[:16]:
        if hr.uvIndex is not None and float(hr.uvIndex) > max_uv_val:
            max_uv_val = float(hr.uvIndex)
            hr_local_uv = hr.time.astimezone(tz) if hr.time.tzinfo else hr.time.replace(tzinfo=timezone.utc).astimezone(tz)
            u_h = hr_local_uv.hour
            u_12 = 12 if u_h % 12 == 0 else u_h % 12
            u_ampm = "P" if u_h >= 12 else "A"
            peak_uv_label = f"Peak {u_12}{u_ampm}"

    pressure_trend = "Steady"
    if len(future_hourly) > 3 and future_hourly[3].pressure is not None:
        p_delta = float(future_hourly[3].pressure) - press_hpa
        if p_delta >= 0.8:
            pressure_trend = "Rising"
        elif p_delta <= -0.8:
            pressure_trend = "Falling"

    solar_label = "Sunset" if is_day else "Sunrise"
    raw_solar = (wx.daily[0].sunset if is_day else wx.daily[0].sunrise) if wx.daily else None
    solar_time = _format_solar_time(raw_solar, "7:42P" if is_day else "6:24A")

    hourly_items: List[Dict[str, Any]] = []
    for idx, hr in enumerate(future_hourly[:24]):
        hr_local = hr.time.astimezone(tz) if hr.time.tzinfo else hr.time.replace(tzinfo=timezone.utc).astimezone(tz)
        h_num = hr_local.hour
        h12 = 12 if h_num % 12 == 0 else h_num % 12
        ampm = "P" if h_num >= 12 else "A"
        label = "NOW" if idx == 0 else f"{h12}{ampm}"
        hr_day = hr.isDay if hr.isDay is not None else (6 <= h_num < 20)
        hr_wmo = wmo if idx == 0 else hr.wmoCode
        hr_cond_label = (
            cond_label
            if idx == 0
            else str(hr.condition.value if hasattr(hr.condition, "value") else hr.condition)
        )
        hr_wind_spd = int(round((hr.windSpeed or wind_spd_kmh) * wind_factor))
        hr_wind_gst = int(round((hr.windGusts if hr.windGusts is not None else (hr.windSpeed or wind_spd_kmh) * 1.45) * wind_factor))
        hr_wind_deg = int(round(hr.windDirection if hr.windDirection is not None else wind_deg))
        hourly_items.append(
            {
                "label": label,
                "temp": conv(hr.temperature),
                "symbolName": _wmo_to_base_symbol(hr_wmo, hr_day),
                "isRain": hr_wmo >= 51,
                "precipProb": int(hr.precipitationChance or 0),
                "conditionLabel": hr_cond_label,
                "feelsLike": conv(hr.feelsLike if hr.feelsLike is not None else hr.temperature),
                "windSpeed": hr_wind_spd,
                "windGusts": hr_wind_gst,
                "windDirectionDeg": hr_wind_deg,
                "windCardinal": _deg_to_cardinal(hr_wind_deg),
                "uvIndex": int(round(hr.uvIndex)) if hr.uvIndex is not None else uv_index,
                "humidityPct": int(round(hr.humidity)) if hr.humidity is not None else humidity_pct,
                "dewPoint": conv(hr.dewPoint) if hr.dewPoint is not None else dew_point,
                "isDay": hr_day,
            }
        )

    daily_items: List[Dict[str, Any]] = []
    for idx, day in enumerate(wx.daily[:7]):
        local_date = (
            day.date.date()
            if (day.date.hour == 12 and day.date.minute == 0 and day.date.second == 0)
            else (day.date.astimezone(tz).date() if day.date.tzinfo else day.date.date())
        )
        d_label = "TODAY" if idx == 0 else local_date.strftime("%a").upper()
        daily_items.append(
            {
                "dayLabel": d_label,
                "precipPct": int(day.precipitationChance or 0),
                "symbolName": f"{_wmo_to_base_symbol(day.wmoCode, True)}.fill",
                "minTemp": conv(day.minTemperature),
                "maxTemp": conv(day.maxTemperature),
                "isToday": idx == 0,
            }
        )

    summary = (
        cur.nowcastSummary
        or f"{cond_label} throughout the day with temperatures reaching a high of {high_temp}°{unit} and an overnight low of {low_temp}°{unit}."
    )
    now_ms = time.time() * 1000.0
    return {
        **entry,
        "timestampMs": now_ms,
        "syncedAtMs": now_ms,
        "currentTemp": cur_temp,
        "feelsLike": feels_temp,
        "highTemp": high_temp,
        "lowTemp": low_temp,
        "conditionLabel": cond_label,
        "conditionSymbol": cond_sym,
        "isPrecipSoon": is_precip_soon,
        "shortRainLabel": short_rain,
        "rainStartingLine": start_line,
        "rainStoppingLine": stop_line,
        "dailySummaryLine": summary,
        "minuteRates": minute_rates,
        "hourlyItems": hourly_items or entry.get("hourlyItems", []),
        "dailyItems": daily_items or entry.get("dailyItems", []),
        "uvIndex": uv_index,
        "uvCategory": uv_category,
        "peakUvLabel": peak_uv_label,
        "windSpeed": wind_speed,
        "windGusts": wind_gusts,
        "windUnit": wind_unit,
        "windDirectionDeg": wind_deg,
        "windCardinal": wind_cardinal,
        "usAqi": us_aqi,
        "aqiCategory": aqi_category,
        "pm25": pm25,
        "humidityPct": humidity_pct,
        "dewPoint": dew_point,
        "visibilityVal": visibility_val,
        "visibilityUnit": visibility_unit,
        "flightCategory": flight_category,
        "pressureDisplay": pressure_display,
        "pressureTrend": pressure_trend,
        "solarLabel": solar_label,
        "solarTime": solar_time,
    }


def _extract_client_ip(request: Request) -> str:
    cf_ip = request.headers.get("cf-connecting-ip")
    if cf_ip:
        return cf_ip.strip()
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "default"



@router.post(
    "/register",
    response_model=PushSubscriptionResponse,
    status_code=status.HTTP_200_OK,
    summary="Register or update client push notification subscription",
    description=(
        "Registers a client device for spatial precipitation and severe weather push notifications. "
        "Server quantizes coordinates to 0.05° (~5km) cells and overwrites in-place without retaining "
        "historical trails."
    ),
)
async def register_subscription(
    payload: PushSubscriptionRegisterRequest,
) -> PushSubscriptionResponse:
    if not payload.device_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="device_id cannot be empty",
        )
    return await push_worker.register_subscription(payload)


@router.post(
    "/location",
    status_code=status.HTTP_200_OK,
    summary="Update subscribed device location if it crossed a 0.05° spatial cell",
    description="Lightweight endpoint for background Significant Location Change pings.",
)
async def update_subscription_location(
    payload: PushLocationUpdateRequest,
) -> Dict[str, bool]:
    if not payload.device_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="device_id cannot be empty",
        )
    updated = await push_worker.update_subscription_location_if_moved(
        payload.device_id, payload.lat, payload.lon
    )
    return {"updated": updated}


@router.delete(
    "/unregister",
    status_code=status.HTTP_200_OK,
    summary="Unregister client push notification subscription",
    description="Removes device subscription and stops push notifications.",
)
async def unregister_subscription(
    device_id: Optional[str] = Query(None, description="Device identifier to unregister"),
    body: Optional[PushSubscriptionUnregisterRequest] = Body(None),
) -> Dict[str, Any]:
    target_id = (device_id or (body.device_id if body else None) or "").strip()
    if not target_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="device_id query parameter or body is required",
        )

    deleted = await push_worker.unregister_subscription(target_id)
    return {
        "device_id": target_id,
        "unregistered": deleted,
        "status": "success" if deleted else "not_found",
    }


@router.get(
    "/stats",
    response_model=NotificationStatsResponse,
    summary="Retrieve spatial subscription registry diagnostics and stats",
    description="Returns aggregate subscription numbers, spatial cells, cell state machine counts, and recent dispatch metrics.",
)
async def get_notification_stats() -> NotificationStatsResponse:
    return await push_worker.get_stats()


@router.post(
    "/evaluate",
    summary="Manually trigger an anti-spam spatial evaluation pass",
    description="Executes a single cycle of the O(1) cell evaluation engine for testing and verification.",
)
async def trigger_evaluation() -> Dict[str, Any]:
    return await push_worker.evaluate_and_dispatch()


@router.post(
    "/widget-sync",
    summary="Sync active weather telemetry snapshot for iOS WidgetKit extension",
)
async def post_widget_sync(
    request: Request,
    payload: Dict[str, Any] = Body(...),
) -> Dict[str, Any]:
    client_ip = _extract_client_ip(request)
    entry = {
        **payload,
        "syncedAtMs": time.time() * 1000.0,
    }
    _store_widget_entry(entry, client_ip=client_ip)
    return {"status": "ok", "client_ip": client_ip}


@router.get(
    "/widget-sync",
    summary="Retrieve active weather telemetry snapshot for iOS WidgetKit extension",
)
async def get_widget_sync(
    request: Request,
    response: Response,
    device_id: Optional[str] = Query(None),
    push_device_id: Optional[str] = Query(None),
    lat: Optional[float] = Query(None),
    lon: Optional[float] = Query(None),
    unit: Optional[str] = Query(None),
    location_name: Optional[str] = Query(None),
    gps_live: bool = Query(False),
) -> Dict[str, Any]:
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    client_ip = _extract_client_ip(request)
    cache_key: Optional[str] = None
    entry: Optional[Dict[str, Any]] = None

    if device_id and f"dev:{device_id.strip()}" in _WIDGET_SYNC_CACHE:
        cache_key = f"dev:{device_id.strip()}"
        entry = _WIDGET_SYNC_CACHE[cache_key]
    elif lat is not None and lon is not None and not gps_live:
        loc_key = _loc_cache_key(lat, lon, unit or "F")
        if loc_key in _WIDGET_SYNC_CACHE:
            cache_key = loc_key
            entry = _WIDGET_SYNC_CACHE[loc_key]
        elif client_ip in _WIDGET_SYNC_CACHE:
            ip_entry = _WIDGET_SYNC_CACHE[client_ip]
            if (
                ip_entry.get("locationRequired") is True
                or (
                    abs(float(ip_entry.get("latitude", 0.0)) - lat) <= 0.05
                    and abs(float(ip_entry.get("longitude", 0.0)) - lon) <= 0.05
                )
            ):
                cache_key = client_ip
                entry = ip_entry
    elif client_ip in _WIDGET_SYNC_CACHE:
        cache_key = client_ip
        entry = _WIDGET_SYNC_CACHE[client_ip]

    if gps_live and lat is not None and lon is not None:
        target_push_id = (
            (push_device_id or "").strip()
            or str((entry or {}).get("pushDeviceId") or "").strip()
        )
        if target_push_id:
            await push_worker.update_subscription_location_if_moved(
                target_push_id, lat, lon, city=location_name
            )

        effective_unit = (unit or str((entry or {}).get("unitSymbol") or "F")).upper()
        moved = (
            (entry is None)
            or bool(entry.get("locationRequired"))
            or abs(float(entry.get("latitude", 0.0)) - lat) > 0.02
            or abs(float(entry.get("longitude", 0.0)) - lon) > 0.02
        )
        if moved:
            loc_label = (location_name or "").strip()
            if not loc_label:
                loc_label = "Current Location"
            seed = {
                **(entry or {}),
                "latitude": lat,
                "longitude": lon,
                "unitSymbol": effective_unit,
                "locationName": loc_label,
                "locationRequired": False,
            }
            if device_id and device_id.strip():
                seed["deviceId"] = device_id.strip()
            if target_push_id:
                seed["pushDeviceId"] = target_push_id

            try:
                task = _get_or_start_widget_refresh(seed, cache_key=cache_key, client_ip=client_ip)
                refreshed = await asyncio.shield(task)
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Widget forecast refresh unavailable: {exc}",
                )
            return refreshed
        else:
            if target_push_id and entry and not entry.get("pushDeviceId"):
                entry["pushDeviceId"] = target_push_id

    if entry and entry.get("locationRequired") is True:
        return entry

    if not entry and lat is not None and lon is not None:
        seed = {
            "latitude": lat,
            "longitude": lon,
            "unitSymbol": (unit or "F").upper(),
            "locationName": location_name or "Current Location",
        }
        if device_id and device_id.strip():
            seed["deviceId"] = device_id.strip()
        if push_device_id and push_device_id.strip():
            seed["pushDeviceId"] = push_device_id.strip()
        try:
            task = _get_or_start_widget_refresh(seed, cache_key=cache_key, client_ip=client_ip)
            refreshed = await asyncio.shield(task)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Widget forecast refresh unavailable: {exc}",
            )
        return refreshed

    if not entry:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No widget snapshot synced yet")

    _record_active_widget_cell(entry, client_ip=client_ip)

    now_ms = time.time() * 1000.0
    entry_ts = float(entry.get("timestampMs") or entry.get("syncedAtMs") or 0.0)
    age_ms = now_ms - entry_ts
    if age_ms > _WIDGET_STALE_REFRESH_MS:
        task = _get_or_start_widget_refresh(entry, cache_key=cache_key, client_ip=client_ip)
        if age_ms <= _WIDGET_HARD_STALE_MS:
            try:
                return await asyncio.wait_for(asyncio.shield(task), timeout=_WIDGET_SWR_WAIT_SECONDS)
            except asyncio.TimeoutError:
                return entry
            except Exception as exc:
                print(f"⚠️ Widget SWR refresh failed (age={int(age_ms / 1000)}s): {exc}")
                return entry
        else:
            try:
                wait_timeout = 8.0 if age_ms <= _WIDGET_MAX_STALE_SERVE_MS else None
                if wait_timeout is not None:
                    return await asyncio.wait_for(asyncio.shield(task), timeout=wait_timeout)
                return await asyncio.shield(task)
            except asyncio.TimeoutError:
                if age_ms <= _WIDGET_MAX_STALE_SERVE_MS:
                    return entry
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Cached widget snapshot expired and refresh timed out",
                )
            except Exception as exc:
                print(f"⚠️ Widget sync refresh failed (age={int(age_ms / 1000)}s): {exc}")
                if age_ms > _WIDGET_MAX_STALE_SERVE_MS:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="Cached widget snapshot expired and refresh failed",
                    )
    return entry

