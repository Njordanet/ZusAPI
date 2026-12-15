import asyncio
import math
import re
import statistics
from collections import OrderedDict
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo
import httpx
from app.config import settings
from app.models.weather import (
    WeatherDataModel,
    HourlyForecastModel,
    DailyForecastModel,
    WeatherCondition,
    WeatherResponse,
    ModelWeightDetail,
    WeatherAlertModel,
    NowcastSummary,
    NowcastPoint,
    RadarLocalTelemetry,
)
from app.services.db import db_manager, eval_diurnal_bias
from app.services.station_service import station_service, calc_relative_humidity, parse_metar_wx
from app.services.doppler_service import doppler_service
from app.services.lightning_service import lightning_service
from app.services.satellite_cloud_service import satellite_cloud_service
from app.services.http_client import http_pool


def classify_aqi(aqi: Optional[int]) -> str:
    if aqi is None:
        return "Good"
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Moderate"
    if aqi <= 150:
        return "Sensitive"
    if aqi <= 200:
        return "Unhealthy"
    if aqi <= 300:
        return "Very Unhealthy"
    return "Hazardous"


def classify_dewpoint_comfort(dewpoint_c: float) -> str:
    # Convert to Fahrenheit for standard meteorological mugginess thresholds
    dp_f = dewpoint_c * 9.0 / 5.0 + 32.0
    if dp_f < 35:
        return "Very Dry & Crisp"
    if dp_f < 50:
        return "Crisp & Pleasant"
    if dp_f < 60:
        return "Optimal Comfort"
    if dp_f < 65:
        return "Slightly Humid"
    if dp_f < 70:
        return "Muggy"
    if dp_f < 75:
        return "Very Humid"
    return "Oppressive"


def calc_wet_bulb_c(temp_c: float, rh_pct: float) -> float:
    """
    Computes wet-bulb temperature (°C) using Stull's empirical formula (2011).
    Valid for RH between 1% and 100% and temperatures between -20°C and 50°C.
    """
    t = float(temp_c)
    rh = max(1.0, min(100.0, float(rh_pct)))
    tw = (
        t * math.atan(0.151977 * math.sqrt(rh + 8.313659))
        + math.atan(t + rh)
        - math.atan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * math.atan(0.023101 * rh)
        - 4.686035
    )
    return round(tw, 2)


def calc_apparent_temp_c(
    temp_c: float,
    rh_pct: float,
    wind_kmh: float,
    shortwave_rad_wm2: Optional[float] = None,
    is_day: Optional[bool] = None,
) -> float:
    """
    Computes apparent ('feels like') temperature (°C) using NWS Wind Chill in cold/windy
    conditions, Rothfusz Heat Index in hot/humid conditions, and Steadman apparent
    temperature in moderate regimes, with smooth transitions across boundaries and
    optional wind-attenuated solar radiation load when zus_accuracy_v3 is enabled.
    """
    t = float(temp_c)
    rh = max(5.0, min(100.0, float(rh_pct)))
    v_kmh = max(0.0, float(wind_kmh))
    v_ms = v_kmh / 3.6

    # Steadman shade apparent temperature
    e_hpa = (rh / 100.0) * 6.105 * math.exp((17.27 * t) / (237.7 + t))
    steadman = t + 0.33 * e_hpa - 0.70 * v_ms - 4.00

    # NWS Wind Chill (valid T <= 10°C, V > 4.8 km/h)
    if v_kmh > 4.8:
        v_pow = v_kmh ** 0.16
        wind_chill = 13.12 + 0.6215 * t - 11.37 * v_pow + 0.3965 * t * v_pow
    else:
        wind_chill = steadman

    # Rothfusz Heat Index (valid T >= 26.7°C, RH >= 40%)
    t_f = t * 9.0 / 5.0 + 32.0
    hi_f = (
        -42.379
        + 2.04901523 * t_f
        + 10.14333127 * rh
        - 0.22475541 * t_f * rh
        - 0.00683783 * t_f * t_f
        - 0.05481717 * rh * rh
        + 0.00122874 * t_f * t_f * rh
        + 0.00085282 * t_f * rh * rh
        - 0.00000199 * t_f * t_f * rh * rh
    )
    if rh < 13.0 and 80.0 <= t_f <= 112.0:
        hi_f -= ((13.0 - rh) / 4.0) * math.sqrt(max(0.0, (17.0 - abs(t_f - 95.0)) / 17.0))
    elif rh > 85.0 and 80.0 <= t_f <= 87.0:
        hi_f += ((rh - 85.0) / 10.0) * ((87.0 - t_f) / 5.0)
    heat_index = (hi_f - 32.0) * 5.0 / 9.0

    if not (settings.zus_accuracy_v2 and settings.zus_accuracy_v3):
        if t <= 8.0:
            val = wind_chill
        elif t < 12.0:
            w = (t - 8.0) / 4.0
            val = (1.0 - w) * wind_chill + w * steadman
        elif t >= 28.0 and rh >= 40.0:
            val = heat_index
        elif t >= 25.0 and rh >= 40.0:
            w = (t - 25.0) / 3.0
            val = (1.0 - w) * steadman + w * heat_index
        else:
            val = steadman
        return round(val, 1)

    # Wave 3: remove RH=40% cliff, add modest warm-regime wind cooling, and add daytime solar load
    wind_cool = max(-2.5, min(0.0, -0.08 * max(0.0, v_kmh - 8.0)))
    heat_index_adj = heat_index + wind_cool
    rh_w = max(0.0, min(1.0, (rh - 30.0) / 20.0))
    warm_val = (1.0 - rh_w) * steadman + rh_w * heat_index_adj

    if t <= 8.0:
        val = wind_chill
    elif t < 12.0:
        w = (t - 8.0) / 4.0
        val = (1.0 - w) * wind_chill + w * steadman
    elif t <= 24.5:
        val = steadman
    elif t < 28.5:
        w = (t - 24.5) / 4.0
        val = (1.0 - w) * steadman + w * warm_val
    else:
        val = warm_val

    if (
        shortwave_rad_wm2 is not None
        and float(shortwave_rad_wm2) > 0.0
        and (is_day is None or is_day)
    ):
        solar_boost = min(4.5, 0.0055 * float(shortwave_rad_wm2) / (1.0 + 0.06 * v_kmh))
        val += solar_boost

    return round(val, 1)


def calc_snow_liquid_ratio(
    temp_c: float,
    precip_type: Optional[str] = None,
    freezing_level_m: Optional[float] = None,
    elevation_m: Optional[float] = None,
) -> float:
    """
    Computes temperature-dependent Kuchera/Cobb Snow-to-Liquid Ratio (SLR).
    ~10:1 near 0°C ramping to ~18:1 at -15°C, and 3:1 for sleet.
    """
    if precip_type == "sleet":
        return 3.0
    if precip_type == "rain":
        return 0.0

    t = float(temp_c)
    if settings.zus_accuracy_v2 and settings.zus_accuracy_v3:
        if t >= 2.5:
            return 0.0
        if t >= 0.5:
            slr = max(0.0, 8.5 * (2.5 - t) / 2.0)
        elif t >= -15.0:
            slr = 10.0 + (8.0 / 15.0) * (-t)
        elif t >= -25.0:
            slr = max(14.0, 18.0 - 0.3 * (-t - 15.0))
        else:
            slr = 14.0

        if freezing_level_m is not None:
            fz_agl = float(freezing_level_m) - float(elevation_m or 0.0)
            if fz_agl > 450.0 and t > -0.5 and slr > 0.0:
                damp = max(0.55, 1.0 - (fz_agl - 450.0) / 1200.0)
                slr = min(slr, max(4.0, slr * damp)) if t < 1.5 else max(0.0, slr * damp)
            elif fz_agl <= 120.0 and t <= -6.0 and slr > 0.0:
                boost = 1.0 + 0.05 * max(0.0, (120.0 - fz_agl) / 120.0)
                slr = min(19.0, slr * boost)

        return round(float(slr), 1)

    if settings.zus_accuracy_v2 and precip_type == "snow" and t >= 3.0:
        return 0.0
    if t >= 0.5:
        slr = max(4.0, 10.0 - 3.0 * t)
    elif t >= -15.0:
        slr = 10.0 + (8.0 / 15.0) * (-t)
    elif t >= -25.0:
        slr = max(14.0, 18.0 - 0.3 * (-t - 15.0))
    else:
        slr = 14.0
    return round(float(slr), 1)


def classify_precip_type(
    temp_c: float,
    rh_pct: Optional[float] = None,
    wet_bulb_c: Optional[float] = None,
    wmo_code: Optional[int] = None,
    metar_wx: Optional[str] = None,
    freezing_level_m: Optional[float] = None,
    elevation_m: Optional[float] = None,
) -> str:
    """
    Classifies precipitation phase into 'rain', 'snow', or 'sleet' using:
    - METAR freezing/pellet tokens (FZRA, FZDZ, PL, IC)
    - WMO freezing/pellet codes (56, 57, 66, 67, 77)
    - Wet-bulb temperature Tw and optional aloft freezing level height:
        Tw <= -0.4°C -> 'snow'
        -0.4°C < Tw <= +0.8°C -> 'sleet'
        Tw > +0.8°C -> 'rain'
    """
    if metar_wx:
        m = metar_wx.upper()
        if any(tok in m for tok in ("FZRA", "FZDZ", "PL", "IC")):
            return "sleet"
        if any(tok in m for tok in ("SN", "SG", "GS")):
            return "snow"

    if wmo_code in (56, 57, 66, 67, 77):
        return "sleet"

    if wet_bulb_c is None:
        if rh_pct is not None:
            wet_bulb_c = calc_wet_bulb_c(temp_c, rh_pct)
        else:
            wet_bulb_c = float(temp_c)

    if wet_bulb_c <= -0.4:
        base_pt = "snow"
    elif wet_bulb_c <= 0.8:
        base_pt = "sleet"
    else:
        if wmo_code in (71, 73, 75, 85, 86) and temp_c <= 2.0:
            base_pt = "snow"
        else:
            base_pt = "rain"

    if (
        settings.zus_accuracy_v2
        and settings.zus_accuracy_v3
        and freezing_level_m is not None
        and metar_wx is None
        and wmo_code not in (56, 57, 66, 67, 77)
    ):
        fz_agl = float(freezing_level_m) - float(elevation_m or 0.0)
        if fz_agl > 900.0 and wet_bulb_c > -0.8:
            if fz_agl > 1300.0 and temp_c > 0.5:
                return "rain"
            if base_pt != "rain":
                return "sleet"

    return base_pt


def estimate_model_pop_from_qpf(
    qpf_mm: float,
    wmo_code: int,
    prev_qpf: float = 0.0,
    next_qpf: float = 0.0,
) -> int:
    """
    Estimates calibrated precipitation probability (%) from QPF rate, neighboring-hour
    precipitation continuity, and WMO code for models that omit native PoP.
    """
    q = max(0.0, float(qpf_mm or 0.0))
    p_prev = max(0.0, float(prev_qpf or 0.0))
    p_next = max(0.0, float(next_qpf or 0.0))
    if q <= 0.005:
        if int(wmo_code or 0) >= 51:
            return 32
        neighbor_max = max(p_prev, p_next)
        if neighbor_max <= 0.005:
            return 0
        return min(15, int(round(neighbor_max * 6.0)))
    eff_qpf = q + 0.10 * (max(0.0, p_prev - q) + max(0.0, p_next - q))
    raw_prob = 100.0 / (1.0 + math.exp(-2.15 * (math.log1p(eff_qpf * 2.4) - 0.57)))
    return int(round(min(98.0, max(5.0, raw_prob))))


def calc_horizon_bias_scales(lead_hours: float) -> Tuple[float, float]:
    """
    Returns (mean_scale, harmonic_amp_scale) for learned station diurnal bias.
    Keeps 100% strength inside 0-36h, then tapers smoothly over 36-96h so a calm
    short-range regime bias does not distort Days 4-10 airmass shifts.
    """
    if lead_hours <= 36.0:
        return 1.0, 1.0
    if lead_hours >= 96.0:
        return 0.15, 0.0
    t = (lead_hours - 36.0) / 60.0
    return round(1.0 - 0.85 * t, 4), round(1.0 - t, 4)


def eval_decayed_diurnal_bias(
    b0: float, bsin: float, bcos: float, utc_hour: int, lead_hours: float
) -> float:
    mean_s, amp_s = calc_horizon_bias_scales(lead_hours)
    return eval_diurnal_bias(b0 * mean_s, bsin * amp_s, bcos * amp_s, utc_hour)


def _raw_model_series(
    raw_map: Dict[str, Any], key_base: str, suffix: str
) -> List[Any]:
    """Fetch a model-specific Open-Meteo series without falling back across models."""
    suffixed_key = f"{key_base}_{suffix}"
    if suffixed_key in raw_map:
        return raw_map.get(suffixed_key) or []
    if suffix == "best_match":
        return raw_map.get(key_base) or []
    return []


def blend_hourly_precip_and_snow(
    model_entries: List[Dict[str, Any]],
    total_w: float,
    blended_temp_c: float,
    blended_rh: float,
    blended_pop: int,
    top_code: int,
    lead_hours: float,
    freezing_level_m: Optional[float] = None,
    elevation_m: Optional[float] = None,
) -> Tuple[str, float]:
    """
    Compute hourly precip type and snow accumulation inside each individual model
    using its own bias-corrected T/RH before blending, eliminating cross-model artifacts.
    """
    blended_snow_cm = 0.0
    snow_model_w = 0.0
    sleet_model_w = 0.0
    rain_model_w = 0.0

    for entry in model_entries:
        w = float(entry["weight"])
        m_temp = float(entry["temp_c"])
        m_dew = float(entry["dew_c"])
        m_pr = float(entry["precip_mm"])
        m_pop = int(entry["precip_prob"])
        m_code = int(entry["wmo_code"])
        m_rh = (
            int(round(float(entry["rh_pct"])))
            if entry.get("rh_pct") is not None
            else calc_relative_humidity(m_temp, m_dew)
        )
        m_wb = calc_wet_bulb_c(m_temp, m_rh)
        m_pt = classify_precip_type(
            temp_c=m_temp,
            rh_pct=float(m_rh),
            wet_bulb_c=m_wb,
            wmo_code=m_code,
            freezing_level_m=freezing_level_m,
            elevation_m=elevation_m,
        )
        m_slr = calc_snow_liquid_ratio(
            m_temp,
            m_pt,
            freezing_level_m=freezing_level_m,
            elevation_m=elevation_m,
        )
        is_freezing_rain = settings.zus_accuracy_v2 and m_code in (56, 57, 66, 67)
        m_snow_cm = (
            0.0
            if is_freezing_rain
            else ((m_pr / 10.0) * m_slr if (m_pt in ("snow", "sleet") and m_pr > 0.0) else 0.0)
        )
        blended_snow_cm += m_snow_cm * w

        if m_pr >= 0.05 or m_pop >= 25:
            if m_pt == "sleet":
                sleet_model_w += w
            elif m_pt == "snow":
                snow_model_w += w
            else:
                rain_model_w += w

    h_wb = calc_wet_bulb_c(blended_temp_c, blended_rh)
    if (snow_model_w + sleet_model_w + rain_model_w) > 0:
        if sleet_model_w >= snow_model_w and sleet_model_w >= rain_model_w:
            h_pt = "sleet"
        elif (
            snow_model_w > 0
            and rain_model_w > 0
            and total_w > 0
            and snow_model_w >= 0.20 * total_w
            and rain_model_w >= 0.20 * total_w
        ):
            h_pt = "sleet"
        elif snow_model_w > rain_model_w:
            h_pt = "snow"
        else:
            h_pt = "rain"
    else:
        h_pt = classify_precip_type(
            temp_c=blended_temp_c,
            rh_pct=float(blended_rh),
            wet_bulb_c=h_wb,
            wmo_code=top_code,
            freezing_level_m=freezing_level_m,
            elevation_m=elevation_m,
        )

    h_snow_cm = round(blended_snow_cm / total_w, 2) if total_w > 0 else 0.0
    if lead_hours > 48.0 and blended_pop < 22 and (snow_model_w + sleet_model_w) < 0.25 * max(total_w, 1e-6):
        h_snow_cm = 0.0

    return h_pt, h_snow_cm


def reconcile_daily_condition_and_snow(
    day_slice: List[HourlyForecastModel],
    d_idx: int,
    d_pop: int,
    d_psum: float,
    d_min: float,
    d_max: float,
    initial_day_code: int,
    tz_delta: timedelta,
) -> Tuple[int, str, float, float]:
    """
    Reconcile daily sky/precip condition code, precip type, confidence-gated snow
    accumulation, and SLR from the blended hourly slice for a single calendar day.
    """
    raw_snow_accum = round(sum((h.snowAccumulationCm or 0.0) for h in day_slice), 2)
    snow_allowed = (d_idx == 0 and (d_pop >= 20 or raw_snow_accum >= 0.25)) or (d_pop >= 25)
    d_snow_accum = raw_snow_accum if snow_allowed else 0.0

    sig_hours = [
        h
        for h in day_slice
        if (h.precipMm or 0.0) >= 0.08 or (h.precipitationChance or 0) >= 25
    ]
    sleet_h = sum(1 for h in sig_hours if h.precipType == "sleet")
    snow_h = sum(
        1
        for h in sig_hours
        if h.precipType == "snow" or (h.snowAccumulationCm or 0.0) >= 0.05
    )
    rain_h = sum(
        1
        for h in sig_hours
        if h.precipType == "rain" and (h.snowAccumulationCm or 0.0) < 0.05
    )

    if d_snow_accum >= 0.25:
        if sleet_h > snow_h or (rain_h >= 2 and snow_h >= 1):
            d_pt = "sleet"
        else:
            d_pt = "snow"
    elif sleet_h > 0 and d_pop >= 30:
        d_pt = "sleet"
    else:
        d_pt = "rain"

    wet_hours = [h.wmoCode for h in day_slice if h.wmoCode >= 51]
    allow_wet_icon = (d_pop >= 30) or (d_idx == 0 and d_pop >= 25 and len(wet_hours) >= 2)
    day_code = initial_day_code

    if allow_wet_icon and (wet_hours or initial_day_code >= 51):
        thunder_codes = [c for c in wet_hours if c >= 95]
        if thunder_codes and d_pop >= 40:
            day_code = max(thunder_codes)
        elif d_pt == "sleet":
            day_code = 67 if d_psum >= 5.0 else 66
        elif d_pt == "snow":
            day_code = 75 if d_snow_accum >= 8.0 else (73 if d_snow_accum >= 2.0 else 71)
        else:
            if d_psum >= 12.0:
                day_code = 65
            elif d_psum >= 4.0:
                day_code = 63
            elif d_psum >= 1.0 or d_pop >= 45:
                day_code = 61
            else:
                day_code = 51
    else:
        fog_hours = [h.wmoCode for h in day_slice if h.wmoCode in (45, 48)]
        if d_idx <= 1 and initial_day_code in (45, 48) and len(fog_hours) >= 3:
            day_code = max(fog_hours)
        else:
            cw_sum = 0.0
            cw_tot = 0.0
            for h in day_slice:
                is_daylight = (
                    h.isDay
                    if h.isDay is not None
                    else (7 <= (h.time + tz_delta).hour <= 17)
                )
                hw = 2.5 if is_daylight else 0.5
                cw_sum += float(h.cloudCover or 0) * hw
                cw_tot += hw
            eff_day_cloud = (cw_sum / cw_tot) if cw_tot > 0 else 0.0
            if eff_day_cloud >= 78.0:
                day_code = 3
            elif eff_day_cloud >= 26.0:
                day_code = 2
            else:
                day_code = 0

    if d_psum > 0 and d_snow_accum > 0:
        d_slr = round(d_snow_accum * 10.0 / d_psum, 1)
    else:
        d_slr = calc_snow_liquid_ratio((d_min + d_max) / 2.0, d_pt)

    return day_code, d_pt, d_snow_accum, d_slr


def calc_dobson_units(lat: float, surface_ozone_ugm3: Optional[float] = None) -> float:
    """
    Computes total column ozone in Dobson Units (DU), blending a latitude and
    seasonally modulated climatological baseline (260-360 DU) with real-time
    surface ozone measurements when available.
    """
    lat_rad = math.radians(lat)
    base_du = 290.0 + 45.0 * (math.sin(abs(lat_rad)) ** 2)
    doy = datetime.now(timezone.utc).timetuple().tm_yday
    if lat >= 0:
        phase = 2.0 * math.pi * (doy - 85) / 365.25
    else:
        phase = 2.0 * math.pi * (doy - 265) / 365.25
    amp = 30.0 * math.sin(abs(lat_rad))
    climatology_du = base_du + amp * math.cos(phase)

    if surface_ozone_ugm3 is not None and surface_ozone_ugm3 > 0:
        o3_delta = (float(surface_ozone_ugm3) - 60.0) * 0.22
        du = max(240.0, min(420.0, climatology_du + o3_delta))
    else:
        du = max(240.0, min(420.0, climatology_du))

    return round(float(du), 1)


def calc_local_sunrise_sunset_iso(
    lat: float, lon: float, local_date: datetime, utc_offset_sec: int
) -> Tuple[str, str]:
    """
    Computes astronomical local sunrise and sunset ISO strings ('YYYY-MM-DDTHH:MM')
    using NOAA solar ephemeris equations for the given latitude, longitude, local date,
    and UTC offset in seconds.
    """
    doy = local_date.timetuple().tm_yday
    gamma = (2.0 * math.pi / 365.0) * (doy - 1)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.00148 * math.sin(3.0 * gamma)
    )
    lat_rad = math.radians(max(-89.5, min(89.5, lat)))
    zenith_rad = math.radians(90.833)
    cos_ha = (math.cos(zenith_rad) / (math.cos(lat_rad) * math.cos(decl))) - (
        math.tan(lat_rad) * math.tan(decl)
    )
    cos_ha = max(-1.0, min(1.0, cos_ha))
    ha_deg = math.degrees(math.acos(cos_ha))

    tz_min = utc_offset_sec / 60.0
    rise_min = int(round(720.0 - 4.0 * (lon + ha_deg) - eqtime + tz_min)) % 1440
    set_min = int(round(720.0 - 4.0 * (lon - ha_deg) - eqtime + tz_min)) % 1440
    if set_min <= rise_min:
        rise_min, set_min = 390, 1110

    date_prefix = local_date.strftime("%Y-%m-%d")
    sr_str = f"{date_prefix}T{rise_min // 60:02d}:{rise_min % 60:02d}"
    ss_str = f"{date_prefix}T{set_min // 60:02d}:{set_min % 60:02d}"
    return sr_str, ss_str


_CARDINAL_DEGREES = {
    "N": 0, "NNE": 23, "NE": 45, "ENE": 68,
    "E": 90, "ESE": 113, "SE": 135, "SSE": 158,
    "S": 180, "SSW": 203, "SW": 225, "WSW": 248,
    "W": 270, "WNW": 293, "NW": 315, "NNW": 338,
}


def _nws_sky_wmo(sf: str) -> int:
    if any(tok in sf for tok in ("fog", "mist")):
        return 45
    if ("overcast" in sf or "cloudy" in sf) and "partly" not in sf:
        return 3
    if any(tok in sf for tok in ("partly", "mostly sunny", "mostly clear")):
        return 2
    return 0


def _nws_short_forecast_to_wmo(
    short_forecast: Optional[str],
    pop_pct: Optional[int] = None,
) -> int:
    sf = str(short_forecast or "").lower()
    is_slight_or_isolated = any(tok in sf for tok in ("slight chance", "isolated"))
    is_chance = "chance" in sf or "scattered" in sf

    if "thunder" in sf:
        if (is_slight_or_isolated or is_chance) and pop_pct is not None and pop_pct < 35:
            return _nws_sky_wmo(sf) or 2
        return 95
    if "heavy rain" in sf:
        if is_slight_or_isolated and pop_pct is not None and pop_pct < 30:
            return _nws_sky_wmo(sf) or 2
        return 65
    if any(tok in sf for tok in ("freezing", "sleet", "ice")):
        if is_slight_or_isolated and pop_pct is not None and pop_pct < 30:
            return _nws_sky_wmo(sf) or 2
        return 66
    if any(tok in sf for tok in ("snow", "flurr", "blizzard")):
        if is_slight_or_isolated and pop_pct is not None and pop_pct < 30:
            return _nws_sky_wmo(sf) or 2
        return 71
    if any(tok in sf for tok in ("rain", "shower")):
        if (
            (is_slight_or_isolated and (pop_pct is None or pop_pct < 35))
            or (is_chance and pop_pct is not None and pop_pct < 35)
            or (pop_pct is not None and pop_pct < 25)
        ):
            return _nws_sky_wmo(sf) or 2
        return 61
    if "drizzle" in sf:
        if (
            (is_slight_or_isolated and (pop_pct is None or pop_pct < 35))
            or (is_chance and pop_pct is not None and pop_pct < 35)
            or (pop_pct is not None and pop_pct < 25)
        ):
            return _nws_sky_wmo(sf) or 2
        return 51
    return _nws_sky_wmo(sf)


def _estimate_solar_uv(
    lat: float,
    lon: float,
    dt_utc: datetime,
    cloud_cover_pct: float,
) -> float:
    utc_dt = dt_utc.astimezone(timezone.utc) if dt_utc.tzinfo else dt_utc.replace(tzinfo=timezone.utc)
    doy = utc_dt.timetuple().tm_yday
    frac_hour = utc_dt.hour + utc_dt.minute / 60.0 + utc_dt.second / 3600.0
    gamma = 2.0 * math.pi * (doy - 1 + (frac_hour - 12.0) / 24.0) / 365.0
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.00148 * math.sin(3.0 * gamma)
    )
    eqtime_min = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    solar_time_min = (frac_hour * 60.0 + eqtime_min + 4.0 * lon) % 1440.0
    hour_angle_rad = math.radians(solar_time_min / 4.0 - 180.0)
    lat_rad = math.radians(max(-89.9, min(89.9, lat)))
    sin_el = (
        math.sin(lat_rad) * math.sin(decl)
        + math.cos(lat_rad) * math.cos(decl) * math.cos(hour_angle_rad)
    )
    if sin_el <= 0.0:
        return 0.0
    clear_uv = 12.0 * (sin_el ** 1.25)
    cc = max(0.0, min(100.0, float(cloud_cover_pct)))
    atten = max(0.2, 1.0 - 0.65 * ((cc / 100.0) ** 1.5))
    return round(min(13.0, clear_uv * atten), 1)


def _is_fresh_dry_station(
    station_composite: Optional[Dict[str, Any]],
    extra_age_min: float = 0.0,
    max_dist_km: float = 35.0,
    max_age_min: float = 15.0,
) -> bool:
    if not station_composite:
        return False
    if (station_composite.get("closest_distance_km") or 99.0) > max_dist_km:
        return False
    if station_composite.get("wx_condition") is not None:
        return False
    obs_age = float(station_composite.get("closest_obs_age_min") or 0.0) + max(0.0, float(extra_age_min or 0.0))
    return obs_age <= max_age_min


def _min_current_doppler_dbz(
    fresh_dry_station: bool,
    nwp_precip_active: bool,
    cloud_cover_low: Optional[float],
    is_snow: bool = False,
) -> float:
    if is_snow:
        return 14.0 if fresh_dry_station else 10.0
    if fresh_dry_station:
        if not nwp_precip_active or (cloud_cover_low is not None and cloud_cover_low < 35.0):
            return 24.0
        return 21.0
    return 18.0


def _is_station_wx_confirmed_for_point(
    station_composite: Optional[Dict[str, Any]],
    doppler_telemetry: Optional[RadarLocalTelemetry],
) -> bool:
    """
    Validates whether a surface station's present-weather report should override
    point conditions/nowcast when high-resolution CONUS Doppler indicates dry air overhead.
    """
    if not station_composite or station_composite.get("wx_condition") is None:
        return False
    if (
        station_composite.get("wx_wmo") == 45
        or station_composite.get("wx_condition") == WeatherCondition.FOGGY
    ):
        return True
    if doppler_telemetry and doppler_telemetry.inConusGrid:
        raw_radar_dry = (
            float(doppler_telemetry.currentDbz or 0.0) < 8.0
            and float(doppler_telemetry.precipRateMmHr or 0.0) < 0.05
            and (
                not doppler_telemetry.minuteByMinuteRates
                or float(doppler_telemetry.minuteByMinuteRates[0] or 0.0) < 0.05
            )
        )
        if raw_radar_dry:
            st_dist = station_composite.get("wx_station_dist_km")
            wx_is_trace = bool(station_composite.get("wx_is_trace", False))
            wx_maint = bool(station_composite.get("wx_maintenance_flag", False))
            wx_gauge_zero = bool(station_composite.get("wx_gauge_zero", False))
            wx_vis = station_composite.get("wx_visibility_km")
            wx_dp = station_composite.get("wx_dp_spread_c")
            radar_sees_nearby_band = bool(
                float(doppler_telemetry.maxDbzNearby or 0.0) >= 15.0
                and doppler_telemetry.nearestEchoKm is not None
                and float(doppler_telemetry.nearestEchoKm) >= 3.0
            )
            if radar_sees_nearby_band:
                if st_dist is not None and float(st_dist) > 4.5:
                    return False
            elif st_dist is not None and float(st_dist) > 15.0:
                return False
            if wx_is_trace:
                return False
            if (
                wx_gauge_zero
                and wx_vis is not None
                and float(wx_vis) >= 11.0
                and (
                    wx_maint
                    or (wx_dp is not None and float(wx_dp) >= 4.0)
                    or radar_sees_nearby_band
                )
            ):
                return False
    return True


def _reconcile_dry_radar_wmo(
    wmo_code: int,
    doppler_telemetry: Optional[RadarLocalTelemetry],
    station_composite: Optional[Dict[str, Any]],
    precip_intensity_mmhr: float,
    cloud_cover: Optional[float],
    is_nws_fallback: bool = False,
) -> Tuple[int, WeatherCondition]:
    has_active_wet_station = _is_station_wx_confirmed_for_point(
        station_composite, doppler_telemetry
    )
    minute_rates = (
        (doppler_telemetry.minuteRates60m or doppler_telemetry.minuteByMinuteRates)
        if doppler_telemetry
        else []
    )
    radar_dry = bool(
        doppler_telemetry
        and doppler_telemetry.inConusGrid
        and float(doppler_telemetry.currentDbz or 0.0) < 15.0
        and float(doppler_telemetry.precipRateMmHr or 0.0) < 0.08
        and float(precip_intensity_mmhr or 0.0) < 0.08
        and (not minute_rates or float(minute_rates[0] or 0.0) < 0.08)
    )
    if wmo_code >= 51 and not has_active_wet_station and radar_dry:
        cc = float(cloud_cover) if cloud_cover is not None else 25.0
        if is_nws_fallback and abs(cc - 90.0) < 0.5:
            dry_wmo = 2
        elif cc >= 85.0:
            dry_wmo = 3
        elif cc >= 35.0:
            dry_wmo = 2
        else:
            dry_wmo = 0
        return dry_wmo, WeatherCondition.from_wmo_code(dry_wmo)
    return wmo_code, WeatherCondition.from_wmo_code(wmo_code)


def _dry_wmo_from_cloud_cover(cloud_pct: int) -> int:
    if cloud_pct >= 80:
        return 3
    if cloud_pct >= 18:
        return 2
    return 0


def _assimilate_observed_cloud_cover(
    nwp_cloud: Optional[float],
    sat_cloud: Optional[int],
    station_composite: Optional[Dict[str, Any]],
    is_nws_fallback: bool = False,
) -> Tuple[int, Optional[int]]:
    nwp_cc = float(nwp_cloud) if nwp_cloud is not None else 20.0
    st_cloud = station_composite.get("sky_cover_pct") if station_composite else None
    st_dist = station_composite.get("sky_cover_dist_km") if station_composite else None

    if sat_cloud is not None:
        if st_cloud is not None and st_dist is not None and float(st_dist) <= 20.0:
            obs_cc = int(round(0.70 * float(sat_cloud) + 0.30 * float(st_cloud)))
        else:
            obs_cc = int(sat_cloud)
        final_cc = obs_cc if is_nws_fallback else int(round(0.85 * obs_cc + 0.15 * nwp_cc))
        return max(0, min(100, final_cc)), max(0, min(100, obs_cc))

    if st_cloud is not None and st_dist is not None and float(st_dist) <= 45.0:
        st_w = max(0.35, min(0.75, 1.0 - (float(st_dist) / 60.0)))
        obs_cc = int(round(float(st_cloud)))
        final_cc = int(round(st_w * float(st_cloud) + (1.0 - st_w) * nwp_cc))
        return max(0, min(100, final_cc)), max(0, min(100, obs_cc))

    return max(0, min(100, int(round(nwp_cc)))), None


def _parse_nws_wind_kmh(wind_str: Optional[str]) -> Tuple[float, float]:
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(wind_str or ""))]
    if not nums:
        return 10.0, 14.0
    factor = 1.0 if "km" in str(wind_str or "").lower() else 1.60934
    speed_kmh = round((sum(nums) / len(nums)) * factor, 1)
    max_kmh = round(max(nums) * factor, 1)
    gust_kmh = round(max(max_kmh * 1.25, speed_kmh * 1.35), 1)
    return speed_kmh, gust_kmh


def _calc_feels_like_c(temp_c: float, rh_pct: float, wind_kmh: float) -> float:
    if temp_c <= 10.0 and wind_kmh > 4.8:
        v_pow = wind_kmh ** 0.16
        wc = 13.12 + 0.6215 * temp_c - 11.37 * v_pow + 0.3965 * temp_c * v_pow
        return round(wc, 1)
    if temp_c >= 26.7 and rh_pct >= 40.0:
        t_f = temp_c * 9.0 / 5.0 + 32.0
        r = rh_pct
        hi_f = (
            -42.379 + 2.04901523 * t_f + 10.14333127 * r
            - 0.22475541 * t_f * r - 0.00683783 * t_f * t_f
            - 0.05481717 * r * r + 0.00122874 * t_f * t_f * r
            + 0.00085282 * t_f * r * r - 0.00000199 * t_f * t_f * r * r
        )
        return round((hi_f - 32.0) * 5.0 / 9.0, 1)
    return round(temp_c, 1)


class WeatherProviderService:
    def __init__(self):
        self._cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._max_cache_entries: int = 512
        self._inflight_locks: Dict[str, asyncio.Lock] = {}
        self._nwp_base_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._nwp_base_locks: Dict[str, asyncio.Lock] = {}
        self._max_nwp_cache_entries: int = 512
        self._aqi_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._bg_tasks: Set[asyncio.Task] = set()
        self._open_meteo_cooldown_until: Optional[datetime] = None
        self._open_meteo_429_streak: int = 0
        self._last_cache_sweep: Optional[datetime] = None

    def _sweep_expired_caches(self, now: datetime) -> None:
        """Proactively remove expired entries from in-memory weather caches (at most once per 60s)."""
        if self._last_cache_sweep is not None and (now - self._last_cache_sweep).total_seconds() < 60.0:
            return
        self._last_cache_sweep = now

        cache_ttl = int(settings.cache_ttl_seconds or 0)
        if cache_ttl > 0 and self._cache:
            expired = [
                k for k, entry in self._cache.items()
                if (now - entry["cached_at"]).total_seconds() >= cache_ttl
            ]
            for k in expired:
                self._cache.pop(k, None)

        nwp_ttl = int(settings.nwp_base_ttl_seconds) if cache_ttl > 0 else 0
        if nwp_ttl > 0 and self._nwp_base_cache:
            expired_nwp = [
                k for k, entry in self._nwp_base_cache.items()
                if (now - entry["cached_at"]).total_seconds() >= nwp_ttl
            ]
            for k in expired_nwp:
                self._nwp_base_cache.pop(k, None)

    def is_open_meteo_cooling_down(self) -> bool:
        if self._open_meteo_cooldown_until is None:
            return False
        now = datetime.now(timezone.utc)
        if now >= self._open_meteo_cooldown_until:
            self._open_meteo_cooldown_until = None
            return False
        return True

    def _record_open_meteo_429(self, retry_after_header: Optional[str] = None) -> None:
        self._open_meteo_429_streak += 1
        cooldown_sec = min(900, 300 * (2 ** min(self._open_meteo_429_streak - 1, 2)))
        if retry_after_header:
            try:
                parsed = int(float(str(retry_after_header).strip()))
                cooldown_sec = max(cooldown_sec, min(3600, parsed))
            except (TypeError, ValueError):
                pass
        self._open_meteo_cooldown_until = datetime.now(timezone.utc) + timedelta(seconds=cooldown_sec)

    def _cache_key(self, lat: float, lon: float) -> str:
        return f"{lat:.2f}:{lon:.2f}"

    def _query_lightning_proximity(
        self, latitude: float, longitude: float
    ) -> Tuple[Optional[float], Optional[int]]:
        if not (settings.zus_accuracy_v3 and settings.glm_enabled):
            return None, None
        try:
            _, nearest_strike, recent_strikes = lightning_service.query_nearby(
                latitude, longitude, radius_km=80.0, window_minutes=60
            )
            nearest_km = (
                round(float(nearest_strike.distanceKm), 1)
                if nearest_strike is not None
                else None
            )
            return nearest_km, len(recent_strikes)
        except Exception:
            return None, None

    async def _get_or_fetch_nwp_base(
        self,
        client: httpx.AsyncClient,
        lat: float,
        lon: float,
        include_past_24h: bool = False,
        bypass_cache: bool = False,
    ) -> Dict[str, Any]:
        if not settings.zus_accuracy_v3 or include_past_24h or bypass_cache:
            return await self._fetch_open_meteo_ensemble(
                client, lat, lon, include_past_24h=include_past_24h
            )

        step = max(0.01, float(settings.nwp_cache_grid_deg or 0.04))
        grid_lat = round(round(lat / step) * step, 4)
        grid_lon = round(round(lon / step) * step, 4)
        nwp_key = f"{grid_lat:.4f}:{grid_lon:.4f}"
        nwp_ttl = int(settings.nwp_base_ttl_seconds) if settings.cache_ttl_seconds > 0 else 0
        now = datetime.now(timezone.utc)

        if nwp_ttl > 0 and nwp_key in self._nwp_base_cache:
            entry = self._nwp_base_cache[nwp_key]
            if (now - entry["cached_at"]).total_seconds() < nwp_ttl:
                self._nwp_base_cache.move_to_end(nwp_key)
                return entry["data"]

        lock = self._nwp_base_locks.setdefault(nwp_key, asyncio.Lock())
        if len(self._nwp_base_locks) > self._max_nwp_cache_entries:
            stale_locks = [
                lk_key
                for lk_key, lk_obj in self._nwp_base_locks.items()
                if lk_key != nwp_key and not lk_obj.locked()
            ]
            for lk_key in stale_locks[: len(self._nwp_base_locks) - self._max_nwp_cache_entries]:
                self._nwp_base_locks.pop(lk_key, None)

        async with lock:
            now = datetime.now(timezone.utc)
            if nwp_ttl > 0 and nwp_key in self._nwp_base_cache:
                entry = self._nwp_base_cache[nwp_key]
                if (now - entry["cached_at"]).total_seconds() < nwp_ttl:
                    self._nwp_base_cache.move_to_end(nwp_key)
                    return entry["data"]

            data = await self._fetch_open_meteo_ensemble(
                client, grid_lat, grid_lon, include_past_24h=False
            )
            if nwp_ttl > 0:
                self._nwp_base_cache[nwp_key] = {"cached_at": now, "data": data}
                self._nwp_base_cache.move_to_end(nwp_key)
                self._sweep_expired_caches(now)
                while len(self._nwp_base_cache) > self._max_nwp_cache_entries:
                    self._nwp_base_cache.popitem(last=False)
            return data

    async def _get_or_fetch_aqi_tz(
        self,
        client: httpx.AsyncClient,
        lat: float,
        lon: float,
        bypass_cache: bool = False,
    ) -> Tuple[
        Optional[int],
        Optional[float],
        Optional[float],
        str,
        int,
        Optional[float],
        Optional[float],
        Optional[float],
    ]:
        if not settings.zus_accuracy_v3 or bypass_cache:
            return await self._fetch_air_quality_and_tz(client, lat, lon)

        aqi_key = f"{round(round(lat / 0.05) * 0.05, 4):.4f}:{round(round(lon / 0.05) * 0.05, 4):.4f}"
        ttl = max(0, int(settings.aqi_cache_ttl_seconds)) if settings.cache_ttl_seconds > 0 else 0
        now = datetime.now(timezone.utc)
        if ttl > 0 and aqi_key in self._aqi_cache:
            entry = self._aqi_cache[aqi_key]
            if (now - entry["cached_at"]).total_seconds() < ttl:
                self._aqi_cache.move_to_end(aqi_key)
                return entry["data"]

        data = await self._fetch_air_quality_and_tz(client, lat, lon)
        if ttl > 0:
            self._aqi_cache[aqi_key] = {"cached_at": now, "data": data}
            self._aqi_cache.move_to_end(aqi_key)
            while len(self._aqi_cache) > self._max_nwp_cache_entries:
                self._aqi_cache.popitem(last=False)
        return data

    async def _fetch_open_meteo_ensemble(
        self,
        client: httpx.AsyncClient,
        lat: float,
        lon: float,
        include_past_24h: bool = False,
    ) -> Dict[str, Any]:
        if self.is_open_meteo_cooling_down():
            raise RuntimeError("Open-Meteo rate-limit cooldown active")

        in_conus = db_manager.is_conus_region(lat, lon)
        if settings.zus_accuracy_v2:
            models_csv = (
                "gfs_hrrr,ecmwf_ifs025,ecmwf_aifs025_single,ncep_nbm_conus,gfs_global,icon_seamless,gem_seamless"
                if in_conus
                else "ecmwf_ifs025,ecmwf_aifs025_single,gfs_global,icon_seamless,gem_seamless"
            )
        else:
            models_csv = (
                "best_match,ecmwf_ifs025,ncep_nbm_conus,gfs_seamless,icon_seamless,gem_seamless"
                if in_conus
                else "best_match,ecmwf_ifs025,gfs_seamless,icon_seamless,gem_seamless"
            )
        ensemble_params: Dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "hourly": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation_probability,"
                "precipitation,weather_code,wind_speed_10m,wind_direction_10m,wind_gusts_10m,"
                "uv_index,dew_point_2m,cloud_cover,visibility,pressure_msl,cape"
            ),
            "daily": (
                "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_probability_max,precipitation_sum,wind_speed_10m_max"
            ),
            "models": models_csv,
            "timezone": "UTC",
            "forecast_days": 10,
        }
        single_params: Dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,dew_point_2m,"
                "weather_code,pressure_msl,surface_pressure,wind_speed_10m,wind_direction_10m,"
                "wind_gusts_10m,cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,"
                "precipitation,cape,shortwave_radiation,vapour_pressure_deficit,is_day"
            ),
            "minutely_15": "precipitation,weather_code",
            "hourly": (
                "cloud_cover_low,cloud_cover_mid,cloud_cover_high,lifted_index,"
                "shortwave_radiation,vapour_pressure_deficit,freezing_level_height,is_day"
            ),
            "daily": "uv_index_max,wind_direction_10m_dominant,sunrise,sunset",
            "timezone": "UTC",
            "forecast_days": 10,
            "forecast_minutely_15": 8,  # Next 2 hours in 15-min intervals
        }
        past_h = 24 if include_past_24h else 12
        ensemble_params["past_hours"] = past_h
        single_params["past_hours"] = past_h

        forecast_url = (
            "https://customer-api.open-meteo.com/v1/forecast"
            if settings.open_meteo_api_key
            else settings.open_meteo_forecast_url
        )
        if settings.open_meteo_api_key:
            ensemble_params["apikey"] = settings.open_meteo_api_key
            single_params["apikey"] = settings.open_meteo_api_key

        resp_ensemble, resp_single = await asyncio.gather(
            client.get(forecast_url, params=ensemble_params),
            client.get(forecast_url, params=single_params),
        )
        if resp_ensemble.status_code == 429:
            self._record_open_meteo_429(resp_ensemble.headers.get("Retry-After"))
        elif resp_single.status_code == 429:
            self._record_open_meteo_429(resp_single.headers.get("Retry-After"))
        resp_ensemble.raise_for_status()
        self._open_meteo_429_streak = 0
        self._open_meteo_cooldown_until = None
        raw_data = resp_ensemble.json()

        if resp_single.status_code == 200:
            single_data = resp_single.json()
            raw_data["current"] = single_data.get("current", {})
            raw_data["minutely_15"] = single_data.get("minutely_15", {})

            ens_hourly = raw_data.setdefault("hourly", {})
            for h_key, h_val in (single_data.get("hourly") or {}).items():
                if h_key != "time" or "time" not in ens_hourly:
                    ens_hourly[h_key] = h_val

            ens_daily = raw_data.setdefault("daily", {})
            for d_key, d_val in (single_data.get("daily") or {}).items():
                if d_key != "time" or "time" not in ens_daily:
                    ens_daily[d_key] = d_val

        return raw_data

    async def _fetch_air_quality_and_tz(
        self, client: httpx.AsyncClient, lat: float, lon: float
    ) -> Tuple[
        Optional[int],
        Optional[float],
        Optional[float],
        str,
        int,
        Optional[float],
        Optional[float],
        Optional[float],
    ]:
        default_offset = int(round(lon / 15.0)) * 3600
        default_ozone = calc_dobson_units(lat, None)
        if self.is_open_meteo_cooling_down():
            return None, None, default_ozone, "UTC", default_offset, None, None, None
        try:
            params = {
                "latitude": lat,
                "longitude": lon,
                "current": (
                    "us_aqi,pm2_5,ozone,alder_pollen,birch_pollen,"
                    "grass_pollen,mugwort_pollen,olive_pollen,ragweed_pollen"
                ),
                "timezone": "auto",
            }
            aqi_url = (
                "https://customer-air-quality-api.open-meteo.com/v1/air-quality"
                if settings.open_meteo_api_key
                else settings.open_meteo_air_quality_url
            )
            if settings.open_meteo_api_key:
                params["apikey"] = settings.open_meteo_api_key
            resp = await client.get(aqi_url, params=params, timeout=5.0)
            if resp.status_code == 429:
                self._record_open_meteo_429(resp.headers.get("Retry-After"))
            elif resp.status_code == 200:
                body = resp.json()
                curr = body.get("current", {})
                aqi = curr.get("us_aqi")
                pm25 = curr.get("pm2_5")
                raw_ozone = curr.get("ozone")
                ozone_du = calc_dobson_units(lat, float(raw_ozone) if raw_ozone is not None else None)
                tz_name = str(body.get("timezone") or "UTC")
                utc_off = int(body.get("utc_offset_seconds") or default_offset)

                tree_vals = [
                    float(curr[k])
                    for k in ("alder_pollen", "birch_pollen", "olive_pollen")
                    if curr.get(k) is not None
                ]
                grass_vals = [float(curr["grass_pollen"])] if curr.get("grass_pollen") is not None else []
                weed_vals = [
                    float(curr[k])
                    for k in ("mugwort_pollen", "ragweed_pollen")
                    if curr.get(k) is not None
                ]
                tree_pollen = round(max(tree_vals), 1) if tree_vals else None
                grass_pollen = round(max(grass_vals), 1) if grass_vals else None
                weed_pollen = round(max(weed_vals), 1) if weed_vals else None

                return (
                    int(aqi) if aqi is not None else None,
                    round(float(pm25), 2) if pm25 is not None else None,
                    ozone_du,
                    tz_name,
                    utc_off,
                    tree_pollen,
                    grass_pollen,
                    weed_pollen,
                )
        except Exception:
            pass
        return None, None, default_ozone, "UTC", default_offset, None, None, None

    async def _fetch_nws_polygon_alerts(
        self, client: httpx.AsyncClient, lat: float, lon: float
    ) -> List[WeatherAlertModel]:
        if not db_manager.is_us_region(lat, lon):
            return []
        alerts: List[WeatherAlertModel] = []
        try:
            resp = await client.get(
                f"{settings.nws_base_url}/alerts/active",
                params={"point": f"{lat:.4f},{lon:.4f}"},
                timeout=5.0,
            )
            if resp.status_code == 200:
                features = resp.json().get("features", [])
                for f in features[:5]:
                    props = f.get("properties", {})
                    alerts.append(
                        WeatherAlertModel(
                            id=str(props.get("id") or f.get("id") or "alert"),
                            event=str(props.get("event") or "Weather Alert"),
                            headline=str(props.get("headline") or props.get("event") or ""),
                            severity=str(props.get("severity") or "Moderate"),
                            urgency=str(props.get("urgency") or "Expected"),
                            description=props.get("description"),
                            instruction=props.get("instruction"),
                            senderName=props.get("senderName"),
                            areaDesc=props.get("areaDesc"),
                            effective=props.get("effective") or props.get("onset") or props.get("sent"),
                            onset=props.get("onset"),
                            ends=props.get("ends"),
                            bulletinExpires=props.get("expires"),
                            expires=props.get("ends") or props.get("expires"),
                            url=f"https://forecast.weather.gov/MapClick.php?lat={lat:.4f}&lon={lon:.4f}",
                        )
                    )
        except Exception:
            pass
        return alerts

    async def _run_verification_pipeline(
        self,
        cell_id: str,
        past_hourly_temps: Dict[datetime, float],
        model_hourly_streams: Dict[str, List[Optional[Dict[str, Any]]]],
        ground_truth_temp: Optional[float],
        ground_truth_precip_active: bool,
        ground_truth_wind: Optional[float],
        ground_truth_precip_mmhr: Optional[float],
        radar_raw_mmhr: Optional[float],
        obs_precip_checked: bool = True,
        consensus_hours: Optional[List[Dict[str, Any]]] = None,
        ground_truth_dewpoint_c: Optional[float] = None,
        ground_truth_wind_dir: Optional[int] = None,
        obs_has_precip_gauge: bool = False,
    ) -> None:
        try:
            if past_hourly_temps or settings.zus_accuracy_v2:
                await db_manager.backfill_expired_snapshots(
                    cell_id=cell_id,
                    past_hourly_temps=({} if settings.zus_accuracy_v2 else past_hourly_temps),
                )
            verify_streams = model_hourly_streams
            if settings.zus_accuracy_v3:
                verify_streams = {}
                for m_name, s_list in model_hourly_streams.items():
                    mapped_hours: List[Optional[Dict[str, Any]]] = []
                    for pt in s_list:
                        if pt is None:
                            mapped_hours.append(None)
                        elif pt.get("precip_prob") is None:
                            est_p = (
                                pt.get("precip_prob_est")
                                if pt.get("precip_prob_est") is not None
                                else pt.get("est_precip_prob")
                            )
                            if est_p is not None:
                                pt_copy = dict(pt)
                                pt_copy["precip_prob"] = int(est_p)
                                mapped_hours.append(pt_copy)
                            else:
                                mapped_hours.append(pt)
                        else:
                            mapped_hours.append(pt)
                    verify_streams[m_name] = mapped_hours

            await db_manager.save_forecast_snapshots_and_verify(
                cell_id=cell_id,
                model_forecasts=verify_streams,
                ground_truth_temp_c=ground_truth_temp,
                ground_truth_precip_active=ground_truth_precip_active,
                ground_truth_wind_kmh=ground_truth_wind,
                ground_truth_precip_mmhr=ground_truth_precip_mmhr,
                radar_raw_mmhr=radar_raw_mmhr,
                obs_precip_checked=obs_precip_checked,
                consensus_hours=consensus_hours,
                ground_truth_dewpoint_c=ground_truth_dewpoint_c,
                ground_truth_wind_dir=ground_truth_wind_dir,
                obs_has_precip_gauge=obs_has_precip_gauge,
            )
        except Exception as e:
            print(f"⚠️ Async RLS verification warning for cell {cell_id}: {e}")

    def _build_nowcast(
        self,
        raw_data: Dict[str, Any],
        doppler: Optional[RadarLocalTelemetry] = None,
        station_composite: Optional[Dict[str, Any]] = None,
        radar_zr_factor: float = 1.0,
        precip_type: Optional[str] = None,
        station_extra_age_min: float = 0.0,
    ) -> NowcastSummary:
        minutely = raw_data.get("minutely_15", {})
        m15_times = minutely.get("time") or []
        precips = minutely.get("precipitation") or minutely.get("precipitation_best_match") or []

        now_utc = datetime.now(timezone.utc)
        parsed_m15: List[Tuple[datetime, float]] = []
        for i, t_str in enumerate(m15_times):
            try:
                dt_m = datetime.strptime(str(t_str)[:16], "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
            except Exception:
                continue
            p_raw = precips[i] if i < len(precips) else None
            rate = max(0.0, float(p_raw) * 4.0) if p_raw is not None else 0.0
            parsed_m15.append((dt_m, rate))

        # Interpolate NWP 15-min precipitation onto exact wall-clock minute offsets (0..60m)
        nwp_rates_61: List[float] = [0.0] * 61
        if parsed_m15:
            anchor_utc = (
                parsed_m15[0][0]
                if parsed_m15[0][0] >= now_utc - timedelta(seconds=60)
                else now_utc
            )
            k_ptr = 0
            n_m15 = len(parsed_m15)
            for t_min in range(61):
                target_dt = anchor_utc + timedelta(minutes=t_min)
                if target_dt <= parsed_m15[0][0]:
                    nwp_rates_61[t_min] = parsed_m15[0][1]
                elif target_dt >= parsed_m15[-1][0]:
                    nwp_rates_61[t_min] = parsed_m15[-1][1]
                else:
                    while k_ptr + 1 < n_m15 and parsed_m15[k_ptr + 1][0] < target_dt:
                        k_ptr += 1
                    t_left, r_left = parsed_m15[k_ptr]
                    t_right, r_right = parsed_m15[min(k_ptr + 1, n_m15 - 1)]
                    span_sec = (t_right - t_left).total_seconds()
                    if span_sec > 0:
                        frac = max(0.0, min(1.0, (target_dt - t_left).total_seconds() / span_sec))
                        mu = (1.0 - math.cos(frac * math.pi)) / 2.0
                        nwp_rates_61[t_min] = r_left * (1.0 - mu) + r_right * mu
                    else:
                        nwp_rates_61[t_min] = r_left

        station_wx_confirmed = _is_station_wx_confirmed_for_point(station_composite, doppler)
        # Ground-truth METAR precipitation rate (if confirmed for the point and within 25km)
        station_mmhr = (
            float(station_composite.get("precip_mmhr") or 0.0)
            if (
                station_wx_confirmed
                and station_composite is not None
                and (station_composite.get("wx_station_dist_km") or 0.0) <= 25.0
            )
            else 0.0
        )
        station_checked_dry = _is_fresh_dry_station(
            station_composite,
            extra_age_min=station_extra_age_min,
            max_dist_km=35.0,
            max_age_min=15.0,
        )

        # Build 61 1-minute fused precipitation rates (0..60m) combining 1km Lagrangian Doppler + METAR + NWP
        has_conus_doppler = bool(doppler and doppler.inConusGrid and len(doppler.minuteByMinuteRates) >= 61)
        has_dop_probs = bool(
            doppler and doppler.inConusGrid and len(doppler.minuteProbabilities60m) >= 61
        )
        has_dop_types = bool(
            doppler and doppler.inConusGrid and len(doppler.minutePrecipTypes60m) >= 61
        )
        raw_61 = list(doppler.minuteByMinuteRates[:61]) if has_conus_doppler else [0.0] * 61

        fused_61: List[float] = []
        for t_min in range(61):
            nwp_mmhr = nwp_rates_61[t_min]

            rad_mmhr = raw_61[t_min]
            # Assimilate sub-beam surface METAR precipitation over the first 20 minutes with exponential decay
            if station_mmhr > 0.0 and t_min <= 20:
                st_decay = math.exp(-t_min / 12.0)
                rad_mmhr = max(rad_mmhr, round(station_mmhr * st_decay, 2))

            if has_conus_doppler:
                if (
                    station_checked_dry
                    and t_min <= 12
                    and rad_mmhr < 0.8
                    and nwp_mmhr < 0.08
                    and (not doppler or doppler.currentDbz < 22.0)
                ):
                    # Nearby METAR station & NWP both report dry; suppress weak near-field radar clutter/virga
                    blended = rad_mmhr * 0.35 if rad_mmhr >= 0.35 else 0.0
                elif settings.zus_accuracy_v2:
                    # Convex radar->NWP handoff: radar dominates early minutes (90%), transitioning smoothly toward NWP by 60m (55%)
                    w_rad = 0.90 - 0.35 * (t_min / 60.0)
                    if rad_mmhr == 0.0 and has_dop_probs:
                        r_prob = float(doppler.minuteProbabilities60m[t_min])
                        if r_prob <= 0.0:
                            blended = 0.0
                        elif r_prob < 0.25 and has_dop_types and doppler.minutePrecipTypes60m[t_min] == "none":
                            blended = nwp_mmhr * (1.0 - w_rad) * r_prob
                        else:
                            blended = rad_mmhr * w_rad + nwp_mmhr * (1.0 - w_rad)
                    else:
                        blended = rad_mmhr * w_rad + nwp_mmhr * (1.0 - w_rad)
                else:
                    # Legacy blend
                    w_rad = 0.88 - 0.16 * (t_min / 60.0)
                    blended = max(rad_mmhr, rad_mmhr * w_rad + nwp_mmhr * (1.0 - w_rad))
            else:
                blended = max(rad_mmhr, nwp_mmhr)
            fused_61.append(round(blended, 2) if blended >= 0.04 else 0.0)

        eff_pt = (
            (precip_type or (doppler.radarPrecipPhase if doppler else None) or "rain")
            .lower()
            .strip()
        )
        if doppler:
            doppler.minuteByMinuteRates = fused_61
            doppler.minuteRates60m = [fused_61[t] for t in range(0, 61, 5)]
            if (doppler.inConusGrid or station_mmhr > 0.0) and station_mmhr > 0.0 and doppler.currentDbz < 18.0:
                doppler.currentDbz = 19.5 if station_mmhr >= 1.0 else 15.0
                doppler.precipRateMmHr = max(doppler.precipRateMmHr, station_mmhr)
                if eff_pt == "snow":
                    doppler.intensityCategory = "Light Snow"
                elif eff_pt == "sleet":
                    doppler.intensityCategory = "Wintry Mix"
                else:
                    doppler.intensityCategory = "Light Rain" if station_mmhr >= 0.8 else "Light Drizzle"

        points: List[NowcastPoint] = []
        for idx in range(5):
            t_m = idx * 15
            b_mmhr = fused_61[t_m]
            if settings.zus_accuracy_v2 and has_dop_probs:
                prob = max(0, min(100, int(round(float(doppler.minuteProbabilities60m[t_m]) * 100.0))))
            elif settings.zus_accuracy_v2:
                prob = min(100, int(round(100.0 * (1.0 - math.exp(-b_mmhr / 0.45))))) if b_mmhr > 0.08 else 0
            else:
                prob = min(100, int(round(b_mmhr * 35))) if b_mmhr > 0.08 else 0
            points.append(
                NowcastPoint(
                    timeOffsetMinutes=t_m,
                    precipProbability=prob,
                    precipIntensityMmHr=b_mmhr,
                )
            )

        max_precip = max(fused_61) if fused_61 else 0.0
        peak_min = int(fused_61.index(max_precip)) if max_precip > 0.0 else 0
        trend_tag = ""
        if doppler and abs(doppler.echoTrendDbzPer10m) >= 1.5:
            trend_tag = ", intensifying" if doppler.echoTrendDbzPer10m > 0 else ", weakening"

        # 1-Minute Precision Summary Generator
        wet_threshold = 0.12
        if max_precip < 0.08:
            if doppler and doppler.nearestEchoKm is not None and doppler.nearestEchoKm <= 35.0:
                summary_text = (
                    f"Dry overhead — nearby precipitation{trend_tag}, "
                    f"tracking {doppler.stormMotionCompass}."
                )
            else:
                summary_text = "Clear skies for the next 60 minutes — no precipitation echoes on Doppler radar."
        elif fused_61[0] >= wet_threshold:
            stop_min = None
            for m_i in range(1, 61):
                window = fused_61[m_i : min(61, m_i + 3)]
                if all(v < 0.08 for v in window):
                    stop_min = m_i
                    break
            if eff_pt == "snow":
                intensity_word = (
                    "Heavy snow" if fused_61[0] >= 3.0 else ("Moderate snow" if fused_61[0] >= 1.0 else "Light snow")
                )
            elif eff_pt == "sleet":
                intensity_word = "Heavy wintry mix" if fused_61[0] >= 3.5 else "Wintry mix"
            else:
                intensity_word = (
                    "Heavy rain" if fused_61[0] >= 4.0 else ("Moderate rain" if fused_61[0] >= 1.5 else "Light rain")
                )
            if stop_min is not None:
                summary_text = f"{intensity_word} stopping in {stop_min} min."
            elif peak_min >= 5 and max_precip >= fused_61[0] * 1.35:
                summary_text = f"{intensity_word} peaking in {peak_min} min."
            else:
                summary_text = f"{intensity_word} continuing for the next hour."
        else:
            start_min = next((m_i for m_i in range(1, 61) if fused_61[m_i] >= wet_threshold), None)
            if start_min is not None:
                stop_after_start = next(
                    (
                        m_i
                        for m_i in range(start_min + 2, 61)
                        if all(v < 0.08 for v in fused_61[m_i : min(61, m_i + 3)])
                    ),
                    None,
                )
                if eff_pt == "snow":
                    intensity_word = (
                        "Heavy snow" if max_precip >= 3.0 else ("Snow" if max_precip >= 1.0 else "Light snow")
                    )
                elif eff_pt == "sleet":
                    intensity_word = "Heavy wintry mix" if max_precip >= 3.5 else "Wintry mix"
                else:
                    intensity_word = (
                        "Heavy rain" if max_precip >= 4.0 else ("Rain" if max_precip >= 1.2 else "Light rain")
                    )
                if stop_after_start is not None:
                    duration_m = stop_after_start - start_min
                    summary_text = f"{intensity_word} starting in {start_min} min, lasting ~{duration_m} min."
                else:
                    summary_text = f"{intensity_word} starting in {start_min} min."
            else:
                if eff_pt == "snow":
                    summary_text = "Light snow or flurries in the vicinity over the next hour."
                elif eff_pt == "sleet":
                    summary_text = "Light wintry mix in the vicinity over the next hour."
                else:
                    summary_text = "Light mist or drizzle in the vicinity over the next hour."

        source_label = (
            "Züs 1km CONUS Lagrangian Doppler (1-Min Sub-Pixel) + ASOS/HRRR"
            if (doppler and doppler.inConusGrid)
            else "HRRR / 15-Min High-Res Radar Assimilation"
        )
        return NowcastSummary(
            summaryText=summary_text,
            source=source_label,
            points=points,
        )

    async def _assimilate_fallback_telemetry(
        self,
        latitude: float,
        longitude: float,
        now: datetime,
        cell_id: str,
        hourly_models: List[HourlyForecastModel],
        current_model: WeatherDataModel,
        station_composite: Optional[Dict[str, Any]],
        us_aqi: Optional[int],
        pm25_val: Optional[float],
        ozone_val: Optional[float],
        tree_pollen_val: Optional[float],
        grass_pollen_val: Optional[float],
        weed_pollen_val: Optional[float],
    ) -> Tuple[Optional[RadarLocalTelemetry], NowcastSummary]:
        rls_meta: Dict[str, Any] = {}
        try:
            rls_meta = await db_manager.get_cell_rls_metadata(cell_id)
        except Exception:
            rls_meta = {}

        h0 = hourly_models[0] if hourly_models else None
        est_temp_now = (
            float(station_composite["temperature_c"])
            if (station_composite and station_composite.get("temperature_c") is not None)
            else (h0.temperature if h0 else current_model.temperature)
        )
        est_dewp_now = (
            float(station_composite["dewpoint_c"])
            if (station_composite and station_composite.get("dewpoint_c") is not None)
            else (h0.dewPoint if (h0 and h0.dewPoint is not None) else (est_temp_now - 4.0))
        )
        st_wet_now = bool(
            station_composite
            and station_composite.get("wx_condition") is not None
            and not station_composite.get("wx_is_trace")
            and (
                station_composite.get("wx_station_dist_km") is None
                or float(station_composite.get("wx_station_dist_km")) <= 15.0
            )
        )
        st_fresh_dry = _is_fresh_dry_station(station_composite)
        h0_cclow = float(h0.cloudCoverLow) if (h0 and h0.cloudCoverLow is not None) else None
        nwp_precip_now = bool(
            h0
            and (
                (h0.precipMm or 0.0) >= 0.1
                or (h0.precipitationChance or 0) >= 25
                or h0.wmoCode >= 51
            )
        )
        radar_zr_factor = float(rls_meta.get("radar_zr_factor") or 1.0)
        est_rh_now = calc_relative_humidity(est_temp_now, est_dewp_now)
        est_wmo_now = int(station_composite["wx_wmo"]) if (station_composite and station_composite.get("wx_wmo")) else (h0.wmoCode if h0 else 0)
        est_wx_now = station_composite.get("wx_string") if station_composite else None
        est_flh_now = h0.freezingLevelMeters if h0 else current_model.freezingLevelMeters
        est_pt_now = classify_precip_type(
            temp_c=est_temp_now,
            rh_pct=float(est_rh_now),
            wmo_code=est_wmo_now,
            metar_wx=est_wx_now,
            freezing_level_m=est_flh_now,
            elevation_m=current_model.elevationMeters,
        )
        est_cape_now = float(h0.capeJkg if (h0 and h0.capeJkg is not None) else (current_model.capeJkg or 0.0))
        doppler_telemetry = await doppler_service.get_point_telemetry(
            latitude,
            longitude,
            temp_c=est_temp_now,
            dewpoint_c=est_dewp_now,
            station_wet=st_wet_now,
            radar_zr_factor=radar_zr_factor,
            station_checked=(st_wet_now or st_fresh_dry),
            cloud_cover_low=h0_cclow,
            nwp_precip_active=nwp_precip_now,
            precip_type=est_pt_now,
            cape_jkg=est_cape_now,
        )
        station_wx_confirmed = _is_station_wx_confirmed_for_point(
            station_composite, doppler_telemetry
        )
        nowcast_obj = self._build_nowcast(
            {"minutely_15": {}},
            doppler_telemetry,
            station_composite,
            radar_zr_factor=radar_zr_factor,
            precip_type=est_pt_now,
        )

        ensemble_temp = h0.temperature if h0 else current_model.temperature
        if station_composite and station_composite["closest_distance_km"] <= 35.0:
            dist = station_composite["closest_distance_km"]
            station_weight = max(0.35, min(0.75, 1.0 - (dist / 50.0)))
            final_temp = round(
                station_composite["temperature_c"] * station_weight
                + ensemble_temp * (1.0 - station_weight),
                1,
            )
            current_model.localStationName = station_composite["closest_station_name"]
            current_model.localStationDistanceKm = dist
            current_model.localStationWx = station_composite.get("wx_string")
        else:
            final_temp = round(ensemble_temp, 1)

        temp_delta_now = round(final_temp - ensemble_temp, 2)
        base_feels = (h0.feelsLike if (h0 and h0.feelsLike is not None) else current_model.feelsLike)
        final_feels = round(float(base_feels) + temp_delta_now, 1)
        dewpoint_c = round(float(est_dewp_now), 1)
        comfort_label = classify_dewpoint_comfort(dewpoint_c)

        is_snow_fb = (est_pt_now == "snow") or bool(doppler_telemetry and doppler_telemetry.radarPrecipPhase == "snow") or (final_temp <= 0.5)
        min_curr_doppler_dbz = _min_current_doppler_dbz(st_fresh_dry, nwp_precip_now, h0_cclow, is_snow=is_snow_fb)
        min_curr_mmhr = 0.08 if is_snow_fb else 0.15
        if station_wx_confirmed and station_composite and station_composite.get("wx_condition") is not None:
            observed_cond = station_composite["wx_condition"]
            observed_wmo = int(station_composite.get("wx_wmo") or 61)
        elif (
            doppler_telemetry
            and doppler_telemetry.currentDbz >= min_curr_doppler_dbz
            and doppler_telemetry.precipRateMmHr >= min_curr_mmhr
        ):
            if final_temp <= 0.5:
                observed_cond = WeatherCondition.SNOW
                observed_wmo = 71
            elif doppler_telemetry.currentDbz >= 35.0:
                observed_cond = WeatherCondition.HEAVY_RAIN
                observed_wmo = 65
            elif doppler_telemetry.currentDbz >= 20.0:
                observed_cond = WeatherCondition.RAIN
                observed_wmo = 61
            else:
                observed_cond = WeatherCondition.DRIZZLE
                observed_wmo = 51
        elif h0 is not None:
            observed_cond = h0.condition
            observed_wmo = h0.wmoCode
        else:
            observed_cond = current_model.condition
            observed_wmo = current_model.observedWeatherCode or 0

        wind_kmh = float(
            station_composite["wind_kmh"]
            if (station_composite and station_composite.get("wind_kmh") is not None)
            else (h0.windSpeed if h0 else current_model.windSpeed)
        )
        gust_kmh = float(
            station_composite["gust_kmh"]
            if (station_composite and station_composite.get("gust_kmh") is not None)
            else (h0.windGusts if (h0 and h0.windGusts is not None) else round(wind_kmh * 1.25, 1))
        )
        wind_dir = int(
            station_composite["wind_dir"]
            if (station_composite and station_composite.get("wind_dir") is not None)
            else (h0.windDirection if (h0 and h0.windDirection is not None) else current_model.windDirection)
        )
        msl_pressure = (
            (station_composite and station_composite.get("pressure_hpa"))
            or (h0.pressure if (h0 and h0.pressure is not None) else None)
            or current_model.airPressure
        )
        visibility_km = float(
            station_composite["visibility_km"]
            if (station_composite and station_composite.get("visibility_km") is not None)
            else (h0.visibilityKm if (h0 and h0.visibilityKm is not None) else current_model.visibility)
        )
        curr_hum = int(
            station_composite["humidity"]
            if (station_composite and station_composite.get("humidity") is not None)
            else (h0.humidity if (h0 and h0.humidity is not None) else calc_relative_humidity(final_temp, dewpoint_c))
        )
        curr_precip_mmhr = float(
            max(
                nowcast_obj.points[0].precipIntensityMmHr if nowcast_obj.points else 0.0,
                doppler_telemetry.precipRateMmHr if doppler_telemetry else 0.0,
                float(station_composite.get("precip_mmhr") or 0.0) if (station_wx_confirmed and station_composite) else 0.0,
            )
        )
        prev_observed_wmo = observed_wmo
        is_nws_fb = current_model.dominantModel == "Regional Consensus"
        observed_wmo, observed_cond = _reconcile_dry_radar_wmo(
            wmo_code=observed_wmo,
            doppler_telemetry=doppler_telemetry,
            station_composite=(station_composite if station_wx_confirmed else None),
            precip_intensity_mmhr=curr_precip_mmhr,
            cloud_cover=(h0.cloudCover if (h0 and h0.cloudCover is not None) else current_model.cloudCover),
            is_nws_fallback=is_nws_fb,
        )
        if observed_wmo != prev_observed_wmo and is_nws_fb:
            reconciled_cc = 88 if observed_wmo == 3 else (45 if observed_wmo == 2 else 10)
            current_model.cloudCover = reconciled_cc
            if h0 is not None:
                h0.cloudCover = reconciled_cc
        base_cc = float(
            h0.cloudCover
            if (h0 and h0.cloudCover is not None)
            else (current_model.cloudCover if current_model.cloudCover is not None else 25)
        )
        sat_sample = satellite_cloud_service.query_cloud_cover(latitude, longitude)
        sat_cc = int(sat_sample["cloud_cover_pct"]) if sat_sample else None
        final_cc, obs_cc = _assimilate_observed_cloud_cover(
            nwp_cloud=base_cc,
            sat_cloud=sat_cc,
            station_composite=station_composite,
            is_nws_fallback=is_nws_fb,
        )
        current_model.cloudCover = final_cc
        current_model.observedCloudCover = obs_cc
        if observed_wmo < 45 and obs_cc is not None:
            observed_wmo = _dry_wmo_from_cloud_cover(final_cc)
            observed_cond = WeatherCondition.from_wmo_code(observed_wmo)
        curr_wb = calc_wet_bulb_c(final_temp, float(curr_hum))
        curr_pt = classify_precip_type(
            temp_c=final_temp,
            rh_pct=float(curr_hum),
            wet_bulb_c=curr_wb,
            wmo_code=observed_wmo,
            metar_wx=current_model.localStationWx,
            freezing_level_m=est_flh_now,
            elevation_m=current_model.elevationMeters,
        )
        nearest_lgt_km, lgt_1h = self._query_lightning_proximity(latitude, longitude)

        current_model.temperature = final_temp
        current_model.feelsLike = final_feels
        current_model.condition = observed_cond
        current_model.observedWeatherCode = observed_wmo
        current_model.tempMin = min(current_model.tempMin, final_temp)
        current_model.tempMax = max(current_model.tempMax, final_temp)
        current_model.humidity = curr_hum
        current_model.windSpeed = round(wind_kmh, 1)
        current_model.windGust = round(gust_kmh, 1)
        current_model.windDirection = wind_dir
        current_model.airPressure = round(float(msl_pressure), 1)
        current_model.visibility = round(visibility_km, 1)
        current_model.dewPoint = dewpoint_c
        current_model.comfortLevel = comfort_label
        current_model.precipIntensityMmHr = round(curr_precip_mmhr, 2)
        current_model.wetBulbTemperature = curr_wb
        current_model.precipType = curr_pt
        current_model.nowcastSummary = nowcast_obj.summaryText
        current_model.timestamp = now
        if settings.zus_accuracy_v3 and settings.glm_enabled:
            current_model.nearestLightningKm = nearest_lgt_km
            current_model.lightningStrikes1h = lgt_1h
        if us_aqi is not None:
            current_model.usAqi = us_aqi
            current_model.aqiCategory = classify_aqi(us_aqi)
        if pm25_val is not None:
            current_model.pm25 = pm25_val
        if ozone_val is not None:
            current_model.ozone = ozone_val
        if tree_pollen_val is not None:
            current_model.treePollen = tree_pollen_val
        if grass_pollen_val is not None:
            current_model.grassPollen = grass_pollen_val
        if weed_pollen_val is not None:
            current_model.weedPollen = weed_pollen_val

        if h0 is not None:
            h0.temperature = final_temp
            h0.tempMin = min(h0.tempMin if h0.tempMin is not None else final_temp, final_temp)
            h0.tempMax = max(h0.tempMax if h0.tempMax is not None else final_temp, final_temp)
            h0.feelsLike = final_feels
            h0.wmoCode = observed_wmo
            h0.condition = observed_cond
            h0.cloudCover = final_cc
            h0.humidity = curr_hum
            h0.dewPoint = dewpoint_c
            h0.windSpeed = round(wind_kmh, 1)
            h0.windGusts = round(gust_kmh, 1)
            h0.windDirection = wind_dir
            h0.pressure = round(float(msl_pressure), 1)
            h0.visibilityKm = round(visibility_km, 2)
            h0.wetBulbTemperature = curr_wb
            h0.precipType = curr_pt
            cloud_delta_fb = float(final_cc) - base_cc
            if obs_cc is not None and abs(cloud_delta_fb) >= 5.0:
                for decay_idx, decay_factor in ((1, 0.60), (2, 0.30)):
                    if decay_idx < len(hourly_models):
                        hk = hourly_models[decay_idx]
                        hk_base_cc = float(hk.cloudCover if hk.cloudCover is not None else base_cc)
                        hk_new_cc = max(0, min(100, int(round(hk_base_cc + cloud_delta_fb * decay_factor))))
                        hk.cloudCover = hk_new_cc
                        if hk.wmoCode < 45:
                            hk.wmoCode = _dry_wmo_from_cloud_cover(hk_new_cc)
                            hk.condition = WeatherCondition.from_wmo_code(hk.wmoCode)
            if abs(temp_delta_now) >= 0.1:
                for decay_idx, decay_factor in ((1, 0.55), (2, 0.25)):
                    if decay_idx < len(hourly_models):
                        hk = hourly_models[decay_idx]
                        adj_delta = round(temp_delta_now * decay_factor, 1)
                        hk.temperature = round(hk.temperature + adj_delta, 1)
                        if hk.feelsLike is not None:
                            hk.feelsLike = round(hk.feelsLike + adj_delta, 1)

        return doppler_telemetry, nowcast_obj

    async def _refresh_cached_fallback(
        self,
        key: str,
        latitude: float,
        longitude: float,
        city_name: str,
        cell_id: str,
        now: datetime,
        station_composite: Optional[Dict[str, Any]],
        nearby_stations: List[Any],
        active_alerts: List[WeatherAlertModel],
        us_aqi: Optional[int],
        pm25_val: Optional[float],
        ozone_val: Optional[float],
        tree_pollen_val: Optional[float],
        grass_pollen_val: Optional[float],
        weed_pollen_val: Optional[float],
    ) -> Optional[WeatherResponse]:
        entry = self._cache.get(key)
        if not entry:
            return None
        cache_age_sec = (now - entry["cached_at"]).total_seconds()
        if cache_age_sec > 10800:
            return None
        entry_data: WeatherResponse = entry["data"]
        is_degraded_entry = (
            not entry_data.modelWeights
            or entry_data.current.dominantModel == "Regional Consensus"
        )
        if is_degraded_entry and cache_age_sec > 1800:
            return None

        cached_resp: WeatherResponse = entry_data.model_copy(deep=True)
        now_hour = now.replace(minute=0, second=0, microsecond=0)
        future_hourly = [
            h
            for h in cached_resp.hourly
            if (h.time.astimezone(timezone.utc) if h.time.tzinfo else h.time.replace(tzinfo=timezone.utc)) >= now_hour
        ]
        if not future_hourly:
            return None
        cached_resp.hourly = future_hourly

        tz_delta = timedelta(seconds=cached_resp.utcOffsetSeconds or 0)
        local_today = (now + tz_delta).date()
        future_daily = [
            d
            for d in cached_resp.daily
            if ((d.date.astimezone(timezone.utc) if d.date.tzinfo else d.date.replace(tzinfo=timezone.utc)) + tz_delta).date() >= local_today
        ]
        if future_daily:
            cached_resp.daily = future_daily

        if not self._is_generic_city_name(city_name):
            cached_resp.current.cityName = city_name

        doppler_telemetry, nowcast_obj = await self._assimilate_fallback_telemetry(
            latitude=latitude,
            longitude=longitude,
            now=now,
            cell_id=cell_id,
            hourly_models=cached_resp.hourly,
            current_model=cached_resp.current,
            station_composite=station_composite,
            us_aqi=us_aqi,
            pm25_val=pm25_val,
            ozone_val=ozone_val,
            tree_pollen_val=tree_pollen_val,
            grass_pollen_val=grass_pollen_val,
            weed_pollen_val=weed_pollen_val,
        )
        cached_resp.nearbyStations = nearby_stations
        cached_resp.alerts = active_alerts
        cached_resp.dopplerTelemetry = doppler_telemetry
        cached_resp.nowcast = nowcast_obj
        cached_resp.generatedAt = now
        cached_resp.cached = True
        return cached_resp

    async def _fetch_nws_fallback_forecast(
        self,
        client: httpx.AsyncClient,
        key: str,
        latitude: float,
        longitude: float,
        city_name: str,
        cell_id: str,
        now: datetime,
        tz_name: str,
        utc_offset_sec: int,
        nearby_stations: List[Any],
        station_composite: Optional[Dict[str, Any]],
        active_alerts: List[WeatherAlertModel],
        us_aqi: Optional[int],
        pm25_val: Optional[float],
        ozone_val: Optional[float],
        tree_pollen_val: Optional[float],
        grass_pollen_val: Optional[float],
        weed_pollen_val: Optional[float],
    ) -> WeatherResponse:
        nws_headers = {"Accept": "application/geo+json"}
        pts_props: Dict[str, Any] = {}
        hourly_props: Dict[str, Any] = {}
        periods: List[Dict[str, Any]] = []
        daily_url: Optional[str] = None
        last_err: Optional[Exception] = None

        for d_lat, d_lon in (
            (0.0, 0.0),
            (0.03, 0.0),
            (-0.03, 0.0),
            (0.0, 0.03),
            (0.0, -0.03),
            (0.05, -0.05),
            (-0.05, -0.05),
        ):
            try:
                pts_resp = await client.get(
                    f"{settings.nws_base_url}/points/{latitude + d_lat:.4f},{longitude + d_lon:.4f}",
                    headers=nws_headers,
                    timeout=6.0 if (d_lat == 0.0 and d_lon == 0.0) else 5.0,
                )
                if pts_resp.status_code != 200:
                    last_err = RuntimeError(f"NWS points HTTP {pts_resp.status_code}")
                    continue
                cand_props = pts_resp.json().get("properties", {})
                cand_hourly_url = cand_props.get("forecastHourly")
                if not cand_hourly_url:
                    last_err = RuntimeError("NWS gridpoint forecastHourly URL unavailable")
                    continue
                cand_hourly_resp = await client.get(
                    cand_hourly_url, headers=nws_headers, timeout=6.5
                )
                if cand_hourly_resp.status_code != 200:
                    last_err = RuntimeError(
                        f"NWS forecastHourly HTTP {cand_hourly_resp.status_code}"
                    )
                    continue
                cand_hourly_props = cand_hourly_resp.json().get("properties", {})
                cand_periods = cand_hourly_props.get("periods") or []
                if not cand_periods:
                    last_err = RuntimeError("NWS forecastHourly returned zero periods")
                    continue
                pts_props = cand_props
                hourly_props = cand_hourly_props
                periods = cand_periods
                daily_url = cand_props.get("forecast")
                break
            except Exception as exc:
                last_err = exc
                continue

        if not periods:
            if last_err is not None:
                raise last_err
            raise RuntimeError("NWS gridpoint forecastHourly unavailable")

        eff_tz = str(pts_props.get("timeZone") or tz_name or "UTC")
        eff_offset = utc_offset_sec
        try:
            tz_obj = ZoneInfo(eff_tz)
            off = datetime.now(tz_obj).utcoffset()
            if off is not None:
                eff_offset = int(off.total_seconds())
        except Exception:
            tz_obj = timezone(timedelta(seconds=eff_offset))

        daily_json: Optional[Dict[str, Any]] = None
        if daily_url:
            try:
                r = await client.get(daily_url, headers=nws_headers, timeout=6.5)
                if r.status_code == 200:
                    daily_json = r.json()
            except Exception:
                daily_json = None

        elev_val = (hourly_props.get("elevation") or {}).get("value")
        target_elevation = float(elev_val) if elev_val is not None else 0.0
        if target_elevation > 5.0 and nearby_stations:
            recomputed = station_service.recompute_for_elevation(
                latitude, longitude, target_elevation
            )
            if recomputed is not None:
                nearby_stations, station_composite = recomputed
            else:
                nearby_stations, station_composite = await station_service.fetch_nearby_stations(
                    lat=latitude,
                    lon=longitude,
                    target_elev_m=target_elevation,
                )

        now_hour_utc = now.replace(minute=0, second=0, microsecond=0)
        parsed_periods: List[Tuple[datetime, Dict[str, Any]]] = []
        for p in periods:
            raw_start = p.get("startTime")
            if not raw_start:
                continue
            try:
                p_dt = datetime.fromisoformat(str(raw_start))
                if p_dt.tzinfo is None:
                    p_dt = p_dt.replace(tzinfo=tz_obj)
                p_utc = p_dt.astimezone(timezone.utc)
                if p_utc >= now_hour_utc:
                    parsed_periods.append((p_utc, p))
            except Exception:
                continue
        if not parsed_periods and periods:
            last_p = periods[-1]
            parsed_periods.append((now_hour_utc, last_p))

        hourly_models: List[HourlyForecastModel] = []
        for p_utc, p in parsed_periods[:156]:
            raw_t = p.get("temperature")
            t_unit = str(p.get("temperatureUnit") or "F").upper()
            temp_c = (
                round((float(raw_t) - 32.0) * 5.0 / 9.0, 1)
                if (raw_t is not None and t_unit == "F")
                else round(float(raw_t if raw_t is not None else 15.0), 1)
            )
            pop_raw = (p.get("probabilityOfPrecipitation") or {}).get("value")
            pop_val = int(pop_raw) if pop_raw is not None else 0
            dew_raw = (p.get("dewpoint") or {}).get("value")
            dew_c = round(float(dew_raw), 1) if dew_raw is not None else round(temp_c - 4.0, 1)
            rh_raw = (p.get("relativeHumidity") or {}).get("value")
            rh_pct = int(round(float(rh_raw))) if rh_raw is not None else calc_relative_humidity(temp_c, dew_c)
            wind_kmh, gust_kmh = _parse_nws_wind_kmh(p.get("windSpeed"))
            wdir_deg = _CARDINAL_DEGREES.get(str(p.get("windDirection") or "").upper(), 180)
            wmo_code = _nws_short_forecast_to_wmo(
                p.get("shortForecast"),
                pop_pct=int(pop_raw) if pop_raw is not None else None,
            )
            if pop_raw is None and wmo_code >= 51:
                pop_val = 50
            is_day_flag = bool(p.get("isDaytime")) if p.get("isDaytime") is not None else (6 <= (p_utc + timedelta(seconds=eff_offset)).hour < 20)
            cloud_cov = 90 if wmo_code >= 51 else (95 if wmo_code in (45, 48) else (88 if wmo_code == 3 else (45 if wmo_code == 2 else 10)))
            feels_c = _calc_feels_like_c(temp_c, float(rh_pct), wind_kmh)
            est_pr_mm = (
                round(max(0.0, ((pop_val - 20) / 100.0) * (0.9 if wmo_code >= 61 else 0.25)), 2)
                if (wmo_code >= 51 and pop_val >= 35)
                else 0.0
            )
            est_uv = _estimate_solar_uv(latitude, longitude, p_utc, float(cloud_cov)) if is_day_flag else 0.0
            h_wb = calc_wet_bulb_c(temp_c, float(rh_pct))
            h_pt = classify_precip_type(temp_c=temp_c, rh_pct=float(rh_pct), wet_bulb_c=h_wb, wmo_code=wmo_code)
            h_snow_cm = round((est_pr_mm / 10.0) * calc_snow_liquid_ratio(temp_c, h_pt), 2) if (h_pt in ("snow", "sleet") and est_pr_mm > 0.0) else 0.0

            hourly_models.append(
                HourlyForecastModel(
                    time=p_utc,
                    temperature=temp_c,
                    tempMin=temp_c,
                    tempMax=temp_c,
                    feelsLike=feels_c,
                    feelsMin=feels_c,
                    feelsMax=feels_c,
                    condition=WeatherCondition.from_wmo_code(wmo_code),
                    wmoCode=wmo_code,
                    precipitationChance=max(0, min(100, pop_val)),
                    precipMm=est_pr_mm,
                    windSpeed=wind_kmh,
                    windGusts=gust_kmh,
                    windDirection=wdir_deg,
                    humidity=max(5, min(100, rh_pct)),
                    uvIndex=est_uv,
                    dewPoint=dew_c,
                    cloudCover=cloud_cov,
                    visibilityKm=16.0,
                    pressure=1013.2,
                    wetBulbTemperature=h_wb,
                    precipType=h_pt,
                    snowAccumulationCm=h_snow_cm,
                    isDay=is_day_flag,
                )
            )

        h0 = hourly_models[0]
        current_model = WeatherDataModel(
            cityName=city_name,
            temperature=h0.temperature,
            feelsLike=h0.feelsLike or h0.temperature,
            condition=h0.condition,
            tempMin=h0.temperature,
            tempMax=h0.temperature,
            humidity=h0.humidity or 65,
            windSpeed=h0.windSpeed,
            windGust=h0.windGusts,
            windDirection=h0.windDirection or 180,
            uvIndex=h0.uvIndex or 0.0,
            airPressure=h0.pressure or 1013.2,
            visibility=h0.visibilityKm or 16.0,
            timestamp=now,
            consensusScore=88,
            dominantModel="Regional Consensus",
            elevationMeters=round(target_elevation, 1),
            usAqi=us_aqi,
            aqiCategory=classify_aqi(us_aqi),
            pm25=pm25_val,
            dewPoint=h0.dewPoint,
            comfortLevel=classify_dewpoint_comfort(h0.dewPoint if h0.dewPoint is not None else h0.temperature - 4.0),
            cloudCover=h0.cloudCover,
            observedWeatherCode=h0.wmoCode,
            wetBulbTemperature=h0.wetBulbTemperature,
            precipType=h0.precipType,
            ozone=ozone_val,
            isDay=h0.isDay,
            treePollen=tree_pollen_val,
            grassPollen=grass_pollen_val,
            weedPollen=weed_pollen_val,
        )

        doppler_telemetry, nowcast_obj = await self._assimilate_fallback_telemetry(
            latitude=latitude,
            longitude=longitude,
            now=now,
            cell_id=cell_id,
            hourly_models=hourly_models,
            current_model=current_model,
            station_composite=station_composite,
            us_aqi=us_aqi,
            pm25_val=pm25_val,
            ozone_val=ozone_val,
            tree_pollen_val=tree_pollen_val,
            grass_pollen_val=grass_pollen_val,
            weed_pollen_val=weed_pollen_val,
        )

        tz_delta = timedelta(seconds=eff_offset)
        hourly_by_local_date: Dict[str, List[HourlyForecastModel]] = {}
        for hm in hourly_models:
            lk = (hm.time + tz_delta).strftime("%Y-%m-%d")
            hourly_by_local_date.setdefault(lk, []).append(hm)

        nws_daily_by_date: Dict[str, List[Dict[str, Any]]] = {}
        for dp in ((daily_json or {}).get("properties") or {}).get("periods") or []:
            raw_s = dp.get("startTime")
            if not raw_s:
                continue
            try:
                dt_d = datetime.fromisoformat(str(raw_s))
                if dt_d.tzinfo is None:
                    dt_d = dt_d.replace(tzinfo=tz_obj)
                lk = dt_d.astimezone(tz_obj).strftime("%Y-%m-%d")
                nws_daily_by_date.setdefault(lk, []).append(dp)
            except Exception:
                continue

        local_now = now + tz_delta
        daily_models: List[DailyForecastModel] = []
        for d_idx in range(7):
            local_day_dt = local_now + timedelta(days=d_idx)
            local_date_key = local_day_dt.strftime("%Y-%m-%d")
            day_date_utc = datetime(
                local_day_dt.year,
                local_day_dt.month,
                local_day_dt.day,
                12,
                0,
                0,
                tzinfo=timezone.utc,
            )
            day_slice = hourly_by_local_date.get(local_date_key, [])
            nws_day_periods = nws_daily_by_date.get(local_date_key, [])
            if not day_slice and not nws_day_periods:
                continue

            slice_temps = [h.temperature for h in day_slice]
            period_temps: List[float] = []
            period_pops: List[int] = []
            period_winds: List[float] = []
            period_codes: List[int] = []
            for np_item in nws_day_periods:
                nt = np_item.get("temperature")
                if nt is not None:
                    nu = str(np_item.get("temperatureUnit") or "F").upper()
                    period_temps.append(round((float(nt) - 32.0) * 5.0 / 9.0, 1) if nu == "F" else round(float(nt), 1))
                npop = (np_item.get("probabilityOfPrecipitation") or {}).get("value")
                if npop is not None:
                    period_pops.append(int(npop))
                nw_kmh, _ = _parse_nws_wind_kmh(np_item.get("windSpeed"))
                period_winds.append(nw_kmh)
                period_codes.append(_nws_short_forecast_to_wmo(np_item.get("shortForecast")))

            all_temps = slice_temps + ([current_model.temperature] if d_idx == 0 else []) + (period_temps if not slice_temps else [])
            if d_idx == 0 and period_temps:
                all_temps.extend(period_temps)
            d_min = round(min(all_temps), 1) if all_temps else current_model.temperature
            d_max = round(max(all_temps), 1) if all_temps else current_model.temperature
            d_pop = max([int(h.precipitationChance) for h in day_slice] + period_pops + [0])
            d_psum = round(sum((h.precipMm or 0.0) for h in day_slice), 2)
            d_wmax = round(max([h.windSpeed for h in day_slice] + period_winds + [10.0]), 1)
            d_wdir = day_slice[0].windDirection if (day_slice and day_slice[0].windDirection is not None) else current_model.windDirection
            initial_code = max([h.wmoCode for h in day_slice] + period_codes + [current_model.observedWeatherCode or 0])

            if day_slice:
                day_code, d_pt, d_snow_accum, d_slr = reconcile_daily_condition_and_snow(
                    day_slice=day_slice,
                    d_idx=d_idx,
                    d_pop=d_pop,
                    d_psum=d_psum,
                    d_min=d_min,
                    d_max=d_max,
                    initial_day_code=initial_code,
                    tz_delta=tz_delta,
                )
            else:
                day_code = initial_code if d_pop >= 30 or initial_code < 51 else 2
                d_pt = classify_precip_type(temp_c=(d_min + d_max) / 2.0, wmo_code=day_code)
                d_slr = calc_snow_liquid_ratio((d_min + d_max) / 2.0, d_pt)
                d_snow_accum = 0.0

            astro_sr, astro_ss = calc_local_sunrise_sunset_iso(
                latitude, longitude, local_day_dt, eff_offset
            )
            noon_utc = (
                datetime(local_day_dt.year, local_day_dt.month, local_day_dt.day, 12, 0, 0)
                - tz_delta
            ).replace(tzinfo=timezone.utc)
            daily_uv_max = (
                round(max([float(h.uvIndex or 0.0) for h in day_slice] + [0.0]), 1)
                if day_slice
                else _estimate_solar_uv(
                    latitude,
                    longitude,
                    noon_utc,
                    85.0 if day_code == 3 else (45.0 if day_code == 2 else 15.0),
                )
            )
            daily_models.append(
                DailyForecastModel(
                    date=day_date_utc,
                    condition=WeatherCondition.from_wmo_code(day_code),
                    wmoCode=day_code,
                    minTemperature=d_min,
                    maxTemperature=max(d_min, d_max),
                    precipitationChance=max(0, min(100, d_pop)),
                    precipSumMm=d_psum,
                    uvIndexMax=daily_uv_max,
                    windSpeedMax=d_wmax,
                    windDirectionDominant=d_wdir,
                    sunrise=astro_sr,
                    sunset=astro_ss,
                    precipType=d_pt,
                    snowAccumulationCm=d_snow_accum,
                    snowToLiquidRatio=d_slr,
                )
            )

        if daily_models:
            current_model.tempMin = min(daily_models[0].minTemperature, current_model.temperature)
            current_model.tempMax = max(daily_models[0].maxTemperature, current_model.temperature)

        result = WeatherResponse(
            current=current_model,
            hourly=hourly_models,
            daily=daily_models,
            modelWeights=[],
            nearbyStations=nearby_stations,
            alerts=active_alerts,
            nowcast=nowcast_obj,
            dopplerTelemetry=doppler_telemetry,
            regionMode="US_HYPERLOCAL",
            timezone=eff_tz,
            utcOffsetSeconds=eff_offset,
            source="ZüsAPI (Regional Consensus)",
            cached=False,
            generatedAt=now,
        )
        self._cache[key] = {
            "cached_at": now,
            "data": result,
        }
        self._sweep_expired_caches(now)
        while len(self._cache) > self._max_cache_entries:
            self._cache.popitem(last=False)
        return result

    @staticmethod
    def _is_generic_city_name(name: Optional[str]) -> bool:
        if not name:
            return True
        s = name.strip()
        if not s or s.lower() == "unknown location":
            return True
        parts = s.split(",")
        if len(parts) == 2:
            try:
                float(parts[0].strip())
                float(parts[1].strip())
                return True
            except ValueError:
                pass
        return False

    async def refresh_live_doppler_on_response(
        self,
        response: WeatherResponse,
        latitude: float,
        longitude: float,
    ) -> WeatherResponse:
        """
        O(1) RAM refresh of dopplerTelemetry, nowcast, hour pruning, timestamp, and GLM lightning
        on cached responses so live timing never lags behind MRMS/GLM ingest.
        """
        if not settings.zus_accuracy_v2:
            return response
        key = self._cache_key(latitude, longitude)
        entry = self._cache.get(key) or {}
        now = datetime.now(timezone.utc)
        now_hour = now.replace(minute=0, second=0, microsecond=0)

        hourly_list = response.hourly
        if settings.zus_accuracy_v3 and hourly_list:
            pruned_hourly = [
                h
                for h in hourly_list
                if (h.time.astimezone(timezone.utc) if h.time.tzinfo else h.time.replace(tzinfo=timezone.utc))
                >= now_hour
            ]
            if pruned_hourly and len(pruned_hourly) != len(hourly_list):
                hourly_list = pruned_hourly

        cur = response.current
        h0 = hourly_list[0] if hourly_list else None
        cached_at = entry.get("cached_at")
        cache_age_min = max(0.0, (now - cached_at).total_seconds() / 60.0) if cached_at else 0.0
        st_comp = entry.get("station_composite")
        st_wet = bool(
            (
                st_comp
                and st_comp.get("wx_condition") is not None
                and not st_comp.get("wx_is_trace")
                and (
                    st_comp.get("wx_station_dist_km") is None
                    or float(st_comp.get("wx_station_dist_km")) <= 15.0
                )
            )
            or (st_comp is None and cur.localStationWx and parse_metar_wx(cur.localStationWx)[0] is not None)
        )
        if st_comp is not None:
            st_fresh_dry = _is_fresh_dry_station(st_comp, extra_age_min=cache_age_min)
        else:
            st_fresh_dry = bool(
                not st_wet
                and cache_age_min <= 15.0
                and cur.localStationName
                and (cur.localStationDistanceKm or 99.0) <= 35.0
            )
        cur_cclow = float(cur.cloudCoverLow) if cur.cloudCoverLow is not None else None
        nwp_precip = bool(
            h0
            and (
                (h0.precipMm or 0.0) >= 0.1
                or (h0.precipitationChance or 0) >= 25
                or h0.wmoCode >= 51
            )
        )
        radar_zr = float(entry.get("radar_zr_factor") or 1.0)
        try:
            fresh_doppler = await doppler_service.get_point_telemetry(
                latitude,
                longitude,
                temp_c=cur.temperature,
                dewpoint_c=cur.dewPoint,
                station_wet=st_wet,
                radar_zr_factor=radar_zr,
                station_checked=(st_wet or st_fresh_dry),
                cloud_cover_low=cur_cclow,
                nwp_precip_active=nwp_precip,
                precip_type=cur.precipType,
                cape_jkg=cur.capeJkg,
            )
        except Exception:
            if settings.zus_accuracy_v3:
                nearest_lgt_km, lgt_1h = self._query_lightning_proximity(latitude, longitude)
                cur_fallback_updates: Dict[str, Any] = {"timestamp": now}
                if settings.glm_enabled:
                    cur_fallback_updates["nearestLightningKm"] = nearest_lgt_km
                    cur_fallback_updates["lightningStrikes1h"] = lgt_1h
                resp_updates_fb: Dict[str, Any] = {"current": cur.model_copy(update=cur_fallback_updates)}
                if hourly_list is not response.hourly:
                    resp_updates_fb["hourly"] = hourly_list
                return response.model_copy(update=resp_updates_fb)
            return response

        if st_comp is not None:
            station_wx_confirmed = _is_station_wx_confirmed_for_point(st_comp, fresh_doppler)
            st_wet = station_wx_confirmed
        else:
            station_wx_confirmed = False
            fresh_radar_dry = bool(
                fresh_doppler
                and fresh_doppler.inConusGrid
                and float(fresh_doppler.currentDbz or 0.0) < 8.0
                and float(fresh_doppler.precipRateMmHr or 0.0) < 0.05
                and (
                    not fresh_doppler.minuteByMinuteRates
                    or float(fresh_doppler.minuteByMinuteRates[0] or 0.0) < 0.05
                )
            )
            if fresh_radar_dry:
                st_wet = False

        raw_m15 = entry.get("raw_m15")
        if raw_m15 is not None:
            fresh_nowcast = self._build_nowcast(
                {"minutely_15": raw_m15},
                fresh_doppler,
                st_comp,
                radar_zr_factor=radar_zr,
                precip_type=cur.precipType,
                station_extra_age_min=cache_age_min,
            )
        else:
            fresh_nowcast = response.nowcast

        cur_updates: Dict[str, Any] = {}
        if settings.zus_accuracy_v3:
            cur_updates["timestamp"] = now
            if settings.glm_enabled:
                nearest_lgt_km, lgt_1h = self._query_lightning_proximity(latitude, longitude)
                cur_updates["nearestLightningKm"] = nearest_lgt_km
                cur_updates["lightningStrikes1h"] = lgt_1h
        if fresh_nowcast and fresh_nowcast.summaryText:
            cur_updates["nowcastSummary"] = fresh_nowcast.summaryText
        if fresh_nowcast and fresh_nowcast.points:
            cur_updates["precipIntensityMmHr"] = round(
                max(
                    float(fresh_nowcast.points[0].precipIntensityMmHr),
                    float(fresh_doppler.precipRateMmHr if fresh_doppler else 0.0),
                    float(st_comp.get("precip_mmhr") or 0.0) if (station_wx_confirmed and st_comp) else 0.0,
                ),
                2,
            )
        curr_wmo = int(
            cur.observedWeatherCode
            if cur.observedWeatherCode is not None
            else (h0.wmoCode if h0 else 0)
        )
        eff_precip = float(cur_updates.get("precipIntensityMmHr", cur.precipIntensityMmHr or 0.0))
        has_wet_st = bool(st_wet)
        is_snow_curr = (
            (cur.precipType == "snow")
            or bool(fresh_doppler and fresh_doppler.radarPrecipPhase == "snow")
            or (cur.temperature <= 0.5)
        )
        min_curr_doppler_dbz = _min_current_doppler_dbz(st_fresh_dry, nwp_precip, cur_cclow, is_snow=is_snow_curr)
        min_curr_mmhr = 0.08 if is_snow_curr else 0.15
        if (
            not has_wet_st
            and fresh_doppler
            and fresh_doppler.inConusGrid
            and float(fresh_doppler.currentDbz or 0.0) >= min_curr_doppler_dbz
            and float(fresh_doppler.precipRateMmHr or 0.0) >= min_curr_mmhr
        ):
            if cur.temperature <= 0.5:
                wet_wmo = 71
            elif float(fresh_doppler.currentDbz or 0.0) >= 35.0:
                wet_wmo = 65
            elif float(fresh_doppler.currentDbz or 0.0) >= 20.0:
                wet_wmo = 61
            else:
                wet_wmo = 51
            if wet_wmo != curr_wmo:
                wet_cond = WeatherCondition.from_wmo_code(wet_wmo)
                cur_updates["observedWeatherCode"] = wet_wmo
                cur_updates["condition"] = wet_cond
                if hourly_list:
                    hourly_list = [
                        hourly_list[0].model_copy(update={"wmoCode": wet_wmo, "condition": wet_cond}),
                        *hourly_list[1:],
                    ]
        else:
            rec_wmo, rec_cond = _reconcile_dry_radar_wmo(
                wmo_code=curr_wmo,
                doppler_telemetry=fresh_doppler,
                station_composite=(st_comp if station_wx_confirmed else None),
                precip_intensity_mmhr=eff_precip,
                cloud_cover=cur.cloudCover,
                is_nws_fallback=(cur.dominantModel == "Regional Consensus"),
            )
            if rec_wmo != curr_wmo:
                cur_updates["observedWeatherCode"] = rec_wmo
                cur_updates["condition"] = rec_cond
                if hourly_list:
                    hourly_list = [
                        hourly_list[0].model_copy(update={"wmoCode": rec_wmo, "condition": rec_cond}),
                        *hourly_list[1:],
                    ]
        eff_wmo = int(cur_updates.get("observedWeatherCode", curr_wmo))
        sat_sample = satellite_cloud_service.query_cloud_cover(latitude, longitude)
        sat_cc = int(sat_sample["cloud_cover_pct"]) if sat_sample else None
        if sat_cc is not None or (st_comp and st_comp.get("sky_cover_pct") is not None):
            nwp_base_cc = float(
                cur.cloudCover
                if cur.cloudCover is not None
                else (h0.cloudCover if (h0 and h0.cloudCover is not None) else 25)
            )
            final_cc, obs_cc = _assimilate_observed_cloud_cover(
                nwp_cloud=nwp_base_cc,
                sat_cloud=sat_cc,
                station_composite=st_comp,
                is_nws_fallback=(cur.dominantModel == "Regional Consensus"),
            )
            cur_updates["cloudCover"] = final_cc
            cur_updates["observedCloudCover"] = obs_cc
            if eff_wmo < 45 and obs_cc is not None:
                sky_wmo = _dry_wmo_from_cloud_cover(final_cc)
                sky_cond = WeatherCondition.from_wmo_code(sky_wmo)
                cur_updates["observedWeatherCode"] = sky_wmo
                cur_updates["condition"] = sky_cond
                if hourly_list:
                    hourly_list = [
                        hourly_list[0].model_copy(
                            update={"wmoCode": sky_wmo, "condition": sky_cond, "cloudCover": final_cc}
                        ),
                        *hourly_list[1:],
                    ]
            elif hourly_list:
                hourly_list = [
                    hourly_list[0].model_copy(update={"cloudCover": final_cc}),
                    *hourly_list[1:],
                ]
        updated_cur = cur.model_copy(update=cur_updates) if cur_updates else cur
        resp_updates: Dict[str, Any] = {
            "current": updated_cur,
            "dopplerTelemetry": fresh_doppler,
            "nowcast": fresh_nowcast,
        }
        if hourly_list is not response.hourly:
            resp_updates["hourly"] = hourly_list
        return response.model_copy(update=resp_updates)

    async def _serve_cached_response(
        self,
        entry: Dict[str, Any],
        latitude: float,
        longitude: float,
        city_name: str,
        now: datetime,
    ) -> WeatherResponse:
        response: WeatherResponse = entry["data"]
        if settings.zus_accuracy_v2:
            response = await self.refresh_live_doppler_on_response(response, latitude, longitude)

        resp_updates: Dict[str, Any] = {"cached": True}
        cur_updates: Dict[str, Any] = {}
        if settings.zus_accuracy_v3:
            now_hour = now.replace(minute=0, second=0, microsecond=0)
            if response.hourly:
                future_hourly = [
                    h
                    for h in response.hourly
                    if (h.time.astimezone(timezone.utc) if h.time.tzinfo else h.time.replace(tzinfo=timezone.utc))
                    >= now_hour
                ]
                if future_hourly and len(future_hourly) != len(response.hourly):
                    resp_updates["hourly"] = future_hourly
            cur_updates["timestamp"] = now
            if settings.glm_enabled:
                nearest_lgt_km, lgt_1h = self._query_lightning_proximity(latitude, longitude)
                cur_updates["nearestLightningKm"] = nearest_lgt_km
                cur_updates["lightningStrikes1h"] = lgt_1h

        if not self._is_generic_city_name(city_name) and response.current.cityName != city_name:
            cur_updates["cityName"] = city_name
        if cur_updates:
            resp_updates["current"] = response.current.model_copy(update=cur_updates)
        return response.model_copy(update=resp_updates)

    async def get_forecast(
        self,
        latitude: float,
        longitude: float,
        city_name: str,
        sync_verify: bool = False,
        bypass_cache: bool = False,
    ) -> WeatherResponse:
        key = self._cache_key(latitude, longitude)
        now = datetime.now(timezone.utc)

        if not bypass_cache and key in self._cache:
            entry = self._cache[key]
            if (now - entry["cached_at"]).total_seconds() < settings.cache_ttl_seconds:
                self._cache.move_to_end(key)
                return await self._serve_cached_response(entry, latitude, longitude, city_name, now)

        lock = self._inflight_locks.setdefault(key, asyncio.Lock())
        if len(self._inflight_locks) > self._max_cache_entries:
            stale_locks = [
                lk_key
                for lk_key, lk_obj in self._inflight_locks.items()
                if lk_key != key and not lk_obj.locked()
            ]
            for lk_key in stale_locks[: len(self._inflight_locks) - self._max_cache_entries]:
                self._inflight_locks.pop(lk_key, None)

        async with lock:
            # Double-check cache after acquiring singleflight lock
            now = datetime.now(timezone.utc)
            if not bypass_cache and key in self._cache:
                entry = self._cache[key]
                if (now - entry["cached_at"]).total_seconds() < settings.cache_ttl_seconds:
                    self._cache.move_to_end(key)
                    return await self._serve_cached_response(entry, latitude, longitude, city_name, now)

            is_us = db_manager.is_us_region(latitude, longitude)
            in_conus = db_manager.is_conus_region(latitude, longitude)
            region_mode = "US_HYPERLOCAL" if is_us else "GLOBAL_ENSEMBLE"
            cell_id = db_manager.make_cell_id(latitude, longitude)

            # Fast O(1) check if this cell has expired snapshots needing past_hours=24 backfill
            need_past_24h = (
                False
                if settings.zus_accuracy_v2
                else await db_manager.has_expired_unverified_snapshots(cell_id)
            )

            # 1. Execute ALL upstream queries in parallel (Ensemble + AQI/TZ + NWS Alerts + Nearby METAR/PWS Stations)
            client = http_pool.get_client()

            async def _safe_ensemble() -> Tuple[Optional[Dict[str, Any]], Optional[Exception]]:
                try:
                    data = await self._get_or_fetch_nwp_base(
                        client,
                        latitude,
                        longitude,
                        include_past_24h=need_past_24h,
                        bypass_cache=bypass_cache,
                    )
                    return data, None
                except Exception as exc:
                    return None, exc

            ensemble_task = _safe_ensemble()
            aqi_task = self._get_or_fetch_aqi_tz(
                client, latitude, longitude, bypass_cache=bypass_cache
            )
            alerts_task = self._fetch_nws_polygon_alerts(client, latitude, longitude)
            stations_task = station_service.fetch_nearby_stations(
                lat=latitude, lon=longitude, target_elev_m=0.0
            )
            cell_reg_task = db_manager.register_active_cell(
                lat=latitude, lon=longitude, city_name=city_name, elevation_m=0.0
            )

            (
                (raw_data, ensemble_err),
                (
                    us_aqi,
                    pm25_val,
                    ozone_val,
                    tz_name,
                    utc_offset_sec,
                    tree_pollen_val,
                    grass_pollen_val,
                    weed_pollen_val,
                ),
                active_alerts,
                (nearby_stations, station_composite),
                _,
            ) = await asyncio.gather(
                ensemble_task, aqi_task, alerts_task, stations_task, cell_reg_task
            )

            if raw_data is None:
                # Fallback Tier 1: Recent In-Memory Cache (<= 3 hours) enriched with live station + 1km Doppler radar
                cached_fallback = await self._refresh_cached_fallback(
                    key=key,
                    latitude=latitude,
                    longitude=longitude,
                    city_name=city_name,
                    cell_id=cell_id,
                    now=now,
                    station_composite=station_composite,
                    nearby_stations=nearby_stations,
                    active_alerts=active_alerts,
                    us_aqi=us_aqi,
                    pm25_val=pm25_val,
                    ozone_val=ozone_val,
                    tree_pollen_val=tree_pollen_val,
                    grass_pollen_val=grass_pollen_val,
                    weed_pollen_val=weed_pollen_val,
                )
                if cached_fallback is not None:
                    return cached_fallback

                # Fallback Tier 2: Official NOAA/NWS forecast + live METAR/Doppler when inside US
                if is_us:
                    try:
                        return await self._fetch_nws_fallback_forecast(
                            client=client,
                            key=key,
                            latitude=latitude,
                            longitude=longitude,
                            city_name=city_name,
                            cell_id=cell_id,
                            now=now,
                            tz_name=tz_name,
                            utc_offset_sec=utc_offset_sec,
                            nearby_stations=nearby_stations,
                            station_composite=station_composite,
                            active_alerts=active_alerts,
                            us_aqi=us_aqi,
                            pm25_val=pm25_val,
                            ozone_val=ozone_val,
                            tree_pollen_val=tree_pollen_val,
                            grass_pollen_val=grass_pollen_val,
                            weed_pollen_val=weed_pollen_val,
                        )
                    except Exception as nws_err:
                        print(f"⚠️ NWS fallback failed after upstream error ({ensemble_err}): {nws_err}")

                if ensemble_err is not None:
                    raise ensemble_err
                raise RuntimeError("Upstream forecast data unavailable")

            target_elevation = float(raw_data.get("elevation") or 0.0)
            if target_elevation > 5.0:
                try:
                    await db_manager.update_cell_elevation(cell_id, target_elevation)
                except Exception:
                    pass
                if nearby_stations:
                    # Re-normalize station lapse-rate adjustment in-memory (<0.05ms via cached sector)
                    cur_raw_tmp = raw_data.get("current") or {}
                    cur_is_day_tmp = (
                        bool(int(cur_raw_tmp["is_day"]))
                        if cur_raw_tmp.get("is_day") is not None
                        else None
                    )
                    cur_cc_tmp = (
                        float(cur_raw_tmp["cloud_cover"])
                        if cur_raw_tmp.get("cloud_cover") is not None
                        else None
                    )
                    cur_wnd_tmp = (
                        float(cur_raw_tmp["wind_speed_10m"])
                        if cur_raw_tmp.get("wind_speed_10m") is not None
                        else None
                    )
                    recomputed = station_service.recompute_for_elevation(
                        latitude,
                        longitude,
                        target_elevation,
                        is_day=cur_is_day_tmp,
                        cloud_cover=cur_cc_tmp,
                        wind_kmh=cur_wnd_tmp,
                    )
                    if recomputed is not None:
                        nearby_stations, station_composite = recomputed
                    else:
                        nearby_stations, station_composite = await station_service.fetch_nearby_stations(
                            lat=latitude,
                            lon=longitude,
                            target_elev_m=target_elevation,
                            is_day=cur_is_day_tmp,
                            cloud_cover=cur_cc_tmp,
                            wind_kmh=cur_wnd_tmp,
                        )

            # 2. Extract individual model hourly streams from Open-Meteo Multi-Model payload
            hourly_raw = raw_data.get("hourly", {})
            daily_raw = raw_data.get("daily", {})
            current_raw = raw_data.get("current", {})

            if settings.zus_accuracy_v2:
                model_suffixes: Dict[str, str] = {
                    "ECMWF": "ecmwf_ifs025",
                    "GFS": "gfs_global",
                    "ICON": "icon_seamless",
                    "GEM": "gem_seamless",
                }
                if any(v is not None for v in (hourly_raw.get("temperature_2m_ecmwf_aifs025_single") or [])):
                    model_suffixes["AIFS"] = "ecmwf_aifs025_single"
                if in_conus and any(v is not None for v in (hourly_raw.get("temperature_2m_gfs_hrrr") or [])):
                    model_suffixes["HRRR"] = "gfs_hrrr"
                if in_conus and any(v is not None for v in (hourly_raw.get("temperature_2m_ncep_nbm_conus") or [])):
                    model_suffixes["NBM"] = "ncep_nbm_conus"
            else:
                model_suffixes = {
                    "HRRR": "best_match",
                    "ECMWF": "ecmwf_ifs025",
                    "GFS": "gfs_seamless",
                    "ICON": "icon_seamless",
                    "GEM": "gem_seamless",
                }
                if not is_us:
                    model_suffixes.pop("HRRR", None)
                if in_conus and any(
                    v is not None for v in (hourly_raw.get("temperature_2m_ncep_nbm_conus") or [])
                ):
                    model_suffixes["NBM"] = "ncep_nbm_conus"

            times_list = hourly_raw.get("time", [])
            current_hour_str = now.strftime("%Y-%m-%dT%H:00")
            start_idx = max(0, len(times_list) - 1) if (settings.zus_accuracy_v2 and times_list) else 0
            for idx, t_str in enumerate(times_list):
                if t_str >= current_hour_str:
                    start_idx = idx
                    break

            wdir_hourly_arr = (
                hourly_raw.get("wind_direction_10m_best_match")
                or hourly_raw.get("wind_direction_10m")
                or []
            )
            rh_hourly_arr = (
                hourly_raw.get("relative_humidity_2m_best_match")
                or hourly_raw.get("relative_humidity_2m")
                or []
            )
            cape_hourly_arr = (
                hourly_raw.get("cape_best_match")
                or hourly_raw.get("cape")
                or []
            )
            li_hourly_arr = (
                hourly_raw.get("lifted_index_best_match")
                or hourly_raw.get("lifted_index")
                or []
            )
            sw_hourly_arr = (
                hourly_raw.get("shortwave_radiation_best_match")
                or hourly_raw.get("shortwave_radiation_ecmwf_ifs025")
                or hourly_raw.get("shortwave_radiation")
                or []
            )
            vpd_hourly_arr = (
                hourly_raw.get("vapour_pressure_deficit_best_match")
                or hourly_raw.get("vapour_pressure_deficit_ecmwf_ifs025")
                or hourly_raw.get("vapour_pressure_deficit")
                or []
            )
            flh_hourly_arr = (
                hourly_raw.get("freezing_level_height_best_match")
                or hourly_raw.get("freezing_level_height_ecmwf_ifs025")
                or hourly_raw.get("freezing_level_height")
                or []
            )
            isday_hourly_arr = (
                hourly_raw.get("is_day_best_match")
                or hourly_raw.get("is_day_ecmwf_ifs025")
                or hourly_raw.get("is_day")
                or []
            )
            cclow_hourly_arr = (
                hourly_raw.get("cloud_cover_low_best_match")
                or hourly_raw.get("cloud_cover_low_ecmwf_ifs025")
                or hourly_raw.get("cloud_cover_low")
                or []
            )
            ccmid_hourly_arr = (
                hourly_raw.get("cloud_cover_mid_best_match")
                or hourly_raw.get("cloud_cover_mid_ecmwf_ifs025")
                or hourly_raw.get("cloud_cover_mid")
                or []
            )
            cchigh_hourly_arr = (
                hourly_raw.get("cloud_cover_high_best_match")
                or hourly_raw.get("cloud_cover_high_ecmwf_ifs025")
                or hourly_raw.get("cloud_cover_high")
                or []
            )

            model_hourly_streams: Dict[str, List[Optional[Dict[str, Any]]]] = {}
            base_hour_utc = now.replace(minute=0, second=0, microsecond=0)
            for m_name, suffix in model_suffixes.items():
                t_arr = _raw_model_series(hourly_raw, "temperature_2m", suffix)
                fl_arr = _raw_model_series(hourly_raw, "apparent_temperature", suffix)
                p_arr = _raw_model_series(hourly_raw, "precipitation_probability", suffix)
                pr_arr = _raw_model_series(hourly_raw, "precipitation", suffix)
                w_arr = _raw_model_series(hourly_raw, "wind_speed_10m", suffix)
                wdir_arr = _raw_model_series(hourly_raw, "wind_direction_10m", suffix)
                wg_arr = _raw_model_series(hourly_raw, "wind_gusts_10m", suffix)
                uv_arr = _raw_model_series(hourly_raw, "uv_index", suffix)
                dp_arr = _raw_model_series(hourly_raw, "dew_point_2m", suffix)
                rh_arr = _raw_model_series(hourly_raw, "relative_humidity_2m", suffix)
                cc_arr = _raw_model_series(hourly_raw, "cloud_cover", suffix)
                vis_arr = _raw_model_series(hourly_raw, "visibility", suffix)
                pr_msl_arr = _raw_model_series(hourly_raw, "pressure_msl", suffix)
                cape_arr = _raw_model_series(hourly_raw, "cape", suffix)
                c_arr = _raw_model_series(hourly_raw, "weather_code", suffix)

                stream: List[Optional[Dict[str, Any]]] = []
                max_offsets = max(25, len(times_list) - start_idx)
                for offset in range(max_offsets):
                    idx = start_idx + offset
                    if idx >= len(t_arr):
                        break
                    temp_val = t_arr[idx]
                    if temp_val is None:
                        if settings.zus_accuracy_v2:
                            stream.append(None)
                        continue
                    w_val = float(w_arr[idx]) if idx < len(w_arr) and w_arr[idx] is not None else 0.0
                    pop_raw = (
                        int(p_arr[idx])
                        if (idx < len(p_arr) and p_arr[idx] is not None)
                        else (None if settings.zus_accuracy_v2 else 0)
                    )
                    pr_mm_val = float(pr_arr[idx]) if idx < len(pr_arr) and pr_arr[idx] is not None else 0.0
                    prev_pr_val = (
                        float(pr_arr[idx - 1])
                        if (idx - 1 >= 0 and idx - 1 < len(pr_arr) and pr_arr[idx - 1] is not None)
                        else 0.0
                    )
                    next_pr_val = (
                        float(pr_arr[idx + 1])
                        if (idx + 1 < len(pr_arr) and pr_arr[idx + 1] is not None)
                        else 0.0
                    )
                    wmo_val = int(c_arr[idx]) if idx < len(c_arr) and c_arr[idx] is not None else 0
                    est_pop = (
                        int(pop_raw)
                        if pop_raw is not None
                        else estimate_model_pop_from_qpf(
                            pr_mm_val,
                            wmo_val,
                            prev_qpf=prev_pr_val,
                            next_qpf=next_pr_val,
                        )
                    )
                    stream.append(
                        {
                            "time": base_hour_utc + timedelta(hours=offset),
                            "temp_c": float(temp_val),
                            "feels_c": float(fl_arr[idx]) if idx < len(fl_arr) and fl_arr[idx] is not None else float(temp_val),
                            "precip_prob": pop_raw,
                            "est_precip_prob": est_pop,
                            "precip_prob_est": est_pop,
                            "precip_mm": pr_mm_val,
                            "wind_kmh": w_val,
                            "wind_dir": float(wdir_arr[idx]) if idx < len(wdir_arr) and wdir_arr[idx] is not None else None,
                            "gust_kmh": float(wg_arr[idx]) if idx < len(wg_arr) and wg_arr[idx] is not None else round(w_val * 1.3, 1),
                            "uv_index": float(uv_arr[idx]) if idx < len(uv_arr) and uv_arr[idx] is not None else None,
                            "dew_c": float(dp_arr[idx]) if idx < len(dp_arr) and dp_arr[idx] is not None else float(temp_val) - 4.0,
                            "rh_pct": float(rh_arr[idx]) if idx < len(rh_arr) and rh_arr[idx] is not None else None,
                            "cloud_pct": int(cc_arr[idx]) if idx < len(cc_arr) and cc_arr[idx] is not None else 0,
                            "vis_km": round(float(vis_arr[idx]) / 1000.0, 2) if idx < len(vis_arr) and vis_arr[idx] is not None else None,
                            "press_hpa": float(pr_msl_arr[idx]) if idx < len(pr_msl_arr) and pr_msl_arr[idx] is not None else None,
                            "cape_jkg": float(cape_arr[idx]) if idx < len(cape_arr) and cape_arr[idx] is not None else None,
                            "wmo_code": wmo_val,
                        }
                    )
                if any(pt is not None for pt in stream):
                    model_hourly_streams[m_name] = stream

            # 3. Query cell RLS metadata, spatially blended weights, & today's observed temperature bounds in parallel
            tz_delta_init = timedelta(seconds=utc_offset_sec)
            local_now_init = now + tz_delta_init
            local_midnight_utc = (
                datetime(local_now_init.year, local_now_init.month, local_now_init.day, 0, 0, 0)
                - tz_delta_init
            ).replace(tzinfo=timezone.utc)
            rls_meta, db_weights, (obs_min_today, obs_max_today) = await asyncio.gather(
                db_manager.get_cell_rls_metadata(cell_id),
                db_manager.get_model_weights(cell_id, latitude, longitude),
                db_manager.get_today_observed_temp_bounds(cell_id, local_midnight_utc),
            )

            est_temp_now = (
                station_composite["temperature_c"]
                if station_composite and station_composite.get("temperature_c") is not None
                else float(current_raw.get("temperature_2m") or current_raw.get("temperature_2m_best_match") or 15.0)
            )
            est_dewp_now = (
                station_composite["dewpoint_c"]
                if station_composite and station_composite.get("dewpoint_c") is not None
                else float(current_raw.get("dew_point_2m") or current_raw.get("dew_point_2m_best_match") or (est_temp_now - 4.0))
            )
            st_wet_now = bool(
                station_composite
                and station_composite.get("wx_condition") is not None
                and not station_composite.get("wx_is_trace")
                and (
                    station_composite.get("wx_station_dist_km") is None
                    or float(station_composite.get("wx_station_dist_km")) <= 15.0
                )
            )
            st_fresh_dry = _is_fresh_dry_station(station_composite)
            est_cclow_now = (
                float(cclow_hourly_arr[start_idx])
                if (start_idx < len(cclow_hourly_arr) and cclow_hourly_arr[start_idx] is not None)
                else None
            )
            nwp_precip_now = any(
                (
                    s[0].get("precip_mm", 0.0) >= 0.1
                    or (s[0].get("precip_prob") or 0) >= 25
                    or s[0].get("wmo_code", 0) >= 51
                )
                for s in model_hourly_streams.values()
                if s and s[0] is not None
            )
            est_rh_now = calc_relative_humidity(est_temp_now, est_dewp_now)
            est_wmo_now = (
                int(station_composite["wx_wmo"])
                if (station_composite and station_composite.get("wx_wmo"))
                else int(current_raw.get("weather_code") or 0)
            )
            est_wx_now = station_composite.get("wx_string") if station_composite else None
            est_flh_now = (
                round(float(flh_hourly_arr[start_idx]), 0)
                if (start_idx < len(flh_hourly_arr) and flh_hourly_arr[start_idx] is not None)
                else None
            )
            est_pt_now = classify_precip_type(
                temp_c=est_temp_now,
                rh_pct=float(est_rh_now),
                wmo_code=est_wmo_now,
                metar_wx=est_wx_now,
                freezing_level_m=est_flh_now,
                elevation_m=target_elevation,
            )
            est_cape_now = float(
                current_raw.get("cape")
                or (cape_hourly_arr[start_idx] if (start_idx < len(cape_hourly_arr) and cape_hourly_arr[start_idx] is not None) else 0.0)
            )
            doppler_telemetry = await doppler_service.get_point_telemetry(
                latitude,
                longitude,
                temp_c=est_temp_now,
                dewpoint_c=est_dewp_now,
                station_wet=st_wet_now,
                radar_zr_factor=float(rls_meta.get("radar_zr_factor") or 1.0),
                station_checked=(st_wet_now or st_fresh_dry),
                cloud_cover_low=est_cclow_now,
                nwp_precip_active=nwp_precip_now,
                precip_type=est_pt_now,
                cape_jkg=est_cape_now,
            )
            station_wx_confirmed = _is_station_wx_confirmed_for_point(
                station_composite, doppler_telemetry
            )

            # 4. Schedule or Run RLS Verification & Snapshot Persistence
            past_hourly_temps: Dict[datetime, float] = {}
            if not settings.zus_accuracy_v2 and need_past_24h and start_idx > 0:
                best_past_arr = (
                    hourly_raw.get("temperature_2m_best_match")
                    or hourly_raw.get("temperature_2m_ecmwf_ifs025")
                    or hourly_raw.get("temperature_2m")
                    or []
                )
                for p_idx in range(min(start_idx, len(times_list), len(best_past_arr))):
                    t_val = best_past_arr[p_idx]
                    if t_val is not None:
                        try:
                            dt_parsed = datetime.strptime(times_list[p_idx], "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
                            past_hourly_temps[dt_parsed] = float(t_val)
                        except Exception:
                            pass

            ground_truth_temp = (
                station_composite["temperature_c"]
                if station_composite and station_composite["closest_distance_km"] <= 45.0
                else None
            )
            ground_truth_wind = (
                float(station_composite["wind_kmh"])
                if (station_composite and station_composite.get("wind_kmh") is not None and station_composite["closest_distance_km"] <= 45.0)
                else None
            )
            ground_truth_dewpoint_c = (
                float(station_composite["dewpoint_c"])
                if (
                    station_composite
                    and station_composite.get("dewpoint_c") is not None
                    and station_composite["closest_distance_km"] <= 45.0
                )
                else None
            )
            ground_truth_wind_dir = (
                int(round(float(station_composite["wind_dir"]))) % 360
                if (
                    station_composite
                    and station_composite.get("wind_dir") is not None
                    and station_composite["closest_distance_km"] <= 45.0
                )
                else None
            )
            obs_has_precip_gauge = bool(
                station_composite and station_composite.get("has_precip_gauge")
            )
            ground_truth_precip_mmhr = (
                float(station_composite.get("precip_mmhr") or 0.0)
                if (station_composite and station_composite["closest_distance_km"] <= 35.0)
                else None
            )
            radar_raw_mmhr = (
                float(doppler_telemetry.precipRateMmHr)
                if (doppler_telemetry and doppler_telemetry.inConusGrid)
                else None
            )
            obs_precip_checked = bool(
                in_conus
                or (station_composite and (station_composite.get("closest_distance_km") or 99.0) <= 25.0)
            )
            is_snow_now = (est_pt_now == "snow") or bool(doppler_telemetry and doppler_telemetry.radarPrecipPhase == "snow") or (est_temp_now <= 0.5)
            min_curr_doppler_dbz = _min_current_doppler_dbz(st_fresh_dry, nwp_precip_now, est_cclow_now, is_snow=is_snow_now)
            min_curr_mmhr = 0.08 if is_snow_now else 0.15
            ground_truth_precip_active = bool(
                (station_composite and station_composite.get("wx_condition") is not None)
                or (
                    doppler_telemetry
                    and doppler_telemetry.currentDbz >= min_curr_doppler_dbz
                    and doppler_telemetry.precipRateMmHr >= min_curr_mmhr
                )
            )

            if sync_verify:
                await self._run_verification_pipeline(
                    cell_id=cell_id,
                    past_hourly_temps=past_hourly_temps,
                    model_hourly_streams=model_hourly_streams,
                    ground_truth_temp=ground_truth_temp,
                    ground_truth_precip_active=ground_truth_precip_active,
                    ground_truth_wind=ground_truth_wind,
                    ground_truth_precip_mmhr=ground_truth_precip_mmhr,
                    radar_raw_mmhr=radar_raw_mmhr,
                    obs_precip_checked=obs_precip_checked,
                    ground_truth_dewpoint_c=ground_truth_dewpoint_c,
                    ground_truth_wind_dir=ground_truth_wind_dir,
                    obs_has_precip_gauge=obs_has_precip_gauge,
                )
                db_weights = await db_manager.get_model_weights(cell_id, latitude, longitude)
            else:
                bg_task = asyncio.create_task(
                    self._run_verification_pipeline(
                        cell_id=cell_id,
                        past_hourly_temps=past_hourly_temps,
                        model_hourly_streams=model_hourly_streams,
                        ground_truth_temp=ground_truth_temp,
                        ground_truth_precip_active=ground_truth_precip_active,
                        ground_truth_wind=ground_truth_wind,
                        ground_truth_precip_mmhr=ground_truth_precip_mmhr,
                        radar_raw_mmhr=radar_raw_mmhr,
                        obs_precip_checked=obs_precip_checked,
                        ground_truth_dewpoint_c=ground_truth_dewpoint_c,
                        ground_truth_wind_dir=ground_truth_wind_dir,
                        obs_has_precip_gauge=obs_has_precip_gauge,
                    )
                )
                self._bg_tasks.add(bg_task)
                bg_task.add_done_callback(self._bg_tasks.discard)

            nowcast_obj = self._build_nowcast(
                raw_data,
                doppler_telemetry,
                station_composite,
                radar_zr_factor=float(rls_meta.get("radar_zr_factor") or 1.0),
                precip_type=est_pt_now,
            )

            # 5. Prepare RLS horizon weights & learned Diurnal Harmonic MOS bias
            weights_map: Dict[str, Dict[str, Any]] = {}
            model_weight_details: List[ModelWeightDetail] = []

            for w_row in db_weights:
                m = w_row["model_name"]
                if m in model_hourly_streams:
                    brier_v = max(0.02, float(w_row.get("brier_precip") or 0.10))
                    wind_mae_v = max(0.5, float(w_row.get("mae_wind_kmh") or 3.5))
                    if w_row.get("weight_precip") is None:
                        w_row["weight_precip"] = 1.0 / ((0.04 + brier_v) ** 1.5)
                    if w_row.get("weight_wind") is None:
                        w_row["weight_wind"] = 1.0 / ((1.0 + wind_mae_v) ** 1.5)
                    weights_map[m] = w_row
                    b0 = float(w_row.get("bias_temp_c") or 0.0)
                    bsin = float(w_row.get("bias_sin_c") or 0.0)
                    bcos = float(w_row.get("bias_cos_c") or 0.0)
                    diurnal_now = round(eval_diurnal_bias(b0, bsin, bcos, now.hour), 2)
                    m_stream0 = next((pt for pt in model_hourly_streams[m] if pt is not None), None)
                    m_wind_bias = float(w_row.get("bias_wind_kmh") or 0.0) * 0.4
                    m_cur_temp = round(float(m_stream0["temp_c"]) - diurnal_now, 1) if m_stream0 else None
                    m_cur_pop = (
                        int(m_stream0["precip_prob"])
                        if (m_stream0 and m_stream0.get("precip_prob") is not None)
                        else (
                            int(m_stream0["est_precip_prob"])
                            if (settings.zus_accuracy_v3 and m_stream0 and m_stream0.get("est_precip_prob") is not None)
                            else None
                        )
                    )
                    m_cur_wind = round(max(0.0, float(m_stream0.get("wind_kmh", 0.0)) - m_wind_bias), 1) if m_stream0 else None
                    model_weight_details.append(
                        ModelWeightDetail(
                            modelName=m,
                            weight=round(float(w_row["dynamic_weight"]), 3),
                            weightShort=round(float(w_row.get("weight_short") or w_row["dynamic_weight"]), 3),
                            weightMed=round(float(w_row.get("weight_med") or w_row["dynamic_weight"]), 3),
                            weightExt=round(float(w_row.get("weight_ext") or w_row["dynamic_weight"]), 3),
                            accuracyPercent=round(float(w_row["accuracy_pct"]), 1),
                            maeCelsius=round(float(w_row["mae_temp_c"]), 2),
                            biasCelsius=round(b0, 2),
                            diurnalBiasNowCelsius=diurnal_now,
                            maeWindKmh=round(wind_mae_v, 2),
                            brierPrecip=round(brier_v, 3),
                            samplesVerified=int(w_row["samples_verified"]),
                            currentTempCelsius=m_cur_temp,
                            currentPrecipProb=m_cur_pop,
                            currentWindKmh=m_cur_wind,
                        )
                    )

            if not weights_map:
                equal_w = round(1.0 / max(1, len(model_hourly_streams)), 3)
                for m in model_hourly_streams:
                    m_stream0 = next((pt for pt in model_hourly_streams[m] if pt is not None), None)
                    weights_map[m] = {
                        "dynamic_weight": equal_w,
                        "weight_short": equal_w,
                        "weight_med": equal_w,
                        "weight_ext": equal_w,
                        "weight_precip": equal_w,
                        "weight_wind": equal_w,
                        "bias_temp_c": 0.0,
                        "bias_sin_c": 0.0,
                        "bias_cos_c": 0.0,
                        "bias_wind_kmh": 0.0,
                        "mae_temp_c": 1.0,
                        "accuracy_pct": 94.0,
                    }
                    model_weight_details.append(
                        ModelWeightDetail(
                            modelName=m,
                            weight=equal_w,
                            weightShort=equal_w,
                            weightMed=equal_w,
                            weightExt=equal_w,
                            weightPrecip=equal_w,
                            weightWind=equal_w,
                            accuracyPercent=94.0,
                            maeCelsius=1.0,
                            biasCelsius=0.0,
                            diurnalBiasNowCelsius=0.0,
                            samplesVerified=1,
                            currentTempCelsius=round(float(m_stream0["temp_c"]), 1) if m_stream0 else None,
                            currentPrecipProb=(
                                int(m_stream0["precip_prob"])
                                if (m_stream0 and m_stream0.get("precip_prob") is not None)
                                else (
                                    int(m_stream0["est_precip_prob"])
                                    if (settings.zus_accuracy_v3 and m_stream0 and m_stream0.get("est_precip_prob") is not None)
                                    else None
                                )
                            ),
                            currentWindKmh=round(float(m_stream0.get("wind_kmh", 0.0)), 1) if m_stream0 else None,
                        )
                    )

            for bucket_key, norm_key in (
                ("dynamic_weight", "norm_w"),
                ("weight_short", "norm_short"),
                ("weight_med", "norm_med"),
                ("weight_ext", "norm_ext"),
                ("weight_precip", "norm_precip"),
                ("weight_wind", "norm_wind"),
            ):
                b_sum = sum(float(weights_map[m].get(bucket_key) or weights_map[m]["dynamic_weight"]) for m in weights_map) or 1.0
                for m in weights_map:
                    weights_map[m][norm_key] = float(weights_map[m].get(bucket_key) or weights_map[m]["dynamic_weight"]) / b_sum

            for mwd in model_weight_details:
                if mwd.modelName in weights_map:
                    mwd.weightPrecip = round(float(weights_map[mwd.modelName]["norm_precip"]), 3)
                    mwd.weightWind = round(float(weights_map[mwd.modelName]["norm_wind"]), 3)

            # Cap secondary global models in extended range when primary extended guidance is present
            if len(weights_map) >= 4 and ("ECMWF" in weights_map or "NBM" in weights_map):
                ext_cap = 0.12
                capped_models = [m for m in ("GEM", "ICON") if m in weights_map and weights_map[m]["norm_ext"] > ext_cap]
                if capped_models:
                    excess_ext = sum(weights_map[m]["norm_ext"] - ext_cap for m in capped_models)
                    for m in capped_models:
                        weights_map[m]["norm_ext"] = ext_cap
                    uncapped_models = [m for m in weights_map if m not in ("GEM", "ICON")]
                    uncapped_sum = sum(weights_map[m]["norm_ext"] for m in uncapped_models)
                    if uncapped_sum > 0 and excess_ext > 0:
                        for m in uncapped_models:
                            weights_map[m]["norm_ext"] += excess_ext * (weights_map[m]["norm_ext"] / uncapped_sum)

            # 6. Compute Horizon-Weighted & Diurnal-Bias-Corrected Multi-Model Hourly Blend + Oracle Consensus Score
            hourly_models: List[HourlyForecastModel] = []
            hourly_spreads: List[float] = []
            total_hourly_horizon = max(24, min(240, len(times_list) - start_idx))

            for h_offset in range(total_hourly_horizon):
                blended_t = 0.0
                blended_fl = 0.0
                blended_p = 0.0
                pop_w_total = 0.0
                wet_qpf_w = 0.0
                blended_pr_mm = 0.0
                qpf_w_total = 0.0
                blended_wind = 0.0
                blended_gust = 0.0
                wind_w_total = 0.0
                blended_wdir_sin = 0.0
                blended_wdir_cos = 0.0
                wdir_w_total = 0.0
                blended_uv = 0.0
                uv_w_total = 0.0
                blended_dew = 0.0
                blended_rh = 0.0
                rh_w_total = 0.0
                blended_cloud = 0.0
                blended_vis = 0.0
                vis_w_total = 0.0
                blended_press = 0.0
                press_w_total = 0.0
                blended_cape = 0.0
                cape_w_total = 0.0
                total_w = 0.0
                wet_w = 0.0
                hour_temps: List[float] = []
                hour_feels: List[float] = []
                hour_pops: List[int] = []
                hour_pr_mms: List[float] = []
                hour_winds: List[float] = []
                hour_gusts: List[float] = []
                hour_uvs: List[float] = []
                hour_dews: List[float] = []
                hour_clouds: List[int] = []
                hour_vis: List[float] = []
                hour_press: List[float] = []
                hour_model_entries: List[Dict[str, Any]] = []
                top_code = 0
                top_w = -1.0
                top_wet_code = 0
                top_wet_w = -1.0
                dt = (
                    (base_hour_utc + timedelta(hours=h_offset))
                    if settings.zus_accuracy_v2
                    else (now + timedelta(hours=h_offset))
                )
                target_utc_hour = dt.hour
                _, wind_bias_scale = calc_horizon_bias_scales(float(h_offset))

                for m_name, stream in model_hourly_streams.items():
                    if h_offset < len(stream) and m_name in weights_map:
                        pt = stream[h_offset]
                        if pt is None:
                            continue
                        w_info = weights_map[m_name]
                        if h_offset <= 6:
                            w = w_info["norm_short"]
                        elif h_offset <= 24:
                            alpha_h = (h_offset - 6.0) / 18.0
                            w = (1.0 - alpha_h) * w_info["norm_short"] + alpha_h * w_info["norm_med"]
                        elif h_offset <= 48:
                            alpha_h = (h_offset - 24.0) / 24.0
                            w = (1.0 - alpha_h) * w_info["norm_med"] + alpha_h * w_info["norm_ext"]
                        else:
                            w = w_info["norm_ext"]

                        w_pop = w_info["norm_precip"] if settings.zus_accuracy_v2 else w
                        w_qpf = (0.5 * w + 0.5 * w_info["norm_precip"]) if settings.zus_accuracy_v2 else w
                        w_wnd = (0.5 * w + 0.5 * w_info["norm_wind"]) if settings.zus_accuracy_v2 else w

                        bias = eval_decayed_diurnal_bias(
                            float(w_info.get("bias_temp_c") or 0.0),
                            float(w_info.get("bias_sin_c") or 0.0),
                            float(w_info.get("bias_cos_c") or 0.0),
                            target_utc_hour,
                            float(h_offset),
                        )
                        wind_bias = float(w_info.get("bias_wind_kmh") or 0.0) * 0.4 * wind_bias_scale
                        bias_corrected_t = pt["temp_c"] - bias
                        bias_corrected_fl = pt.get("feels_c", pt["temp_c"]) - bias
                        raw_dew = pt.get("dew_c", pt["temp_c"] - 4.0)
                        bias_corrected_dew = (
                            min(bias_corrected_t, raw_dew - 0.45 * bias)
                            if settings.zus_accuracy_v2
                            else (raw_dew - bias)
                        )
                        pop_raw = pt.get("precip_prob")
                        pr_mm_val = float(pt.get("precip_mm", 0.0))
                        w_val = max(0.0, float(pt.get("wind_kmh", 0.0)) - wind_bias)
                        g_val = max(w_val, float(pt.get("gust_kmh", round(w_val * 1.3, 1))) - wind_bias)
                        c_val = int(pt.get("cloud_pct", 0))
                        code = int(pt["wmo_code"])

                        blended_t += bias_corrected_t * w
                        blended_fl += bias_corrected_fl * w
                        if settings.zus_accuracy_v2 and settings.zus_accuracy_v3:
                            if pop_raw is not None:
                                eff_pop = int(pop_raw)
                                pop_entry_w = w_pop
                            else:
                                est_p_val = pt.get("est_precip_prob")
                                eff_pop = (
                                    int(est_p_val)
                                    if est_p_val is not None
                                    else estimate_model_pop_from_qpf(pr_mm_val, code)
                                )
                                pop_entry_w = 0.75 * w_pop
                            blended_p += eff_pop * pop_entry_w
                            pop_w_total += pop_entry_w
                            hour_pops.append(eff_pop)
                            entry_pop = eff_pop
                            if pr_mm_val >= 0.1:
                                wet_qpf_w += w_qpf
                        elif pop_raw is not None:
                            pop_int = int(pop_raw)
                            blended_p += pop_int * w_pop
                            pop_w_total += w_pop
                            hour_pops.append(pop_int)
                            entry_pop = pop_int
                        else:
                            entry_pop = int(min(90, round(pr_mm_val * 60.0))) if pr_mm_val > 0 else 0
                        blended_pr_mm += pr_mm_val * w_qpf
                        qpf_w_total += w_qpf
                        blended_wind += w_val * w_wnd
                        blended_gust += g_val * w_wnd
                        wind_w_total += w_wnd
                        blended_dew += bias_corrected_dew * w
                        blended_cloud += c_val * w
                        total_w += w

                        hour_temps.append(bias_corrected_t)
                        hour_feels.append(bias_corrected_fl)
                        hour_pr_mms.append(pr_mm_val)
                        hour_winds.append(w_val)
                        hour_gusts.append(g_val)
                        hour_dews.append(bias_corrected_dew)
                        hour_clouds.append(c_val)
                        hour_model_entries.append(
                            {
                                "weight": w_qpf,
                                "temp_c": bias_corrected_t,
                                "dew_c": bias_corrected_dew,
                                "rh_pct": pt.get("rh_pct"),
                                "precip_mm": pr_mm_val,
                                "precip_prob": entry_pop,
                                "wmo_code": code,
                            }
                        )

                        if pt.get("press_hpa") is not None:
                            p_val = float(pt["press_hpa"])
                            blended_press += p_val * w
                            press_w_total += w
                            hour_press.append(p_val)

                        if pt.get("wind_dir") is not None:
                            wd_rad = math.radians(float(pt["wind_dir"]))
                            blended_wdir_sin += math.sin(wd_rad) * w_wnd
                            blended_wdir_cos += math.cos(wd_rad) * w_wnd
                            wdir_w_total += w_wnd

                        if pt.get("rh_pct") is not None:
                            blended_rh += float(pt["rh_pct"]) * w
                            rh_w_total += w

                        if pt.get("cape_jkg") is not None:
                            blended_cape += float(pt["cape_jkg"]) * w
                            cape_w_total += w

                        if pt.get("uv_index") is not None:
                            uv_v = float(pt["uv_index"])
                            blended_uv += uv_v * w
                            uv_w_total += w
                            hour_uvs.append(uv_v)

                        if pt.get("vis_km") is not None:
                            vis_v = float(pt["vis_km"])
                            blended_vis += vis_v * w
                            vis_w_total += w
                            hour_vis.append(vis_v)

                        if w > top_w:
                            top_w = w
                            top_code = code
                        if code >= 51:
                            hrrr_boost = (
                                (1.25 if (m_name == "HRRR" and h_offset <= 18) else 1.0)
                                if settings.zus_accuracy_v2
                                else (1.35 if m_name == "HRRR" else 1.0)
                            )
                            eff_wet_w = w * hrrr_boost
                            wet_w += eff_wet_w
                            if eff_wet_w > top_wet_w:
                                top_wet_w = eff_wet_w
                                top_wet_code = code

                if total_w > 0:
                    final_h_temp = round(blended_t / total_w, 1)
                    final_h_feels = round(blended_fl / total_w, 1)
                    final_h_pr_mm = round(blended_pr_mm / qpf_w_total, 2) if qpf_w_total > 0 else 0.0
                    base_pop = (blended_p / pop_w_total) if pop_w_total > 0 else 0.0
                    if settings.zus_accuracy_v2 and settings.zus_accuracy_v3 and qpf_w_total > 0:
                        wet_agree_frac = wet_qpf_w / qpf_w_total
                        wet_agree_prob = min(
                            92.0,
                            80.0 * wet_agree_frac
                            + 12.0 * max(0.0, min(1.0, (final_h_pr_mm - 1.0) / 3.0)) * wet_agree_frac,
                        )
                        emos_pop = 0.82 * base_pop + 0.18 * wet_agree_prob
                        if len(hour_pops) >= 2:
                            pop_std = statistics.pstdev(hour_pops)
                            if pop_std > 20.0:
                                damp_shift = min(12.0, 0.25 * (pop_std - 20.0)) * ((emos_pop - 35.0) / 65.0)
                                emos_pop -= damp_shift
                        final_h_precip = max(0, min(100, int(round(emos_pop))))
                    else:
                        final_h_precip = int(round(base_pop))
                    final_h_wind = round(blended_wind / wind_w_total, 1) if wind_w_total > 0 else 0.0
                    final_h_gust = round(blended_gust / wind_w_total, 1) if wind_w_total > 0 else 0.0
                    final_h_dew = round(blended_dew / total_w, 1)
                    final_h_cloud = int(round(blended_cloud / total_w))
                    final_h_press = round(blended_press / press_w_total, 1) if press_w_total > 0 else 1013.2
                else:
                    if settings.zus_accuracy_v2:
                        continue
                    final_h_temp, final_h_feels, final_h_precip, final_h_pr_mm, final_h_wind = 0.0, 0.0, 0, 0.0, 0.0
                    final_h_gust, final_h_dew, final_h_cloud, final_h_press = 0.0, 0.0, 0, 1013.2

                final_h_uv = round(blended_uv / uv_w_total, 2) if uv_w_total > 0 else 0.0
                final_h_vis = round(blended_vis / vis_w_total, 2) if vis_w_total > 0 else 16.0

                raw_idx = start_idx + h_offset
                h_sw = (
                    round(float(sw_hourly_arr[raw_idx]), 1)
                    if (raw_idx < len(sw_hourly_arr) and sw_hourly_arr[raw_idx] is not None)
                    else None
                )
                h_vpd = (
                    round(float(vpd_hourly_arr[raw_idx]), 2)
                    if (raw_idx < len(vpd_hourly_arr) and vpd_hourly_arr[raw_idx] is not None)
                    else None
                )
                h_flh = (
                    round(float(flh_hourly_arr[raw_idx]), 0)
                    if (raw_idx < len(flh_hourly_arr) and flh_hourly_arr[raw_idx] is not None)
                    else None
                )
                h_isday = (
                    bool(int(isday_hourly_arr[raw_idx]))
                    if (raw_idx < len(isday_hourly_arr) and isday_hourly_arr[raw_idx] is not None)
                    else None
                )
                h_cclow = (
                    int(round(float(cclow_hourly_arr[raw_idx])))
                    if (raw_idx < len(cclow_hourly_arr) and cclow_hourly_arr[raw_idx] is not None)
                    else None
                )
                h_ccmid = (
                    int(round(float(ccmid_hourly_arr[raw_idx])))
                    if (raw_idx < len(ccmid_hourly_arr) and ccmid_hourly_arr[raw_idx] is not None)
                    else None
                )
                h_cchigh = (
                    int(round(float(cchigh_hourly_arr[raw_idx])))
                    if (raw_idx < len(cchigh_hourly_arr) and cchigh_hourly_arr[raw_idx] is not None)
                    else None
                )

                if wdir_w_total > 0:
                    h_wdir = int(round(math.degrees(math.atan2(blended_wdir_sin, blended_wdir_cos)))) % 360
                else:
                    h_wdir = (
                        int(wdir_hourly_arr[raw_idx])
                        if (raw_idx < len(wdir_hourly_arr) and wdir_hourly_arr[raw_idx] is not None)
                        else 180
                    )

                thermo_rh = calc_relative_humidity(final_h_temp, final_h_dew)
                if rh_w_total > 0:
                    model_rh = blended_rh / rh_w_total
                    h_rh = int(round(0.65 * thermo_rh + 0.35 * model_rh))
                else:
                    h_rh = thermo_rh
                if settings.zus_accuracy_v2:
                    final_h_feels = calc_apparent_temp_c(
                        final_h_temp,
                        float(h_rh),
                        final_h_wind,
                        shortwave_rad_wm2=h_sw,
                        is_day=h_isday,
                    )

                if cape_w_total > 0:
                    h_cape = round(blended_cape / cape_w_total, 1)
                else:
                    h_cape = (
                        round(float(cape_hourly_arr[raw_idx]), 1)
                        if (raw_idx < len(cape_hourly_arr) and cape_hourly_arr[raw_idx] is not None)
                        else 0.0
                    )

                if top_wet_code >= 51 and (
                    (wet_w >= 0.40 and (final_h_precip >= 35 or final_h_pr_mm >= 0.25))
                    or final_h_precip >= 45
                    or final_h_pr_mm >= 0.35
                ):
                    top_code = top_wet_code
                elif top_code < 45:
                    # Reconcile sky condition code with RLS-blended cloud cover
                    if final_h_cloud >= 80:
                        top_code = 3
                    elif final_h_cloud >= 26:
                        top_code = 2
                    else:
                        top_code = 0

                if (
                    settings.zus_accuracy_v3
                    and h_offset == 0
                    and doppler_telemetry
                    and doppler_telemetry.inConusGrid
                    and doppler_telemetry.minuteProbabilities60m
                ):
                    cone_probs = [float(p) for p in doppler_telemetry.minuteProbabilities60m[:61]]
                    radar_hr_pop = max(
                        0.0,
                        min(
                            100.0,
                            (0.70 * max(cone_probs) + 0.30 * (sum(cone_probs) / len(cone_probs))) * 100.0,
                        ),
                    )
                    final_h_precip = max(0, min(100, int(round(0.55 * final_h_precip + 0.45 * radar_hr_pop))))

                # Assimilate live ground-truth METAR / 1km Doppler radar into hour 0
                live_wet_override = False
                if h_offset == 0:
                    is_snow_h0 = (final_h_temp <= 0.5) or (est_pt_now == "snow") or bool(doppler_telemetry and doppler_telemetry.radarPrecipPhase == "snow")
                    min_doppler_dbz = _min_current_doppler_dbz(st_fresh_dry, nwp_precip_now, est_cclow_now, is_snow=is_snow_h0)
                    min_doppler_mmhr = 0.08 if is_snow_h0 else 0.15
                    if station_wx_confirmed and station_composite and station_composite.get("wx_wmo"):
                        top_code = int(station_composite["wx_wmo"])
                        final_h_precip = max(final_h_precip, 85)
                        final_h_pr_mm = max(final_h_pr_mm, float(station_composite.get("precip_mmhr") or 0.5))
                        live_wet_override = top_code >= 51
                    elif (
                        doppler_telemetry
                        and doppler_telemetry.currentDbz >= min_doppler_dbz
                        and doppler_telemetry.precipRateMmHr >= min_doppler_mmhr
                    ):
                        top_code = 65 if doppler_telemetry.currentDbz >= 35.0 else (61 if doppler_telemetry.currentDbz >= 20.0 else 51)
                        if final_h_temp <= 0.5:
                            top_code = 71
                        final_h_precip = max(final_h_precip, 75)
                        final_h_pr_mm = max(final_h_pr_mm, doppler_telemetry.precipRateMmHr)
                        live_wet_override = True

                if len(hour_temps) >= 2:
                    hourly_spreads.append(statistics.pstdev(hour_temps))

                h_wb = calc_wet_bulb_c(final_h_temp, h_rh)
                h_pt, h_snow_cm = blend_hourly_precip_and_snow(
                    model_entries=hour_model_entries,
                    total_w=total_w,
                    blended_temp_c=final_h_temp,
                    blended_rh=float(h_rh),
                    blended_pop=final_h_precip,
                    top_code=top_code,
                    lead_hours=float(h_offset),
                    freezing_level_m=h_flh,
                    elevation_m=target_elevation,
                )
                if h_offset == 0 and live_wet_override:
                    live_pt = classify_precip_type(
                        temp_c=final_h_temp,
                        rh_pct=float(h_rh),
                        wet_bulb_c=h_wb,
                        wmo_code=top_code,
                        freezing_level_m=h_flh,
                        elevation_m=target_elevation,
                    )
                    if live_pt in ("snow", "sleet"):
                        h_pt = live_pt
                        h_snow_cm = max(
                            h_snow_cm,
                            round(
                                (final_h_pr_mm / 10.0)
                                * calc_snow_liquid_ratio(
                                    final_h_temp,
                                    live_pt,
                                    freezing_level_m=h_flh,
                                    elevation_m=target_elevation,
                                ),
                                2,
                            ),
                        )

                hourly_models.append(
                    HourlyForecastModel(
                        time=dt,
                        temperature=final_h_temp,
                        tempMin=round(min(hour_temps), 1) if hour_temps else final_h_temp,
                        tempMax=round(max(hour_temps), 1) if hour_temps else final_h_temp,
                        feelsLike=final_h_feels,
                        feelsMin=round(min(hour_feels), 1) if hour_feels else final_h_feels,
                        feelsMax=round(max(hour_feels), 1) if hour_feels else final_h_feels,
                        condition=WeatherCondition.from_wmo_code(top_code),
                        wmoCode=top_code,
                        precipitationChance=max(0, min(100, final_h_precip)),
                        precipProbMin=max(0, min(hour_pops)) if hour_pops else final_h_precip,
                        precipProbMax=min(100, max(hour_pops)) if hour_pops else final_h_precip,
                        precipMm=final_h_pr_mm,
                        precipMmMin=round(min(hour_pr_mms), 2) if hour_pr_mms else final_h_pr_mm,
                        precipMmMax=round(max(hour_pr_mms), 2) if hour_pr_mms else final_h_pr_mm,
                        windSpeed=final_h_wind,
                        windMin=round(min(hour_winds), 1) if hour_winds else final_h_wind,
                        windMax=round(max(hour_winds), 1) if hour_winds else final_h_wind,
                        windGusts=final_h_gust,
                        gustMin=round(min(hour_gusts), 1) if hour_gusts else final_h_gust,
                        gustMax=round(max(hour_gusts), 1) if hour_gusts else final_h_gust,
                        windDirection=h_wdir,
                        humidity=max(5, min(100, h_rh)),
                        uvIndex=final_h_uv,
                        uvMin=round(min(hour_uvs), 2) if hour_uvs else final_h_uv,
                        uvMax=round(max(hour_uvs), 2) if hour_uvs else final_h_uv,
                        dewPoint=final_h_dew,
                        dewMin=round(min(hour_dews), 1) if hour_dews else final_h_dew,
                        dewMax=round(max(hour_dews), 1) if hour_dews else final_h_dew,
                        cloudCover=final_h_cloud,
                        cloudMin=max(0, min(hour_clouds)) if hour_clouds else final_h_cloud,
                        cloudMax=min(100, max(hour_clouds)) if hour_clouds else final_h_cloud,
                        visibilityKm=final_h_vis,
                        visMin=round(min(hour_vis), 2) if hour_vis else final_h_vis,
                        visMax=round(max(hour_vis), 2) if hour_vis else final_h_vis,
                        pressure=final_h_press,
                        pressMin=round(min(hour_press), 1) if hour_press else final_h_press,
                        pressMax=round(max(hour_press), 1) if hour_press else final_h_press,
                        capeJkg=h_cape,
                        wetBulbTemperature=h_wb,
                        precipType=h_pt,
                        snowAccumulationCm=h_snow_cm,
                        isDay=h_isday,
                        shortwaveRadiation=h_sw,
                        vpdKpa=h_vpd,
                        cloudCoverLow=h_cclow,
                        cloudCoverMid=h_ccmid,
                        cloudCoverHigh=h_cchigh,
                        freezingLevelMeters=h_flh,
                    )
                )

            avg_spread = statistics.mean(hourly_spreads) if hourly_spreads else 0.8
            consensus_score = int(round(max(62.0, min(99.0, 100.0 - (avg_spread * 8.5)))))

            # 7. Assimilate Hyperlocal Station Ground-Truth with Bias-Corrected Model Ensemble for Current Weather & Anchor NOW
            ensemble_current_temp = (
                hourly_models[0].temperature
                if hourly_models
                else float(current_raw.get("temperature_2m") or current_raw.get("temperature_2m_best_match") or 0.0)
            )

            local_station_name: Optional[str] = None
            local_station_dist: Optional[float] = None
            local_station_wx: Optional[str] = None
            station_in_range = bool(station_composite and station_composite["closest_distance_km"] <= 35.0)
            station_weight = 0.0

            if station_in_range:
                dist = station_composite["closest_distance_km"]
                station_weight = max(0.35, min(0.75, 1.0 - (dist / 50.0)))
                final_current_temp = round(
                    station_composite["temperature_c"] * station_weight
                    + ensemble_current_temp * (1.0 - station_weight),
                    1,
                )
                local_station_name = station_composite["closest_station_name"]
                local_station_dist = dist
                local_station_wx = station_composite.get("wx_string")
            else:
                final_current_temp = round(ensemble_current_temp, 1)

            temp_delta_now = round(final_current_temp - ensemble_current_temp, 2)

            ens_dewp = (
                float(hourly_models[0].dewPoint)
                if (hourly_models and hourly_models[0].dewPoint is not None)
                else (final_current_temp - 5.0)
            )
            if settings.zus_accuracy_v2:
                if station_in_range and station_composite.get("dewpoint_c") is not None:
                    dewpoint_c = round(
                        min(
                            final_current_temp,
                            float(station_composite["dewpoint_c"]) * station_weight
                            + ens_dewp * (1.0 - station_weight),
                        ),
                        1,
                    )
                else:
                    dewpoint_c = round(min(final_current_temp, ens_dewp), 1)
            else:
                raw_dewp = (
                    station_composite["dewpoint_c"]
                    if (station_composite and station_composite.get("dewpoint_c") is not None)
                    else ens_dewp
                )
                dewpoint_c = round(float(raw_dewp), 1)
            dewp_delta_now = round(dewpoint_c - ens_dewp, 2)
            comfort_label = classify_dewpoint_comfort(dewpoint_c)

            is_snow_cur = (final_current_temp <= 0.5) or (est_pt_now == "snow") or bool(doppler_telemetry and doppler_telemetry.radarPrecipPhase == "snow")
            min_curr_doppler_dbz = _min_current_doppler_dbz(st_fresh_dry, nwp_precip_now, est_cclow_now, is_snow=is_snow_cur)
            min_curr_mmhr = 0.08 if is_snow_cur else 0.15
            if station_in_range and station_wx_confirmed and station_composite.get("wx_condition") is not None:
                current_condition = station_composite["wx_condition"]
                observed_wmo = int(station_composite.get("wx_wmo") or 61)
            elif (
                doppler_telemetry
                and doppler_telemetry.currentDbz >= min_curr_doppler_dbz
                and doppler_telemetry.precipRateMmHr >= min_curr_mmhr
            ):
                if final_current_temp <= 0.5:
                    current_condition = WeatherCondition.SNOW
                    observed_wmo = 71
                elif doppler_telemetry.currentDbz >= 35.0:
                    current_condition = WeatherCondition.HEAVY_RAIN
                    observed_wmo = 65
                elif doppler_telemetry.currentDbz >= 20.0:
                    current_condition = WeatherCondition.RAIN
                    observed_wmo = 61
                else:
                    current_condition = WeatherCondition.DRIZZLE
                    observed_wmo = 51
            elif hourly_models:
                current_condition = hourly_models[0].condition
                observed_wmo = hourly_models[0].wmoCode
            else:
                wmo_fallback = int(current_raw.get("weather_code") or 0)
                current_condition = WeatherCondition.from_wmo_code(wmo_fallback)
                observed_wmo = wmo_fallback

            current_uv = float(hourly_models[0].uvIndex) if hourly_models and hourly_models[0].uvIndex is not None else 0.0

            top_models = [m.modelName for m in model_weight_details[:2]]
            dominant_str = " + ".join(top_models) + " Blend" if top_models else "Multi-Model Blend"

            ens_press = float(
                (hourly_models[0].pressure if hourly_models and hourly_models[0].pressure is not None else None)
                or current_raw.get("pressure_msl")
                or 1013.25
            )
            ens_wind = float(
                hourly_models[0].windSpeed
                if hourly_models
                else (current_raw.get("wind_speed_10m") or 0.0)
            )
            ens_gust = float(
                hourly_models[0].windGusts
                if (hourly_models and hourly_models[0].windGusts is not None)
                else round(ens_wind * 1.25, 1)
            )
            ens_wdir = int(
                hourly_models[0].windDirection
                if (hourly_models and hourly_models[0].windDirection is not None)
                else 180
            )
            ens_vis = float(
                hourly_models[0].visibilityKm
                if (hourly_models and hourly_models[0].visibilityKm is not None)
                else 16.0
            )

            if settings.zus_accuracy_v2:
                wind_w = 0.70 * station_weight if station_in_range else 0.0
                if station_in_range and station_composite.get("pressure_hpa") is not None:
                    msl_pressure = round(
                        float(station_composite["pressure_hpa"]) * station_weight
                        + ens_press * (1.0 - station_weight),
                        1,
                    )
                else:
                    msl_pressure = round(ens_press, 1)

                if station_in_range and station_composite.get("wind_kmh") is not None:
                    wind_speed_kmh = round(
                        float(station_composite["wind_kmh"]) * wind_w + ens_wind * (1.0 - wind_w),
                        1,
                    )
                else:
                    wind_speed_kmh = round(ens_wind, 1)

                if station_in_range and station_composite.get("gust_kmh") is not None:
                    wind_gust_kmh = round(
                        max(
                            wind_speed_kmh,
                            float(station_composite["gust_kmh"]) * wind_w + ens_gust * (1.0 - wind_w),
                        ),
                        1,
                    )
                else:
                    wind_gust_kmh = round(max(wind_speed_kmh, ens_gust), 1)

                if station_in_range and station_composite.get("wind_dir") is not None:
                    s_rad = math.radians(float(station_composite["wind_dir"]))
                    e_rad = math.radians(float(ens_wdir))
                    w_sin = math.sin(s_rad) * wind_w + math.sin(e_rad) * (1.0 - wind_w)
                    w_cos = math.cos(s_rad) * wind_w + math.cos(e_rad) * (1.0 - wind_w)
                    wind_dir_deg = int(round(math.degrees(math.atan2(w_sin, w_cos)))) % 360
                else:
                    wind_dir_deg = ens_wdir

                if station_in_range and station_composite.get("visibility_km") is not None:
                    visibility_km = round(
                        float(station_composite["visibility_km"]) * station_weight
                        + ens_vis * (1.0 - station_weight),
                        1,
                    )
                else:
                    visibility_km = round(ens_vis, 1)
            else:
                msl_pressure = (
                    (station_composite and station_composite.get("pressure_hpa"))
                    or ens_press
                )
                wind_speed_kmh = float(
                    (station_composite and station_composite.get("wind_kmh"))
                    if (station_composite and station_composite.get("wind_kmh") is not None)
                    else ens_wind
                )
                wind_gust_kmh = float(
                    (station_composite and station_composite.get("gust_kmh"))
                    if (station_composite and station_composite.get("gust_kmh") is not None)
                    else ens_gust
                )
                wind_dir_deg = int(
                    (station_composite and station_composite.get("wind_dir"))
                    if (station_composite and station_composite.get("wind_dir") is not None)
                    else ens_wdir
                )
                visibility_km = float(
                    (station_composite and station_composite.get("visibility_km"))
                    if (station_composite and station_composite.get("visibility_km") is not None)
                    else ens_vis
                )
            wind_delta_now = round(wind_speed_kmh - ens_wind, 2)

            cloud_cover_pct = int(
                hourly_models[0].cloudCover
                if (hourly_models and hourly_models[0].cloudCover is not None)
                else (95 if observed_wmo >= 3 else 25)
            )
            curr_precip_mmhr = float(
                max(
                    nowcast_obj.points[0].precipIntensityMmHr if nowcast_obj.points else 0.0,
                    doppler_telemetry.precipRateMmHr if doppler_telemetry else 0.0,
                    float(station_composite.get("precip_mmhr") or 0.0)
                    if (station_in_range and station_wx_confirmed and station_composite)
                    else 0.0,
                )
            )
            observed_wmo, current_condition = _reconcile_dry_radar_wmo(
                wmo_code=observed_wmo,
                doppler_telemetry=doppler_telemetry,
                station_composite=(station_composite if (station_in_range and station_wx_confirmed) else None),
                precip_intensity_mmhr=curr_precip_mmhr,
                cloud_cover=cloud_cover_pct,
                is_nws_fallback=False,
            )
            if (
                observed_wmo < 45
                and hourly_models
                and hourly_models[0].wmoCode >= 51
                and (not nowcast_obj.points or max(p.precipIntensityMmHr for p in nowcast_obj.points) < 0.08)
            ):
                hourly_models[0] = hourly_models[0].model_copy(
                    update={"wmoCode": observed_wmo, "condition": current_condition}
                )
            base_cloud_pct = float(cloud_cover_pct)
            sat_sample = satellite_cloud_service.query_cloud_cover(latitude, longitude)
            sat_cc = int(sat_sample["cloud_cover_pct"]) if sat_sample else None
            cloud_cover_pct, observed_cloud_pct = _assimilate_observed_cloud_cover(
                nwp_cloud=base_cloud_pct,
                sat_cloud=sat_cc,
                station_composite=station_composite,
                is_nws_fallback=False,
            )
            if observed_wmo < 45 and observed_cloud_pct is not None:
                observed_wmo = _dry_wmo_from_cloud_cover(cloud_cover_pct)
                current_condition = WeatherCondition.from_wmo_code(observed_wmo)
            if observed_wmo >= 51:
                cloud_cover_pct = max(cloud_cover_pct, 88)
            elif observed_wmo == 3:
                cloud_cover_pct = max(cloud_cover_pct, 85)
            cloud_delta_now = float(cloud_cover_pct) - base_cloud_pct

            curr_cape = float(
                hourly_models[0].capeJkg
                if (hourly_models and hourly_models[0].capeJkg is not None)
                else (current_raw.get("cape") or 0.0)
            )
            curr_li = float(
                li_hourly_arr[start_idx]
                if (start_idx < len(li_hourly_arr) and li_hourly_arr[start_idx] is not None)
                else 2.0
            )

            curr_sw = (
                hourly_models[0].shortwaveRadiation
                if (hourly_models and hourly_models[0].shortwaveRadiation is not None)
                else (
                    round(float(current_raw["shortwave_radiation"]), 1)
                    if current_raw.get("shortwave_radiation") is not None
                    else None
                )
            )
            curr_vpd = (
                hourly_models[0].vpdKpa
                if (hourly_models and hourly_models[0].vpdKpa is not None)
                else (
                    round(float(current_raw["vapour_pressure_deficit"]), 2)
                    if current_raw.get("vapour_pressure_deficit") is not None
                    else None
                )
            )
            curr_flh = (
                hourly_models[0].freezingLevelMeters
                if (hourly_models and hourly_models[0].freezingLevelMeters is not None)
                else est_flh_now
            )
            curr_isday = (
                bool(int(current_raw["is_day"]))
                if current_raw.get("is_day") is not None
                else (
                    hourly_models[0].isDay
                    if (hourly_models and hourly_models[0].isDay is not None)
                    else None
                )
            )
            curr_cclow = (
                hourly_models[0].cloudCoverLow
                if (hourly_models and hourly_models[0].cloudCoverLow is not None)
                else (
                    int(round(float(current_raw["cloud_cover_low"])))
                    if current_raw.get("cloud_cover_low") is not None
                    else None
                )
            )
            curr_ccmid = (
                hourly_models[0].cloudCoverMid
                if (hourly_models and hourly_models[0].cloudCoverMid is not None)
                else (
                    int(round(float(current_raw["cloud_cover_mid"])))
                    if current_raw.get("cloud_cover_mid") is not None
                    else None
                )
            )
            curr_cchigh = (
                hourly_models[0].cloudCoverHigh
                if (hourly_models and hourly_models[0].cloudCoverHigh is not None)
                else (
                    int(round(float(current_raw["cloud_cover_high"])))
                    if current_raw.get("cloud_cover_high") is not None
                    else None
                )
            )

            thermo_rh_now = calc_relative_humidity(final_current_temp, dewpoint_c)
            if settings.zus_accuracy_v2:
                if station_in_range and station_composite.get("humidity") is not None:
                    curr_hum = int(
                        max(
                            5,
                            min(
                                100,
                                round(
                                    float(station_composite["humidity"]) * station_weight
                                    + thermo_rh_now * (1.0 - station_weight)
                                ),
                            ),
                        )
                    )
                else:
                    curr_hum = thermo_rh_now
                final_current_feels = calc_apparent_temp_c(
                    final_current_temp,
                    float(curr_hum),
                    wind_speed_kmh,
                    shortwave_rad_wm2=curr_sw,
                    is_day=curr_isday,
                )
            else:
                curr_hum = int(
                    (station_composite and station_composite.get("humidity"))
                    if (station_composite and station_composite.get("humidity") is not None)
                    else (
                        hourly_models[0].humidity
                        if (hourly_models and hourly_models[0].humidity is not None)
                        else thermo_rh_now
                    )
                )
                base_feels = (
                    hourly_models[0].feelsLike
                    if (hourly_models and hourly_models[0].feelsLike is not None)
                    else final_current_temp
                )
                final_current_feels = round(float(base_feels) + temp_delta_now, 1)

            curr_wb = calc_wet_bulb_c(final_current_temp, float(curr_hum))
            curr_pt = classify_precip_type(
                temp_c=final_current_temp,
                rh_pct=float(curr_hum),
                wet_bulb_c=curr_wb,
                wmo_code=observed_wmo,
                metar_wx=local_station_wx,
                freezing_level_m=curr_flh,
                elevation_m=target_elevation,
            )

            # Anchor hourly[0] ("NOW") to assimilated current state and smoothly decay station innovations into +1h..+3h
            if hourly_models:
                h0 = hourly_models[0]
                h0.temperature = final_current_temp
                h0.tempMin = min(h0.tempMin if h0.tempMin is not None else final_current_temp, final_current_temp)
                h0.tempMax = max(h0.tempMax if h0.tempMax is not None else final_current_temp, final_current_temp)
                h0.feelsLike = final_current_feels
                h0.feelsMin = min(h0.feelsMin if h0.feelsMin is not None else final_current_feels, final_current_feels)
                h0.feelsMax = max(h0.feelsMax if h0.feelsMax is not None else final_current_feels, final_current_feels)
                h0.wmoCode = observed_wmo
                h0.condition = current_condition
                h0.cloudCover = cloud_cover_pct
                h0.humidity = curr_hum
                h0.dewPoint = dewpoint_c
                h0.windSpeed = round(wind_speed_kmh, 1)
                h0.windGusts = round(wind_gust_kmh, 1)
                h0.windDirection = wind_dir_deg
                h0.pressure = round(float(msl_pressure), 1)
                h0.visibilityKm = round(visibility_km, 2)
                h0.wetBulbTemperature = curr_wb
                h0.precipType = curr_pt

                decay_schedule = ((1, 0.55), (2, 0.25), (3, 0.10)) if settings.zus_accuracy_v2 else ((1, 0.55), (2, 0.25))
                for decay_idx, decay_factor in decay_schedule:
                    if decay_idx < len(hourly_models):
                        hk = hourly_models[decay_idx]
                        if observed_cloud_pct is not None and abs(cloud_delta_now) >= 5.0 and decay_idx in (1, 2):
                            c_decay = 0.60 if decay_idx == 1 else 0.30
                            hk_base_cc = float(hk.cloudCover if hk.cloudCover is not None else base_cloud_pct)
                            hk_new_cc = max(0, min(100, int(round(hk_base_cc + cloud_delta_now * c_decay))))
                            hk.cloudCover = hk_new_cc
                            if hk.wmoCode < 45:
                                hk.wmoCode = _dry_wmo_from_cloud_cover(hk_new_cc)
                                hk.condition = WeatherCondition.from_wmo_code(hk.wmoCode)
                        if abs(temp_delta_now) >= 0.1:
                            adj_delta = round(temp_delta_now * decay_factor, 1)
                            hk.temperature = round(hk.temperature + adj_delta, 1)
                            if hk.tempMin is not None:
                                hk.tempMin = min(hk.tempMin, hk.temperature)
                            if hk.tempMax is not None:
                                hk.tempMax = max(hk.tempMax, hk.temperature)
                        if settings.zus_accuracy_v2:
                            if abs(dewp_delta_now) >= 0.1 and hk.dewPoint is not None:
                                hk.dewPoint = round(min(hk.temperature, hk.dewPoint + dewp_delta_now * decay_factor), 1)
                            if abs(wind_delta_now) >= 0.3:
                                hk.windSpeed = round(max(0.0, hk.windSpeed + wind_delta_now * decay_factor), 1)
                                hk.windGusts = round(
                                    max(hk.windSpeed, (hk.windGusts or hk.windSpeed) + wind_delta_now * decay_factor),
                                    1,
                                )
                            if hk.dewPoint is not None:
                                hk.humidity = calc_relative_humidity(hk.temperature, hk.dewPoint)
                            hk.feelsLike = calc_apparent_temp_c(
                                hk.temperature,
                                float(hk.humidity if hk.humidity is not None else 55),
                                hk.windSpeed,
                                shortwave_rad_wm2=hk.shortwaveRadiation,
                                is_day=hk.isDay,
                            )
                        elif abs(temp_delta_now) >= 0.1 and hk.feelsLike is not None:
                            hk.feelsLike = round(hk.feelsLike + round(temp_delta_now * decay_factor, 1), 1)

            if settings.zus_accuracy_v2 and hourly_models:
                consensus_hours = [
                    {
                        "time": hm.time,
                        "temp_c": hm.temperature,
                        "precip_prob": hm.precipitationChance,
                        "wind_kmh": hm.windSpeed,
                        "wmo_code": hm.wmoCode,
                        "dew_c": hm.dewPoint,
                        "precip_mm": hm.precipMm,
                        "wind_dir": hm.windDirection,
                    }
                    for hm in hourly_models
                ]
                if sync_verify:
                    await db_manager.archive_consensus_snapshots(cell_id, consensus_hours)
                else:
                    cons_task = asyncio.create_task(
                        db_manager.archive_consensus_snapshots(cell_id, consensus_hours)
                    )
                    self._bg_tasks.add(cons_task)
                    cons_task.add_done_callback(self._bg_tasks.discard)

            # 8. Compute Multi-Model Daily Blend (10 Days) Reconciled with RLS Hourly Slices
            daily_times = daily_raw.get("time", [])
            daily_models: List[DailyForecastModel] = []
            day_limit = min(len(daily_times), 10)
            d_uv_arr = daily_raw.get("uv_index_max") or daily_raw.get("uv_index_max_best_match") or []
            d_sr_arr = daily_raw.get("sunrise") or daily_raw.get("sunrise_best_match") or []
            d_ss_arr = daily_raw.get("sunset") or daily_raw.get("sunset_best_match") or []

            # Convert Open-Meteo UTC sunrise/sunset timestamps into location-local clock strings
            # ('YYYY-MM-DDTHH:MM') indexed by local calendar date so timezones never shift sunrise/sunset.
            local_sr_by_date: Dict[str, str] = {}
            local_ss_by_date: Dict[str, str] = {}
            tz_delta = timedelta(seconds=utc_offset_sec)
            for raw_sr in d_sr_arr:
                if raw_sr:
                    try:
                        dt_utc = datetime.strptime(str(raw_sr)[:16], "%Y-%m-%dT%H:%M")
                        dt_loc = dt_utc + tz_delta
                        local_sr_by_date[dt_loc.strftime("%Y-%m-%d")] = dt_loc.strftime("%Y-%m-%dT%H:%M")
                    except Exception:
                        pass
            for raw_ss in d_ss_arr:
                if raw_ss:
                    try:
                        dt_utc = datetime.strptime(str(raw_ss)[:16], "%Y-%m-%dT%H:%M")
                        dt_loc = dt_utc + tz_delta
                        local_ss_by_date[dt_loc.strftime("%Y-%m-%d")] = dt_loc.strftime("%Y-%m-%dT%H:%M")
                    except Exception:
                        pass

            local_now = now + tz_delta
            utc_offset_hrs = int(round(utc_offset_sec / 3600.0))

            hourly_by_local_date: Dict[str, List[HourlyForecastModel]] = {}
            for h_m in hourly_models:
                h_loc_key = (h_m.time + tz_delta).strftime("%Y-%m-%d")
                hourly_by_local_date.setdefault(h_loc_key, []).append(h_m)

            raw_hours_by_local_date: Dict[str, List[Tuple[int, int]]] = {}
            for r_idx, t_str in enumerate(times_list):
                try:
                    dt_u = datetime.strptime(str(t_str)[:16], "%Y-%m-%dT%H:%M")
                    loc_k = (dt_u + tz_delta).strftime("%Y-%m-%d")
                    raw_hours_by_local_date.setdefault(loc_k, []).append((r_idx, dt_u.hour))
                except Exception:
                    pass

            daily_idx_by_date: Dict[str, int] = {
                str(t_d)[:10]: idx_d for idx_d, t_d in enumerate(daily_times)
            }

            for d_idx in range(day_limit):
                local_day_dt = local_now + timedelta(days=d_idx)
                local_date_key = local_day_dt.strftime("%Y-%m-%d")
                day_date_utc = datetime(
                    local_day_dt.year,
                    local_day_dt.month,
                    local_day_dt.day,
                    12,
                    0,
                    0,
                    tzinfo=timezone.utc,
                )
                raw_d_idx = daily_idx_by_date.get(local_date_key)
                loc_raw_hours = raw_hours_by_local_date.get(local_date_key, [])
                min_t_blend = 0.0
                max_t_blend = 0.0
                precip_blend = 0.0
                d_pop_w_total = 0.0
                psum_blend = 0.0
                d_qpf_w_total = 0.0
                wmax_blend = 0.0
                d_wind_w_total = 0.0
                w_total = 0.0
                wet_day_w = 0.0
                mod_wet_w = 0.0
                day_code = 0
                best_w = -1.0
                day_lead_h = float(d_idx * 24 + 12)

                afternoon_utc_h = (15 - utc_offset_hrs) % 24
                dawn_utc_h = (5 - utc_offset_hrs) % 24

                for m_name, suffix in model_suffixes.items():
                    if m_name not in weights_map:
                        continue
                    w_info = weights_map[m_name]
                    if d_idx == 0:
                        w = 0.6 * w_info["norm_short"] + 0.4 * w_info["norm_med"]
                    elif d_idx == 1:
                        w = 0.5 * w_info["norm_med"] + 0.5 * w_info["norm_ext"]
                    else:
                        w = w_info["norm_ext"]

                    w_pop = w_info["norm_precip"] if settings.zus_accuracy_v2 else w
                    w_qpf = (0.5 * w + 0.5 * w_info["norm_precip"]) if settings.zus_accuracy_v2 else w
                    w_wnd = (0.5 * w + 0.5 * w_info["norm_wind"]) if settings.zus_accuracy_v2 else w

                    b0 = float(w_info.get("bias_temp_c") or 0.0)
                    bsin = float(w_info.get("bias_sin_c") or 0.0)
                    bcos = float(w_info.get("bias_cos_c") or 0.0)

                    h_t_arr = _raw_model_series(hourly_raw, "temperature_2m", suffix)
                    h_p_arr = _raw_model_series(hourly_raw, "precipitation_probability", suffix)
                    h_pr_arr = _raw_model_series(hourly_raw, "precipitation", suffix)
                    h_w_arr = _raw_model_series(hourly_raw, "wind_speed_10m", suffix)
                    h_c_arr = _raw_model_series(hourly_raw, "weather_code", suffix)

                    loc_adj_temps = [
                        float(h_t_arr[ri]) - eval_decayed_diurnal_bias(b0, bsin, bcos, uh, max(0.0, float(ri - start_idx)))
                        for ri, uh in loc_raw_hours
                        if ri < len(h_t_arr) and h_t_arr[ri] is not None
                    ]
                    if len(loc_adj_temps) >= 12 or (raw_d_idx is None and len(loc_adj_temps) >= 1):
                        max_t_blend += max(loc_adj_temps) * w
                        min_t_blend += min(loc_adj_temps) * w
                        pop_vals = [
                            float(h_p_arr[ri])
                            for ri, _ in loc_raw_hours
                            if ri < len(h_p_arr) and h_p_arr[ri] is not None
                        ]
                        pr_vals = [
                            float(h_pr_arr[ri])
                            for ri, _ in loc_raw_hours
                            if ri < len(h_pr_arr) and h_pr_arr[ri] is not None
                        ]
                        w_vals = [
                            float(h_w_arr[ri])
                            for ri, _ in loc_raw_hours
                            if ri < len(h_w_arr) and h_w_arr[ri] is not None
                        ]
                        c_vals = [
                            int(h_c_arr[ri])
                            for ri, _ in loc_raw_hours
                            if ri < len(h_c_arr) and h_c_arr[ri] is not None
                        ]
                        m_psum = sum(pr_vals) if pr_vals else 0.0
                        eff_pop_list = list(pop_vals)
                        if pop_vals:
                            precip_blend += max(pop_vals) * w_pop
                            d_pop_w_total += w_pop
                        elif settings.zus_accuracy_v2 and settings.zus_accuracy_v3:
                            eff_pop_list = [
                                float(
                                    estimate_model_pop_from_qpf(
                                        float(h_pr_arr[ri]) if (ri < len(h_pr_arr) and h_pr_arr[ri] is not None) else 0.0,
                                        int(h_c_arr[ri]) if (ri < len(h_c_arr) and h_c_arr[ri] is not None) else 0,
                                    )
                                )
                                for ri, _ in loc_raw_hours
                            ]
                            if eff_pop_list:
                                precip_blend += max(eff_pop_list) * (0.75 * w_pop)
                                d_pop_w_total += 0.75 * w_pop
                        elif not settings.zus_accuracy_v2:
                            d_pop_w_total += w
                        psum_blend += m_psum * w_qpf
                        d_qpf_w_total += w_qpf
                        wmax_blend += (max(w_vals) if w_vals else 12.0) * w_wnd
                        d_wind_w_total += w_wnd
                        w_total += w
                        if m_psum >= 1.0:
                            wet_day_w += w
                        if m_psum >= 2.5:
                            mod_wet_w += w
                        if w > best_w and c_vals:
                            best_w = w
                            wet_c = [cv for cv in c_vals if cv >= 51]
                            if wet_c and max(eff_pop_list or [0.0]) >= 30:
                                day_code = max(wet_c)
                            else:
                                dry_c = [cv for cv in c_vals if cv < 51]
                                day_code = max(dry_c) if dry_c else 2
                        continue

                    bias_max = eval_decayed_diurnal_bias(b0, bsin, bcos, afternoon_utc_h, day_lead_h)
                    bias_min = eval_decayed_diurnal_bias(b0, bsin, bcos, dawn_utc_h, max(0.0, day_lead_h - 6.0))

                    d_max_arr = _raw_model_series(daily_raw, "temperature_2m_max", suffix)
                    d_min_arr = _raw_model_series(daily_raw, "temperature_2m_min", suffix)
                    d_pop_arr = _raw_model_series(daily_raw, "precipitation_probability_max", suffix)
                    d_psum_arr = _raw_model_series(daily_raw, "precipitation_sum", suffix)
                    d_wmax_arr = _raw_model_series(daily_raw, "wind_speed_10m_max", suffix)
                    d_code_arr = _raw_model_series(daily_raw, "weather_code", suffix)

                    if (
                        raw_d_idx is not None
                        and raw_d_idx < len(d_max_arr)
                        and d_max_arr[raw_d_idx] is not None
                        and raw_d_idx < len(d_min_arr)
                        and d_min_arr[raw_d_idx] is not None
                    ):
                        max_t_blend += (float(d_max_arr[raw_d_idx]) - bias_max) * w
                        min_t_blend += (float(d_min_arr[raw_d_idx]) - bias_min) * w
                        raw_dc = (
                            int(d_code_arr[raw_d_idx])
                            if (raw_d_idx < len(d_code_arr) and d_code_arr[raw_d_idx] is not None)
                            else 0
                        )
                        has_d_pop = raw_d_idx < len(d_pop_arr) and d_pop_arr[raw_d_idx] is not None
                        pop_val = float(d_pop_arr[raw_d_idx]) if has_d_pop else 0.0
                        psum_val = float(d_psum_arr[raw_d_idx]) if raw_d_idx < len(d_psum_arr) and d_psum_arr[raw_d_idx] is not None else 0.0
                        wmax_val = float(d_wmax_arr[raw_d_idx]) if raw_d_idx < len(d_wmax_arr) and d_wmax_arr[raw_d_idx] is not None else 12.0
                        if has_d_pop:
                            precip_blend += pop_val * w_pop
                            d_pop_w_total += w_pop
                        elif settings.zus_accuracy_v2 and settings.zus_accuracy_v3:
                            est_d_pop = float(estimate_model_pop_from_qpf(psum_val / 4.0, raw_dc))
                            precip_blend += est_d_pop * (0.75 * w_pop)
                            d_pop_w_total += 0.75 * w_pop
                            pop_val = est_d_pop
                        elif not settings.zus_accuracy_v2:
                            d_pop_w_total += w
                        psum_blend += psum_val * w_qpf
                        d_qpf_w_total += w_qpf
                        wmax_blend += wmax_val * w_wnd
                        d_wind_w_total += w_wnd
                        w_total += w
                        if psum_val >= 1.0:
                            wet_day_w += w
                        if psum_val >= 2.5:
                            mod_wet_w += w
                        if w > best_w and raw_d_idx < len(d_code_arr) and d_code_arr[raw_d_idx] is not None:
                            best_w = w
                            day_code = 2 if (pop_val < 30 and raw_dc >= 51) else raw_dc

                if w_total > 0:
                    d_min = round(min_t_blend / w_total, 1)
                    d_max = round(max_t_blend / w_total, 1)
                    base_d_pop = (precip_blend / d_pop_w_total) if d_pop_w_total > 0 else 0.0
                    agree_frac = wet_day_w / w_total
                    mod_agree_frac = mod_wet_w / w_total
                    if agree_frac >= 0.60 and base_d_pop >= 25.0:
                        d_pop = int(min(90, round(base_d_pop + 22.0 * (agree_frac - 0.45) + 12.0 * mod_agree_frac)))
                    else:
                        d_pop = int(round(base_d_pop))
                    d_psum = round(psum_blend / d_qpf_w_total, 2) if d_qpf_w_total > 0 else 0.0
                    d_wmax = round(wmax_blend / d_wind_w_total, 1) if d_wind_w_total > 0 else 10.0
                else:
                    d_min, d_max, d_pop, d_psum, d_wmax = 0.0, 0.0, 0, 0.0, 10.0

                d_wdir_arr = (
                    daily_raw.get("wind_direction_10m_dominant_best_match")
                    or daily_raw.get("wind_direction_10m_dominant")
                    or []
                )
                eff_d_idx = raw_d_idx if raw_d_idx is not None else min(d_idx, max(0, len(daily_times) - 1))
                d_wdir = int(d_wdir_arr[eff_d_idx]) if eff_d_idx < len(d_wdir_arr) and d_wdir_arr[eff_d_idx] is not None else 180
                d_uv = float(d_uv_arr[eff_d_idx]) if eff_d_idx < len(d_uv_arr) and d_uv_arr[eff_d_idx] is not None else 5.0
                astro_sr, astro_ss = calc_local_sunrise_sunset_iso(
                    latitude, longitude, local_day_dt, utc_offset_sec
                )
                d_sr = local_sr_by_date.get(local_date_key) or astro_sr
                d_ss = local_ss_by_date.get(local_date_key) or astro_ss
                if d_ss <= d_sr:
                    d_sr, d_ss = astro_sr, astro_ss

                day_slice = hourly_by_local_date.get(local_date_key, [])
                if day_slice:
                    slice_temps = [h.temperature for h in day_slice]
                    if d_idx == 0:
                        min_candidates = [d_min, min(slice_temps), final_current_temp]
                        max_candidates = [d_max, max(slice_temps), final_current_temp]
                        if obs_min_today is not None:
                            min_candidates.append(obs_min_today)
                        if obs_max_today is not None:
                            max_candidates.append(obs_max_today)
                        d_min = round(min(min_candidates), 1)
                        d_max = round(max(max_candidates), 1)
                    else:
                        d_min = round(min(d_min, min(slice_temps)), 1)
                        d_max = round(max(d_max, max(slice_temps)), 1)

                    slice_pops = [int(h.precipitationChance) for h in day_slice if h.precipitationChance is not None]
                    if slice_pops:
                        d_pop = max(d_pop, max(slice_pops))

                    slice_uvs = [float(h.uvIndex) for h in day_slice if h.uvIndex is not None]
                    if slice_uvs:
                        d_uv = max(d_uv, max(slice_uvs))

                    sin_sum = sum(math.sin(math.radians(float(h.windDirection))) for h in day_slice if h.windDirection is not None)
                    cos_sum = sum(math.cos(math.radians(float(h.windDirection))) for h in day_slice if h.windDirection is not None)
                    if abs(sin_sum) > 1e-6 or abs(cos_sum) > 1e-6:
                        d_wdir = int(round(math.degrees(math.atan2(sin_sum, cos_sum)))) % 360

                    eff_d_psum = (
                        round(sum(float(h.precipMm or 0.0) for h in day_slice), 2)
                        if (settings.zus_accuracy_v2 and d_idx == 0)
                        else d_psum
                    )
                    day_code, d_pt, d_snow_accum, d_slr = reconcile_daily_condition_and_snow(
                        day_slice=day_slice,
                        d_idx=d_idx,
                        d_pop=d_pop,
                        d_psum=eff_d_psum,
                        d_min=d_min,
                        d_max=d_max,
                        initial_day_code=day_code,
                        tz_delta=tz_delta,
                    )
                elif d_idx == 0:
                    min_candidates = [d_min, final_current_temp]
                    max_candidates = [d_max, final_current_temp]
                    if obs_min_today is not None:
                        min_candidates.append(obs_min_today)
                    if obs_max_today is not None:
                        max_candidates.append(obs_max_today)
                    d_min = round(min(min_candidates), 1)
                    d_max = round(max(max_candidates), 1)
                    d_mid = (d_min + d_max) / 2.0
                    d_pt = classify_precip_type(temp_c=d_mid, wmo_code=day_code)
                    d_slr = calc_snow_liquid_ratio(d_mid, d_pt)
                    raw_snow_accum = round((d_psum / 10.0) * d_slr, 2) if (d_pt in ("snow", "sleet") and d_psum > 0) else 0.0
                    d_snow_accum = raw_snow_accum if (d_pop >= 20 or raw_snow_accum >= 0.25) else 0.0
                    if d_pop < 25 and day_code >= 51:
                        day_code = 2
                else:
                    d_mid = (d_min + d_max) / 2.0
                    d_pt = classify_precip_type(temp_c=d_mid, wmo_code=day_code)
                    d_slr = calc_snow_liquid_ratio(d_mid, d_pt)
                    d_snow_accum = round((d_psum / 10.0) * d_slr, 2) if (d_pt in ("snow", "sleet") and d_psum > 0 and d_pop >= 25) else 0.0
                    if d_pop < 30 and day_code >= 51:
                        day_code = 2

                daily_models.append(
                    DailyForecastModel(
                        date=day_date_utc,
                        condition=WeatherCondition.from_wmo_code(day_code),
                        wmoCode=day_code,
                        minTemperature=d_min,
                        maxTemperature=max(d_min, d_max),
                        precipitationChance=max(0, min(100, d_pop)),
                        precipSumMm=eff_d_psum if day_slice else d_psum,
                        uvIndexMax=round(d_uv, 1),
                        windSpeedMax=d_wmax,
                        windDirectionDominant=d_wdir,
                        sunrise=d_sr,
                        sunset=d_ss,
                        precipType=d_pt,
                        snowAccumulationCm=d_snow_accum,
                        snowToLiquidRatio=d_slr,
                    )
                )

            temp_max_today = daily_models[0].maxTemperature if daily_models else final_current_temp
            temp_min_today = daily_models[0].minTemperature if daily_models else final_current_temp

            effective_city_name = city_name
            if self._is_generic_city_name(city_name):
                prev_entry = self._cache.get(key)
                if prev_entry and not self._is_generic_city_name(prev_entry["data"].current.cityName):
                    effective_city_name = prev_entry["data"].current.cityName

            nearest_lgt_km, lgt_1h = self._query_lightning_proximity(latitude, longitude)

            current_model = WeatherDataModel(
                cityName=effective_city_name,
                temperature=final_current_temp,
                feelsLike=final_current_feels,
                condition=current_condition,
                tempMin=min(temp_min_today, final_current_temp),
                tempMax=max(temp_max_today, final_current_temp),
                humidity=curr_hum,
                windSpeed=wind_speed_kmh,
                windDirection=wind_dir_deg,
                uvIndex=round(current_uv, 1),
                airPressure=round(float(msl_pressure), 1),
                visibility=visibility_km,
                timestamp=now,
                consensusScore=consensus_score,
                dominantModel=dominant_str,
                localStationName=local_station_name,
                localStationDistanceKm=local_station_dist,
                localStationWx=local_station_wx,
                elevationMeters=round(target_elevation, 1),
                usAqi=us_aqi,
                aqiCategory=classify_aqi(us_aqi),
                pm25=pm25_val,
                dewPoint=dewpoint_c,
                comfortLevel=comfort_label,
                nowcastSummary=nowcast_obj.summaryText,
                windGust=wind_gust_kmh,
                cloudCover=cloud_cover_pct,
                observedCloudCover=observed_cloud_pct,
                precipIntensityMmHr=round(curr_precip_mmhr, 2),
                observedWeatherCode=observed_wmo,
                capeJkg=round(curr_cape, 1),
                liftedIndex=round(curr_li, 2),
                wetBulbTemperature=curr_wb,
                precipType=curr_pt,
                ozone=ozone_val,
                isDay=curr_isday,
                shortwaveRadiation=curr_sw,
                vpdKpa=curr_vpd,
                cloudCoverLow=curr_cclow,
                cloudCoverMid=curr_ccmid,
                cloudCoverHigh=curr_cchigh,
                freezingLevelMeters=curr_flh,
                treePollen=tree_pollen_val,
                grassPollen=grass_pollen_val,
                weedPollen=weed_pollen_val,
                nearestLightningKm=nearest_lgt_km,
                lightningStrikes1h=lgt_1h,
            )

            result = WeatherResponse(
                current=current_model,
                hourly=hourly_models,
                daily=daily_models,
                modelWeights=model_weight_details,
                nearbyStations=nearby_stations,
                alerts=active_alerts,
                nowcast=nowcast_obj,
                dopplerTelemetry=doppler_telemetry,
                regionMode=region_mode,
                timezone=tz_name,
                utcOffsetSeconds=utc_offset_sec,
                source=f"ZüsAPI ({dominant_str})",
                cached=False,
                generatedAt=now,
            )

            self._cache[key] = {
                "cached_at": now,
                "data": result,
                "raw_m15": raw_data.get("minutely_15", {}),
                "station_composite": station_composite,
                "radar_zr_factor": float(rls_meta.get("radar_zr_factor") or 1.0),
            }
            while len(self._cache) > self._max_cache_entries:
                self._cache.popitem(last=False)

            return result


weather_service = WeatherProviderService()
