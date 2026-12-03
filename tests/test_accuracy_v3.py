import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from app.config import settings
from app.models.notifications import PushSubscriptionRegisterRequest
from app.models.weather import (
    DailyForecastModel,
    RadarLocalTelemetry,
    WeatherCondition,
    WeatherDataModel,
    WeatherResponse,
)
from app.services.db import DatabaseManager, _rls_ensemble_substep
from app.services.push_worker import PushWorker
from app.services.station_service import HyperlocalStationService
from app.services.weather_provider import (
    WeatherProviderService,
    calc_apparent_temp_c,
    calc_snow_liquid_ratio,
    classify_precip_type,
    estimate_model_pop_from_qpf,
)


# ==============================================================================
# 1. WAVE 3 THERMODYNAMICS, APPARENT TEMP, SLR & PRECIP PHASE
# ==============================================================================


def test_v3_apparent_temp_rh_continuity_and_solar_load(monkeypatch):
    """
    calc_apparent_temp_c removes the RH=40% cliff, caps daytime solar load at +4.5C
    attenuated by wind, and suppresses solar load when is_day=False.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)

    # 1. Continuity across RH 39.9% -> 40.1% at T=30C
    at_399 = calc_apparent_temp_c(30.0, 39.9, 5.0)
    at_401 = calc_apparent_temp_c(30.0, 40.1, 5.0)
    assert abs(at_401 - at_399) <= 0.2

    # Legacy had a sharp discontinuity at RH=40%
    monkeypatch.setattr(settings, "zus_accuracy_v3", False)
    leg_399 = calc_apparent_temp_c(30.0, 39.9, 5.0)
    leg_401 = calc_apparent_temp_c(30.0, 40.1, 5.0)
    assert abs(leg_401 - leg_399) >= 0.8

    monkeypatch.setattr(settings, "zus_accuracy_v3", True)

    # 2. Daytime shortwave radiation increases apparent temp, capped at <= +4.5C, attenuated by wind
    shade_calm = calc_apparent_temp_c(22.0, 50.0, 0.0, shortwave_rad_wm2=0.0, is_day=True)
    sun_calm_max = calc_apparent_temp_c(22.0, 50.0, 0.0, shortwave_rad_wm2=1200.0, is_day=True)
    assert sun_calm_max > shade_calm
    assert (sun_calm_max - shade_calm) == pytest.approx(4.5, abs=0.1)

    sun_mod_calm = calc_apparent_temp_c(22.0, 50.0, 0.0, shortwave_rad_wm2=600.0, is_day=True)
    shade_windy = calc_apparent_temp_c(22.0, 50.0, 20.0, shortwave_rad_wm2=0.0, is_day=True)
    sun_mod_windy = calc_apparent_temp_c(22.0, 50.0, 20.0, shortwave_rad_wm2=600.0, is_day=True)
    boost_calm = sun_mod_calm - shade_calm
    boost_windy = sun_mod_windy - shade_windy
    assert 0.0 < boost_windy < boost_calm <= 4.5

    # 3. Nighttime (is_day=False) suppresses solar load completely
    night_with_sw = calc_apparent_temp_c(22.0, 50.0, 5.0, shortwave_rad_wm2=900.0, is_day=False)
    night_no_sw = calc_apparent_temp_c(22.0, 50.0, 5.0, shortwave_rad_wm2=None, is_day=False)
    assert night_with_sw == night_no_sw


def test_v3_slr_melt_taper_and_aloft_warm_layer_phase(monkeypatch):
    """
    calc_snow_liquid_ratio tapers smoothly over 0.5..2.5C; classify_precip_type
    reclassifies snow/mix when freezing_level_m - elevation_m > 900m.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)

    # Smooth 0.5..2.5C melt taper
    slr_05 = calc_snow_liquid_ratio(0.5, precip_type="snow")
    slr_10 = calc_snow_liquid_ratio(1.0, precip_type="snow")
    slr_15 = calc_snow_liquid_ratio(1.5, precip_type="snow")
    slr_20 = calc_snow_liquid_ratio(2.0, precip_type="snow")
    slr_25 = calc_snow_liquid_ratio(2.5, precip_type="snow")
    assert slr_05 == 8.5
    assert slr_05 > slr_10 > slr_15 > slr_20 > slr_25 == 0.0

    # Aloft warm-layer reclassification: fz_agl > 900m shifts snow/mix -> sleet; > 1300m & T > 0.5 -> rain
    pt_cold_aloft = classify_precip_type(
        temp_c=0.2,
        wet_bulb_c=-0.6,
        freezing_level_m=500.0,
        elevation_m=100.0,
    )
    assert pt_cold_aloft == "snow"

    pt_warm_sleet = classify_precip_type(
        temp_c=0.4,
        wet_bulb_c=-0.5,
        freezing_level_m=1150.0,  # fz_agl = 1050m (> 900m)
        elevation_m=100.0,
    )
    assert pt_warm_sleet == "sleet"

    pt_warm_rain = classify_precip_type(
        temp_c=1.0,
        wet_bulb_c=-0.5,
        freezing_level_m=1500.0,  # fz_agl = 1400m (> 1300m and temp_c > 0.5)
        elevation_m=100.0,
    )
    assert pt_warm_rain == "rain"


# ==============================================================================
# 2. POP ESTIMATION, EMOS POP BLENDING, GUST-DELTA PROPAGATION & DAILY PRECIP SUM
# ==============================================================================


def test_v3_estimate_model_pop_from_qpf():
    """estimate_model_pop_from_qpf handles dry/wet, WMO drizzle, and neighboring-hour continuity."""
    assert estimate_model_pop_from_qpf(0.0, 0) == 0
    assert estimate_model_pop_from_qpf(0.0, 61) == 32
    assert 0 < estimate_model_pop_from_qpf(0.0, 0, prev_qpf=2.0, next_qpf=0.0) <= 15
    light = estimate_model_pop_from_qpf(0.2, 61)
    heavy = estimate_model_pop_from_qpf(5.0, 65)
    assert 5 <= light < heavy <= 98
    # Neighboring wet hours raise effective QPF PoP
    isolated = estimate_model_pop_from_qpf(0.3, 61, prev_qpf=0.0, next_qpf=0.0)
    continuous = estimate_model_pop_from_qpf(0.3, 61, prev_qpf=4.0, next_qpf=4.0)
    assert continuous > isolated


@pytest.mark.asyncio
async def test_v3_emos_pop_gust_delta_and_daily_precip_sum(monkeypatch):
    """
    Verifies EMOS PoP blending (with QPF agreement & spread damping), station wind_delta
    propagation into hourly[1..3].windGusts, and DailyForecastModel.precipSumMm.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)

    svc = WeatherProviderService()
    svc._cache.clear()
    svc._nwp_base_cache.clear()

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    times = [(now + timedelta(hours=i)).strftime("%Y-%m-%dT%H:00") for i in range(48)]
    zeros = [0.0] * 48
    hum_80 = [80] * 48

    # 3 global models:
    # Hour 0: strong wet agreement -> high EMOS PoP, wind=10, gust=15
    # Hour 1: high PoP spread (95 vs 5 vs 5 -> std > 20) -> spread damping pulls EMOS PoP down
    ecmwf_pop = [80, 95] + [0] * 46
    aifs_pop = [None, 5] + [0] * 46  # None at hr 0 triggers estimate_model_pop_from_qpf on QPF=2.5
    gfs_pop = [85, 5] + [0] * 46

    qpf_series = [2.5, 0.2] + [0.0] * 46
    wind_series = [10.0] * 48
    gust_series = [18.0] * 48

    hourly_raw = {
        "time": times,
        "temperature_2m_ecmwf_ifs025": [12.0] * 48,
        "temperature_2m_ecmwf_aifs025_single": [12.0] * 48,
        "temperature_2m_gfs_global": [12.0] * 48,
        "apparent_temperature_ecmwf_ifs025": [12.0] * 48,
        "apparent_temperature_ecmwf_aifs025_single": [12.0] * 48,
        "apparent_temperature_gfs_global": [12.0] * 48,
        "precipitation_probability_ecmwf_ifs025": ecmwf_pop,
        "precipitation_probability_ecmwf_aifs025_single": aifs_pop,
        "precipitation_probability_gfs_global": gfs_pop,
        "precipitation_ecmwf_ifs025": qpf_series,
        "precipitation_ecmwf_aifs025_single": qpf_series,
        "precipitation_gfs_global": qpf_series,
        "wind_speed_10m_ecmwf_ifs025": wind_series,
        "wind_speed_10m_ecmwf_aifs025_single": wind_series,
        "wind_speed_10m_gfs_global": wind_series,
        "wind_gusts_10m_ecmwf_ifs025": gust_series,
        "wind_gusts_10m_ecmwf_aifs025_single": gust_series,
        "wind_gusts_10m_gfs_global": gust_series,
        "dew_point_2m_ecmwf_ifs025": [8.0] * 48,
        "dew_point_2m_ecmwf_aifs025_single": [8.0] * 48,
        "dew_point_2m_gfs_global": [8.0] * 48,
        "relative_humidity_2m_ecmwf_ifs025": hum_80,
        "relative_humidity_2m_ecmwf_aifs025_single": hum_80,
        "relative_humidity_2m_gfs_global": hum_80,
        "cloud_cover_ecmwf_ifs025": [70] * 48,
        "cloud_cover_ecmwf_aifs025_single": [70] * 48,
        "cloud_cover_gfs_global": [70] * 48,
        "weather_code_ecmwf_ifs025": [61, 61] + [1] * 46,
        "weather_code_ecmwf_aifs025_single": [61, 61] + [1] * 46,
        "weather_code_gfs_global": [61, 61] + [1] * 46,
    }
    daily_times = [(now + timedelta(days=d)).strftime("%Y-%m-%d") for d in range(3)]
    raw_ensemble = {
        "utc_offset_seconds": 0,
        "timezone": "UTC",
        "elevation": 10.0,
        "hourly": hourly_raw,
        "daily": {
            "time": daily_times,
            "weather_code_gfs_global": [61, 1, 1],
            "temperature_2m_max_gfs_global": [15.0, 15.0, 15.0],
            "temperature_2m_min_gfs_global": [8.0, 8.0, 8.0],
            "precipitation_probability_max_gfs_global": [85, 10, 10],
            "precipitation_sum_gfs_global": [1.0, 0.0, 0.0],
            "wind_speed_10m_max_gfs_global": [15.0, 12.0, 12.0],
        },
        "current": {"temperature_2m": 12.0, "weather_code": 61},
        "minutely_15": {"time": [], "precipitation": []},
    }

    # Station composite injects strong positive wind speed (+20 km/h above 10 km/h NWP)
    station_comp = {
        "temperature_c": 12.0,
        "dewpoint_c": 8.0,
        "humidity": 80,
        "pressure_hpa": 1012.0,
        "wind_kmh": 30.0,
        "gust_kmh": 45.0,
        "wind_dir": 240,
        "visibility_km": 10.0,
        "closest_station_id": "EGLC",
        "closest_station_name": "EGLC (London City)",
        "closest_distance_km": 2.0,
        "wx_string": "-RA",
        "wx_condition": WeatherCondition.RAIN,
        "wx_wmo": 61,
        "precip_mmhr": 2.5,
        "wx_station_dist_km": 2.0,
        "has_precip_gauge": True,
        "obs_age_min": 5.0,
    }

    with patch("app.services.weather_provider.http_pool.get_client", return_value=MagicMock()), \
         patch.object(svc, "_fetch_open_meteo_ensemble", new=AsyncMock(return_value=raw_ensemble)), \
         patch.object(svc, "_fetch_air_quality_and_tz", new=AsyncMock(return_value=(None, None, None, "UTC", 0, None, None, None))), \
         patch.object(svc, "_fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])), \
         patch("app.services.weather_provider.station_service.fetch_nearby_stations", new=AsyncMock(return_value=([], station_comp))), \
         patch("app.services.weather_provider.doppler_service.get_point_telemetry", new=AsyncMock(return_value=None)), \
         patch("app.services.weather_provider.db_manager.register_active_cell", new=AsyncMock(return_value=None)), \
         patch("app.services.weather_provider.db_manager.update_cell_elevation", new=AsyncMock(return_value=None)), \
         patch("app.services.weather_provider.db_manager.get_cell_rls_metadata", new=AsyncMock(return_value={})), \
         patch("app.services.weather_provider.db_manager.get_model_weights", new=AsyncMock(return_value=[])), \
         patch("app.services.weather_provider.db_manager.get_today_observed_temp_bounds", new=AsyncMock(return_value=(None, None))), \
         patch.object(svc, "_run_verification_pipeline", new=AsyncMock(return_value=None)):

        resp = await svc.get_forecast(51.5, -0.12, "London", bypass_cache=True)

    # EMOS PoP: hour 0 agrees strongly wet -> >= 80%; hour 1 has high spread (std > 20) -> moderated
    assert resp.hourly[0].precipitationChance >= 80
    assert 20 <= resp.hourly[1].precipitationChance <= 55

    # Wind gust-delta propagation from station innovation into hours +1..+3 (base NWP gust was 18.0)
    assert resp.hourly[1].windSpeed > 15.0
    assert resp.hourly[1].windGusts > 18.0
    assert resp.hourly[2].windGusts > 18.0
    assert resp.hourly[3].windGusts > 18.0
    assert resp.hourly[1].windGusts > resp.hourly[2].windGusts > resp.hourly[3].windGusts

    # DailyForecastModel.precipSumMm for day 0 reflects hourly sum (~2.7 mm)
    assert resp.daily[0].precipSumMm == pytest.approx(2.7, abs=0.1)


# ==============================================================================
# 3. _build_nowcast & 0.04° NWP BASE CACHE REUSE
# ==============================================================================


def test_v3_build_nowcast_cosine_interp_approaching_storm_and_winter_phrasing(monkeypatch):
    """
    Verifies minutely_15 cosine interpolation, non-suppression of approaching storms
    beyond 12 min or >= 0.8 mm/hr, and snow/sleet summary wording.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)
    svc = WeatherProviderService()

    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    m15_times = [(now + timedelta(minutes=15 * i)).strftime("%Y-%m-%dT%H:%M") for i in range(5)]
    # 0.0 mm at t=0, 1.0 mm (4.0 mm/hr) at t=15 -> cosine midpoint at t=7.5m is 2.0 mm/hr
    raw_m15 = {
        "minutely_15": {
            "time": m15_times,
            "precipitation": [0.0, 1.0, 1.0, 0.0, 0.0],
        }
    }
    nowcast_cos = svc._build_nowcast(raw_m15, doppler=None, station_composite=None, precip_type="rain")
    # At t=0 rate=0.0, at t=15 rate=4.0; midpoint t=7 should follow cosine curve ~1.8..2.0 mm/hr
    rates_nwp = [0.0] * 5
    # Verify via minute-level interpolation on doppler object
    dop_probe = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteByMinuteRates=[0.0] * 61,
    )
    svc._build_nowcast(raw_m15, doppler=dop_probe, station_composite=None, precip_type="rain")
    # With w_rad(7) ~ 0.86, NWP contribution at t=7 is (1-0.86)*cos_val > linear? Let's check exact cosine via doppler=None
    assert nowcast_cos.points[1].timeOffsetMinutes == 15
    assert nowcast_cos.points[1].precipIntensityMmHr == pytest.approx(4.0, abs=0.05)

    # Pure cosine interpolation check using zero-precip NWP vs 4.0 mm/hr at 15m -> check t=5 < linear (1.33) and t=10 > linear (2.67)
    # Because cos is S-shaped: mu(1/3) = 0.25 < 0.333, mu(2/3) = 0.75 > 0.667!
    dop_zero = RadarLocalTelemetry(inConusGrid=True, currentDbz=0.0, precipRateMmHr=0.0, minuteByMinuteRates=[0.0] * 61)
    svc._build_nowcast(raw_m15, doppler=dop_zero, station_composite=None, precip_type="rain")
    # At t=5: w_nwp = 0.1 + 0.35*(5/60) = 0.1292. mu(5/15) = 0.25 -> nwp=1.0 -> blended ~ 0.13
    # At t=10: w_nwp = 0.1 + 0.35*(10/60) = 0.1583. mu(10/15) = 0.75 -> nwp=3.0 -> blended ~ 0.48
    assert dop_zero.minuteByMinuteRates[5] == pytest.approx(0.13, abs=0.03)
    assert dop_zero.minuteByMinuteRates[10] == pytest.approx(0.48, abs=0.03)

    # Approaching storm non-suppression: station_checked_dry ONLY suppresses t_min <= 12 & rad < 0.8
    rates_app = [0.0] * 61
    rates_app[5] = 0.50   # t <= 12 and rad < 0.8 -> suppressed (0.50 * 0.35 = 0.175 -> 0.18)
    rates_app[8] = 1.20   # t <= 12 but rad >= 0.8 -> NOT suppressed
    for m in range(20, 35):
        rates_app[m] = 0.60  # t > 12 -> NOT suppressed
    dop_app = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=12.0,
        precipRateMmHr=0.0,
        minuteByMinuteRates=rates_app,
    )
    dry_station = {"closest_distance_km": 5.0, "wx_condition": None, "precip_mmhr": 0.0}
    svc._build_nowcast({"minutely_15": {"time": [], "precipitation": []}}, doppler=dop_app, station_composite=dry_station)
    assert dop_app.minuteByMinuteRates[5] < 0.25  # suppressed
    assert dop_app.minuteByMinuteRates[8] >= 1.0  # >= 0.8 preserved
    assert dop_app.minuteByMinuteRates[25] >= 0.4  # > 12 min preserved

    # Snow & sleet phrasing
    snow_rates = [0.0] * 61
    for m in range(12, 28):
        snow_rates[m] = 3.5
    dop_snow = RadarLocalTelemetry(inConusGrid=True, currentDbz=24.0, precipRateMmHr=0.0, minuteByMinuteRates=snow_rates, radarPrecipPhase="snow")
    nc_snow = svc._build_nowcast({"minutely_15": {"time": [], "precipitation": []}}, doppler=dop_snow, precip_type="snow")
    assert "snow" in nc_snow.summaryText.lower()

    sleet_rates = [2.0] * 61
    dop_sleet = RadarLocalTelemetry(inConusGrid=True, currentDbz=28.0, precipRateMmHr=2.0, minuteByMinuteRates=sleet_rates, radarPrecipPhase="sleet")
    nc_sleet = svc._build_nowcast({"minutely_15": {"time": [], "precipitation": []}}, doppler=dop_sleet, precip_type="sleet")
    assert "wintry mix" in nc_sleet.summaryText.lower()


@pytest.mark.asyncio
async def test_v3_nwp_base_cache_004_deg_reuse(monkeypatch):
    """Two nearby coordinates inside the same 0.04° quantized NWP cell share a single upstream fetch."""
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)
    monkeypatch.setattr(settings, "nwp_cache_grid_deg", 0.04)
    monkeypatch.setattr(settings, "cache_ttl_seconds", 600)

    svc = WeatherProviderService()
    svc._nwp_base_cache.clear()
    svc._nwp_base_locks.clear()

    mock_fetch = AsyncMock(return_value={"hourly": {"time": []}, "daily": {"time": []}})
    client = MagicMock()
    with patch.object(svc, "_fetch_open_meteo_ensemble", mock_fetch):
        # Both round to (40.7200, -74.0000) under 0.04° quantization
        r1 = await svc._get_or_fetch_nwp_base(client, 40.7128, -74.0060)
        r2 = await svc._get_or_fetch_nwp_base(client, 40.7180, -74.0110)
        # Outside 0.04° cell triggers a second fetch
        r3 = await svc._get_or_fetch_nwp_base(client, 40.7620, -74.0060)

    assert r1 is r2
    assert mock_fetch.await_count == 2
    assert r3 is not None


# ==============================================================================
# 4. DB.PY: EXT SUB-VECTOR RLS, SINGLE-UPDATE GUARD, UN-GAUGED ZR, SEA-LEVEL BACKFILL
# ==============================================================================


def test_v3_rls_ext_substep_without_hrrr():
    """_rls_ensemble_substep updates weights cleanly in ext bucket when HRRR is absent."""
    models = ["HRRR", "ECMWF", "AIFS", "NBM", "GFS_GLOBAL", "ICON"]
    k = len(models)
    w = [1.0 / k] * k
    cov = [0.35 if i == j else 0.0 for i in range(k) for j in range(k)]

    # Only 5 models present (HRRR omitted at 25h+ horizon)
    bucket_ext = {
        "ECMWF": 20.0,
        "AIFS": 20.1,
        "NBM": 23.5,
        "GFS_GLOBAL": 24.0,
        "ICON": 22.5,
    }
    for _ in range(10):
        w, cov, updated = _rls_ensemble_substep(w, cov, models, bucket_ext, y_true=20.0)
        assert updated is True

    assert sum(w) == pytest.approx(1.0, abs=1e-4)
    assert min(w) >= 0.03
    # ECMWF and AIFS (accurate at 20.0C) should outweigh inaccurate NBM/GFS_GLOBAL
    assert w[1] > w[3]
    assert w[2] > w[4]

    # Fewer than 3 active models refuses update
    w_skip, cov_skip, updated_skip = _rls_ensemble_substep(
        w, cov, models, {"ECMWF": 20.0, "AIFS": 20.1}, y_true=20.0
    )
    assert updated_skip is False
    assert w_skip == w


class _FakePool:
    def __init__(self, conn: Any):
        self._conn = conn

    def acquire(self):
        conn = self._conn

        class _Ctx:
            async def __aenter__(self_inner):
                return conn

            async def __aexit__(self_inner, exc_type, exc, tb):
                return False

        return _Ctx()


@pytest.mark.asyncio
async def test_v3_db_single_update_guard_and_ungauged_zr_protection(monkeypatch):
    """
    save_forecast_snapshots_and_verify enforces single-update-per-model-per-hour anti-overfit
    and refuses to alter radar_zr_factor when obs_has_precip_gauge=False on wet reports.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)

    now_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    models = ["HRRR", "ECMWF", "AIFS", "GFS_GLOBAL"]
    k = len(models)

    def _make_w_rows():
        return [
            {
                "model_name": m,
                "mae_temp_c": 1.0,
                "bias_temp_c": 0.0,
                "bias_sin_c": 0.0,
                "bias_cos_c": 0.0,
                "mae_wind_kmh": 3.0,
                "bias_wind_kmh": 0.0,
                "brier_precip": 0.1,
                "mae_dewpoint_c": 1.5,
                "bias_dewpoint_c": 0.0,
                "rmse_wind_vec_kmh": 4.0,
                "dynamic_weight": 0.25,
                "weight_short": 0.25,
                "weight_med": 0.25,
                "weight_ext": 0.25,
                "weight_precip": 0.25,
                "weight_wind": 0.25,
                "samples_verified": 10,
            }
            for m in models
        ]

    # Two unverified snapshots for HRRR (lead 1 and lead 3) -> must increment samples_verified ONLY ONCE!
    unverified_rows = [
        {
            "id": 101,
            "model_name": "HRRR",
            "target_hour": now_hour,
            "lead_hours": 1,
            "predicted_temp_c": 21.0,
            "predicted_precip_prob": 20,
            "predicted_wind_kmh": 10.0,
            "wmo_code": 1,
            "predicted_dewpoint_c": 12.0,
            "predicted_qpf_mm": 0.0,
            "predicted_wind_dir": 180,
        },
        {
            "id": 102,
            "model_name": "HRRR",
            "target_hour": now_hour,
            "lead_hours": 3,
            "predicted_temp_c": 22.0,
            "predicted_precip_prob": 20,
            "predicted_wind_kmh": 10.0,
            "wmo_code": 1,
            "predicted_dewpoint_c": 12.0,
            "predicted_qpf_mm": 0.0,
            "predicted_wind_dir": 180,
        },
    ]

    rls_state = {
        "model_order": models,
        "cov_short": [0.35 if i == j else 0.0 for i in range(k) for j in range(k)],
        "cov_med": [0.35 if i == j else 0.0 for i in range(k) for j in range(k)],
        "cov_ext": [0.35 if i == j else 0.0 for i in range(k) for j in range(k)],
        "radar_zr_factor": 1.0,
        "rls_updates": 5,
        "last_live_graded_hour": None,
    }

    captured_rls_updates: List[Dict[str, Any]] = []
    captured_weight_batches: List[List[Any]] = []

    class FakeConn:
        def __init__(self, unverified_list, rls_dict):
            self._unverified = unverified_list
            self._rls = rls_dict

        async def fetch(self, sql, *args):
            if "FROM model_accuracy_weights" in sql:
                return _make_w_rows()
            if "FROM forecast_snapshots" in sql:
                return list(self._unverified)
            return []

        async def fetchrow(self, sql, *args):
            return dict(self._rls)

        async def execute(self, sql, *args):
            if "UPDATE cell_rls_state" in sql:
                captured_rls_updates.append({"zr_factor": args[4], "rls_updates": args[5], "hour": args[6]})

        async def executemany(self, sql, batch):
            if "UPDATE model_accuracy_weights" in sql:
                captured_weight_batches.append(list(batch))

    db = DatabaseManager()
    model_fc = {
        m: [{"temp_c": 20.5, "wind_kmh": 10.0, "precip_prob": 20, "wmo_code": 1}]
        for m in models
    }

    # Run 1: obs_has_precip_gauge=False while wet -> zr_factor MUST remain 1.0; HRRR samples_verified=11 (not 12!)
    db.pool = _FakePool(FakeConn(unverified_rows, rls_state))
    await db.save_forecast_snapshots_and_verify(
        cell_id="40.71:-74.01",
        ground_truth_temp_c=20.0,
        ground_truth_wind_kmh=10.0,
        ground_truth_precip_active=True,
        model_forecasts=model_fc,
        ground_truth_precip_mmhr=0.5,
        radar_raw_mmhr=4.0,
        obs_precip_checked=True,
        obs_has_precip_gauge=False,
    )
    assert captured_rls_updates[-1]["zr_factor"] == 1.0
    hrrr_row = [r for r in captured_weight_batches[-1] if r[1] == "HRRR"][0]
    assert hrrr_row[14] == 11  # incremented once despite 2 snapshots + 0h live stream

    # Run 2: Same hour, no remaining unverified snapshots, last_live_graded_hour == now_hour -> NO weight update!
    rls_state_same_hr = dict(rls_state, last_live_graded_hour=now_hour)
    db.pool = _FakePool(FakeConn([], rls_state_same_hr))
    prev_batches = len(captured_weight_batches)
    await db.save_forecast_snapshots_and_verify(
        cell_id="40.71:-74.01",
        ground_truth_temp_c=20.0,
        ground_truth_wind_kmh=10.0,
        ground_truth_precip_active=True,
        model_forecasts=model_fc,
        ground_truth_precip_mmhr=0.5,
        radar_raw_mmhr=4.0,
        obs_precip_checked=True,
        obs_has_precip_gauge=False,
    )
    assert len(captured_weight_batches) == prev_batches

    # Run 3: obs_has_precip_gauge=True on new hour -> zr_factor calibrates downward from 1.0
    rls_state_prev_hr = dict(rls_state, last_live_graded_hour=now_hour - timedelta(hours=1))
    db.pool = _FakePool(FakeConn([], rls_state_prev_hr))
    await db.save_forecast_snapshots_and_verify(
        cell_id="40.71:-74.01",
        ground_truth_temp_c=20.0,
        ground_truth_wind_kmh=10.0,
        ground_truth_precip_active=True,
        model_forecasts=model_fc,
        ground_truth_precip_mmhr=0.5,
        radar_raw_mmhr=4.0,
        obs_precip_checked=True,
        obs_has_precip_gauge=True,
    )
    assert captured_rls_updates[-1]["zr_factor"] < 1.0


@pytest.mark.asyncio
async def test_v3_db_sea_level_backfill_handling(monkeypatch):
    """backfill_expired_snapshots handles sea-level cells (c.elevation_m IS NOT NULL, 0.0m)."""
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    expired_hr = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    executed_sql: List[str] = []

    class FakeConn:
        async def fetch(self, sql, *args):
            executed_sql.append(sql)
            if "FROM forecast_snapshots" in sql:
                return [{"id": 55, "model_name": "ECMWF", "target_hour": expired_hr, "predicted_temp_c": 14.0}]
            if "FROM station_observations" in sql:
                # Simulate sea-level cell (0.0m) receiving lapse-adjusted temp from 100m station
                return [{"obs_hour": expired_hr, "avg_temp_c": 13.0}]
            return []

        async def execute(self, sql, *args):
            executed_sql.append(sql)

    db = DatabaseManager()
    db.pool = _FakePool(FakeConn())
    graded = await db.backfill_expired_snapshots("40.71:-74.01", {})
    assert graded == 1
    obs_sql = [s for s in executed_sql if "FROM station_observations" in s][0]
    assert "c.elevation_m IS NOT NULL" in obs_sql


# ==============================================================================
# 5. STATION_SERVICE: recompute_for_elevation WITH STABILITY CONTEXT
# ==============================================================================


def test_v3_station_recompute_for_elevation_stability_context(monkeypatch):
    """
    recompute_for_elevation uses is_day, cloud_cover, and wind_kmh stability context
    to adjust lapse rate cleanly in memory.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)

    svc = HyperlocalStationService()
    svc._station_cache.clear()
    lat, lon = 40.0, -105.0
    sector = svc._sector_key(lat, lon)

    candidates = [
        {
            "station_id": "S_LOW",
            "name": "Valley",
            "network": "NWS_METAR",
            "lat": 40.01,
            "lon": -105.01,
            "dist_km": 1.4,
            "elev_m": 1500.0,
            "raw_temp_c": 10.0,
            "adj_temp_c": 10.0,
            "dewpoint_c": 2.0,
            "humidity": 55,
            "wind_kmh": 6.0,
            "gust_kmh": None,
            "wind_dir": 180,
            "pressure_hpa": 1015.0,
            "visibility_km": 16.0,
            "wx_string": None,
            "wx_condition": None,
            "wx_wmo": None,
            "precip_mmhr": 0.0,
            "has_precip_gauge": True,
            "obs_age_min": 5.0,
            "qc_passed": True,
            "qc_zscore": 0.0,
        },
        {
            "station_id": "S_MID",
            "name": "Foothills",
            "network": "CWOP_MESONET",
            "lat": 40.02,
            "lon": -105.02,
            "dist_km": 2.8,
            "elev_m": 1700.0,
            "raw_temp_c": 9.8,
            "adj_temp_c": 9.8,
            "dewpoint_c": 1.8,
            "humidity": 55,
            "wind_kmh": 6.0,
            "gust_kmh": None,
            "wind_dir": 180,
            "pressure_hpa": 1015.0,
            "visibility_km": 16.0,
            "wx_string": None,
            "wx_condition": None,
            "wx_wmo": None,
            "precip_mmhr": 0.0,
            "has_precip_gauge": False,
            "obs_age_min": 5.0,
            "qc_passed": True,
            "qc_zscore": 0.0,
        },
        {
            "station_id": "S_HIGH",
            "name": "Ridge",
            "network": "CWOP_MESONET",
            "lat": 40.03,
            "lon": -105.03,
            "dist_km": 4.2,
            "elev_m": 1900.0,
            "raw_temp_c": 9.6,
            "adj_temp_c": 9.6,
            "dewpoint_c": 1.5,
            "humidity": 55,
            "wind_kmh": 6.0,
            "gust_kmh": None,
            "wind_dir": 180,
            "pressure_hpa": 1015.0,
            "visibility_km": 16.0,
            "wx_string": None,
            "wx_condition": None,
            "wx_wmo": None,
            "precip_mmhr": 0.0,
            "has_precip_gauge": False,
            "obs_age_min": 5.0,
            "qc_passed": True,
            "qc_zscore": 0.0,
        },
    ]
    svc._station_cache[sector] = {
        "cached_at": datetime.now(timezone.utc),
        "candidates": candidates,
    }

    # Target higher than S_LOW (2000m): clear calm night prior (1.0 C/km) vs sunny daytime prior (7.2 C/km)
    res_night = svc.recompute_for_elevation(
        lat, lon, target_elev_m=2000.0, is_day=False, cloud_cover=10.0, wind_kmh=4.0
    )
    res_day = svc.recompute_for_elevation(
        lat, lon, target_elev_m=2000.0, is_day=True, cloud_cover=10.0, wind_kmh=15.0
    )
    assert res_night is not None and res_day is not None
    _, comp_night = res_night
    _, comp_day = res_day
    # Stronger daytime lapse rate cools 2000m target more than shallow nighttime inversion lapse
    assert comp_day["temperature_c"] < comp_night["temperature_c"]


# ==============================================================================
# 6. PUSH_WORKER: COMMIT-AFTER-EXPO-SUCCESS, AMBIENT TRIGGERS, SNOW/MIX TIER A
# ==============================================================================


@pytest.mark.asyncio
async def test_v3_push_worker_commit_after_expo_success_and_ambient_triggers(tmp_path, monkeypatch):
    """
    dispatched_ambient_alerts is NOT finalized on Expo 5xx/network failure (allowing retry),
    IS finalized on Expo 2xx (preventing duplicate dispatch), and emits freeze/aqi/wind alerts.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)

    worker = PushWorker()
    worker._db_path = tmp_path / "test_v3_ambient.db"
    worker._init_sqlite()

    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="dev_amb",
            expo_push_token="ExponentPushToken[ambient123]",
            lat=40.71,
            lon=-74.00,
            city="New York",
            timezone="UTC",
            notifications_enabled=True,
            dnd_enabled=False,
            precip_alerts_enabled=False,
            morning_briefing_enabled=False,
            evening_briefing_enabled=False,
            freeze_alert_enabled=True,
            aqi_alert_enabled=True,
            wind_alert_threshold_mph=30,
        )
    )

    now = datetime.now(timezone.utc)
    wx_ambient = WeatherResponse(
        current=WeatherDataModel(
            cityName="New York",
            temperature=3.0,
            feelsLike=-2.0,
            condition=WeatherCondition.CLEAR,
            tempMin=-3.0,
            tempMax=4.0,
            humidity=60,
            windSpeed=25.0,
            windGust=60.0,  # ~37.3 mph >= 30 mph threshold
            windDirection=290,
            uvIndex=1.0,
            airPressure=1012.0,
            usAqi=125,
            aqiCategory="Unhealthy for Sensitive Groups",
        ),
        hourly=[
            {
                "time": now + timedelta(hours=3),
                "temperature": -2.5,  # <= 0.0C freeze trigger
                "condition": WeatherCondition.CLEAR,
                "precipitationChance": 0,
            }
        ],
        daily=[],
    )

    # Seed weather_service cache for _lookup_cached_cell_weather
    from app.services.weather_provider import weather_service

    cell_key_wx = weather_service._cache_key(40.71, -74.00)
    fake_cache = {cell_key_wx: {"cached_at": now, "data": wx_ambient}}

    class _FailResp:
        status_code = 502
        text = "Bad Gateway"

    class _OkResp:
        status_code = 200
        text = '{"data": []}'

    sent_batches: List[List[Dict[str, Any]]] = []

    class _FakeClientFail:
        async def post(self, url, json=None, headers=None, timeout=None):
            sent_batches.append(json)
            return _FailResp()

    class _FakeClientNetworkErr:
        async def post(self, url, json=None, headers=None, timeout=None):
            raise RuntimeError("network timeout")

    class _FakeClientOk:
        async def post(self, url, json=None, headers=None, timeout=None):
            sent_batches.append(json)
            return _OkResp()

    # 1. HTTP 502 -> fails delivery; dispatched_ambient_alerts MUST stay empty
    with patch.object(weather_service, "_cache", fake_cache), \
         patch("app.services.push_worker.http_pool.get_client", return_value=_FakeClientFail()), \
         patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=None)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])):
        res_502 = await worker.evaluate_and_dispatch()
    assert res_502["ambient_dispatches"] == 0
    with worker._get_connection() as conn:
        rows = conn.execute("SELECT * FROM dispatched_ambient_alerts").fetchall()
        assert len(rows) == 0

    # 2. Network exception -> fails delivery; dispatched_ambient_alerts MUST stay empty
    with patch.object(weather_service, "_cache", fake_cache), \
         patch("app.services.push_worker.http_pool.get_client", return_value=_FakeClientNetworkErr()), \
         patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=None)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])):
        res_net = await worker.evaluate_and_dispatch()
    assert res_net["ambient_dispatches"] == 0

    # 3. HTTP 200 -> delivers freeze + aqi + wind (3 alerts) and commits ledger
    sent_batches.clear()
    with patch.object(weather_service, "_cache", fake_cache), \
         patch("app.services.push_worker.http_pool.get_client", return_value=_FakeClientOk()), \
         patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=None)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])):
        res_200 = await worker.evaluate_and_dispatch()
    assert res_200["ambient_dispatches"] == 3
    titles = {item["title"] for batch in sent_batches for item in batch}
    assert titles == {"Freeze Advisory", "Air Quality Advisory", "High Wind Alert"}
    with worker._get_connection() as conn:
        rows = conn.execute("SELECT alert_type FROM dispatched_ambient_alerts").fetchall()
        assert {r["alert_type"] for r in rows} == {"freeze", "aqi", "wind"}

    # 4. Immediate subsequent cycle -> deduplicated (0 ambient dispatches)
    with patch.object(weather_service, "_cache", fake_cache), \
         patch("app.services.push_worker.http_pool.get_client", return_value=_FakeClientOk()), \
         patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=None)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])):
        res_dup = await worker.evaluate_and_dispatch()
    assert res_dup["ambient_dispatches"] == 0


@pytest.mark.asyncio
async def test_v3_push_worker_snow_and_mix_tier_a_wording(tmp_path, monkeypatch):
    """Tier A precipitation onset emits Snow / Wintry mix wording when radarPrecipPhase is snow/sleet."""
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)

    async def _run_phase(phase: str, db_name: str) -> List[str]:
        worker = PushWorker()
        worker._db_path = tmp_path / db_name
        worker._init_sqlite()
        await worker.register_subscription(
            PushSubscriptionRegisterRequest(
                device_id=f"dev_{phase}",
                expo_push_token=f"ExponentPushToken[{phase}]",
                lat=40.71,
                lon=-74.00,
                timezone="UTC",
                notifications_enabled=True,
                dnd_enabled=False,
                precip_alerts_enabled=True,
                precip_sensitivity="any",
            )
        )
        rates = [0.0] * 61
        for m in range(12, 22):
            rates[m] = 1.5
        telem = RadarLocalTelemetry(
            inConusGrid=True,
            currentDbz=0.0,
            precipRateMmHr=0.0,
            minuteByMinuteRates=rates,
            radarPrecipPhase=phase,
        )
        bodies: List[str] = []

        class _OkClient:
            async def post(self, url, json=None, headers=None, timeout=None):
                for item in json:
                    bodies.append(item["body"])

                class _R:
                    status_code = 200
                    text = "{}"

                return _R()

        with patch("app.services.push_worker.http_pool.get_client", return_value=_OkClient()), \
             patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=telem)), \
             patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])):
            await worker.evaluate_and_dispatch()
        return bodies

    snow_bodies = await _run_phase("snow", "snow_tier_a.db")
    sleet_bodies = await _run_phase("sleet", "sleet_tier_a.db")
    assert len(snow_bodies) == 1 and snow_bodies[0].startswith("Snow starting in")
    assert len(sleet_bodies) == 1 and sleet_bodies[0].startswith("Wintry mix starting in")
