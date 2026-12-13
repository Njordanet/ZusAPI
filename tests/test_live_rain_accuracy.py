from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.models.weather import (
    HourlyForecastModel,
    NowcastPoint,
    NowcastSummary,
    RadarLocalTelemetry,
    WeatherCondition,
    WeatherDataModel,
    WeatherResponse,
)
from app.services.doppler_service import DopplerGridFrame, DopplerRadarService
from app.services.station_service import station_service
from app.services.weather_provider import WeatherProviderService


def _make_rain_box(h: int, w: int, r0: int, c0: int, half: int = 6, idx: int = 115) -> np.ndarray:
    grid = np.zeros((h, w), dtype=np.uint8)
    grid[r0 - half : r0 + half + 1, c0 - half : c0 + half + 1] = idx
    return grid


@pytest.mark.asyncio
async def test_mrms_latency_advection_shifts_approaching_rain_to_now(monkeypatch):
    """
    When live_frame.dt is 8 minutes behind wall-clock UTC and a rain band sits 8 min upstream
    along the storm motion vector, get_point_telemetry advects it onto t=0 (NOW).
    Historical fixtures (>25m old) or zero-lag frames keep lag_min=0.0.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)
    monkeypatch.setattr(settings, "mrms_dualpol_enabled", False)

    svc = DopplerRadarService()
    lat, lon = 42.28, -83.74
    f_row = (svc.LAT_MAX - lat) / svc.STEP_DEG - 0.5
    f_col = (lon - svc.LON_MIN) / svc.STEP_DEG - 0.5

    # Motion: moving east at 15 cols per 15 min (1 col/min, 0 rows/min)
    th, tw = 110, 245
    for s in range(1, 9):
        svc._cum_drow_fields[s] = np.zeros((th, tw), dtype=np.float32)
        svc._cum_dcol_fields[s] = np.full((th, tw), float(15 * s), dtype=np.float32)

    # Place rain band 8 cols west (upstream) so at t=0 + 8m lag it sits directly overhead
    r_pt = int(round(f_row))
    c_up = int(round(f_col - 8.0))
    grid = _make_rain_box(svc.GRID_H, svc.GRID_W, r_pt, c_up, half=3, idx=118)  # 26.5 dBZ

    now_utc = datetime.now(timezone.utc)
    lagged_dt = now_utc - timedelta(minutes=8)
    svc._frames = {
        "ref": DopplerGridFrame("ref", lagged_dt - timedelta(minutes=14), "-15m", -15, False, grid, 0),
        "live": DopplerGridFrame("live", lagged_dt, "LIVE", 0, False, grid, 0),
    }

    telem_lagged = await svc.get_point_telemetry(lat, lon, temp_c=9.0, dewpoint_c=8.0, precip_type="rain")
    assert telem_lagged.currentDbz >= 24.0
    assert telem_lagged.precipRateMmHr >= 0.8
    assert telem_lagged.minuteByMinuteRates[0] >= 0.8

    # With zero lag (live_frame.dt == now) or historical fixture (>25m old), overhead remains dry at t=0
    svc._frames["live"] = DopplerGridFrame("live", now_utc, "LIVE", 0, False, grid, 0)
    telem_now = await svc.get_point_telemetry(lat, lon, temp_c=9.0, dewpoint_c=8.0, precip_type="rain")
    assert telem_now.currentDbz == 0.0
    assert telem_now.minuteByMinuteRates[0] == 0.0
    assert telem_now.minuteByMinuteRates[8] >= 0.8

    old_dt = now_utc - timedelta(hours=3)
    svc._frames["live"] = DopplerGridFrame("live", old_dt, "LIVE", 0, False, grid, 0)
    telem_hist = await svc.get_point_telemetry(lat, lon, temp_c=9.0, dewpoint_c=8.0, precip_type="rain")
    assert telem_hist.currentDbz == 0.0
    assert telem_hist.minuteByMinuteRates[8] >= 0.8


@pytest.mark.asyncio
async def test_stale_dry_metar_does_not_suppress_light_rain_on_fresh_or_cached_path(monkeypatch):
    """
    A stale dry METAR (24 min old, like routine :53 KARB before SPECI) must NOT block
    20.5 dBZ (~0.65 mm/hr) Doppler rain on either cached refresh_live_doppler_on_response
    or _build_nowcast t<=12, whereas a fresh (5 min old) dry METAR still gates weak clutter.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)
    monkeypatch.setattr(settings, "glm_enabled", False)

    svc = WeatherProviderService()
    now = datetime.now(timezone.utc)

    # 1. Stale dry METAR (24m old) preserves light Doppler rain in _build_nowcast
    dop_light = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=20.5,
        precipRateMmHr=0.65,
        minuteRates60m=[0.65] * 13,
        minuteByMinuteRates=[0.65] * 61,
        minuteProbabilities60m=[0.85] * 61,
        minuteIntensityErrors60m=[0.2] * 61,
        radarPrecipPhase="stratiform_rain",
    )
    stale_dry_st = {
        "closest_distance_km": 6.2,
        "closest_obs_age_min": 24.0,
        "wx_condition": None,
        "precip_mmhr": 0.0,
    }
    fresh_dry_st = {
        "closest_distance_km": 6.2,
        "closest_obs_age_min": 5.0,
        "wx_condition": None,
        "precip_mmhr": 0.0,
    }

    nc_stale = svc._build_nowcast(
        {"minutely_15": {"time": [], "precipitation": []}},
        doppler=dop_light.model_copy(deep=True),
        station_composite=stale_dry_st,
        precip_type="rain",
    )
    assert nc_stale.points[0].precipIntensityMmHr >= 0.5
    assert "stopping" in nc_stale.summaryText.lower() or "continuing" in nc_stale.summaryText.lower()

    nc_fresh = svc._build_nowcast(
        {"minutely_15": {"time": [], "precipitation": []}},
        doppler=dop_light.model_copy(deep=True),
        station_composite=fresh_dry_st,
        precip_type="rain",
    )
    assert nc_fresh.points[0].precipIntensityMmHr < 0.3

    # 2. Cached refresh_live_doppler_on_response upgrades Overcast -> Rain at 20.5 dBZ when METAR is 24m old
    base_cur = WeatherDataModel(
        cityName="Ann Arbor",
        temperature=9.2,
        feelsLike=5.5,
        condition=WeatherCondition.OVERCAST,
        tempMin=-4.0,
        tempMax=11.0,
        humidity=56,
        windSpeed=19.6,
        windDirection=186,
        uvIndex=0.0,
        airPressure=1014.0,
        visibility=16.0,
        timestamp=now - timedelta(minutes=4),
        localStationName="KARB (Ann Arbor Muni, MI, US)",
        localStationDistanceKm=6.24,
        localStationWx=None,
        dominantModel="ECMWF + GFS Blend",
        observedWeatherCode=3,
        cloudCover=92,
        cloudCoverLow=57,
        precipType="rain",
    )
    base_hr = HourlyForecastModel(
        time=now.replace(minute=0, second=0, microsecond=0),
        temperature=9.2,
        condition=WeatherCondition.OVERCAST,
        wmoCode=3,
        precipitationChance=41,
        windSpeed=19.6,
        cloudCover=92,
    )
    cached_resp = WeatherResponse(
        current=base_cur,
        hourly=[base_hr],
        daily=[],
        modelWeights=[],
        nearbyStations=[],
        alerts=[],
        nowcast=NowcastSummary(summaryText="Clear", source="Test", points=[]),
        timezone="America/New_York",
        utcOffsetSeconds=-18000,
    )

    key = svc._cache_key(42.28, -83.74)
    svc._cache[key] = {
        "cached_at": now - timedelta(minutes=4),
        "data": cached_resp,
        "raw_m15": {"time": [], "precipitation": []},
        "station_composite": stale_dry_st,
        "radar_zr_factor": 1.0,
    }

    with patch(
        "app.services.weather_provider.doppler_service.get_point_telemetry",
        new=AsyncMock(return_value=dop_light.model_copy(deep=True)),
    ), patch(
        "app.services.weather_provider.satellite_cloud_service.query_cloud_cover",
        return_value={"cloud_cover_pct": 92},
    ):
        refreshed = await svc.refresh_live_doppler_on_response(cached_resp, 42.28, -83.74)

    assert refreshed.current.observedWeatherCode == 61
    assert refreshed.current.condition == WeatherCondition.RAIN
    assert refreshed.current.precipIntensityMmHr >= 0.5
    assert refreshed.hourly[0].wmoCode == 61


@pytest.mark.asyncio
async def test_station_service_closest_obs_age_min_computed_from_metar_list():
    """station_service.fetch_nearby_stations includes closest_obs_age_min on composite."""
    now = datetime.now(timezone.utc)
    obs_time = int((now - timedelta(minutes=24)).timestamp())
    metar_payload = [
        {
            "icaoId": "KARB",
            "name": "Ann Arbor Muni",
            "lat": 42.223,
            "lon": -83.745,
            "elev": 256.0,
            "temp": 9.4,
            "dewp": 1.1,
            "wspd": 8,
            "wdir": 190,
            "wgst": 19,
            "slp": 1014.1,
            "visib": "10+",
            "obsTime": obs_time,
            "wxString": "",
            "clouds": [{"cover": "BKN", "base": 8000}, {"cover": "BKN", "base": 11000}],
        }
    ]

    mock_metar_resp = MagicMock()
    mock_metar_resp.status_code = 200
    mock_metar_resp.json.return_value = metar_payload

    mock_nws_resp = MagicMock()
    mock_nws_resp.status_code = 404

    async def fake_get(url: str, **kwargs):
        if "aviationweather.gov" in url:
            return mock_metar_resp
        return mock_nws_resp

    mock_client = MagicMock()
    mock_client.get = AsyncMock(side_effect=fake_get)

    station_service._station_cache.clear()
    with patch("app.services.station_service.http_pool.get_client", return_value=mock_client):
        _, comp = await station_service.fetch_nearby_stations(
            42.28, -83.74, target_elev_m=275.0, persist_bg=False
        )

    assert comp is not None
    assert comp["closest_station_id"] == "KARB"
    assert 23.0 <= comp["closest_obs_age_min"] <= 25.0


@pytest.mark.asyncio
async def test_refresh_dataset_short_circuits_when_live_frame_unchanged(monkeypatch):
    """When IEM's live timestamp matches the latest in-memory frame, refresh_dataset skips PNG downloads."""
    svc = DopplerRadarService()
    live_dt = datetime(2026, 12, 13, 1, 16, 0, tzinfo=timezone.utc)
    empty = np.zeros((10, 10), dtype=np.uint8)
    frames_list = [
        DopplerGridFrame("mrms_202612130032", live_dt - timedelta(minutes=44), "-45m", -45, False, empty, 0),
        DopplerGridFrame("mrms_202612130046", live_dt - timedelta(minutes=30), "-30m", -30, False, empty, 0),
        DopplerGridFrame("mrms_202612130056", live_dt - timedelta(minutes=20), "-20m", -20, False, empty, 0),
        DopplerGridFrame("mrms_202612130106", live_dt - timedelta(minutes=10), "-10m", -10, False, empty, 0),
        DopplerGridFrame("mrms_202612130112", live_dt - timedelta(minutes=4), "-5m", -5, False, empty, 0),
        DopplerGridFrame("mrms_202612130116", live_dt, "LIVE", 0, False, empty, 0),
        DopplerGridFrame("nowcast_202612130131", live_dt + timedelta(minutes=15), "+15m", 15, True, empty, 0),
        DopplerGridFrame("nowcast_202612130146", live_dt + timedelta(minutes=30), "+30m", 30, True, empty, 0),
        DopplerGridFrame("nowcast_202612130201", live_dt + timedelta(minutes=45), "+45m", 45, True, empty, 0),
        DopplerGridFrame("nowcast_202612130216", live_dt + timedelta(minutes=60), "+1h", 60, True, empty, 0),
    ]
    svc._frames = {f.frame_id: f for f in frames_list}
    svc._last_ingested_at = datetime.now(timezone.utc) - timedelta(seconds=60)

    called_urls = []

    async def fake_get(url: str, **kwargs):
        called_urls.append(url)
        resp = MagicMock()
        if "weather-maps.json" in url:
            resp.status_code = 200
            resp.json.return_value = {"host": "https://tilecache.rainviewer.com", "radar": {"past": [], "nowcast": []}}
            return resp
        if "lcref.json" in url:
            resp.status_code = 200
            resp.json.return_value = {"meta": {"end_valid": "2026-12-13T01:16:00Z"}}
            return resp
        raise AssertionError(f"Should not download frame URL when unchanged: {url}")

    mock_client = MagicMock()
    mock_client.get = AsyncMock(side_effect=fake_get)
    monkeypatch.setattr(settings, "mrms_dualpol_enabled", False)

    with patch("app.services.doppler_service.http_pool.get_client", return_value=mock_client):
        await svc.refresh_dataset(force=False)

    assert any("lcref.json" in u for u in called_urls)
    assert not any(".png" in u for u in called_urls)


def test_weather_and_radar_point_adaptive_cdn_cache_headers():
    """
    /api/v1/weather serves short s-maxage=30 headers when precip/echoes are active
    and s-maxage=90 when dry; /api/v1/radar/point serves s-maxage=30.
    """
    now = datetime.now(timezone.utc)

    def make_resp(wet: bool) -> WeatherResponse:
        return WeatherResponse(
            current=WeatherDataModel(
                cityName="Ann Arbor",
                temperature=9.2,
                feelsLike=5.5,
                condition=WeatherCondition.RAIN if wet else WeatherCondition.CLEAR,
                tempMin=0.0,
                tempMax=10.0,
                humidity=60,
                windSpeed=15.0,
                windDirection=180,
                uvIndex=0.0,
                airPressure=1014.0,
                visibility=16.0,
                timestamp=now,
                observedWeatherCode=61 if wet else 0,
                precipIntensityMmHr=0.8 if wet else 0.0,
            ),
            hourly=[],
            daily=[],
            modelWeights=[],
            nearbyStations=[],
            alerts=[],
            nowcast=NowcastSummary(
                summaryText="Rain" if wet else "Clear",
                source="Test",
                points=[NowcastPoint(timeOffsetMinutes=0, precipProbability=80 if wet else 0, precipIntensityMmHr=0.8 if wet else 0.0)],
            ),
            dopplerTelemetry=RadarLocalTelemetry(
                inConusGrid=True,
                currentDbz=22.0 if wet else 0.0,
                precipRateMmHr=0.8 if wet else 0.0,
                minuteRates60m=[0.8 if wet else 0.0] * 13,
                minuteByMinuteRates=[0.8 if wet else 0.0] * 61,
            ),
            timezone="America/New_York",
            utcOffsetSeconds=-18000,
        )

    client = TestClient(app)

    with patch("app.api.v1.endpoints.weather.weather_service.get_forecast", new=AsyncMock(return_value=make_resp(True))):
        r_wet = client.get("/api/v1/weather?lat=42.28&lon=-83.74")
        assert r_wet.status_code == 200
        assert "s-maxage=30" in r_wet.headers["cache-control"]
        assert "max-age=30" in r_wet.headers["cdn-cache-control"]

    with patch("app.api.v1.endpoints.weather.weather_service.get_forecast", new=AsyncMock(return_value=make_resp(False))):
        r_dry = client.get("/api/v1/weather?lat=42.28&lon=-83.74")
        assert r_dry.status_code == 200
        assert "s-maxage=90" in r_dry.headers["cache-control"]
        assert "max-age=90" in r_dry.headers["cdn-cache-control"]

    pt_telem = RadarLocalTelemetry(inConusGrid=True, currentDbz=0.0, precipRateMmHr=0.0)
    with patch("app.api.v1.endpoints.radar.doppler_service.get_point_telemetry", new=AsyncMock(return_value=pt_telem)):
        r_pt = client.get("/api/v1/radar/point?lat=42.28&lon=-83.74")
        assert r_pt.status_code == 200
        assert "s-maxage=30" in r_pt.headers["cache-control"]
