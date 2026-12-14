from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from app.models.weather import RadarLocalTelemetry, WeatherCondition
from app.services.doppler_service import DopplerGridFrame, DopplerRadarService
from app.services.station_service import is_trace_metar_wx, parse_metar_wx
from app.services.weather_provider import (
    WeatherProviderService,
    _estimate_solar_uv,
    _is_station_wx_confirmed_for_point,
    _nws_short_forecast_to_wmo,
    _reconcile_dry_radar_wmo,
)


def test_nws_short_forecast_to_wmo_handles_tentative_showers():
    assert _nws_short_forecast_to_wmo("Slight Chance Rain Showers", pop_pct=15) == 2
    assert _nws_short_forecast_to_wmo("Isolated Showers", pop_pct=20) == 2
    assert _nws_short_forecast_to_wmo("Partly Sunny then Slight Chance Showers", pop_pct=15) == 2
    assert _nws_short_forecast_to_wmo("Rain", pop_pct=70) == 61
    assert _nws_short_forecast_to_wmo("Thunderstorms Likely", pop_pct=65) == 95
    assert _nws_short_forecast_to_wmo("Sunny") == 0


def test_estimate_solar_uv_day_and_night_islamorada():
    midday_uv = _estimate_solar_uv(
        24.92,
        -80.63,
        datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc),
        10.0,
    )
    night_uv = _estimate_solar_uv(
        24.92,
        -80.63,
        datetime(2026, 12, 6, 5, 0, tzinfo=timezone.utc),
        10.0,
    )
    assert midday_uv >= 4.0
    assert night_uv == 0.0


def test_reconcile_dry_radar_wmo_clears_false_rain_and_keeps_real_rain():
    dry_doppler = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteRates60m=[0.0] * 61,
        minuteByMinuteRates=[0.0] * 61,
    )
    wet_doppler = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=30.0,
        precipRateMmHr=1.8,
        minuteRates60m=[1.8] * 61,
        minuteByMinuteRates=[1.8] * 61,
    )

    code_dry, cond_dry = _reconcile_dry_radar_wmo(
        wmo_code=61,
        doppler_telemetry=dry_doppler,
        station_composite=None,
        precip_intensity_mmhr=0.0,
        cloud_cover=90.0,
        is_nws_fallback=True,
    )
    assert code_dry == 2
    assert cond_dry == WeatherCondition.PARTLY_CLOUDY

    code_station, cond_station = _reconcile_dry_radar_wmo(
        wmo_code=61,
        doppler_telemetry=dry_doppler,
        station_composite={"wx_condition": WeatherCondition.RAIN},
        precip_intensity_mmhr=0.0,
        cloud_cover=90.0,
        is_nws_fallback=False,
    )
    assert code_station == 61
    assert cond_station == WeatherCondition.RAIN

    code_radar, cond_radar = _reconcile_dry_radar_wmo(
        wmo_code=61,
        doppler_telemetry=wet_doppler,
        station_composite=None,
        precip_intensity_mmhr=1.8,
        cloud_cover=90.0,
        is_nws_fallback=False,
    )
    assert code_radar == 61
    assert cond_radar == WeatherCondition.RAIN


@pytest.mark.asyncio
async def test_nws_fallback_no_pop_inflation_solar_uv_and_404_land_nudge():
    svc = WeatherProviderService()
    now = datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc)

    def make_resp(status_code: int, payload: dict):
        resp = MagicMock()
        resp.status_code = status_code
        resp.headers = {}
        resp.json.return_value = payload
        if status_code >= 400:
            resp.raise_for_status.side_effect = RuntimeError(f"HTTP {status_code}")
        else:
            resp.raise_for_status.return_value = None
        return resp

    points_calls = []

    async def fake_get(url: str, **kwargs):
        if "/points/" in url:
            points_calls.append(url)
            if len(points_calls) == 1:
                return make_resp(404, {})
            return make_resp(
                200,
                {
                    "properties": {
                        "forecastHourly": "https://api.weather.gov/gridpoints/KEY/106,69/forecast/hourly",
                        "forecast": "https://api.weather.gov/gridpoints/KEY/106,69/forecast",
                        "timeZone": "America/New_York",
                    }
                },
            )
        if url.endswith("/forecast/hourly"):
            return make_resp(
                200,
                {
                    "properties": {
                        "elevation": {"value": 1.0},
                        "periods": [
                            {
                                "startTime": "2026-12-05T14:00:00-05:00",
                                "temperature": 80,
                                "temperatureUnit": "F",
                                "probabilityOfPrecipitation": {"value": 10},
                                "dewpoint": {"value": 21.0},
                                "relativeHumidity": {"value": 72},
                                "windSpeed": "10 mph",
                                "windDirection": "E",
                                "shortForecast": "Slight Chance Rain Showers",
                                "isDaytime": True,
                            },
                            {
                                "startTime": "2026-12-05T15:00:00-05:00",
                                "temperature": 80,
                                "temperatureUnit": "F",
                                "probabilityOfPrecipitation": {"value": 15},
                                "dewpoint": {"value": 21.0},
                                "relativeHumidity": {"value": 72},
                                "windSpeed": "10 mph",
                                "windDirection": "E",
                                "shortForecast": "Isolated Showers",
                                "isDaytime": True,
                            },
                        ],
                    }
                },
            )
        if url.endswith("/forecast"):
            return make_resp(
                200,
                {
                    "properties": {
                        "periods": [
                            {
                                "startTime": "2026-12-05T12:00:00-05:00",
                                "temperature": 80,
                                "temperatureUnit": "F",
                                "probabilityOfPrecipitation": {"value": 10},
                                "windSpeed": "10 mph",
                                "shortForecast": "Partly Sunny",
                            }
                        ]
                    }
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    client = MagicMock()
    client.get = AsyncMock(side_effect=fake_get)

    dry_doppler = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteRates60m=[0.0] * 61,
        minuteByMinuteRates=[0.0] * 61,
    )

    with patch("app.services.weather_provider.doppler_service.get_point_telemetry", new=AsyncMock(return_value=dry_doppler)), \
         patch("app.services.weather_provider.db_manager.get_cell_rls_metadata", new=AsyncMock(return_value={})):
        wx = await svc._fetch_nws_fallback_forecast(
            client=client,
            key="24.95:-80.65",
            latitude=24.95,
            longitude=-80.65,
            city_name="Upper Keys",
            cell_id="25.0:-80.7",
            now=now,
            tz_name="America/New_York",
            utc_offset_sec=-18000,
            nearby_stations=[],
            station_composite=None,
            active_alerts=[],
            us_aqi=33,
            pm25_val=6.5,
            ozone_val=293.0,
            tree_pollen_val=None,
            grass_pollen_val=None,
            weed_pollen_val=None,
        )

    assert len(points_calls) == 2
    assert wx.hourly[0].precipitationChance == 10
    assert wx.hourly[0].precipMm == 0.0
    assert wx.hourly[0].wmoCode == 2
    assert wx.hourly[0].uvIndex != 2.0
    assert wx.hourly[0].uvIndex >= 4.0
    assert wx.current.observedWeatherCode == 2
    assert wx.current.condition == WeatherCondition.PARTLY_CLOUDY


@pytest.mark.asyncio
async def test_open_meteo_429_triggers_cooldown_and_short_circuits():
    svc = WeatherProviderService()
    assert svc.is_open_meteo_cooling_down() is False

    resp_429 = MagicMock()
    resp_429.status_code = 429
    resp_429.headers = {"Retry-After": "120"}
    resp_429.raise_for_status.side_effect = RuntimeError("429 Too Many Requests")

    resp_200 = MagicMock()
    resp_200.status_code = 200
    resp_200.headers = {}
    resp_200.raise_for_status.return_value = None
    resp_200.json.return_value = {}

    client = MagicMock()
    client.get = AsyncMock(side_effect=[resp_429, resp_200])

    with pytest.raises(RuntimeError):
        await svc._fetch_open_meteo_ensemble(client, 24.92, -80.63)

    assert svc.is_open_meteo_cooling_down() is True
    with pytest.raises(RuntimeError, match="cooldown"):
        await svc._fetch_open_meteo_ensemble(client, 24.92, -80.63)
    assert client.get.await_count == 2


@pytest.mark.asyncio
async def test_refresh_cached_fallback_expires_stale_degraded_nws_after_30m():
    from datetime import timedelta
    from app.models.weather import (
        HourlyForecastModel,
        ModelWeightDetail,
        NowcastSummary,
        WeatherDataModel,
        WeatherResponse,
    )

    svc = WeatherProviderService()
    now = datetime(2026, 12, 5, 19, 30, tzinfo=timezone.utc)

    base_cur = WeatherDataModel(
        cityName="Upper Keys",
        temperature=29.0,
        feelsLike=34.0,
        condition=WeatherCondition.RAIN,
        tempMin=26.0,
        tempMax=30.0,
        humidity=80,
        windSpeed=16.0,
        windDirection=90,
        uvIndex=2.0,
        airPressure=1016.0,
        visibility=16.0,
        timestamp=now - timedelta(minutes=45),
        dominantModel="Regional Consensus",
        observedWeatherCode=61,
    )
    base_hr = HourlyForecastModel(
        time=now.replace(minute=0, second=0, microsecond=0),
        temperature=29.0,
        condition=WeatherCondition.RAIN,
        wmoCode=61,
        precipitationChance=30,
        windSpeed=16.0,
    )
    degraded_resp = WeatherResponse(
        current=base_cur,
        hourly=[base_hr],
        daily=[],
        modelWeights=[],
        nearbyStations=[],
        alerts=[],
        nowcast=NowcastSummary(summaryText="Dry", source="Test", points=[]),
        timezone="America/New_York",
        utcOffsetSeconds=-18000,
    )

    svc._cache["24.86:-80.74"] = {
        "cached_at": now - timedelta(minutes=45),
        "data": degraded_resp,
    }
    res = await svc._refresh_cached_fallback(
        key="24.86:-80.74",
        latitude=24.86,
        longitude=-80.74,
        city_name="Upper Keys",
        cell_id="24.9:-80.7",
        now=now,
        station_composite=None,
        nearby_stations=[],
        active_alerts=[],
        us_aqi=30,
        pm25_val=5.0,
        ozone_val=290.0,
        tree_pollen_val=None,
        grass_pollen_val=None,
        weed_pollen_val=None,
    )
    assert res is None

    # A true multi-model cached entry at 45m old is still refreshed and returned
    multi_resp = degraded_resp.model_copy(
        update={
            "current": base_cur.model_copy(update={"dominantModel": "HRRR + ECMWF Blend"}),
            "modelWeights": [
                ModelWeightDetail(
                    modelName="HRRR",
                    weight=0.5,
                    maeCelsius=0.8,
                    biasCelsius=0.1,
                    accuracyPercent=92.0,
                    samplesVerified=25,
                )
            ],
        }
    )
    svc._cache["24.86:-80.74"] = {
        "cached_at": now - timedelta(minutes=45),
        "data": multi_resp,
    }
    with patch("app.services.weather_provider.doppler_service.get_point_telemetry", new=AsyncMock(return_value=None)), \
         patch("app.services.weather_provider.db_manager.get_cell_rls_metadata", new=AsyncMock(return_value={})):
        res_multi = await svc._refresh_cached_fallback(
            key="24.86:-80.74",
            latitude=24.86,
            longitude=-80.74,
            city_name="Upper Keys",
            cell_id="24.9:-80.7",
            now=now,
            station_composite=None,
            nearby_stations=[],
            active_alerts=[],
            us_aqi=30,
            pm25_val=5.0,
            ozone_val=290.0,
            tree_pollen_val=None,
            grass_pollen_val=None,
            weed_pollen_val=None,
        )
    assert res_multi is not None
    assert res_multi.cached is True


@pytest.mark.asyncio
async def test_nws_fallback_recovers_when_forecast_hourly_returns_404():
    svc = WeatherProviderService()
    now = datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc)

    def make_resp(status_code: int, payload: dict):
        resp = MagicMock()
        resp.status_code = status_code
        resp.headers = {}
        resp.json.return_value = payload
        resp.raise_for_status.return_value = None
        return resp

    hourly_calls = []

    async def fake_get(url: str, **kwargs):
        if "/points/24.9879,-80.5161" in url:
            return make_resp(
                200,
                {
                    "properties": {
                        "forecastHourly": "https://api.weather.gov/gridpoints/KEY/110,72/forecast/hourly",
                        "forecast": "https://api.weather.gov/gridpoints/KEY/110,72/forecast",
                        "timeZone": "America/New_York",
                    }
                },
            )
        if "/points/" in url:
            return make_resp(
                200,
                {
                    "properties": {
                        "forecastHourly": "https://api.weather.gov/gridpoints/KEY/109,72/forecast/hourly",
                        "forecast": "https://api.weather.gov/gridpoints/KEY/109,72/forecast",
                        "timeZone": "America/New_York",
                    }
                },
            )
        if "KEY/110,72/forecast/hourly" in url:
            hourly_calls.append(url)
            return make_resp(404, {})
        if "KEY/109,72/forecast/hourly" in url:
            hourly_calls.append(url)
            return make_resp(
                200,
                {
                    "properties": {
                        "elevation": {"value": 1.0},
                        "periods": [
                            {
                                "startTime": "2026-12-05T14:00:00-05:00",
                                "temperature": 81,
                                "temperatureUnit": "F",
                                "probabilityOfPrecipitation": {"value": 5},
                                "dewpoint": {"value": 21.0},
                                "relativeHumidity": {"value": 72},
                                "windSpeed": "10 mph",
                                "windDirection": "E",
                                "shortForecast": "Sunny",
                                "isDaytime": True,
                            }
                        ],
                    }
                },
            )
        if url.endswith("/forecast"):
            return make_resp(200, {"properties": {"periods": []}})
        raise AssertionError(f"Unexpected URL: {url}")

    client = MagicMock()
    client.get = AsyncMock(side_effect=fake_get)
    with patch("app.services.weather_provider.doppler_service.get_point_telemetry", new=AsyncMock(return_value=None)), \
         patch("app.services.weather_provider.db_manager.get_cell_rls_metadata", new=AsyncMock(return_value={})):
        wx = await svc._fetch_nws_fallback_forecast(
            client=client,
            key="24.99:-80.52",
            latitude=24.9879,
            longitude=-80.5161,
            city_name="Upper Keys",
            cell_id="25.0:-80.5",
            now=now,
            tz_name="America/New_York",
            utc_offset_sec=-18000,
            nearby_stations=[],
            station_composite=None,
            active_alerts=[],
            us_aqi=30,
            pm25_val=5.0,
            ozone_val=290.0,
            tree_pollen_val=None,
            grass_pollen_val=None,
            weed_pollen_val=None,
        )

    assert len(hourly_calls) == 2
    assert wx.current.condition == WeatherCondition.CLEAR
    assert wx.hourly[0].precipitationChance == 5


def test_parse_metar_wx_handles_aviationweather_trace_0005_and_fmh1_visibility():
    # KARB: AviationWeather 0.005 trace sentinel with 12.9 km vis, maintenance flag, wide dp_spread
    assert (
        is_trace_metar_wx(
            "-SN",
            visibility_km=12.9,
            gauge_zero=True,
            maintenance_flag=True,
            dp_spread_c=6.1,
        )
        is True
    )
    assert parse_metar_wx(
        "-SN",
        0.005,
        visibility_km=12.9,
        gauge_zero=True,
        maintenance_flag=True,
        dp_spread_c=6.1,
    ) == (WeatherCondition.SNOW, 71, 0.05)

    # KYIP: real light snow with trace gauge and low visibility (2.4 km)
    assert (
        is_trace_metar_wx(
            "-SN BR",
            visibility_km=2.4,
            gauge_zero=True,
            dp_spread_c=1.2,
        )
        is False
    )
    assert parse_metar_wx(
        "-SN BR",
        0.005,
        visibility_km=2.4,
        gauge_zero=True,
        dp_spread_c=1.2,
    ) == (WeatherCondition.SNOW, 71, 0.8)

    # KDTW: measurable 0.01 in light snow with 6.4 km visibility -> 0.45 mm/hr vis floor
    assert (
        is_trace_metar_wx(
            "-SN BR",
            visibility_km=6.4,
            gauge_zero=False,
            dp_spread_c=0.6,
        )
        is False
    )
    assert parse_metar_wx(
        "-SN BR",
        0.01,
        visibility_km=6.4,
        gauge_zero=False,
        dp_spread_c=0.6,
    ) == (WeatherCondition.SNOW, 71, 0.45)


def test_station_wx_confirmation_balances_sharp_edges_and_shallow_subbeam_snow():
    dry_band_nearby = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        maxDbzNearby=28.5,
        nearestEchoKm=5.4,
        precipRateMmHr=0.0,
        minuteRates60m=[0.0] * 13,
        minuteByMinuteRates=[0.0] * 61,
    )

    # Rejects KARB at 6.72 km (48103) when radar sees nearby band (> 4.5 km)
    assert (
        _is_station_wx_confirmed_for_point(
            {
                "wx_condition": WeatherCondition.SNOW,
                "wx_station_dist_km": 6.72,
                "wx_is_trace": False,
                "wx_gauge_zero": False,
                "wx_visibility_km": 6.4,
                "wx_dp_spread_c": 1.0,
            },
            dry_band_nearby,
        )
        is False
    )

    # Rejects Dexter at 17.65 km (> 15.0 km) even without nearby radar band
    dry_no_band = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        maxDbzNearby=0.0,
        nearestEchoKm=None,
        precipRateMmHr=0.0,
        minuteRates60m=[0.0] * 13,
        minuteByMinuteRates=[0.0] * 61,
    )
    assert (
        _is_station_wx_confirmed_for_point(
            {
                "wx_condition": WeatherCondition.SNOW,
                "wx_station_dist_km": 17.65,
                "wx_is_trace": False,
                "wx_gauge_zero": False,
                "wx_visibility_km": 4.0,
                "wx_dp_spread_c": 1.0,
            },
            dry_no_band,
        )
        is False
    )

    # Rejects 0.52 km trace report
    assert (
        _is_station_wx_confirmed_for_point(
            {
                "wx_condition": WeatherCondition.SNOW,
                "wx_station_dist_km": 0.52,
                "wx_is_trace": True,
                "wx_gauge_zero": True,
                "wx_visibility_km": 12.9,
                "wx_dp_spread_c": 6.1,
            },
            dry_band_nearby,
        )
        is False
    )

    # Preserves KDTW (2.78 km, vis=6.4 km, gauge_zero=False, dp_spread=0.6, nearestEchoKm=2.2)
    dry_kdtw_radar = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        maxDbzNearby=28.5,
        nearestEchoKm=2.2,
        precipRateMmHr=0.0,
        minuteRates60m=[0.0] * 13,
        minuteByMinuteRates=[0.0] * 61,
    )
    assert (
        _is_station_wx_confirmed_for_point(
            {
                "wx_condition": WeatherCondition.SNOW,
                "wx_station_dist_km": 2.78,
                "wx_is_trace": False,
                "wx_gauge_zero": False,
                "wx_visibility_km": 6.4,
                "wx_dp_spread_c": 0.6,
            },
            dry_kdtw_radar,
        )
        is True
    )

    # Preserves genuine shallow sub-beam snow (8.0 km, vis=2.4 km, gauge_zero=True, dp_spread=1.0, no radar band)
    assert (
        _is_station_wx_confirmed_for_point(
            {
                "wx_condition": WeatherCondition.SNOW,
                "wx_station_dist_km": 8.0,
                "wx_is_trace": False,
                "wx_gauge_zero": True,
                "wx_visibility_km": 2.4,
                "wx_dp_spread_c": 1.0,
            },
            dry_no_band,
        )
        is True
    )

    # Preserves synthetic dicts with only wx_condition
    assert (
        _is_station_wx_confirmed_for_point(
            {"wx_condition": WeatherCondition.RAIN},
            dry_band_nearby,
        )
        is True
    )


def test_build_nowcast_blocks_unconfirmed_station_and_zero_prob_nwp_leakage():
    svc = WeatherProviderService()
    now_utc = datetime.now(timezone.utc)
    m15_times = [
        (now_utc + timedelta(minutes=15 * i)).strftime("%Y-%m-%dT%H:%M")
        for i in range(6)
    ]
    raw_data = {
        "minutely_15": {
            "time": m15_times,
            "precipitation": [0.375] * 6,  # 0.375 mm/15m = 1.5 mm/hr
        }
    }

    dry_doppler = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        maxDbzNearby=28.5,
        nearestEchoKm=5.4,
        precipRateMmHr=0.0,
        stormMotionCompass="ENE",
        minuteRates60m=[0.0] * 13,
        minuteByMinuteRates=[0.0] * 61,
        minuteProbabilities60m=[0.0] * 61,
        minutePrecipTypes60m=["none"] * 61,
    )
    karb_station = {
        "wx_condition": WeatherCondition.SNOW,
        "wx_wmo": 71,
        "precip_mmhr": 0.8,
        "wx_station_dist_km": 6.72,
        "wx_is_trace": True,
        "wx_maintenance_flag": True,
        "wx_gauge_zero": True,
        "wx_visibility_km": 12.9,
        "wx_dp_spread_c": 6.1,
    }

    summary = svc._build_nowcast(
        raw_data=raw_data,
        doppler=dry_doppler,
        station_composite=karb_station,
        precip_type="snow",
    )
    assert all(r == 0.0 for r in dry_doppler.minuteByMinuteRates)
    assert "Dry overhead" in summary.summaryText
    assert dry_doppler.currentDbz == 0.0

    reconciled_wmo, reconciled_cond = _reconcile_dry_radar_wmo(
        wmo_code=71,
        doppler_telemetry=dry_doppler,
        station_composite=karb_station,
        precip_intensity_mmhr=0.0,
        cloud_cover=90.0,
        is_nws_fallback=False,
    )
    assert reconciled_wmo == 3
    assert reconciled_cond == WeatherCondition.OVERCAST

    # Approaching real band: t=0..8 dry, t=15..60 wet 85% / 1.5 mm/hr / snow
    rates_61 = [0.0] * 15 + [1.5] * 46
    probs_61 = [0.0] * 15 + [0.85] * 46
    types_61 = ["none"] * 15 + ["snow"] * 46
    approaching_doppler = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        maxDbzNearby=28.5,
        nearestEchoKm=8.0,
        precipRateMmHr=0.0,
        stormMotionCompass="ENE",
        minuteRates60m=[rates_61[t] for t in range(0, 61, 5)],
        minuteByMinuteRates=rates_61,
        minuteProbabilities60m=probs_61,
        minutePrecipTypes60m=types_61,
    )
    approaching_summary = svc._build_nowcast(
        raw_data=raw_data,
        doppler=approaching_doppler,
        station_composite=None,
        precip_type="snow",
    )
    assert approaching_doppler.minuteByMinuteRates[0] == 0.0
    assert all(r > 0.0 for r in approaching_doppler.minuteByMinuteRates[15:])
    assert "starting in" in approaching_summary.summaryText.lower()


@pytest.mark.asyncio
async def test_doppler_snow_virga_caps_boost_without_slashing_real_snow():
    svc = DopplerRadarService()
    grid = np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8)
    lat, lon = 42.28, -83.74
    row = int(round((svc.LAT_MAX - lat) / svc.STEP_DEG - 0.5))
    col = int(round((lon - svc.LON_MIN) / svc.STEP_DEG - 0.5))
    grid[max(0, row - 3) : min(svc.GRID_H, row + 4), max(0, col - 3) : min(svc.GRID_W, col + 4)] = 115

    svc._frames["live"] = DopplerGridFrame(
        frame_id="live",
        dt=datetime.now(timezone.utc),
        label="Live",
        offset_minutes=0,
        is_future=False,
        grid=grid,
        raw_bytes=grid.nbytes,
    )

    res = await svc.get_point_telemetry(
        lat=lat,
        lon=lon,
        temp_c=2.1,
        dewpoint_c=-2.8,
        station_wet=False,
        radar_zr_factor=1.226,
        precip_type="snow",
    )
    assert res.virgaFactor == 1.0
