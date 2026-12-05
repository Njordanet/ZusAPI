from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models.weather import RadarLocalTelemetry, WeatherCondition
from app.services.weather_provider import (
    WeatherProviderService,
    _estimate_solar_uv,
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
