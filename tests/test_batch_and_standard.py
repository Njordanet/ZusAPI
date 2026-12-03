from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.api.v1.endpoints.notifications import _compute_rain_strings, _refresh_stale_widget_entry
from app.api.v1.endpoints.standard import (
    _build_darksky_payload,
    _daily_local_date,
    _parse_iso_to_ts,
)
from app.api.v1.endpoints.weather import _apply_weather_transforms
from app.config import settings
from app.main import app
from app.models.weather import (
    DailyForecastModel,
    HourlyForecastModel,
    RadarLocalTelemetry,
    WeatherAlertModel,
    WeatherCondition,
    WeatherDataModel,
    WeatherResponse,
)


# ==============================================================================
# 1. STANDARD.PY: _parse_iso_to_ts, LOCAL-MIDNIGHT DAILY & HIGH/LOW TIMES
# ==============================================================================


def test_standard_parse_iso_to_ts_naive_local_solar_and_daily_local_date():
    """
    _parse_iso_to_ts interprets naive local sunrise/sunset timestamps using utc_offset_seconds,
    while honoring explicit Z / offsets; _daily_local_date keeps 12:00Z daily anchors.
    """
    # Naive local sunrise 06:50 in America/New_York (UTC-5 = -18000s) -> 11:50Z
    ts_ny = _parse_iso_to_ts("2026-11-24T06:50:00", default_ts=0, utc_offset_seconds=-18000)
    expected_utc = int(datetime(2026, 11, 24, 11, 50, 0, tzinfo=timezone.utc).timestamp())
    assert ts_ny == expected_utc

    # Explicit UTC timestamp ignores utc_offset_seconds
    ts_z = _parse_iso_to_ts("2026-11-24T11:50:00Z", default_ts=0, utc_offset_seconds=-18000)
    assert ts_z == expected_utc

    # _daily_local_date preserves noon-UTC daily anchor vs shifting non-noon timestamps
    tz_delta = timedelta(hours=-5)
    noon_dt = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)
    early_utc = datetime(2026, 11, 24, 2, 0, 0, tzinfo=timezone.utc)
    assert _daily_local_date(noon_dt, tz_delta).isoformat() == "2026-11-24"
    assert _daily_local_date(early_utc, tz_delta).isoformat() == "2026-11-23"


@pytest.mark.asyncio
async def test_standard_local_midnight_daily_and_high_low_times(monkeypatch):
    """
    _build_darksky_payload emits local-midnight daily timestamps and exact
    temperatureHighTime / temperatureLowTime derived from the local day's hourly points.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    tz_off = -18000  # UTC-5

    # Local Nov 24 runs from 2026-11-24 05:00Z to 2026-11-25 04:00Z
    local_midnight_utc = datetime(2026, 11, 24, 5, 0, tzinfo=timezone.utc)
    hourly_list = []
    for h_i in range(24):
        dt_h = local_midnight_utc + timedelta(hours=h_i)
        # Peak at local 14:00 (h_i=14 -> 19:00Z), Low at local 05:00 (h_i=5 -> 10:00Z)
        if h_i == 14:
            temp = 21.0
        elif h_i == 5:
            temp = 4.0
        else:
            temp = 12.0
        hourly_list.append(
            HourlyForecastModel(
                time=dt_h,
                temperature=temp,
                feelsLike=temp,
                condition=WeatherCondition.CLEAR,
                precipitationChance=0,
                windSpeed=8.0,
                windGusts=12.0,
                humidity=50,
            )
        )

    daily_list = [
        DailyForecastModel(
            date=datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc),
            condition=WeatherCondition.CLEAR,
            minTemperature=4.0,
            maxTemperature=21.0,
            precipitationChance=0,
            precipSumMm=0.0,
            sunrise="2026-11-24T06:50",
            sunset="2026-11-24T16:35",
        )
    ]
    cur = WeatherDataModel(
        cityName="New York",
        timestamp=datetime.now(timezone.utc),
        temperature=12.0,
        feelsLike=12.0,
        condition=WeatherCondition.CLEAR,
        tempMin=4.0,
        tempMax=21.0,
        humidity=50,
        windSpeed=8.0,
        windDirection=180,
        uvIndex=3.0,
        airPressure=1015.0,
    )
    resp = WeatherResponse(
        current=cur,
        hourly=hourly_list,
        daily=daily_list,
        timezone="America/New_York",
        utcOffsetSeconds=tz_off,
    )

    with patch("app.api.v1.endpoints.standard.weather_service.get_forecast", new=AsyncMock(return_value=resp)):
        ds = await _build_darksky_payload(40.7128, -74.0060, units="si")

    day0 = ds["daily"]["data"][0]
    assert day0["time"] == int(local_midnight_utc.timestamp())
    assert day0["sunriseTime"] == int(datetime(2026, 11, 24, 11, 50, tzinfo=timezone.utc).timestamp())
    assert day0["sunsetTime"] == int(datetime(2026, 11, 24, 21, 35, tzinfo=timezone.utc).timestamp())
    assert day0["temperatureHighTime"] == int((local_midnight_utc + timedelta(hours=14)).timestamp())
    assert day0["temperatureLowTime"] == int((local_midnight_utc + timedelta(hours=5)).timestamp())


# ==============================================================================
# 2. NOTIFICATIONS.PY: WEEKDAY ALIGNMENT & PHASE-AWARE _compute_rain_strings
# ==============================================================================


def test_notifications_phase_aware_compute_rain_strings():
    """
    _compute_rain_strings formats phase-aware rain/snow/wintry mix strings and uses
    the actual onset minute index (never hardcoded 28 min).
    """
    # Onset at minute 14, lasting until minute 36 (duration 22 min)
    rates_14 = [0.0] * 61
    for m in range(14, 37):
        rates_14[m] = 2.0
    short_r, start_r, stop_r = _compute_rain_strings(rates_14, precip_type="rain")
    assert short_r == "Rain in 14 min"
    assert start_r == "Rain starting in 14 min"
    assert stop_r == "Moderate rain stopping 22 min later"
    assert "28 min" not in short_r and "28 min" not in start_r

    # Snow onset at minute 42
    rates_42 = [0.0] * 61
    for m in range(42, 55):
        rates_42[m] = 1.5
    short_s, start_s, stop_s = _compute_rain_strings(rates_42, precip_type="snow")
    assert short_s == "Snow in 42 min"
    assert start_s == "Snow starting in 42 min"
    assert "Snow stopping" in stop_s

    # Sleet / wintry mix currently falling, stopping at minute 19
    rates_sleet = [0.0] * 61
    for m in range(0, 19):
        rates_sleet[m] = 1.2
    short_m, start_m, stop_m = _compute_rain_strings(rates_sleet, precip_type="sleet")
    assert short_m == "Wintry mix for 19 min"
    assert start_m == "Wintry mix currently falling"
    assert stop_m == "Stopping in 19 min"


@pytest.mark.asyncio
async def test_notifications_widget_daily_weekday_alignment():
    """
    _refresh_stale_widget_entry aligns weekday labels properly for 12:00Z daily anchors
    as well as timezone-aware non-noon dates.
    """
    # 2026-11-24 is Tuesday, 2026-11-25 is Wednesday
    now = datetime.now(timezone.utc)
    daily_list = [
        DailyForecastModel(
            date=datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc),
            condition=WeatherCondition.CLEAR,
            wmoCode=0,
            minTemperature=5.0,
            maxTemperature=15.0,
            precipitationChance=10,
        ),
        DailyForecastModel(
            date=datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc),
            condition=WeatherCondition.SNOW,
            wmoCode=73,
            minTemperature=-2.0,
            maxTemperature=2.0,
            precipitationChance=80,
        ),
        DailyForecastModel(
            # 02:00Z on Nov 27 in UTC-5 is Nov 26 (Thursday) local!
            date=datetime(2026, 11, 27, 2, 0, tzinfo=timezone.utc),
            condition=WeatherCondition.CLEAR,
            wmoCode=0,
            minTemperature=0.0,
            maxTemperature=10.0,
            precipitationChance=0,
        ),
    ]
    rates = [0.0] * 61
    for m in range(17, 30):
        rates[m] = 1.8

    wx = WeatherResponse(
        current=WeatherDataModel(
            cityName="Boston",
            timestamp=now,
            temperature=1.0,
            feelsLike=-3.0,
            condition=WeatherCondition.SNOW,
            observedWeatherCode=73,
            tempMin=-2.0,
            tempMax=4.0,
            humidity=85,
            windSpeed=16.0,
            windDirection=30,
            uvIndex=1.0,
            airPressure=1008.0,
            precipType="snow",
            isDay=True,
        ),
        hourly=[
            HourlyForecastModel(
                time=now + timedelta(hours=1),
                temperature=0.5,
                condition=WeatherCondition.SNOW,
                wmoCode=73,
                precipitationChance=80,
                windSpeed=16.0,
                isDay=True,
            )
        ],
        daily=daily_list,
        dopplerTelemetry=RadarLocalTelemetry(
            inConusGrid=True,
            currentDbz=24.0,
            precipRateMmHr=1.8,
            minuteByMinuteRates=rates,
            radarPrecipPhase="snow",
        ),
        timezone="America/New_York",
        utcOffsetSeconds=-18000,
    )

    with patch("app.api.v1.endpoints.notifications.weather_service.get_forecast", new=AsyncMock(return_value=wx)):
        payload = await _refresh_stale_widget_entry(
            {"latitude": 42.36, "longitude": -71.06, "unitSymbol": "F", "locationName": "Boston"}
        )

    assert [d["dayLabel"] for d in payload["dailyItems"]] == ["TODAY", "WED", "THU"]
    assert payload["shortRainLabel"] == "Snow in 17 min"


# ==============================================================================
# 3. WEATHER.PY: wetBulbTemperature US CONVERSION & POST /api/v1/weather/batch
# ==============================================================================


def test_weather_wet_bulb_us_fahrenheit_conversion():
    """_apply_weather_transforms converts current & hourly wetBulbTemperature to °F when units='us'."""
    now = datetime.now(timezone.utc)
    cur = WeatherDataModel(
        cityName="Chicago",
        temperature=5.0,
        feelsLike=2.0,
        condition=WeatherCondition.CLEAR,
        tempMin=0.0,
        tempMax=10.0,
        humidity=50,
        windSpeed=10.0,
        windDirection=270,
        uvIndex=2.0,
        airPressure=1015.0,
        wetBulbTemperature=0.0,
    )
    h0 = HourlyForecastModel(
        time=now,
        temperature=-10.0,
        condition=WeatherCondition.SNOW,
        precipitationChance=60,
        windSpeed=15.0,
        wetBulbTemperature=-17.7778,  # 0.0°F exact
    )
    resp = WeatherResponse(current=cur, hourly=[h0], daily=[])
    us_resp = _apply_weather_transforms(resp, units="us", exclude=None, hours=None)
    assert us_resp.current.wetBulbTemperature == 32.0
    assert us_resp.hourly[0].wetBulbTemperature == 0.0


def test_weather_batch_endpoint_multi_city_cards():
    """POST /api/v1/weather/batch returns compact converted cards for multiple cities and handles empty input."""
    client = TestClient(app)

    # Empty batch short-circuits cleanly
    empty_res = client.post("/api/v1/weather/batch", json={"locations": [], "units": "us"})
    assert empty_res.status_code == 200
    assert empty_res.json()["items"] == []

    now = datetime.now(timezone.utc)

    async def _fake_get_forecast(latitude: float, longitude: float, city_name: str = "Unknown Location"):
        is_nyc = latitude > 35.0
        temp_c = 0.0 if is_nyc else 20.0
        return WeatherResponse(
            current=WeatherDataModel(
                cityName=city_name,
                temperature=temp_c,
                feelsLike=temp_c,
                condition=WeatherCondition.SNOW if is_nyc else WeatherCondition.CLEAR,
                observedWeatherCode=71 if is_nyc else 0,
                isDay=True,
                tempMin=temp_c - 2.0,
                tempMax=temp_c + 3.0,
                humidity=70,
                windSpeed=16.0,
                windDirection=180,
                uvIndex=2.0,
                airPressure=1013.0,
                precipIntensityMmHr=1.2 if is_nyc else 0.0,
                precipType="snow" if is_nyc else None,
                nowcastSummary="Light snow" if is_nyc else "Clear skies",
            ),
            hourly=[
                HourlyForecastModel(
                    time=now,
                    temperature=temp_c,
                    condition=WeatherCondition.SNOW if is_nyc else WeatherCondition.CLEAR,
                    wmoCode=71 if is_nyc else 0,
                    precipitationChance=70 if is_nyc else 0,
                )
            ],
            daily=[],
            alerts=(
                [
                    WeatherAlertModel(
                        id="a1",
                        event="Winter Weather Advisory",
                        headline="Snow expected",
                        severity="Moderate",
                        urgency="Expected",
                    )
                ]
                if is_nyc
                else []
            ),
            timezone="America/New_York" if is_nyc else "America/Los_Angeles",
            utcOffsetSeconds=-18000 if is_nyc else -28800,
        )

    with patch("app.api.v1.endpoints.weather.weather_service.get_forecast", side_effect=_fake_get_forecast):
        res = client.post(
            "/api/v1/weather/batch",
            json={
                "units": "us",
                "locations": [
                    {"id": "nyc", "lat": 40.71, "lon": -74.00, "city": "New York"},
                    {"id": "mia", "lat": 25.76, "lon": -80.19, "city": "Miami"},
                ],
            },
        )

    assert res.status_code == 200
    items = res.json()["items"]
    assert len(items) == 2
    assert items[0]["id"] == "nyc"
    assert items[0]["temperature"] == 32.0
    assert items[0]["wmoCode"] == 71
    assert items[0]["precipType"] == "snow"
    assert items[0]["alertsCount"] == 1
    assert items[1]["id"] == "mia"
    assert items[1]["temperature"] == 68.0
    assert items[1]["alertsCount"] == 0


# ==============================================================================
# 4. ACCURACY.PY: GET /api/v1/accuracy/report ADMIN KEY AUTH & REPORT
# ==============================================================================


def test_accuracy_report_auth_and_success(monkeypatch):
    """
    GET /api/v1/accuracy/report enforces X-Zus-Admin-Key (503 when unconfigured,
    401 when missing/invalid, 200 with valid key and mocked DB report).
    """
    client = TestClient(app)

    # 1. Unconfigured admin key -> 503
    monkeypatch.setattr(settings, "zus_admin_api_key", "")
    r_unconf = client.get("/api/v1/accuracy/report")
    assert r_unconf.status_code == 503

    # 2. Configured key: missing or wrong header -> 401
    monkeypatch.setattr(settings, "zus_admin_api_key", "super-secret-zus-admin")
    r_no_hdr = client.get("/api/v1/accuracy/report")
    assert r_no_hdr.status_code == 401

    r_bad_hdr = client.get("/api/v1/accuracy/report", headers={"X-Zus-Admin-Key": "wrong-key"})
    assert r_bad_hdr.status_code == 401

    # 3. Valid key -> 200 returning mocked DB report
    fake_report = {
        "windowDays": 14,
        "zusAccuracyV3": True,
        "byHorizon": {"short": [{"model_name": "HRRR", "mae_c": 0.72}], "med": [], "ext": []},
        "radarNowcast": [{"lead_minutes": 15, "csi": 0.68}],
    }
    mock_report = AsyncMock(return_value=fake_report)
    with patch("app.api.v1.endpoints.accuracy.db_manager.get_accuracy_report", mock_report):
        r_ok = client.get(
            "/api/v1/accuracy/report?days=7",
            headers={"X-Zus-Admin-Key": "super-secret-zus-admin"},
        )

    assert r_ok.status_code == 200
    assert r_ok.json() == fake_report
    mock_report.assert_awaited_once_with(days=7)
