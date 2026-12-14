import pytest
import sqlite3
import time
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo
from fastapi.testclient import TestClient

from app.main import app
from app.models.notifications import (
    PushSubscriptionRegisterRequest,
    PushSubscriptionResponse,
)
from app.models.weather import (
    WeatherAlertModel,
    RadarLocalTelemetry,
    WeatherResponse,
    WeatherDataModel,
    DailyForecastModel,
    WeatherCondition,
)
from app.services.push_worker import (
    PushWorker,
    quantize_cell,
    is_in_dnd_window,
    push_worker,
)


def test_spatial_cell_quantization():
    """
    Verifies 0.05° (~5km) spatial cell quantization formula:
    cell_lat = round(lat * 20) / 20
    cell_lon = round(lon * 20) / 20
    """
    # NYC Coordinates
    lat, lon = 40.7128, -74.0060
    c_lat, c_lon = quantize_cell(lat, lon)
    assert c_lat == 40.7
    assert c_lon == -74.0

    # Slight shift within same ~5km cell
    lat2, lon2 = 40.7140, -74.0080
    c_lat2, c_lon2 = quantize_cell(lat2, lon2)
    assert (c_lat2, c_lon2) == (c_lat, c_lon)

    # Coords stepping into next cell (0.05° higher)
    lat3 = 40.7350
    c_lat3, _ = quantize_cell(lat3, lon)
    assert c_lat3 == 40.75


def test_dnd_window_logic():
    """
    Verifies exact-minute local time evaluation and overnight wrap-around windows.
    """
    # 1. Overnight wrap-around window: 22:15 -> 06:45 in America/New_York
    tz_ny = "America/New_York"
    ny_tz_obj = ZoneInfo(tz_ny)

    # 22:14 local NY time (1 minute BEFORE DND begins)
    dt_before = datetime(2026, 11, 9, 22, 14, tzinfo=ny_tz_obj).astimezone(timezone.utc)
    assert not is_in_dnd_window(dt_before, tz_ny, "22:15", "06:45")

    # 22:15 local NY time (Exact minute DND begins)
    dt_start = datetime(2026, 11, 9, 22, 15, tzinfo=ny_tz_obj).astimezone(timezone.utc)
    assert is_in_dnd_window(dt_start, tz_ny, "22:15", "06:45")

    # 02:30 local NY time (Middle of night)
    dt_night = datetime(2026, 11, 10, 2, 30, tzinfo=ny_tz_obj).astimezone(timezone.utc)
    assert is_in_dnd_window(dt_night, tz_ny, "22:15", "06:45")

    # 06:44 local NY time (1 minute BEFORE DND ends)
    dt_end_minus1 = datetime(2026, 11, 10, 6, 44, tzinfo=ny_tz_obj).astimezone(timezone.utc)
    assert is_in_dnd_window(dt_end_minus1, tz_ny, "22:15", "06:45")

    # 06:45 local NY time (Exact minute DND ends)
    dt_end = datetime(2026, 11, 10, 6, 45, tzinfo=ny_tz_obj).astimezone(timezone.utc)
    assert not is_in_dnd_window(dt_end, tz_ny, "22:15", "06:45")

    # 14:00 local NY time (Afternoon, clear)
    dt_afternoon = datetime(2026, 11, 10, 14, 0, tzinfo=ny_tz_obj).astimezone(timezone.utc)
    assert not is_in_dnd_window(dt_afternoon, tz_ny, "22:15", "06:45")

    # 2. Same-day window: 13:00 -> 15:30
    dt_1305 = datetime(2026, 11, 10, 13, 5, tzinfo=ny_tz_obj).astimezone(timezone.utc)
    assert is_in_dnd_window(dt_1305, tz_ny, "13:00", "15:30")

    dt_1600 = datetime(2026, 11, 10, 16, 0, tzinfo=ny_tz_obj).astimezone(timezone.utc)
    assert not is_in_dnd_window(dt_1600, tz_ny, "13:00", "15:30")


@pytest.mark.asyncio
async def test_subscription_registration_and_update(tmp_path):
    """
    Tests subscription registration, coordinate quantization, in-place update (no location trail),
    and unregistering.
    """
    worker = PushWorker()
    worker._db_path = tmp_path / "test_subs.db"
    worker._init_sqlite()

    req = PushSubscriptionRegisterRequest(
        device_id="test_dev_001",
        expo_push_token="ExponentPushToken[mock-abc-123]",
        lat=37.7749,
        lon=-122.4194,
        timezone="America/Los_Angeles",
        notifications_enabled=True,
        dnd_enabled=True,
        dnd_start_time="23:00",
        dnd_end_time="08:00",
        dnd_severe_breakthrough=True,
        precip_alerts_enabled=True,
        precip_sensitivity="moderate",
        severe_alerts_enabled=True,
    )

    res = await worker.register_subscription(req)
    assert res.device_id == "test_dev_001"
    assert res.cell_lat == 37.75
    assert res.cell_lon == -122.4

    # Verify stored in SQLite
    with worker._get_connection() as conn:
        row = conn.execute("SELECT * FROM push_subscriptions WHERE device_id = ?", ("test_dev_001",)).fetchone()
        assert row is not None
        assert row["cell_lat"] == 37.75
        assert row["cell_lon"] == -122.4
        assert row["precip_sensitivity"] == "moderate"

    # Update location: in-place overwrite, no location trail
    req_updated = PushSubscriptionRegisterRequest(
        device_id="test_dev_001",
        expo_push_token="ExponentPushToken[mock-abc-123]",
        lat=34.0522,
        lon=-118.2437,
        timezone="America/Los_Angeles",
        notifications_enabled=True,
        dnd_enabled=False,
    )
    await worker.register_subscription(req_updated)

    with worker._get_connection() as conn:
        rows = conn.execute("SELECT * FROM push_subscriptions WHERE device_id = ?", ("test_dev_001",)).fetchall()
        assert len(rows) == 1
        assert rows[0]["cell_lat"] == 34.05
        assert rows[0]["cell_lon"] == -118.25
        assert rows[0]["dnd_enabled"] == 0

    # Unregister
    deleted = await worker.unregister_subscription("test_dev_001")
    assert deleted is True

    with worker._get_connection() as conn:
        row_del = conn.execute("SELECT * FROM push_subscriptions WHERE device_id = ?", ("test_dev_001",)).fetchone()
        assert row_del is None


@pytest.mark.asyncio
async def test_anti_bounce_hysteresis_and_cooldown(tmp_path):
    """
    Verifies cell state transitions (IDLE -> APPROACHING -> ACTIVE -> COOLDOWN -> IDLE),
    90-minute cooldown suppression, and anti-bounce mechanics.
    """
    worker = PushWorker()
    worker._db_path = tmp_path / "test_hysteresis.db"
    worker._init_sqlite()
    worker._dispatch_expo_batches = AsyncMock(return_value=set())

    # Register 2 devices in same cell (NYC)
    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="dev_nyc_1",
            expo_push_token="ExponentPushToken[mock-1]",
            lat=40.71,
            lon=-74.00,
            timezone="America/New_York",
            notifications_enabled=True,
            dnd_enabled=False,
            precip_alerts_enabled=True,
            precip_sensitivity="any",
        )
    )
    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="dev_nyc_2",
            expo_push_token="ExponentPushToken[mock-2]",
            lat=40.72,
            lon=-74.01,
            timezone="America/New_York",
            notifications_enabled=True,
            dnd_enabled=False,
            precip_alerts_enabled=True,
            precip_sensitivity="heavy",  # Needs heavy rain (>=6.0 mm/h)
        )
    )

    # 1. First cycle: Approaching light rain (1.2 mm/h starting in 15 min)
    rates_approaching = [0.0] * 61
    for m in range(15, 45):
        rates_approaching[m] = 1.2

    mock_telemetry_approaching = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteByMinuteRates=rates_approaching,
    )

    with patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry_approaching)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])), \
         patch("app.services.push_worker.weather_service.get_forecast", new=AsyncMock(return_value=None)):

        res = await worker.evaluate_and_dispatch()
        # NYC cell collapses 2 users into 1 cell
        assert res["evaluated_cells"] == 1
        # dev_nyc_1 ("any" sensitivity >= 0.25) is dispatched; dev_nyc_2 ("heavy" >= 6.0) is not
        assert res["dispatched"] == 1

        # Check cell state transitioned to APPROACHING
        stats = await worker.get_stats()
        assert stats.cell_states.get("APPROACHING", 0) == 1

    # 2. Second cycle (5 mins later): Rain still approaching
    # Because state is already APPROACHING, no duplicate onset notification should be fired!
    with patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry_approaching)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])):

        res2 = await worker.evaluate_and_dispatch()
        assert res2["dispatched"] == 0

    # 3. Third cycle: Rain arrives at minute 0 (Active rain)
    rates_active = [2.5] * 61
    mock_telemetry_active = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=32.0,
        precipRateMmHr=2.5,
        minuteByMinuteRates=rates_active,
    )
    with patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry_active)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])):

        res3 = await worker.evaluate_and_dispatch()
        assert res3["dispatched"] == 0  # No onset notification while actively raining
        stats3 = await worker.get_stats()
        assert stats3.cell_states.get("ACTIVE", 0) == 1

    # 4. Fourth cycle: Rain stops (Transitions to COOLDOWN)
    mock_telemetry_clear = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteByMinuteRates=[0.0] * 61,
    )
    with patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry_clear)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])):

        res4 = await worker.evaluate_and_dispatch()
        assert res4["dispatched"] == 0
        stats4 = await worker.get_stats()
        assert stats4.cell_states.get("COOLDOWN", 0) == 1


@pytest.mark.asyncio
async def test_severe_suppression_and_deduplication(tmp_path):
    """
    Verifies:
    1. Tier A rain onset alert is SUPPRESSED when an active Tier B severe warning is present in the cell.
    2. NWS severe warning is sent once and deduplicated by (device_id, alert.id).
    3. DND severe breakthrough behavior.
    """
    worker = PushWorker()
    worker._db_path = tmp_path / "test_severe.db"
    worker._init_sqlite()
    worker._dispatch_expo_batches = AsyncMock(return_value=set())

    # Device with DND enabled, severe breakthrough enabled
    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="dev_severe_breakthrough",
            expo_push_token="ExponentPushToken[mock-sev-1]",
            lat=32.7767,
            lon=-96.7970,  # Dallas, TX
            timezone="America/Chicago",
            notifications_enabled=True,
            dnd_enabled=True,
            dnd_start_time="00:00",
            dnd_end_time="23:59",  # 24h DND
            dnd_severe_breakthrough=True,
            precip_alerts_enabled=True,
            severe_alerts_enabled=True,
        )
    )

    # Device with DND enabled, severe breakthrough DISABLED
    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="dev_severe_blocked",
            expo_push_token="ExponentPushToken[mock-sev-2]",
            lat=32.7767,
            lon=-96.7970,
            timezone="America/Chicago",
            notifications_enabled=True,
            dnd_enabled=True,
            dnd_start_time="00:00",
            dnd_end_time="23:59",
            dnd_severe_breakthrough=False,
            precip_alerts_enabled=True,
            severe_alerts_enabled=True,
        )
    )

    rates_approaching = [0.0] * 61
    for m in range(10, 50):
        rates_approaching[m] = 4.0

    mock_telemetry = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteByMinuteRates=rates_approaching,
    )

    severe_alert = WeatherAlertModel(
        id="NWS-ALERT-TORNADO-101",
        event="Tornado Warning",
        headline="Tornado Warning issued for Dallas County until 10:00 PM CDT.",
        severity="Extreme",
        urgency="Immediate",
    )

    with patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[severe_alert])), \
         patch("app.services.push_worker.weather_service.get_forecast", new=AsyncMock(return_value=None)):

        res = await worker.evaluate_and_dispatch()

        # 1. Precip alert was suppressed because severe alert is active
        assert res["suppressed_severe_active"] >= 2

        # 2. dev_severe_breakthrough got the severe alert; dev_severe_blocked was suppressed by DND
        assert res["dispatched"] == 1
        assert res["suppressed_dnd"] >= 1

    # Cycle 2: Exactly same severe alert still active
    # Must be deduplicated (0 dispatched)
    with patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[severe_alert])):

        res2 = await worker.evaluate_and_dispatch()
        assert res2["dispatched"] == 0


def test_api_endpoints():
    """
    Verifies FastAPI endpoints:
    - POST /api/v1/notifications/register
    - DELETE /api/v1/notifications/unregister
    - GET /api/v1/notifications/stats
    - POST /api/v1/notifications/evaluate
    """
    client = TestClient(app)

    # 1. Register device
    reg_payload = {
        "device_id": "api_test_dev_99",
        "expo_push_token": "ExponentPushToken[api-test-token]",
        "lat": 33.7490,
        "lon": -84.3880,
        "timezone": "America/New_York",
        "notifications_enabled": True,
        "dnd_enabled": True,
        "dnd_start_time": "22:00",
        "dnd_end_time": "07:00",
        "dnd_severe_breakthrough": True,
        "precip_alerts_enabled": True,
        "precip_sensitivity": "moderate",
        "severe_alerts_enabled": True,
    }
    r = client.post("/api/v1/notifications/register", json=reg_payload)
    assert r.status_code == 200
    data = r.json()
    assert data["device_id"] == "api_test_dev_99"
    assert data["cell_lat"] == 33.75
    assert data["cell_lon"] == -84.4
    assert data["precip_sensitivity"] == "moderate"

    # 2. Get stats
    s = client.get("/api/v1/notifications/stats")
    assert s.status_code == 200
    stats_data = s.json()
    assert stats_data["total_subscriptions"] >= 1
    assert stats_data["status"] == "operational"

    # 3. Evaluate cycle
    ev = client.post("/api/v1/notifications/evaluate")
    assert ev.status_code == 200
    ev_data = ev.json()
    assert "evaluated_cells" in ev_data
    assert "duration_ms" in ev_data

    # 4. Unregister device
    u = client.delete("/api/v1/notifications/unregister?device_id=api_test_dev_99")
    assert u.status_code == 200
    u_data = u.json()
    assert u_data["unregistered"] is True
    assert u_data["device_id"] == "api_test_dev_99"


def test_legacy_nested_payload_normalization():
    """
    Verifies that legacy v2.26.4 nested payloads with latitude/longitude/push_token
    and nested settings dict are properly normalized:
    - lat/lon mapped from latitude/longitude
    - non-Expo push_token sanitized to None
    - Tier A/B settings copied
    - morning_briefing_enabled / evening_outlook_enabled not inherited (remain False)
    """
    client = TestClient(app)
    legacy_payload = {
        "device_id": "legacy_dev_001",
        "latitude": 40.7128,
        "longitude": -74.0060,
        "push_token": "zus_device_legacy",
        "settings": {
            "notifications_enabled": True,
            "precip_sensitivity": "heavy",
            "morning_briefing_enabled": True,
            "evening_outlook_enabled": True,
        },
    }
    r = client.post("/api/v1/notifications/register", json=legacy_payload)
    assert r.status_code == 200
    data = r.json()
    assert data["device_id"] == "legacy_dev_001"
    assert data["expo_push_token"] is None
    assert data["precip_sensitivity"] == "heavy"
    assert data["morning_briefing_enabled"] is False
    assert data["evening_outlook_enabled"] is False

    # Cleanup
    u = client.delete("/api/v1/notifications/unregister?device_id=legacy_dev_001")
    assert u.status_code == 200


class _MockDateTime(datetime):
    _mock_now = None

    @classmethod
    def now(cls, tz=None):
        if cls._mock_now is not None:
            if tz is not None:
                return cls._mock_now.astimezone(tz)
            return cls._mock_now
        return datetime.now(tz)


@pytest.mark.asyncio
async def test_server_briefings_fahrenheit_celsius_and_deduplication(tmp_path):
    """
    Verifies:
    1. Morning briefing and evening outlook formatting for Fahrenheit and Celsius subscribers.
    2. Shared forecast fetching (single get_forecast call per cell).
    3. Strict deduplication across evaluation cycles.
    4. SQLite dispatched_briefings cleanup when changing briefing times.
    """
    worker = PushWorker()
    worker._db_path = tmp_path / "test_briefings.db"
    worker._init_sqlite()

    # Register two devices in the same 0.05° cell (NYC: 40.7, -74.0)
    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="dev_briefing_f",
            expo_push_token="ExponentPushToken[mock-f-token]",
            lat=40.7128,
            lon=-74.0060,
            timezone="America/New_York",
            city="City of New York",
            temp_unit="F",
            morning_briefing_enabled=True,
            morning_briefing_time="07:30",
            evening_outlook_enabled=True,
            evening_outlook_time="20:00",
            notifications_enabled=True,
            dnd_enabled=False,
        )
    )
    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="dev_briefing_c",
            expo_push_token="ExponentPushToken[mock-c-token]",
            lat=40.7140,
            lon=-74.0080,
            timezone="America/New_York",
            city="City of New York",
            temp_unit="C",
            morning_briefing_enabled=True,
            morning_briefing_time="07:30",
            evening_outlook_enabled=True,
            evening_outlook_time="20:00",
            notifications_enabled=True,
            dnd_enabled=False,
        )
    )

    mock_telemetry_dry = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteByMinuteRates=[0.0] * 61,
    )

    cur = WeatherDataModel(
        cityName="City of New York",
        temperature=5.0,
        feelsLike=3.0,
        condition=WeatherCondition.PARTLY_CLOUDY,
        tempMin=-1.0,
        tempMax=6.0,
        humidity=50,
        windSpeed=10.0,
        windDirection=180,
        uvIndex=3.0,
        airPressure=1013.25,
    )
    d1 = DailyForecastModel(
        date=datetime(2026, 11, 14, 0, 0, tzinfo=timezone.utc),
        condition=WeatherCondition.PARTLY_CLOUDY,
        minTemperature=-1.0,
        maxTemperature=6.0,
        precipitationChance=10,
    )
    d2 = DailyForecastModel(
        date=datetime(2026, 11, 15, 0, 0, tzinfo=timezone.utc),
        condition=WeatherCondition.CLEAR,
        minTemperature=2.0,
        maxTemperature=12.0,
        precipitationChance=5,
    )
    mock_wx = WeatherResponse(current=cur, hourly=[], daily=[d1, d2])

    captured_batches = []

    async def mock_dispatch(client, payloads):
        captured_batches.extend(payloads)

    worker._dispatch_expo_batches = AsyncMock(side_effect=mock_dispatch)

    # 1. First cycle at 07:32 America/New_York (morning briefing due)
    _MockDateTime._mock_now = datetime(2026, 11, 14, 7, 32, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
    mock_get_forecast = AsyncMock(return_value=mock_wx)

    with patch("app.services.push_worker.datetime", _MockDateTime), \
         patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry_dry)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])), \
         patch("app.services.push_worker.weather_service.get_forecast", mock_get_forecast):

        res1 = await worker.evaluate_and_dispatch()
        assert mock_get_forecast.await_count == 1
        assert res1["briefing_dispatches"] == 2
        assert len(captured_batches) == 2

        f_msg = next(m for m in captured_batches if m["to"] == "ExponentPushToken[mock-f-token]")
        assert f_msg["title"] == "☀️ Morning Briefing • City of New York"
        assert f_msg["body"] == "Today: Partly Cloudy. High 43°F / Low 30°F. Dry atmospheric conditions."
        assert "Tomorrow:" not in f_msg["body"]
        assert "6°" not in f_msg["body"]
        assert "-1°" not in f_msg["body"]

        c_msg = next(m for m in captured_batches if m["to"] == "ExponentPushToken[mock-c-token]")
        assert c_msg["title"] == "☀️ Morning Briefing • City of New York"
        assert c_msg["body"] == "Today: Partly Cloudy. High 6°C / Low -1°C. Dry atmospheric conditions."

        # 2. Deduplication cycle at 07:35 America/New_York
        _MockDateTime._mock_now = datetime(2026, 11, 14, 7, 35, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
        mock_get_forecast.reset_mock()
        captured_batches.clear()
        res2 = await worker.evaluate_and_dispatch()
        assert res2["dispatched"] == 0
        assert res2["briefing_dispatches"] == 0
        assert mock_get_forecast.await_count == 0
        assert len(captured_batches) == 0

        # 3. Evening outlook cycle at 20:02 America/New_York
        _MockDateTime._mock_now = datetime(2026, 11, 14, 20, 2, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
        mock_get_forecast.reset_mock()
        captured_batches.clear()
        res3 = await worker.evaluate_and_dispatch()
        assert mock_get_forecast.await_count == 1
        assert res3["briefing_dispatches"] == 2
        assert len(captured_batches) == 2

        f_eve = next(m for m in captured_batches if m["to"] == "ExponentPushToken[mock-f-token]")
        assert f_eve["title"] == "🌙 Evening Outlook • City of New York"
        assert f_eve["body"] == "Tomorrow's Outlook: Clear. High 54°F / Low 36°F."

        c_eve = next(m for m in captured_batches if m["to"] == "ExponentPushToken[mock-c-token]")
        assert c_eve["title"] == "🌙 Evening Outlook • City of New York"
        assert c_eve["body"] == "Tomorrow's Outlook: Clear. High 12°C / Low 2°C."

        # 4. Updating morning_briefing_time to 07:40
        await worker.register_subscription(
            PushSubscriptionRegisterRequest(
                device_id="dev_briefing_f",
                expo_push_token="ExponentPushToken[mock-f-token]",
                lat=40.7128,
                lon=-74.0060,
                timezone="America/New_York",
                city="City of New York",
                temp_unit="F",
                morning_briefing_enabled=True,
                morning_briefing_time="07:40",
                evening_outlook_enabled=True,
                evening_outlook_time="20:00",
                notifications_enabled=True,
                dnd_enabled=False,
            )
        )

        with worker._get_connection() as conn:
            m_count = conn.execute(
                "SELECT COUNT(*) as c FROM dispatched_briefings WHERE device_id = 'dev_briefing_f' AND briefing_type = 'morning'"
            ).fetchone()["c"]
            e_count = conn.execute(
                "SELECT COUNT(*) as c FROM dispatched_briefings WHERE device_id = 'dev_briefing_f' AND briefing_type = 'evening'"
            ).fetchone()["c"]
            assert m_count == 0
            assert e_count == 1


@pytest.mark.asyncio
async def test_update_subscription_location_if_moved(tmp_path):
    """
    Verifies that push subscription coordinates, cell quantization, and city name
    update in-place if and only if the device moves into a different 0.05° spatial cell.
    """
    worker = PushWorker()
    worker._db_path = tmp_path / "test_moved.db"
    worker._init_sqlite()

    # Register subscription dev_move_1 at Boston (42.3601, -71.0589, city="Boston")
    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="dev_move_1",
            lat=42.3601,
            lon=-71.0589,
            city="Boston",
            expo_push_token="ExponentPushToken[test-move-token]",
        )
    )

    # Move slightly within same 0.05° cell -> returns False, cell stays (42.35, -71.05)
    moved_slight = await worker.update_subscription_location_if_moved(
        "dev_move_1", 42.3580, -71.0550, city="Boston"
    )
    assert moved_slight is False
    with worker._get_connection() as conn:
        row = conn.execute(
            "SELECT cell_lat, cell_lon, city FROM push_subscriptions WHERE device_id = 'dev_move_1'"
        ).fetchone()
        assert abs(float(row["cell_lat"]) - 42.35) < 1e-4
        assert abs(float(row["cell_lon"]) - (-71.05)) < 1e-4
        assert row["city"] == "Boston"

    # Move to Providence (41.8240, -71.4128, city="Providence") -> returns True, cell becomes (41.8, -71.4)
    moved_prov = await worker.update_subscription_location_if_moved(
        "dev_move_1", 41.8240, -71.4128, city="Providence"
    )
    assert moved_prov is True
    with worker._get_connection() as conn:
        row = conn.execute(
            "SELECT cell_lat, cell_lon, city FROM push_subscriptions WHERE device_id = 'dev_move_1'"
        ).fetchone()
        assert abs(float(row["cell_lat"]) - 41.8) < 1e-4
        assert abs(float(row["cell_lon"]) - (-71.4)) < 1e-4
        assert row["city"] == "Providence"

    # Move slightly within Providence cell with city=None -> returns False (same cell)
    moved_same = await worker.update_subscription_location_if_moved(
        "dev_move_1", 41.8250, -71.4100, city=None
    )
    assert moved_same is False

    # Move to NYC with city=None -> returns True and city == "Current Location" (never retains stale "Providence")
    moved_nyc = await worker.update_subscription_location_if_moved(
        "dev_move_1", 40.7128, -74.0060, city=None
    )
    assert moved_nyc is True
    with worker._get_connection() as conn:
        row = conn.execute(
            "SELECT cell_lat, cell_lon, city FROM push_subscriptions WHERE device_id = 'dev_move_1'"
        ).fetchone()
        assert abs(float(row["cell_lat"]) - 40.7) < 1e-4
        assert abs(float(row["cell_lon"]) - (-74.0)) < 1e-4
        assert row["city"] == "Current Location"

    # Call on unknown device -> returns False
    moved_unknown = await worker.update_subscription_location_if_moved(
        "unknown_dev", 40.7128, -74.0060
    )
    assert moved_unknown is False


@pytest.mark.asyncio
async def test_widget_sync_location_required_and_live_gps_override(tmp_path):
    """
    Verifies:
    A. locationRequired=True in widget sync returns immediately without triggering forecast re-fetches.
    B. gps_live=true overrides widget snapshot location, refreshes forecast data, and in-place
       updates the device's push subscription spatial cell.
    """
    from app.api.v1.endpoints.notifications import _WIDGET_SYNC_CACHE

    _WIDGET_SYNC_CACHE.clear()

    test_worker = PushWorker()
    test_worker._db_path = tmp_path / "test_widget_worker.db"
    test_worker._init_sqlite()

    client = TestClient(app)
    mock_get_forecast = AsyncMock()

    try:
        with patch("app.api.v1.endpoints.notifications.push_worker", test_worker), \
             patch("app.api.v1.endpoints.notifications.weather_service.get_forecast", mock_get_forecast):

            # Test A: POST with locationRequired=True -> GET returns 200 with locationRequired is True and no get_forecast call
            post_a = client.post(
                "/api/v1/notifications/widget-sync",
                json={
                    "deviceId": "wdev_1",
                    "pushDeviceId": "pdev_1",
                    "unitSymbol": "F",
                    "locationRequired": True,
                },
            )
            assert post_a.status_code == 200

            get_a = client.get("/api/v1/notifications/widget-sync?device_id=wdev_1")
            assert get_a.status_code == 200
            data_a = get_a.json()
            assert data_a.get("locationRequired") is True
            assert mock_get_forecast.await_count == 0

            # Test B: Register subscription pdev_1 in Boston, post Boston snapshot, then live GPS override to Providence
            await test_worker.register_subscription(
                PushSubscriptionRegisterRequest(
                    device_id="pdev_1",
                    lat=42.3601,
                    lon=-71.0589,
                    city="Boston",
                    expo_push_token="ExponentPushToken[pdev_1_tok]",
                )
            )

            client.post(
                "/api/v1/notifications/widget-sync",
                json={
                    "deviceId": "wdev_1",
                    "pushDeviceId": "pdev_1",
                    "latitude": 42.3601,
                    "longitude": -71.0589,
                    "unitSymbol": "F",
                    "locationName": "Boston",
                    "locationRequired": False,
                },
            )

            cur_prov = WeatherDataModel(
                cityName="Providence",
                temperature=14.0,
                feelsLike=14.0,
                condition=WeatherCondition.CLEAR,
                tempMin=10.0,
                tempMax=18.0,
                humidity=55,
                windSpeed=8.0,
                windDirection=200,
                uvIndex=4.0,
                airPressure=1015.0,
            )
            d_prov = DailyForecastModel(
                date=datetime(2026, 11, 14, 0, 0, tzinfo=timezone.utc),
                condition=WeatherCondition.CLEAR,
                minTemperature=10.0,
                maxTemperature=18.0,
                precipitationChance=0,
            )
            prov_wx = WeatherResponse(current=cur_prov, hourly=[], daily=[d_prov])
            mock_get_forecast.return_value = prov_wx

            get_prov = client.get(
                "/api/v1/notifications/widget-sync",
                params={
                    "device_id": "wdev_1",
                    "push_device_id": "pdev_1",
                    "lat": 41.8240,
                    "lon": -71.4128,
                    "location_name": "Providence",
                    "gps_live": "true",
                },
            )
            assert get_prov.status_code == 200
            data_prov = get_prov.json()
            assert data_prov.get("locationRequired") is False
            assert data_prov.get("locationName") == "Providence"
            assert data_prov.get("latitude") == 41.8240
            assert data_prov.get("longitude") == -71.4128

            with test_worker._get_connection() as conn:
                row = conn.execute(
                    "SELECT cell_lat, cell_lon, city FROM push_subscriptions WHERE device_id = 'pdev_1'"
                ).fetchone()
                assert abs(float(row["cell_lat"]) - 41.8) < 1e-4
                assert abs(float(row["cell_lon"]) - (-71.4)) < 1e-4
                assert row["city"] == "Providence"

    finally:
        _WIDGET_SYNC_CACHE.clear()


@pytest.mark.asyncio
async def test_widget_sync_rejects_expired_cache_and_returns_503_on_refresh_failure():
    """
    Verifies:
    1. Cached snapshots older than 30 minutes never return 200 OK when refresh fails
       (both stationary gps_live=true and gps_live=false return 503).
    2. Moving with gps_live=true when forecast refresh fails returns 503 (not 500).
    """
    from app.api.v1.endpoints.notifications import _WIDGET_SYNC_CACHE

    _WIDGET_SYNC_CACHE.clear()
    client = TestClient(app)
    stale_ms = (time.time() - 3600.0) * 1000.0  # 60 minutes old (> 30m limit)

    try:
        with patch(
            "app.api.v1.endpoints.notifications.weather_service.get_forecast",
            AsyncMock(side_effect=RuntimeError("429 Too Many Requests")),
        ):
            post_res = client.post(
                "/api/v1/notifications/widget-sync",
                json={
                    "deviceId": "wdev_stale",
                    "latitude": 42.2569,
                    "longitude": -83.7705,
                    "unitSymbol": "F",
                    "locationName": "Ann Arbor",
                    "locationRequired": False,
                    "timestampMs": stale_ms,
                },
            )
            assert post_res.status_code == 200

            # Stationary gps_live=true must return 503 rather than serving 60m-old 200 OK
            res_live = client.get(
                "/api/v1/notifications/widget-sync",
                params={
                    "device_id": "wdev_stale",
                    "lat": 42.2569,
                    "lon": -83.7705,
                    "unit": "F",
                    "location_name": "Ann Arbor",
                    "gps_live": "true",
                },
            )
            assert res_live.status_code == 503

            # Non-live gps_live=false must also return 503 when > 30m stale
            res_non_live = client.get(
                "/api/v1/notifications/widget-sync",
                params={"device_id": "wdev_stale"},
            )
            assert res_non_live.status_code == 503

            # Moving > 0.02° with gps_live=true must return 503 (not unhandled 500)
            res_moved = client.get(
                "/api/v1/notifications/widget-sync",
                params={
                    "device_id": "wdev_stale",
                    "lat": 42.3407,
                    "lon": -83.0545,
                    "unit": "F",
                    "location_name": "Detroit",
                    "gps_live": "true",
                },
            )
            assert res_moved.status_code == 503
    finally:
        _WIDGET_SYNC_CACHE.clear()


@pytest.mark.asyncio
async def test_tokenless_subscription_skipped_and_server_briefings_flag(tmp_path):
    """
    Verifies:
    1. register_subscription with expo_push_token=None returns server_briefings_supported=False,
       and with a valid ExponentPushToken[...] returns server_briefings_supported=True.
    2. evaluate_and_dispatch skips expo_push_token=None rows without calling get_forecast
       and without writing to dispatched_briefings.
    3. When the device subsequently registers a valid ExponentPushToken[...] within the 20-minute window,
       its Morning Briefing dispatches immediately.
    """
    worker = PushWorker()
    worker._db_path = tmp_path / "test_tokenless.db"
    worker._init_sqlite()

    res_none = await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="dev_tokenless_1",
            expo_push_token=None,
            lat=42.26,
            lon=-83.77,
            timezone="America/New_York",
            city="Ann Arbor",
            temp_unit="F",
            morning_briefing_enabled=True,
            morning_briefing_time="07:30",
            notifications_enabled=True,
            dnd_enabled=False,
        )
    )
    assert res_none.server_briefings_supported is False

    mock_telemetry_dry = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteByMinuteRates=[0.0] * 61,
    )
    cur = WeatherDataModel(
        cityName="Ann Arbor",
        temperature=6.0,
        feelsLike=4.0,
        condition=WeatherCondition.CLEAR,
        tempMin=1.0,
        tempMax=12.0,
        humidity=55,
        windSpeed=10.0,
        windDirection=210,
        uvIndex=3.0,
        airPressure=1016.0,
    )
    d1 = DailyForecastModel(
        date=datetime(2026, 11, 14, 0, 0, tzinfo=timezone.utc),
        condition=WeatherCondition.CLEAR,
        minTemperature=1.0,
        maxTemperature=12.0,
        precipitationChance=5,
    )
    mock_wx = WeatherResponse(current=cur, hourly=[], daily=[d1])

    captured_batches = []

    async def mock_dispatch(client, payloads):
        captured_batches.extend(payloads)

    worker._dispatch_expo_batches = AsyncMock(side_effect=mock_dispatch)

    _MockDateTime._mock_now = datetime(2026, 11, 14, 7, 35, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
    mock_get_forecast = AsyncMock(return_value=mock_wx)

    with patch("app.services.push_worker.datetime", _MockDateTime), \
         patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry_dry)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])), \
         patch("app.services.push_worker.weather_service.get_forecast", mock_get_forecast):

        res_skip = await worker.evaluate_and_dispatch()
        assert mock_get_forecast.await_count == 0
        assert res_skip["briefing_dispatches"] == 0
        assert len(captured_batches) == 0
        with worker._get_connection() as conn:
            cnt = conn.execute("SELECT COUNT(*) as c FROM dispatched_briefings").fetchone()["c"]
            assert cnt == 0

        # Now register valid token within the 20-minute window (at 07:42)
        res_valid = await worker.register_subscription(
            PushSubscriptionRegisterRequest(
                device_id="dev_tokenless_1",
                expo_push_token="ExponentPushToken[valid-tok-123]",
                lat=42.26,
                lon=-83.77,
                timezone="America/New_York",
                city="Ann Arbor",
                temp_unit="F",
                morning_briefing_enabled=True,
                morning_briefing_time="07:30",
                notifications_enabled=True,
                dnd_enabled=False,
            )
        )
        assert res_valid.server_briefings_supported is True

        _MockDateTime._mock_now = datetime(2026, 11, 14, 7, 42, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
        res_sent = await worker.evaluate_and_dispatch()
        assert mock_get_forecast.await_count == 1
        assert res_sent["briefing_dispatches"] == 1
        assert len(captured_batches) == 1
        assert captured_batches[0]["to"] == "ExponentPushToken[valid-tok-123]"


@pytest.mark.asyncio
async def test_briefing_uses_subscriber_coords_and_reconciles_current_extremes(tmp_path):
    """
    Verifies:
    1. Subscriber at (42.26, -83.77) (cell 42.25, -83.75) calls get_forecast with
       (latitude=42.26, longitude=-83.77, city_name='Ann Arbor'), NOT the quantized cell center.
    2. Morning briefing reconciles High / Low with wx.current.tempMax / wx.current.tempMin.
    """
    worker = PushWorker()
    worker._db_path = tmp_path / "test_coords_extremes.db"
    worker._init_sqlite()

    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="dev_ann_arbor",
            expo_push_token="ExponentPushToken[ann-arbor-1]",
            lat=42.26,
            lon=-83.77,
            timezone="America/New_York",
            city="Ann Arbor",
            temp_unit="C",
            morning_briefing_enabled=True,
            morning_briefing_time="07:30",
            notifications_enabled=True,
            dnd_enabled=False,
        )
    )

    mock_telemetry_dry = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteByMinuteRates=[0.0] * 61,
    )
    # Daily says High 10°C / Low 2°C, while current.tempMax is 14°C and current.tempMin is -1°C
    cur = WeatherDataModel(
        cityName="Ann Arbor",
        temperature=8.0,
        feelsLike=6.0,
        condition=WeatherCondition.PARTLY_CLOUDY,
        tempMin=-1.0,
        tempMax=14.0,
        humidity=60,
        windSpeed=12.0,
        windDirection=240,
        uvIndex=2.0,
        airPressure=1014.0,
    )
    d1 = DailyForecastModel(
        date=datetime(2026, 11, 14, 0, 0, tzinfo=timezone.utc),
        condition=WeatherCondition.PARTLY_CLOUDY,
        minTemperature=2.0,
        maxTemperature=10.0,
        precipitationChance=10,
    )
    mock_wx = WeatherResponse(current=cur, hourly=[], daily=[d1])

    captured_batches = []

    async def mock_dispatch(client, payloads):
        captured_batches.extend(payloads)

    worker._dispatch_expo_batches = AsyncMock(side_effect=mock_dispatch)

    _MockDateTime._mock_now = datetime(2026, 11, 14, 7, 35, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
    mock_get_forecast = AsyncMock(return_value=mock_wx)

    with patch("app.services.push_worker.datetime", _MockDateTime), \
         patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry_dry)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])), \
         patch("app.services.push_worker.weather_service.get_forecast", mock_get_forecast):

        res = await worker.evaluate_and_dispatch()
        assert res["briefing_dispatches"] == 1
        mock_get_forecast.assert_awaited_once_with(
            latitude=42.26,
            longitude=-83.77,
            city_name="Ann Arbor",
        )
        assert len(captured_batches) == 1
        assert "High 14°C / Low -1°C" in captured_batches[0]["body"]


def _build_rich_mock_wx(now_utc: datetime) -> WeatherResponse:
    from app.models.weather import HourlyForecastModel

    cur = WeatherDataModel(
        cityName="Ann Arbor",
        temperature=10.0,
        feelsLike=7.5,
        condition=WeatherCondition.PARTLY_CLOUDY,
        tempMin=4.0,
        tempMax=15.0,
        humidity=62,
        windSpeed=18.0,
        windGust=32.0,
        windDirection=270,
        uvIndex=6.0,
        airPressure=1012.0,
        visibility=16.0,
        usAqi=34,
        aqiCategory="Good",
        pm25=7.2,
        dewPoint=3.0,
        isDay=True,
        observedWeatherCode=2,
    )
    hourly = []
    base_hour = now_utc.replace(minute=0, second=0, microsecond=0)
    for idx in range(28):
        t = base_hour + timedelta(hours=idx)
        hourly.append(
            HourlyForecastModel(
                time=t,
                temperature=10.0 + (idx % 6),
                feelsLike=8.0 + (idx % 6),
                condition=WeatherCondition.PARTLY_CLOUDY,
                wmoCode=2,
                precipitationChance=15,
                windSpeed=16.0 + idx * 0.5,
                windGusts=28.0 + idx * 0.5,
                windDirection=(270 + idx * 5) % 360,
                humidity=60 + (idx % 10),
                uvIndex=8.0 if idx == 3 else 3.0,
                dewPoint=2.5,
                pressure=1014.0 if idx == 3 else 1012.0,
                isDay=True,
            )
        )
    daily = [
        DailyForecastModel(
            date=base_hour,
            condition=WeatherCondition.PARTLY_CLOUDY,
            wmoCode=2,
            minTemperature=4.0,
            maxTemperature=15.0,
            precipitationChance=15,
            sunrise="2026-11-29T07:35:00",
            sunset="2026-11-29T17:04:00",
        )
    ]
    return WeatherResponse(
        current=cur,
        hourly=hourly,
        daily=daily,
        dopplerTelemetry=RadarLocalTelemetry(
            inConusGrid=True,
            currentDbz=0.0,
            precipRateMmHr=0.0,
            minuteByMinuteRates=[0.0] * 61,
        ),
        utcOffsetSeconds=-18000,
    )


@pytest.mark.asyncio
async def test_refresh_stale_widget_entry_populates_telemetry_and_24_hours():
    from app.api.v1.endpoints import notifications as notif_ep

    now_utc = datetime.now(timezone.utc)
    mock_wx = _build_rich_mock_wx(now_utc)
    with patch.object(notif_ep.weather_service, "get_forecast", new=AsyncMock(return_value=mock_wx)):
        refreshed = await notif_ep._refresh_stale_widget_entry(
            {
                "latitude": 42.26,
                "longitude": -83.77,
                "unitSymbol": "F",
                "locationName": "Ann Arbor",
                "uvIndex": 1,
                "windSpeed": 2,
                "usAqi": 99,
            }
        )

    assert len(refreshed["hourlyItems"]) == 24
    assert refreshed["uvIndex"] == 6
    assert refreshed["uvCategory"] == "High"
    assert refreshed["peakUvLabel"].startswith("Peak ")
    assert refreshed["windSpeed"] == 11  # 18 km/h -> 11 mph
    assert refreshed["windGusts"] == 20  # 32 km/h -> 20 mph
    assert refreshed["windCardinal"] == "W"
    assert refreshed["usAqi"] == 34
    assert refreshed["aqiCategory"] == "Good"
    assert refreshed["pm25"] == 7.2
    assert refreshed["humidityPct"] == 62
    assert refreshed["dewPoint"] == 37  # 3 C -> 37 F
    assert refreshed["visibilityVal"] == 10
    assert refreshed["flightCategory"] == "VFR"
    assert refreshed["pressureDisplay"] == '29.88"'
    assert refreshed["pressureTrend"] == "Rising"
    assert refreshed["solarLabel"] == "Sunset"
    assert refreshed["solarTime"] == "5:04P"

    first_hr = refreshed["hourlyItems"][0]
    assert "feelsLike" in first_hr
    assert "windSpeed" in first_hr
    assert "windGusts" in first_hr
    assert "windDirectionDeg" in first_hr
    assert "windCardinal" in first_hr
    assert "uvIndex" in first_hr
    assert "humidityPct" in first_hr
    assert "dewPoint" in first_hr
    assert "isDay" in first_hr


@pytest.mark.asyncio
async def test_widget_sync_single_flight_and_swr():
    import asyncio
    from starlette.requests import Request
    from fastapi import Response
    from app.api.v1.endpoints import notifications as notif_ep

    notif_ep._WIDGET_SYNC_CACHE.clear()
    notif_ep._INFLIGHT_WIDGET_REFRESHES.clear()
    notif_ep._ACTIVE_WIDGET_CELLS.clear()

    now_ms = time.time() * 1000.0
    stale_entry = {
        "deviceId": "dev_sf_1",
        "latitude": 42.26,
        "longitude": -83.77,
        "unitSymbol": "F",
        "locationName": "Ann Arbor",
        "timestampMs": now_ms - (10 * 60 * 1000.0),  # 10m old (in SWR 8m..20m window)
        "currentTemp": 40,
        "hourlyItems": [],
        "dailyItems": [],
    }
    notif_ep._store_widget_entry(stale_entry, client_ip="1.2.3.4")

    mock_wx = _build_rich_mock_wx(datetime.now(timezone.utc))
    call_count = 0

    async def slow_forecast(**kwargs):
        nonlocal call_count
        call_count += 1
        await asyncio.sleep(0.35)
        return mock_wx

    def make_req() -> Request:
        return Request({"type": "http", "headers": [], "client": ("1.2.3.4", 12345)})

    with patch.object(notif_ep.weather_service, "get_forecast", side_effect=slow_forecast), \
         patch.object(notif_ep, "_WIDGET_SWR_WAIT_SECONDS", 0.12):
        # 3 concurrent stale requests during SWR window should return cached immediately & coalesce to 1 upstream call
        results = await asyncio.gather(
            notif_ep.get_widget_sync(make_req(), Response(), device_id="dev_sf_1", push_device_id=None, lat=42.26, lon=-83.77, unit="F", location_name=None, gps_live=True),
            notif_ep.get_widget_sync(make_req(), Response(), device_id="dev_sf_1", push_device_id=None, lat=42.26, lon=-83.77, unit="F", location_name=None, gps_live=True),
            notif_ep.get_widget_sync(make_req(), Response(), device_id="dev_sf_1", push_device_id=None, lat=42.26, lon=-83.77, unit="F", location_name=None, gps_live=True),
        )
        assert call_count == 1
        assert all(r["currentTemp"] == 40 for r in results)

        # Wait for background single-flight task to finish and verify cache is now fresh (50F = 10C)
        await asyncio.sleep(0.35)
        resp = Response()
        fresh = await notif_ep.get_widget_sync(make_req(), resp, device_id="dev_sf_1", push_device_id=None, lat=42.26, lon=-83.77, unit="F", location_name=None, gps_live=True)
        assert call_count == 1
        assert fresh["currentTemp"] == 50
        assert resp.headers["Cache-Control"] == "no-store, no-cache, must-revalidate"


@pytest.mark.asyncio
async def test_warm_active_widget_caches_refreshes_stale_and_skips_fresh():
    from app.api.v1.endpoints import notifications as notif_ep

    notif_ep._WIDGET_SYNC_CACHE.clear()
    notif_ep._INFLIGHT_WIDGET_REFRESHES.clear()
    notif_ep._ACTIVE_WIDGET_CELLS.clear()

    now_ms = time.time() * 1000.0
    notif_ep._store_widget_entry(
        {
            "deviceId": "dev_stale",
            "latitude": 42.26,
            "longitude": -83.77,
            "unitSymbol": "F",
            "locationName": "Ann Arbor",
            "timestampMs": now_ms - (30 * 60 * 1000.0),
            "currentTemp": 40,
        },
        client_ip="10.0.0.1",
    )
    notif_ep._store_widget_entry(
        {
            "deviceId": "dev_fresh",
            "latitude": 40.71,
            "longitude": -74.01,
            "unitSymbol": "F",
            "locationName": "New York",
            "timestampMs": now_ms - (2 * 60 * 1000.0),
            "currentTemp": 55,
        },
        client_ip="10.0.0.2",
    )

    mock_wx = _build_rich_mock_wx(datetime.now(timezone.utc))
    warmed_coords = []

    async def track_forecast(**kwargs):
        warmed_coords.append((kwargs["latitude"], kwargs["longitude"]))
        return mock_wx

    with patch.object(notif_ep.weather_service, "get_forecast", side_effect=track_forecast):
        stats = await notif_ep.warm_active_widget_caches()

    assert stats["refreshed"] == 1
    assert stats["skipped"] == 1
    assert warmed_coords == [(42.26, -83.77)]


def _write_test_apns_p8(tmp_path) -> str:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    key_path = tmp_path / "AuthKey_TEST.p8"
    key_path.write_bytes(pem)
    return str(key_path)


@pytest.mark.asyncio
async def test_direct_apns_routing_headers_and_host_selection(tmp_path):
    """
    Verifies:
    1. Direct APNs HTTP/2 delivery is preferred over Expo when apns_device_token & .p8 creds exist.
    2. Sandbox vs production host selection respects apns_environment.
    3. Tier A, Tier B (Extreme -> time-sensitive), Tier C, and Tier D headers are set properly.
    """
    import json as _json
    import httpx
    from app.services.push_worker import ApnsAlertClient

    key_path = _write_test_apns_p8(tmp_path)
    captured_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": _json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(200, headers={"apns-id": "mock-apns-id"})

    worker = PushWorker()
    worker._db_path = tmp_path / "test_apns_direct.db"
    worker._init_sqlite()
    worker._apns_client = ApnsAlertClient(
        key_path=key_path,
        key_id="KEY1234567",
        team_id="TEAM123456",
        bundle_id="com.zuscast.mobile",
        use_sandbox=False,
        transport=httpx.MockTransport(handler),
    )
    worker._dispatch_expo_batches = AsyncMock(side_effect=AssertionError("Expo should not be called when APNs is active"))

    reg = await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="ios_apns_dev_1",
            expo_push_token="ExponentPushToken[ios-fallback-tok]",
            apns_device_token="a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2",
            apns_environment="sandbox",
            platform="ios",
            lat=42.26,
            lon=-83.77,
            timezone="America/New_York",
            city="Ann Arbor",
            temp_unit="F",
            notifications_enabled=True,
            dnd_enabled=False,
            precip_alerts_enabled=True,
            severe_alerts_enabled=True,
            morning_briefing_enabled=True,
            morning_briefing_time="07:30",
            freeze_alert_enabled=True,
        )
    )
    assert reg.has_apns_token is True
    assert reg.server_briefings_supported is True

    # 1. Tier A (precip) + Tier D (morning) + Tier C (freeze)
    rates_approaching = [0.0] * 61
    for m in range(12, 35):
        rates_approaching[m] = 2.0
    mock_telemetry = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteByMinuteRates=rates_approaching,
    )
    mock_wx = _build_rich_mock_wx(datetime(2026, 11, 14, 7, 32, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc))
    mock_wx.hourly[0].temperature = -3.0  # Trigger freeze Tier C

    _MockDateTime._mock_now = datetime(2026, 11, 14, 7, 32, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
    with patch("app.services.push_worker.datetime", _MockDateTime), \
         patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])), \
         patch("app.services.push_worker.weather_service.get_forecast", new=AsyncMock(return_value=mock_wx)):

        res1 = await worker.evaluate_and_dispatch()
        assert res1["dispatched"] == 3  # Tier A precip + Tier D morning + Tier C freeze

    assert len(captured_requests) == 3
    for req in captured_requests:
        assert req["url"].startswith("https://api.sandbox.push.apple.com/3/device/")
        assert req["headers"]["apns-push-type"] == "alert"
        assert req["headers"]["apns-topic"] == "com.zuscast.mobile"

    precip_req = next(r for r in captured_requests if r["body"].get("type") == "precip")
    assert precip_req["headers"]["apns-priority"] == "10"
    assert "apns-expiration" in precip_req["headers"]
    assert precip_req["headers"]["apns-collapse-id"].startswith("precip-")
    assert precip_req["body"]["aps"]["interruption-level"] == "active"

    briefing_req = next(r for r in captured_requests if r["body"].get("type") == "briefing_morning")
    assert briefing_req["headers"]["apns-priority"] == "5"
    assert briefing_req["headers"]["apns-collapse-id"] == "briefing-2026-11-14"
    assert briefing_req["body"]["aps"]["interruption-level"] == "active"

    freeze_req = next(r for r in captured_requests if r["body"].get("type") == "ambient_freeze")
    assert freeze_req["headers"]["apns-priority"] == "5"
    assert freeze_req["headers"]["apns-collapse-id"] == "ambient-freeze-2026-11-14"

    # 2. Tier B Extreme alert -> time-sensitive (never critical), apns-priority 10, alert- collapse-id
    captured_requests.clear()
    worker._cell_alerts_cache.clear()
    extreme_alert = WeatherAlertModel(
        id="NWS-EXTREME-999",
        event="Tornado Warning",
        headline="Tornado Warning for Washtenaw County.",
        severity="Extreme",
        urgency="Immediate",
    )
    with patch("app.services.push_worker.datetime", _MockDateTime), \
         patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[extreme_alert])), \
         patch("app.services.push_worker.weather_service.get_forecast", new=AsyncMock(return_value=mock_wx)):

        res2 = await worker.evaluate_and_dispatch()
        assert res2["dispatched"] == 1

    assert len(captured_requests) == 1
    sev_req = captured_requests[0]
    assert sev_req["headers"]["apns-priority"] == "10"
    assert "apns-expiration" in sev_req["headers"]
    assert sev_req["headers"]["apns-collapse-id"] == "alert-NWS-EXTREME-999"
    assert sev_req["body"]["aps"]["interruption-level"] == "time-sensitive"


@pytest.mark.asyncio
async def test_apns_410_clears_token_and_skips_dedup(tmp_path):
    """
    Verifies APNs HTTP 410 Unregistered clears apns_device_token in SQLite
    and does NOT commit dispatched_nws_alerts dedup ledger.
    """
    import httpx
    from app.services.push_worker import ApnsAlertClient

    key_path = _write_test_apns_p8(tmp_path)

    def handler_410(request: httpx.Request) -> httpx.Response:
        return httpx.Response(410, json={"reason": "Unregistered"})

    worker = PushWorker()
    worker._db_path = tmp_path / "test_apns_410.db"
    worker._init_sqlite()
    worker._apns_client = ApnsAlertClient(
        key_path=key_path,
        key_id="KEY1234567",
        team_id="TEAM123456",
        bundle_id="com.zuscast.mobile",
        use_sandbox=False,
        transport=httpx.MockTransport(handler_410),
    )

    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="ios_410_dev",
            apns_device_token="deadbeef" * 8,
            apns_environment="production",
            platform="ios",
            lat=42.26,
            lon=-83.77,
            timezone="America/New_York",
            notifications_enabled=True,
            dnd_enabled=False,
            severe_alerts_enabled=True,
        )
    )

    mock_telemetry = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteByMinuteRates=[0.0] * 61,
    )
    alert = WeatherAlertModel(
        id="NWS-410-TEST",
        event="Severe Thunderstorm Warning",
        headline="Warning",
        severity="Severe",
        urgency="Immediate",
    )

    with patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[alert])), \
         patch("app.services.push_worker.weather_service.get_forecast", new=AsyncMock(return_value=None)):

        res = await worker.evaluate_and_dispatch()
        assert res["dispatched"] == 0

    with worker._get_connection() as conn:
        row = conn.execute(
            "SELECT apns_device_token FROM push_subscriptions WHERE device_id = 'ios_410_dev'"
        ).fetchone()
        assert row["apns_device_token"] is None
        dedup_cnt = conn.execute(
            "SELECT COUNT(*) AS c FROM dispatched_nws_alerts WHERE device_id = 'ios_410_dev'"
        ).fetchone()["c"]
        assert dedup_cnt == 0


@pytest.mark.asyncio
async def test_expo_http_200_ticket_error_clears_token_and_skips_dedup(tmp_path):
    """
    Verifies:
    1. _dispatch_expo_batches parses HTTP 200 ticket errors (DeviceNotRegistered),
       clears expo_push_token, and skips dedup commit for failed tickets while keeping ok ones.
    2. Extreme NWS alerts use interruptionLevel == "time-sensitive" in Expo payload.
    """
    import json as _json
    import httpx

    worker = PushWorker()
    worker._db_path = tmp_path / "test_expo_tickets.db"
    worker._init_sqlite()

    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="expo_ok_dev",
            expo_push_token="ExponentPushToken[ok-token]",
            lat=42.26,
            lon=-83.77,
            timezone="America/New_York",
            notifications_enabled=True,
            dnd_enabled=False,
            severe_alerts_enabled=True,
        )
    )
    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="expo_dead_dev",
            expo_push_token="ExponentPushToken[dead-token]",
            lat=42.26,
            lon=-83.77,
            timezone="America/New_York",
            notifications_enabled=True,
            dnd_enabled=False,
            severe_alerts_enabled=True,
        )
    )

    captured_expo_payloads = []

    def expo_handler(request: httpx.Request) -> httpx.Response:
        batch = _json.loads(request.content.decode("utf-8"))
        captured_expo_payloads.extend(batch)
        tickets = []
        for item in batch:
            if item["to"] == "ExponentPushToken[dead-token]":
                tickets.append({"status": "error", "details": {"error": "DeviceNotRegistered"}})
            else:
                tickets.append({"status": "ok", "id": "ticket-ok"})
        return httpx.Response(200, json={"data": tickets})

    mock_telemetry = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteByMinuteRates=[0.0] * 61,
    )
    extreme_alert = WeatherAlertModel(
        id="NWS-EXPO-EXTREME",
        event="Tornado Warning",
        headline="Tornado Warning",
        severity="Extreme",
        urgency="Immediate",
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(expo_handler)) as mock_http:
        with patch("app.services.push_worker.http_pool.get_client", return_value=mock_http), \
             patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry)), \
             patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[extreme_alert])), \
             patch("app.services.push_worker.weather_service.get_forecast", new=AsyncMock(return_value=None)):

            res = await worker.evaluate_and_dispatch()
            assert res["dispatched"] == 1

    assert len(captured_expo_payloads) == 2
    assert all(p["interruptionLevel"] == "time-sensitive" for p in captured_expo_payloads)

    with worker._get_connection() as conn:
        dead_row = conn.execute(
            "SELECT expo_push_token FROM push_subscriptions WHERE device_id = 'expo_dead_dev'"
        ).fetchone()
        assert dead_row["expo_push_token"] is None
        ok_row = conn.execute(
            "SELECT expo_push_token FROM push_subscriptions WHERE device_id = 'expo_ok_dev'"
        ).fetchone()
        assert ok_row["expo_push_token"] == "ExponentPushToken[ok-token]"

        dedup_rows = conn.execute("SELECT device_id FROM dispatched_nws_alerts").fetchall()
        assert [r["device_id"] for r in dedup_rows] == ["expo_ok_dev"]


@pytest.mark.asyncio
async def test_location_endpoint_and_legacy_migration(tmp_path):
    """
    Verifies POST /api/v1/notifications/location updates cell only on 0.05° crossing,
    and _init_sqlite auto-migrates legacy tables missing apns_device_token/apns_environment/platform.
    """
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE push_subscriptions (
                device_id TEXT PRIMARY KEY,
                expo_push_token TEXT,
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
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.commit()

    worker = PushWorker()
    worker._db_path = db_path
    worker._init_sqlite()

    with worker._get_connection() as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(push_subscriptions)").fetchall()}
        assert {"apns_device_token", "apns_environment", "platform"}.issubset(cols)

    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="loc_ep_dev",
            apns_device_token="abc123",
            apns_environment="production",
            platform="ios",
            lat=42.26,
            lon=-83.77,
        )
    )

    client = TestClient(app)
    with patch("app.api.v1.endpoints.notifications.push_worker", worker):
        r_empty = client.post("/api/v1/notifications/location", json={"device_id": "  ", "lat": 42.26, "lon": -83.77})
        assert r_empty.status_code == 400

        r_same = client.post("/api/v1/notifications/location", json={"device_id": "loc_ep_dev", "lat": 42.262, "lon": -83.772})
        assert r_same.status_code == 200
        assert r_same.json() == {"updated": False}

        r_moved = client.post("/api/v1/notifications/location", json={"device_id": "loc_ep_dev", "lat": 42.33, "lon": -83.05})
        assert r_moved.status_code == 200
        assert r_moved.json() == {"updated": True}

        r_unknown = client.post("/api/v1/notifications/location", json={"device_id": "nonexistent", "lat": 42.33, "lon": -83.05})
        assert r_unknown.status_code == 200
        assert r_unknown.json() == {"updated": False}


@pytest.mark.asyncio
async def test_tier_c_cold_cell_throttling_and_cooldown(tmp_path):
    """
    Verifies Tier C cold-cell refresh:
    1. Fetches at most once per 60 minutes per unique 0.05° cell when cache is cold.
    2. Skips fetch when weather_service.is_open_meteo_cooling_down() is True.
    3. Skips fetch when weather_service._cache has a fresh entry.
    """
    worker = PushWorker()
    worker._db_path = tmp_path / "test_tier_c_cold.db"
    worker._init_sqlite()
    worker._dispatch_expo_batches = AsyncMock(return_value=set())

    await worker.register_subscription(
        PushSubscriptionRegisterRequest(
            device_id="tierc_dev_1",
            expo_push_token="ExponentPushToken[tierc-1]",
            lat=42.26,
            lon=-83.77,
            timezone="America/New_York",
            notifications_enabled=True,
            dnd_enabled=False,
            freeze_alert_enabled=True,
        )
    )

    mock_telemetry = RadarLocalTelemetry(
        inConusGrid=True,
        currentDbz=0.0,
        precipRateMmHr=0.0,
        minuteByMinuteRates=[0.0] * 61,
    )
    base_now = datetime(2026, 11, 14, 14, 0, tzinfo=timezone.utc)
    mock_wx = _build_rich_mock_wx(base_now)
    mock_get_forecast = AsyncMock(return_value=mock_wx)

    # 1. Open-Meteo cooling down -> 0 cold-cell fetches
    _MockDateTime._mock_now = base_now
    with patch("app.services.push_worker.datetime", _MockDateTime), \
         patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])), \
         patch("app.services.push_worker.weather_service.is_open_meteo_cooling_down", return_value=True), \
         patch("app.services.push_worker.weather_service._cache", {}), \
         patch("app.services.push_worker.weather_service.get_forecast", mock_get_forecast):

        await worker.evaluate_and_dispatch()
        assert mock_get_forecast.await_count == 0

    # 2. Not cooling down + cold cache -> 1 fetch; 10 min later -> still throttled (0 fetches)
    with patch("app.services.push_worker.datetime", _MockDateTime), \
         patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])), \
         patch("app.services.push_worker.weather_service.is_open_meteo_cooling_down", return_value=False), \
         patch("app.services.push_worker.weather_service._cache", {}), \
         patch("app.services.push_worker.weather_service.get_forecast", mock_get_forecast):

        await worker.evaluate_and_dispatch()
        assert mock_get_forecast.await_count == 1

        _MockDateTime._mock_now = base_now + timedelta(minutes=10)
        await worker.evaluate_and_dispatch()
        assert mock_get_forecast.await_count == 1

        # 3. 61 minutes later -> allowed again (2nd fetch)
        _MockDateTime._mock_now = base_now + timedelta(minutes=61)
        await worker.evaluate_and_dispatch()
        assert mock_get_forecast.await_count == 2

    # 4. Warm weather_service._cache -> skips get_forecast even after >60m
    _MockDateTime._mock_now = base_now + timedelta(minutes=130)
    warm_ts = _MockDateTime.fromtimestamp(_MockDateTime._mock_now.timestamp(), tz=timezone.utc)
    warm_cache = {"42.25:-83.75": {"cached_at": warm_ts, "data": mock_wx}}
    with patch("app.services.push_worker.datetime", _MockDateTime), \
         patch("app.services.push_worker.doppler_service.get_point_nowcast", new=AsyncMock(return_value=mock_telemetry)), \
         patch("app.services.push_worker.weather_service._fetch_nws_polygon_alerts", new=AsyncMock(return_value=[])), \
         patch("app.services.push_worker.weather_service.is_open_meteo_cooling_down", return_value=False), \
         patch("app.services.push_worker.weather_service._cache", warm_cache), \
         patch("app.services.push_worker.weather_service.get_forecast", mock_get_forecast):

        await worker.evaluate_and_dispatch()
        assert mock_get_forecast.await_count == 2



