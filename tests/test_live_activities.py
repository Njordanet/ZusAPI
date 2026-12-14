from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.models.weather import (
    DailyForecastModel,
    HourlyForecastModel,
    NowcastSummary,
    RadarLocalTelemetry,
    WeatherAlertModel,
    WeatherCondition,
    WeatherDataModel,
    WeatherResponse,
)
from app.services.live_activity_payload import (
    build_live_activity_payload_from_client_weather,
    build_live_activity_payload_from_weather_response,
    to_apns_content_state,
)
from app.services.live_activity_push import (
    APNS_MAX_PAYLOAD_BYTES,
    ApnsLiveActivityClient,
    run_live_activity_push_cycle,
)
from app.services.live_activity_store import LiveActivityStore


def _make_ephemeral_p8(tmp_path: Path) -> tuple[Path, Any]:
    """Generate a throwaway EC P-256 private key for tests only."""
    private_key = ec.generate_private_key(ec.SECP256R1())
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    key_path = tmp_path / "test_apns_key.p8"
    key_path.write_bytes(pem)
    return key_path, private_key.public_key()


def test_apns_jwt_signing_and_50min_cache(tmp_path: Path):
    key_path, pub_key = _make_ephemeral_p8(tmp_path)
    client = ApnsLiveActivityClient(
        key_path=str(key_path),
        key_id="KEY1234567",
        team_id="TEAM123456",
        bundle_id="com.zuscast.mobile",
        use_sandbox=False,
    )

    t0 = 1_790_000_000.0
    tok1 = client.get_auth_jwt(now=t0)
    header = jwt.get_unverified_header(tok1)
    assert header["alg"] == "ES256"
    assert header["kid"] == "KEY1234567"

    decoded = jwt.decode(tok1, pub_key, algorithms=["ES256"])
    assert decoded["iss"] == "TEAM123456"
    assert decoded["iat"] == int(t0)

    # Cached before 50 min
    tok2 = client.get_auth_jwt(now=t0 + 49 * 60)
    assert tok2 == tok1

    # Refreshed at/after 50 min
    tok3 = client.get_auth_jwt(now=t0 + 50 * 60 + 1)
    assert tok3 != tok1
    decoded3 = jwt.decode(tok3, pub_key, algorithms=["ES256"])
    assert decoded3["iat"] == int(t0 + 50 * 60 + 1)


def test_apns_payload_shapes_and_4kb_cap():
    content_state = {
        "kind": "alert",
        "title": "Winter Weather Advisory",
        "subtitle": "Until Tue 10 AM",
        "symbolName": "cloud.snow.fill",
        "accentHex": "38BDF8",
        "accentTone": "sky",
        "tempDisplay": "28°",
        "precipBadge": "WINTER MIX",
        "compactBadge": "Winter",
        "progress": 0.42,
        "minuteRates": [round((i % 10) * 0.1111, 4) for i in range(200)],
        "timelineStartLabel": "Winter now",
        "timelineEndLabel": "Tue 10a",
        "timelineAxisLabels": ["NOW", "5p", "3a", "12a", "Tue 10a"],
    }

    update_p = ApnsLiveActivityClient.build_update_payload(
        content_state, timestamp=1800000000, stale_date=1800004500
    )
    end_p = ApnsLiveActivityClient.build_end_payload(
        content_state, timestamp=1800000000, dismissal_date=1800000900
    )
    start_p = ApnsLiveActivityClient.build_start_payload(
        content_state,
        location_name="Ann Arbor",
        alert_title="Winter Weather Advisory",
        alert_body="Until Tue 10 AM",
        timestamp=1800000000,
        stale_date=1800004500,
    )

    assert start_p["aps"]["attributes-type"] == "ZusWeatherActivityAttributes"
    assert start_p["aps"]["attributes"] == {"locationName": "Ann Arbor"}
    assert start_p["aps"]["event"] == "start"
    assert update_p["aps"]["event"] == "update"
    assert end_p["aps"]["event"] == "end"

    for p in (update_p, end_p, start_p):
        cs = p["aps"]["content-state"]
        assert len(cs["minuteRates"]) <= 48
        raw = ApnsLiveActivityClient.serialize_payload(p)
        assert len(raw) <= APNS_MAX_PAYLOAD_BYTES


def _sample_weather_response(now_dt: datetime, alert_end_dt: datetime) -> WeatherResponse:
    hourly = []
    for h in range(18):
        t = now_dt.replace(minute=0, second=0, microsecond=0) + timedelta(hours=h)
        hourly.append(
            HourlyForecastModel(
                time=t,
                temperature=-1.5,
                condition=WeatherCondition.SNOW,
                wmoCode=73,
                precipitationChance=80 if h < 10 else 25,
                precipMm=1.4 if h < 8 else 0.2,
                snowAccumulationCm=1.2 if h < 8 else 0.0,
                precipType="snow",
            )
        )
    return WeatherResponse(
        current=WeatherDataModel(
            cityName="Ann Arbor",
            temperature=-1.5,
            feelsLike=-6.0,
            condition=WeatherCondition.SNOW,
            tempMin=-4.0,
            tempMax=0.0,
            humidity=86,
            windSpeed=16.0,
            windDirection=300,
            uvIndex=1.0,
            airPressure=1012.0,
        ),
        hourly=hourly,
        daily=[
            DailyForecastModel(
                date=now_dt,
                condition=WeatherCondition.SNOW,
                wmoCode=73,
                minTemperature=-4.0,
                maxTemperature=0.0,
                precipitationChance=85,
            )
        ],
        alerts=[
            WeatherAlertModel(
                id="urn:oid:test-winter-1",
                event="Winter Weather Advisory",
                headline="Winter Weather Advisory until Tue 10 AM",
                severity="Moderate",
                urgency="Expected",
                effective=(now_dt - timedelta(hours=1)).isoformat(),
                onset=(now_dt - timedelta(hours=1)).isoformat(),
                ends=alert_end_dt.isoformat(),
                expires=alert_end_dt.isoformat(),
            )
        ],
        nowcast=NowcastSummary(summaryText="Snow continuing", source="ZusAPI"),
        dopplerTelemetry=RadarLocalTelemetry(
            inConusGrid=True,
            precipRateMmHr=1.6,
            minuteRates60m=[1.6] * 60,
            radarPrecipPhase="snow",
        ),
        timezone="America/Detroit",
        utcOffsetSeconds=-18000,
        generatedAt=now_dt,
    )


@pytest.mark.asyncio
async def test_chaining_at_7h30m_and_410_deletion_and_end_flow(tmp_path: Path):
    key_path, _ = _make_ephemeral_p8(tmp_path)
    store = LiveActivityStore(path=tmp_path / "la.db")
    sent_requests: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        token = request.url.path.split("/")[-1]
        body = json.loads(request.content.decode("utf-8"))
        sent_requests.append({
            "token": token,
            "headers": dict(request.headers),
            "body": body,
        })
        if token == "expired-410-token":
            return httpx.Response(410, json={"reason": "Unregistered"})
        if token == "bad-device-token":
            return httpx.Response(400, json={"reason": "BadDeviceToken"})
        return httpx.Response(200)

    client = ApnsLiveActivityClient(
        key_path=str(key_path),
        key_id="KEY1234567",
        team_id="TEAM123456",
        bundle_id="com.zuscast.mobile",
        use_sandbox=False,
        transport=httpx.MockTransport(handler),
    )

    now_dt = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    alert_end_long = now_dt + timedelta(hours=12)
    resp = _sample_weather_response(now_dt, alert_end_long)

    async def fake_forecast(lat: float, lon: float, city: str):
        return resp

    async def fake_alerts_active():
        return {"urn:oid:test-winter-1"}, {"urn:oid:test-winter-1": alert_end_long}

    # 1) 7h 20m old -> routine update, NO chaining
    store.upsert(
        activity_token="act-7h20m",
        push_to_start_token="pts-token-1",
        kind="alert",
        alert_id="urn:oid:test-winter-1",
        alert_end=alert_end_long.isoformat(),
        lat=42.28,
        lon=-83.74,
        location_name="Ann Arbor",
        now=now_dt - timedelta(hours=7, minutes=20),
    )
    stats1 = await run_live_activity_push_cycle(
        store=store,
        apns_client=client,
        now=now_dt,
        fetch_forecast=fake_forecast,
        fetch_active_alerts=fake_alerts_active,
    )
    assert stats1["updated"] == 1
    assert stats1["chained"] == 0
    assert sent_requests[-1]["body"]["aps"]["event"] == "update"
    assert sent_requests[-1]["headers"]["apns-priority"] == "5"
    assert sent_requests[-1]["headers"]["apns-topic"] == "com.zuscast.mobile.push-type.liveactivity"

    # 2) 7h 35m old with alert extending past 8h -> chain (start to pts + end to old + delete old)
    sent_requests.clear()
    store.delete("act-7h20m")
    store.upsert(
        activity_token="act-7h35m",
        push_to_start_token="pts-token-1",
        kind="alert",
        alert_id="urn:oid:test-winter-1",
        alert_end=alert_end_long.isoformat(),
        lat=42.28,
        lon=-83.74,
        location_name="Ann Arbor",
        now=now_dt - timedelta(hours=7, minutes=35),
    )
    stats2 = await run_live_activity_push_cycle(
        store=store,
        apns_client=client,
        now=now_dt,
        fetch_forecast=fake_forecast,
        fetch_active_alerts=fake_alerts_active,
    )
    assert stats2["chained"] == 1
    assert store.count() == 0
    assert [r["body"]["aps"]["event"] for r in sent_requests] == ["start", "end"]
    assert sent_requests[0]["token"] == "pts-token-1"
    assert sent_requests[1]["token"] == "act-7h35m"

    # 3) 410 and BadDeviceToken -> deleted from store
    sent_requests.clear()
    store.upsert(
        activity_token="expired-410-token",
        kind="alert",
        alert_id="urn:oid:test-winter-1",
        alert_end=alert_end_long.isoformat(),
        lat=42.28,
        lon=-83.74,
        now=now_dt - timedelta(minutes=20),
    )
    store.upsert(
        activity_token="bad-device-token",
        kind="alert",
        alert_id="urn:oid:test-winter-1",
        alert_end=alert_end_long.isoformat(),
        lat=42.28,
        lon=-83.74,
        now=now_dt - timedelta(minutes=20),
    )
    stats3 = await run_live_activity_push_cycle(
        store=store,
        apns_client=client,
        now=now_dt,
        fetch_forecast=fake_forecast,
        fetch_active_alerts=fake_alerts_active,
    )
    assert stats3["deleted"] == 2
    assert store.count() == 0

    # 4) Alert past alertEnd -> sends event:end with dismissal-date = alertEnd + 15m and deletes row
    sent_requests.clear()
    past_end = now_dt - timedelta(minutes=2)

    async def fake_alerts_ended():
        return {"urn:oid:test-winter-1"}, {"urn:oid:test-winter-1": past_end}

    store.upsert(
        activity_token="act-ended",
        kind="alert",
        alert_id="urn:oid:test-winter-1",
        alert_end=past_end.isoformat(),
        lat=42.28,
        lon=-83.74,
        now=now_dt - timedelta(hours=2),
    )
    stats4 = await run_live_activity_push_cycle(
        store=store,
        apns_client=client,
        now=now_dt,
        fetch_forecast=fake_forecast,
        fetch_active_alerts=fake_alerts_ended,
    )
    assert stats4["ended"] == 1
    assert store.count() == 0
    assert sent_requests[0]["body"]["aps"]["event"] == "end"
    assert sent_requests[0]["body"]["aps"]["dismissal-date"] == int((past_end + timedelta(minutes=15)).timestamp())

    # 5) Cancelled alert (absent from active NWS alerts) -> sends event:end and deletes row
    sent_requests.clear()
    store.upsert(
        activity_token="act-cancelled",
        kind="alert",
        alert_id="urn:oid:cancelled-alert",
        alert_end=alert_end_long.isoformat(),
        lat=42.28,
        lon=-83.74,
        now=now_dt - timedelta(minutes=30),
    )
    stats5 = await run_live_activity_push_cycle(
        store=store,
        apns_client=client,
        now=now_dt,
        fetch_forecast=fake_forecast,
        fetch_active_alerts=fake_alerts_active,
    )
    assert stats5["ended"] == 1
    assert store.count() == 0
    assert sent_requests[0]["body"]["aps"]["event"] == "end"

    await client.aclose()


def test_live_activities_endpoints(tmp_path: Path):
    test_store = LiveActivityStore(path=tmp_path / "endpoints.db")
    now_dt = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    resp = _sample_weather_response(now_dt, now_dt + timedelta(hours=10))

    async def fake_get_forecast(**kwargs):
        return resp

    with (
        patch("app.api.v1.endpoints.live_activities.live_activity_store", test_store),
        patch("app.api.v1.endpoints.live_activities.weather_service.get_forecast", side_effect=fake_get_forecast),
    ):
        client = TestClient(app)
        reg_resp = client.post(
            "/api/v1/live-activities/register",
            json={
                "activityToken": "tok-abc-123456",
                "pushToStartToken": "pts-xyz-987654",
                "kind": "alert",
                "alertId": "urn:oid:test-winter-1",
                "alertEnd": (now_dt + timedelta(hours=10)).isoformat(),
                "lat": 42.28149,
                "lon": -83.74832,
                "locationName": "Ann Arbor",
                "units": {"temp": "F", "precip": "in"},
                "platform": "ios",
                "appVersion": "2.43.0",
            },
        )
        assert reg_resp.status_code == 200
        body = reg_resp.json()
        assert body["status"] == "registered"
        assert body["lat"] == 42.28
        assert body["lon"] == -83.75
        assert test_store.count() == 1

        payload_resp = client.get(
            "/api/v1/live-activities/payload",
            params={"lat": 42.28, "lon": -83.75, "tempUnit": "F", "precipUnit": "in", "locationName": "Ann Arbor"},
        )
        assert payload_resp.status_code == 200
        p_json = payload_resp.json()
        assert p_json["active"] is True
        assert p_json["payload"]["kind"] == "alert"
        assert p_json["payload"]["precipBadge"] == "WINTER MIX"

        unreg_resp = client.post(
            "/api/v1/live-activities/unregister",
            json={"activityToken": "tok-abc-123456"},
        )
        assert unreg_resp.status_code == 200
        assert unreg_resp.json()["deleted"] is True
        assert test_store.count() == 0


def test_js_python_golden_payload_parity():
    zus_root = Path(__file__).resolve().parents[2] / "Zus"
    ts_file = zus_root / "src" / "services" / "liveActivityService.ts"
    if not ts_file.exists():
        pytest.skip("Sibling Zus repo not present")

    now_ms = 1_797_264_000_000  # 2026-12-14T16:00:00Z

    def make_hourly(start_ms: int, hours: int, precip_mm: float, snow_cm: float, prob: int):
        out = []
        for i in range(hours):
            iso = datetime.fromtimestamp((start_ms + i * 3_600_000) / 1000.0, tz=timezone.utc).isoformat()
            out.append({
                "isoTime": iso,
                "precipMm": precip_mm,
                "snowAccumulationCm": snow_cm,
                "precipProb": prob,
                "precipType": "snow" if snow_cm > 0 else "rain",
            })
        return out

    fixtures: List[Dict[str, Any]] = [
        {
            "name": "winter_advisory_36h",
            "units": {"temp": "F", "precip": "in"},
            "weather": {
                "location": {"name": "Ann Arbor", "latitude": 42.2808, "longitude": -83.743},
                "fetchedAtIso": datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).isoformat(),
                "timezone": "America/Detroit",
                "utcOffsetSeconds": -18000,
                "current": {"tempC": -2.2, "condition": {"key": "snow", "wmoCode": 73}},
                "nowcast": {
                    "headline": "Snow continuing for the next hour.",
                    "isWet": True,
                    "isApproaching": False,
                    "maxRateMmHr": 1.8,
                    "hasDoppler": True,
                    "radarPrecipPhase": "snow",
                    "precipNoun": "snow",
                    "minuteRates": [1.5 if i < 40 else 0.8 for i in range(61)],
                },
                "hourly": make_hourly(now_ms, 24, 1.4, 1.3, 85),
                "alerts": [
                    {
                        "id": "alert-winter-1",
                        "event": "Winter Weather Advisory",
                        "headline": "Winter Weather Advisory",
                        "severity": "Moderate",
                        "effective": datetime.fromtimestamp((now_ms - 3_600_000) / 1000.0, tz=timezone.utc).isoformat(),
                        "ends": datetime.fromtimestamp((now_ms + 36 * 3_600_000) / 1000.0, tz=timezone.utc).isoformat(),
                        "expires": datetime.fromtimestamp((now_ms + 36 * 3_600_000) / 1000.0, tz=timezone.utc).isoformat(),
                    }
                ],
            },
        },
        {
            "name": "severe_tstorm_45m",
            "units": {"temp": "F", "precip": "in"},
            "weather": {
                "location": {"name": "Norman", "latitude": 35.2226, "longitude": -97.4395},
                "fetchedAtIso": datetime.fromtimestamp((now_ms - 120_000) / 1000.0, tz=timezone.utc).isoformat(),
                "timezone": "America/Chicago",
                "utcOffsetSeconds": -21600,
                "current": {"tempC": 24.4, "condition": {"key": "thunderstorm", "wmoCode": 95}},
                "nowcast": {
                    "headline": "Rain continuing for ~30 min.",
                    "isWet": True,
                    "isApproaching": False,
                    "maxRateMmHr": 12.5,
                    "hasDoppler": True,
                    "radarPrecipPhase": "rain",
                    "precipNoun": "rain",
                    "minuteRates": [10.0 if i < 35 else 0.0 for i in range(61)],
                },
                "hourly": make_hourly(now_ms, 6, 8.0, 0.0, 90),
                "alerts": [
                    {
                        "id": "alert-tor-1",
                        "event": "Severe Thunderstorm Warning",
                        "headline": "Severe Thunderstorm Warning",
                        "severity": "Severe",
                        "effective": datetime.fromtimestamp((now_ms - 600_000) / 1000.0, tz=timezone.utc).isoformat(),
                        "ends": datetime.fromtimestamp((now_ms + 45 * 60_000) / 1000.0, tz=timezone.utc).isoformat(),
                        "expires": datetime.fromtimestamp((now_ms + 45 * 60_000) / 1000.0, tz=timezone.utc).isoformat(),
                    }
                ],
            },
        },
        {
            "name": "dry_high_wind_warning",
            "units": {"temp": "C", "precip": "mm"},
            "weather": {
                "location": {"name": "Denver", "latitude": 39.7392, "longitude": -104.9903},
                "fetchedAtIso": datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).isoformat(),
                "timezone": "America/Denver",
                "utcOffsetSeconds": -25200,
                "current": {"tempC": 11.6, "condition": {"key": "clear", "wmoCode": 0}},
                "nowcast": {
                    "headline": "No precipitation expected in the next hour.",
                    "isWet": False,
                    "isApproaching": False,
                    "maxRateMmHr": 0.0,
                    "hasDoppler": True,
                    "minuteRates": [0.0] * 61,
                },
                "hourly": make_hourly(now_ms, 12, 0.0, 0.0, 5),
                "alerts": [
                    {
                        "id": "alert-wind-1",
                        "event": "High Wind Warning",
                        "headline": "High Wind Warning",
                        "severity": "Severe",
                        "effective": datetime.fromtimestamp((now_ms + 30 * 60_000) / 1000.0, tz=timezone.utc).isoformat(),
                        "ends": datetime.fromtimestamp((now_ms + 8 * 3_600_000) / 1000.0, tz=timezone.utc).isoformat(),
                        "expires": datetime.fromtimestamp((now_ms + 8 * 3_600_000) / 1000.0, tz=timezone.utc).isoformat(),
                    }
                ],
            },
        },
        {
            "name": "imminent_rain_nowcast",
            "units": {"temp": "F", "precip": "in"},
            "weather": {
                "location": {"name": "Seattle", "latitude": 47.6062, "longitude": -122.3321},
                "fetchedAtIso": datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).isoformat(),
                "timezone": "America/Los_Angeles",
                "utcOffsetSeconds": -28800,
                "current": {"tempC": 8.4, "condition": {"key": "overcast", "wmoCode": 3}},
                "nowcast": {
                    "headline": "Rain starting in ~12 min.",
                    "isWet": False,
                    "isApproaching": True,
                    "maxRateMmHr": 3.2,
                    "hasDoppler": True,
                    "radarPrecipPhase": "rain",
                    "precipNoun": "rain",
                    "minuteRates": [0.0 if i < 12 else 2.6 for i in range(61)],
                },
                "hourly": make_hourly(now_ms, 6, 2.0, 0.0, 75),
                "alerts": [],
            },
        },
    ]

    node_script = r"""
const fs = require('fs');
const path = require('path');
const Module = require('module');
const ts = require(path.join(process.env.ZUS_ROOT, 'node_modules/typescript'));

const origLoad = Module._load;
Module._load = function(request, parent, isMain) {
  if (request === 'react-native') {
    return {
      Platform: { OS: 'ios' },
      DeviceEventEmitter: { addListener: () => ({ remove: () => {} }) },
      NativeEventEmitter: class { addListener() { return { remove: () => {} }; } },
      NativeModules: {},
    };
  }
  if (request === '@react-native-async-storage/async-storage') {
    return { default: { getItem: async () => null, setItem: async () => {}, removeItem: async () => {} } };
  }
  if (request === '../constants/releaseNotes') {
    return { CURRENT_APP_VERSION: 'v2.42.0' };
  }
  if (request === '../theme/colors') {
    return { Colors: { condSnow: '#fff', condHeavyRain: '#00f', condRain: '#0af', condLightRain: '#8df' } };
  }
  if (request === './weatherService') {
    return {
      convertTempValue: (tempC, unit = 'F') => (unit === 'C' ? tempC : tempC * 1.8 + 32),
      getZusApiHosts: () => ['https://api.zuscast.com/api/v1'],
    };
  }
  if (request === '../hooks/useSettings') {
    return {
      formatPrecipRate: (mmHr, unit) => {
        const safe = Number.isFinite(mmHr) && mmHr > 0 ? mmHr : 0;
        if (unit === 'in') {
          if (safe <= 0) return { formatted: '0.00 in/hr' };
          const inHr = safe / 25.4;
          const str = inHr < 0.01 ? '<0.01' : inHr.toFixed(2);
          return { formatted: `${str} in/hr` };
        }
        if (safe <= 0) return { formatted: '0.0 mm/hr' };
        const str = safe < 0.1 ? '<0.1' : safe.toFixed(1);
        return { formatted: `${str} mm/hr` };
      },
    };
  }
  return origLoad.apply(this, arguments);
};

require.extensions['.ts'] = function(mod, filename) {
  const src = fs.readFileSync(filename, 'utf8');
  const out = ts.transpileModule(src, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, esModuleInterop: true },
    fileName: filename,
  });
  return mod._compile(out.outputText, filename);
};

const { buildLiveActivityPayload } = require(path.join(process.env.ZUS_ROOT, 'src/services/liveActivityService.ts'));
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = {};
for (const fx of input.fixtures) {
  results[fx.name] = buildLiveActivityPayload(
    fx.weather,
    { tempUnit: fx.units.temp, precipUnit: fx.units.precip },
    input.nowMs
  );
}
process.stdout.write(JSON.stringify(results));
"""

    proc = subprocess.run(
        ["node", "-e", node_script],
        input=json.dumps({"fixtures": fixtures, "nowMs": now_ms}),
        text=True,
        capture_output=True,
        env={"PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin", "ZUS_ROOT": str(zus_root)},
        check=True,
    )
    js_results = json.loads(proc.stdout)

    for fx in fixtures:
        py_payload = build_live_activity_payload_from_client_weather(
            fx["weather"], units=fx["units"], now_ms=now_ms
        )
        assert py_payload is not None, fx["name"]
        js_payload = js_results[fx["name"]]
        assert js_payload is not None, fx["name"]
        assert to_apns_content_state(py_payload) == to_apns_content_state(js_payload), fx["name"]


@pytest.mark.asyncio
async def test_chaining_read_timeout_does_not_retry_push_to_start(tmp_path: Path):
    key_path, _ = _make_ephemeral_p8(tmp_path)
    store = LiveActivityStore(path=tmp_path / "timeout.db")
    sent_requests: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        token = request.url.path.split("/")[-1]
        body = json.loads(request.content.decode("utf-8"))
        sent_requests.append({"token": token, "body": body})
        if token == "pts-token-timeout":
            raise httpx.ReadTimeout("", request=request)
        return httpx.Response(200)

    client = ApnsLiveActivityClient(
        key_path=str(key_path),
        key_id="KEY1234567",
        team_id="TEAM123456",
        bundle_id="com.zuscast.mobile",
        use_sandbox=False,
        transport=httpx.MockTransport(handler),
    )

    now_dt = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    alert_end_long = now_dt + timedelta(hours=12)
    resp = _sample_weather_response(now_dt, alert_end_long)

    async def fake_forecast(lat: float, lon: float, city: str):
        return resp

    async def fake_alerts_active():
        return {"urn:oid:test-winter-1"}, {"urn:oid:test-winter-1": alert_end_long}

    store.upsert(
        activity_token="act-timeout",
        push_to_start_token="pts-token-timeout",
        kind="alert",
        alert_id="urn:oid:test-winter-1",
        alert_end=alert_end_long.isoformat(),
        lat=42.28,
        lon=-83.74,
        location_name="Ann Arbor",
        now=now_dt - timedelta(hours=7, minutes=35),
    )

    stats1 = await run_live_activity_push_cycle(
        store=store,
        apns_client=client,
        now=now_dt,
        fetch_forecast=fake_forecast,
        fetch_active_alerts=fake_alerts_active,
    )
    assert stats1["chained"] == 0
    assert stats1["updated"] == 1
    rows = store.list_all()
    assert len(rows) == 1
    assert rows[0]["chain_attempted_at"] is not None

    stats2 = await run_live_activity_push_cycle(
        store=store,
        apns_client=client,
        now=now_dt + timedelta(minutes=15),
        fetch_forecast=fake_forecast,
        fetch_active_alerts=fake_alerts_active,
    )
    assert stats2["chained"] == 0
    assert stats2["updated"] == 1

    start_requests = [r for r in sent_requests if r["body"]["aps"]["event"] == "start"]
    assert len(start_requests) == 1
    assert start_requests[0]["token"] == "pts-token-timeout"
    update_requests = [r for r in sent_requests if r["body"]["aps"]["event"] == "update"]
    assert len(update_requests) == 2

    await client.aclose()


@pytest.mark.asyncio
async def test_chaining_read_timeout_detects_concurrent_successor_registration(tmp_path: Path):
    key_path, _ = _make_ephemeral_p8(tmp_path)
    store = LiveActivityStore(path=tmp_path / "race.db")
    sent_requests: List[Dict[str, Any]] = []

    now_dt = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    alert_end_long = now_dt + timedelta(hours=12)
    resp = _sample_weather_response(now_dt, alert_end_long)

    def handler(request: httpx.Request) -> httpx.Response:
        token = request.url.path.split("/")[-1]
        body = json.loads(request.content.decode("utf-8"))
        sent_requests.append({"token": token, "body": body})
        if token == "pts-token-race":
            store.upsert(
                activity_token="act-new-race",
                push_to_start_token="pts-token-race",
                kind="alert",
                alert_id="urn:oid:test-winter-1",
                alert_end=alert_end_long.isoformat(),
                lat=42.28,
                lon=-83.74,
                location_name="Ann Arbor",
                now=now_dt + timedelta(seconds=1),
            )
            raise httpx.ReadTimeout("", request=request)
        return httpx.Response(200)

    client = ApnsLiveActivityClient(
        key_path=str(key_path),
        key_id="KEY1234567",
        team_id="TEAM123456",
        bundle_id="com.zuscast.mobile",
        use_sandbox=False,
        transport=httpx.MockTransport(handler),
    )

    async def fake_forecast(lat: float, lon: float, city: str):
        return resp

    async def fake_alerts_active():
        return {"urn:oid:test-winter-1"}, {"urn:oid:test-winter-1": alert_end_long}

    store.upsert(
        activity_token="act-old-race",
        push_to_start_token="pts-token-race",
        kind="alert",
        alert_id="urn:oid:test-winter-1",
        alert_end=alert_end_long.isoformat(),
        lat=42.28,
        lon=-83.74,
        location_name="Ann Arbor",
        now=now_dt - timedelta(hours=7, minutes=35),
    )

    stats1 = await run_live_activity_push_cycle(
        store=store,
        apns_client=client,
        now=now_dt,
        fetch_forecast=fake_forecast,
        fetch_active_alerts=fake_alerts_active,
    )
    assert stats1["chained"] == 1
    assert stats1["deleted"] == 1
    assert [r["activity_token"] for r in store.list_all()] == ["act-new-race"]
    assert any(
        r["token"] == "act-old-race" and r["body"]["aps"]["event"] == "end"
        for r in sent_requests
    )

    stats2 = await run_live_activity_push_cycle(
        store=store,
        apns_client=client,
        now=now_dt + timedelta(minutes=1),
        fetch_forecast=fake_forecast,
        fetch_active_alerts=fake_alerts_active,
    )
    assert stats2["chained"] == 0
    assert stats2["updated"] == 1
    start_requests = [r for r in sent_requests if r["body"]["aps"]["event"] == "start"]
    assert len(start_requests) == 1

    await client.aclose()


@pytest.mark.asyncio
async def test_cycle_deduplicates_multiple_rows_for_same_push_to_start_token(tmp_path: Path):
    key_path, _ = _make_ephemeral_p8(tmp_path)
    store = LiveActivityStore(path=tmp_path / "dedup.db")
    sent_requests: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        token = request.url.path.split("/")[-1]
        body = json.loads(request.content.decode("utf-8"))
        sent_requests.append({"token": token, "body": body})
        return httpx.Response(200)

    client = ApnsLiveActivityClient(
        key_path=str(key_path),
        key_id="KEY1234567",
        team_id="TEAM123456",
        bundle_id="com.zuscast.mobile",
        use_sandbox=False,
        transport=httpx.MockTransport(handler),
    )

    now_dt = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    alert_end_long = now_dt + timedelta(hours=12)
    resp = _sample_weather_response(now_dt, alert_end_long)

    async def fake_forecast(lat: float, lon: float, city: str):
        return resp

    async def fake_alerts_active():
        return {"urn:oid:test-winter-1"}, {"urn:oid:test-winter-1": alert_end_long}

    for tok, mins_ago in (("act-dup-1", 35), ("act-dup-2", 20), ("act-dup-3", 5)):
        store.upsert(
            activity_token=tok,
            push_to_start_token="pts-dup",
            kind="alert",
            alert_id="urn:oid:test-winter-1",
            alert_end=alert_end_long.isoformat(),
            lat=42.28,
            lon=-83.74,
            location_name="Ann Arbor",
            now=now_dt - timedelta(minutes=mins_ago),
        )

    stats = await run_live_activity_push_cycle(
        store=store,
        apns_client=client,
        now=now_dt,
        fetch_forecast=fake_forecast,
        fetch_active_alerts=fake_alerts_active,
    )
    assert stats["updated"] == 1
    assert stats["ended"] == 2
    assert stats["deleted"] == 2
    assert store.count() == 1
    assert store.list_all()[0]["activity_token"] == "act-dup-3"
    assert store.is_recently_ended("act-dup-1", now=now_dt) is True
    assert store.is_recently_ended("act-dup-2", now=now_dt) is True

    ended_reqs = [r for r in sent_requests if r["body"]["aps"]["event"] == "end"]
    assert {r["token"] for r in ended_reqs} == {"act-dup-1", "act-dup-2"}
    for r in ended_reqs:
        assert r["body"]["aps"]["dismissal-date"] == int(now_dt.timestamp())

    update_reqs = [r for r in sent_requests if r["body"]["aps"]["event"] == "update"]
    assert [r["token"] for r in update_reqs] == ["act-dup-3"]

    await client.aclose()


def test_register_supersedes_older_token_and_ignores_late_reregister(tmp_path: Path):
    key_path, _ = _make_ephemeral_p8(tmp_path)
    test_store = LiveActivityStore(path=tmp_path / "supersede.db")
    sent_requests: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        token = request.url.path.split("/")[-1]
        body = json.loads(request.content.decode("utf-8"))
        sent_requests.append({"token": token, "body": body})
        return httpx.Response(200)

    mock_apns = ApnsLiveActivityClient(
        key_path=str(key_path),
        key_id="KEY1234567",
        team_id="TEAM123456",
        bundle_id="com.zuscast.mobile",
        use_sandbox=False,
        transport=httpx.MockTransport(handler),
    )

    now_dt = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    resp = _sample_weather_response(now_dt, now_dt + timedelta(hours=10))

    async def fake_get_forecast(**kwargs):
        return resp

    with (
        patch("app.api.v1.endpoints.live_activities.live_activity_store", test_store),
        patch("app.api.v1.endpoints.live_activities.apns_live_activity_client", mock_apns),
        patch("app.api.v1.endpoints.live_activities.weather_service.get_forecast", side_effect=fake_get_forecast),
    ):
        client = TestClient(app)
        base_payload = {
            "pushToStartToken": "pts-shared-1",
            "kind": "alert",
            "alertId": "urn:oid:test-winter-1",
            "alertEnd": (now_dt + timedelta(hours=10)).isoformat(),
            "lat": 42.28149,
            "lon": -83.74832,
            "locationName": "Ann Arbor",
            "units": {"temp": "F", "precip": "in"},
            "platform": "ios",
            "appVersion": "2.43.0",
        }

        reg_a = client.post(
            "/api/v1/live-activities/register",
            json={**base_payload, "activityToken": "tok-old-123456"},
        )
        assert reg_a.status_code == 200
        assert reg_a.json()["status"] == "registered"
        assert test_store.count() == 1

        reg_b = client.post(
            "/api/v1/live-activities/register",
            json={**base_payload, "activityToken": "tok-new-123456"},
        )
        assert reg_b.status_code == 200
        b_json = reg_b.json()
        assert b_json["status"] == "registered"
        assert b_json["superseded"] == 1
        assert test_store.count() == 1
        assert test_store.list_all()[0]["activity_token"] == "tok-new-123456"
        assert any(
            r["token"] == "tok-old-123456" and r["body"]["aps"]["event"] == "end"
            for r in sent_requests
        )

        late_a = client.post(
            "/api/v1/live-activities/register",
            json={**base_payload, "activityToken": "tok-old-123456"},
        )
        assert late_a.status_code == 200
        assert late_a.json() == {"status": "ignored_ended", "activityToken": "tok-old-123456"}
        assert test_store.count() == 1
        assert test_store.list_all()[0]["activity_token"] == "tok-new-123456"
        assert not any(
            r["token"] == "tok-new-123456" and r["body"]["aps"]["event"] == "end"
            for r in sent_requests
        )
