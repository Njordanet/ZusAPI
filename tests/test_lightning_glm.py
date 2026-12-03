import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.models.weather import LightningStrike
from app.services.lightning_service import LightningService, _unpack_cf_array


class _FakeDataset:
    def __init__(self, data: np.ndarray, attrs: Dict[str, Any]):
        self._data = data
        self.attrs = attrs

    def __getitem__(self, key):
        return self._data


class _FakeH5File:
    def __init__(self, datasets: Dict[str, _FakeDataset], attrs: Dict[str, Any]):
        self._datasets = datasets
        self.attrs = attrs

    def __contains__(self, key: str) -> bool:
        return key in self._datasets

    def __getitem__(self, key: str) -> _FakeDataset:
        return self._datasets[key]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


# ==============================================================================
# 1. CF _Unsigned UNPACKING & GLM ARRAY EXTRACTION (h5py SHIM)
# ==============================================================================


def test_glm_cf_unsigned_uint16_int16_unpacking():
    """
    _unpack_cf_array reinterprets signed int16 bits as uint16 when _Unsigned=b'true',
    applies _FillValue masking to NaN, and applies scale_factor + add_offset.
    """
    # -1 as int16 == 65535 as uint16 (_FillValue); -32768 as int16 == 32768 as uint16
    raw_i16 = np.array([100, -32768, -1], dtype=np.int16)
    ds = _FakeDataset(
        raw_i16,
        attrs={
            "_Unsigned": b"true",
            "_FillValue": np.int16(-1),
            "scale_factor": np.float64(0.01),
            "add_offset": np.float64(10.0),
        },
    )
    unpacked = _unpack_cf_array(ds)
    assert unpacked[0] == pytest.approx(100 * 0.01 + 10.0, abs=1e-6)
    assert unpacked[1] == pytest.approx(32768 * 0.01 + 10.0, abs=1e-6)
    assert np.isnan(unpacked[2])

    # Native uint16 with string "true" and no FillValue
    raw_u16 = np.array([1000, 2000], dtype=np.uint16)
    ds_u = _FakeDataset(
        raw_u16,
        attrs={
            "_Unsigned": "true",
            "scale_factor": 0.5,
            "add_offset": -100.0,
        },
    )
    unpacked_u = _unpack_cf_array(ds_u)
    assert unpacked_u[0] == pytest.approx(400.0)
    assert unpacked_u[1] == pytest.approx(900.0)


def test_glm_parse_bytes_with_mocked_h5py(monkeypatch):
    """parse_glm_bytes extracts valid quality_flag==0 flashes via shimmed h5py."""
    fake_file = _FakeH5File(
        datasets={
            "flash_lat": _FakeDataset(
                np.array([2500, 2600, 2700], dtype=np.int16),
                {"_Unsigned": b"true", "scale_factor": 0.01, "add_offset": 0.0},
            ),
            "flash_lon": _FakeDataset(
                np.array([-8000, -8100, -8200], dtype=np.int16),
                {"scale_factor": 0.01, "add_offset": 0.0},
            ),
            "flash_time_offset_of_first_event": _FakeDataset(
                np.array([10, 20, 30], dtype=np.int16),
                {"_Unsigned": b"true", "scale_factor": 0.1, "add_offset": 0.0},
            ),
            "flash_quality_flag": _FakeDataset(np.array([0, 1, 0], dtype=np.int16), {}),
            "flash_energy": _FakeDataset(np.array([1e-13, 2e-13, 5e-13], dtype=np.float64), {}),
        },
        attrs={"time_coverage_start": "2026-11-24T12:00:00.0Z"},
    )

    class _FakeH5py:
        @staticmethod
        def File(bio, mode="r"):
            return fake_file

    monkeypatch.setattr("app.services.lightning_service.h5py", _FakeH5py)
    svc = LightningService()
    lats, lons, ts_arr, ka_arr = svc.parse_glm_bytes(b"fake_nc_bytes")

    # Index 1 has flash_quality_flag == 1 so it must be filtered out
    assert lats.tolist() == pytest.approx([25.0, 27.0], abs=1e-5)
    assert lons.tolist() == pytest.approx([-80.0, -82.0], abs=1e-5)
    base_epoch = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc).timestamp()
    assert ts_arr.tolist() == pytest.approx([base_epoch + 1.0, base_epoch + 3.0], abs=1e-4)
    assert np.all((ka_arr >= 5.0) & (ka_arr <= 250.0))


# ==============================================================================
# 2. FILE / FLASH DEDUPLICATION & 60K ROLLING BUFFER CAP EVICTION
# ==============================================================================


@pytest.mark.asyncio
async def test_glm_file_key_and_flash_dedup(monkeypatch):
    """_fetch_satellite_unseen skips seen keys; ingest_flashes deduplicates intra-batch & buffer."""
    svc = LightningService()
    svc.available = True

    downloaded_keys: List[str] = []

    class _FakeResp:
        def __init__(self, key: str):
            self.status_code = 200
            self.content = key.encode("utf-8")

    class _FakeClient:
        async def get(self, url: str, timeout=None):
            key = url.split("amazonaws.com/")[-1]
            downloaded_keys.append(key)
            return _FakeResp(key)

    parsed_lat = np.array([35.0], dtype=np.float64)
    parsed_lon = np.array([-95.0], dtype=np.float64)
    parsed_ts = np.array([time.time()], dtype=np.float64)
    parsed_ka = np.array([25.0], dtype=np.float64)

    with patch("app.services.lightning_service.http_pool.get_client", return_value=_FakeClient()), \
         patch.object(svc, "parse_glm_bytes", return_value=(parsed_lat, parsed_lon, parsed_ts, parsed_ka)):
        keys = ["GLM-L2-LCFA/2026/328/12/a.nc", "GLM-L2-LCFA/2026/328/12/b.nc"]
        res1 = await svc._fetch_satellite_unseen(svc.GOES_EAST_PRIMARY_URL, keys)
        assert len(res1) == 2
        assert len(downloaded_keys) == 2

        # Second pass with overlapping + 1 new key only downloads the unseen key
        res2 = await svc._fetch_satellite_unseen(
            svc.GOES_EAST_PRIMARY_URL,
            keys + ["GLM-L2-LCFA/2026/328/12/c.nc"],
        )
        assert len(res2) == 1
        assert downloaded_keys[-1].endswith("c.nc")

    # Flash deduplication: dual-satellite overlap within <=2.0s & <=0.05 deg
    now_ts = time.time()
    added1 = svc.ingest_flashes(
        lats=[35.00, 35.01, 35.50],
        lons=[-95.00, -95.01, -95.50],
        timestamps=[now_ts - 5.0, now_ts - 4.2, now_ts - 4.0],
        ka_values=[20.0, 22.0, 30.0],
        now_ts=now_ts,
    )
    assert added1 == 2  # 2nd flash deduped against 1st within batch

    # Re-ingesting near-duplicate against buffer drops it while admitting distinct flash
    added2 = svc.ingest_flashes(
        lats=[35.02, 36.00],
        lons=[-95.02, -96.00],
        timestamps=[now_ts - 4.5, now_ts - 2.0],
        ka_values=[25.0, 40.0],
        now_ts=now_ts,
    )
    assert added2 == 1
    assert svc._buffer[2].size == 3


def test_glm_60k_rolling_cap_eviction():
    """Ring buffer defaults to 60,000 max flashes and evicts oldest flashes on overflow."""
    svc = LightningService()
    assert svc._max_flashes == 60000

    n = 60050
    now_ts = time.time()
    # Space timestamps by 2.5s? Wait: 60050 * 2.5s > 86400s (24h retention!).
    # Space timestamps by 1.0s (< 86400s total span) and vary lat/lon by >0.05 deg grid so none are deduped.
    idx = np.arange(n, dtype=np.float64)
    ts_vals = now_ts - (n - idx) * 1.0  # spans ~16.7 hours, all within 24h
    lats = -40.0 + (idx % 1600) * 0.055
    lons = -170.0 + (idx // 1600) * 0.10

    added = svc.ingest_flashes(lats, lons, ts_vals, np.full(n, 18.0), now_ts=now_ts)
    assert added == n
    assert svc._buffer[2].size == 60000
    # Oldest 50 flashes must have been evicted; earliest surviving timestamp matches idx=50
    assert svc._buffer[2][0] == pytest.approx(ts_vals[50], abs=1e-6)
    assert svc._buffer[2][-1] == pytest.approx(ts_vals[-1], abs=1e-6)


# ==============================================================================
# 3. VECTORIZED query_nearby DISTANCE & BEARING MATH + ENDPOINT THREAT ESCALATION
# ==============================================================================


def test_glm_query_nearby_distance_and_bearing_math():
    """query_nearby computes accurate haversine distance, forward bearing, and 24h vs window counts."""
    svc = LightningService()
    now_ts = 1_800_000_000.0
    origin_lat, origin_lon = 40.0, -90.0

    # 1 deg latitude north ~ 111.19 km? Keep within radius_km=150:
    # 0.1 deg north (~11.12 km, bearing ~0.0 deg),
    # 0.2 deg east (~17.04 km, bearing ~90.0 deg),
    # 0.3 deg south (~33.36 km, bearing ~180.0 deg),
    # Old strike 3h ago inside radius (counted in 24h count, outside 60m window),
    # Far strike 3 deg away (~333 km, excluded from radius=50 km).
    svc.ingest_flashes(
        lats=[40.10, 40.00, 39.70, 40.05, 43.00],
        lons=[-90.00, -89.80, -90.00, -90.00, -90.00],
        timestamps=[now_ts - 600.0, now_ts - 300.0, now_ts - 120.0, now_ts - 10800.0, now_ts - 60.0],
        ka_values=[15.0, 22.0, 35.0, 12.0, 50.0],
        now_ts=now_ts,
    )

    count_24h, nearest, recent = svc.query_nearby(
        lat=origin_lat,
        lon=origin_lon,
        radius_km=50.0,
        window_minutes=60,
        max_strikes=60,
        now_ts=now_ts,
    )
    assert count_24h == 4  # 3 in window + 1 at 3h ago; excludes 333km strike
    assert nearest is not None
    expected_north_km = round(2.0 * 6371.0 * math.sin(math.radians(0.10) / 2.0), 2)
    assert nearest.distanceKm == pytest.approx(expected_north_km, abs=0.05)
    assert nearest.bearingDegrees == pytest.approx(0.0, abs=0.2)

    assert len(recent) == 3
    # Sorted newest-first: -120s (south, 180 deg), -300s (east, ~90 deg), -600s (north, 0 deg)
    assert recent[0].bearingDegrees == pytest.approx(180.0, abs=0.2)
    assert recent[1].bearingDegrees == pytest.approx(90.0, abs=0.5)
    assert recent[2].bearingDegrees == pytest.approx(0.0, abs=0.2)


def test_glm_endpoint_threat_escalation(monkeypatch):
    """GET /api/v1/lightning escalates threat level across <=15km, <=40km, and strikesCount24h > 0."""
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)
    monkeypatch.setattr(settings, "glm_enabled", True)

    client = TestClient(app)

    class _DryResp:
        status_code = 200

        def json(self):
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:00")
            return {
                "current": {"weather_code": 0},
                "hourly": {"time": [now_str], "cape": [10.0], "lifted_index": [4.0]},
            }

    class _DryClient:
        async def get(self, url, params=None, timeout=None):
            return _DryResp()

    def _make_strike(dist_km: float) -> LightningStrike:
        return LightningStrike(
            latitude=40.7,
            longitude=-74.0,
            distanceKm=dist_km,
            bearingDegrees=90.0,
            intensityKa=25.0,
            timestamp=datetime.now(timezone.utc),
        )

    with patch("app.api.v1.endpoints.lightning.weather_service._cache", {}), \
         patch("app.api.v1.endpoints.lightning.http_pool.get_client", return_value=_DryClient()):

        # 1. <= 15 km -> "Divine Wrath (Severe)"
        s12 = _make_strike(12.4)
        with patch(
            "app.api.v1.endpoints.lightning.lightning_service.query_nearby",
            return_value=(3, s12, [s12]),
        ):
            r_sev = client.get("/api/v1/lightning?lat=40.71&lon=-74.00")
        assert r_sev.status_code == 200
        assert r_sev.json()["stormThreatLevel"] == "Divine Wrath (Severe)"

        # 2. <= 40 km -> "High"
        s28 = _make_strike(28.0)
        with patch(
            "app.api.v1.endpoints.lightning.lightning_service.query_nearby",
            return_value=(2, s28, [s28]),
        ):
            r_high = client.get("/api/v1/lightning?lat=40.71&lon=-74.00")
        assert r_high.status_code == 200
        assert r_high.json()["stormThreatLevel"] == "High"

        # 3. strikesCount24h > 0 (older strike outside 60m window or >40km) -> "Moderate"
        with patch(
            "app.api.v1.endpoints.lightning.lightning_service.query_nearby",
            return_value=(5, None, []),
        ):
            r_mod = client.get("/api/v1/lightning?lat=40.71&lon=-74.00")
        assert r_mod.status_code == 200
        assert r_mod.json()["stormThreatLevel"] == "Moderate"
