import gzip
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import pytest

from app.config import settings
from app.services.doppler_service import DopplerGridFrame, DopplerRadarService, _mmhr_from_dbz
from app.services.mrms_dualpol_service import MrmsDualPolService


def _make_textured_patch(h: int, w: int, r0: int, c0: int, radius: int = 20, peak_idx: int = 155) -> np.ndarray:
    grid = np.zeros((h, w), dtype=np.uint8)
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    d = np.hypot(yy, xx)
    d1 = np.hypot(yy - radius * 0.35, xx + radius * 0.25)
    sig = 75.0 * np.exp(-(d ** 2) / (2.0 * (radius * 0.45) ** 2)) + 45.0 * np.exp(-(d1 ** 2) / (2.0 * (radius * 0.2) ** 2))
    patch = np.where(d <= radius, np.clip(np.round(85.0 + sig), 105, peak_idx), 0).astype(np.uint8)
    grid[r0 - radius : r0 + radius + 1, c0 - radius : c0 + radius + 1] = patch
    return grid


# ==============================================================================
# 1. HRRR 23.2N PADDING, DUAL-POL SNOW 8.0 dBZ THRESHOLD & NARROW BAND min_px=5
# ==============================================================================


def test_v3_hrrr_pad_to_conus_23_2n_1340_to_1350(monkeypatch):
    """
    HRRR 1340-row grid (50.0..23.2N) pads 10 rows to 1350 (50.0..23.0N) inside
    _build_curved_trajectories_sync without errors and tracks echoes near 23.2N.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)

    svc = DopplerRadarService()
    now = datetime.now(timezone.utc)
    empty_live = np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8)
    frames = [
        DopplerGridFrame("p", now - timedelta(minutes=15), "-15m", -15, False, empty_live, 0),
        DopplerGridFrame("l", now, "Live", 0, False, empty_live, 0),
    ]

    # Row 1315 on 1340x3050 (~23.7N, very close to 23.2N southern boundary) moving east 20 px / 30 min
    h0 = _make_textured_patch(1340, 3050, r0=1315, c0=1500, radius=18)
    h30 = _make_textured_patch(1340, 3050, r0=1315, c0=1520, radius=18)

    obs_dr, obs_dc, cum_dr, cum_dc, _ = svc._build_curved_trajectories_sync(frames, {0: h0, 30: h30})
    assert obs_dr.shape == (55, 123)
    assert obs_dc.shape == (55, 123)
    assert 4 in cum_dc and cum_dc[4].shape == (110, 245)
    # Southern-edge rows (104..109 of 110) must capture positive eastward flow from the padded HRRR echo
    assert float(np.max(cum_dc[4][102:, 115:130])) > 12.0


@pytest.mark.asyncio
async def test_v3_dualpol_snow_8dbz_threshold_vs_rain_suppression(monkeypatch):
    """
    With zus_accuracy_v3=True, Dual-Pol snow accepts echoes >= 8.0 dBZ (idx >= 81),
    while rain suppresses < 14.5 dBZ (idx < 94) to 0.0.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)
    monkeypatch.setattr(settings, "mrms_dualpol_enabled", True)

    # Unit helper checks
    assert _mmhr_from_dbz(7.5, precip_type="snow") == 0.0
    assert _mmhr_from_dbz(8.0, precip_type="snow") > 0.0
    assert _mmhr_from_dbz(14.0, precip_type="rain") == 0.0

    svc = DopplerRadarService()
    now = datetime.now(timezone.utc)
    lat, lon = 42.0, -88.0
    r_pt = int(round((svc.LAT_MAX - lat) / svc.STEP_DEG - 0.5))
    c_pt = int(round((lon - svc.LON_MIN) / svc.STEP_DEG - 0.5))

    # 9.5 dBZ => idx = round((9.5 + 32.5) * 2) = 84 (>= 81 snow min, < 92 rain min)
    grid = np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8)
    grid[r_pt - 5 : r_pt + 6, c_pt - 5 : c_pt + 6] = 84

    svc._frames = {
        "ref": DopplerGridFrame("ref", now - timedelta(minutes=15), "-15m", -15, False, grid, 0),
        "live": DopplerGridFrame("live", now, "Live", 0, False, grid, 0),
    }
    th, tw = 110, 245
    for s in range(1, 9):
        svc._cum_drow_fields[s] = np.zeros((th, tw), dtype=np.float32)
        svc._cum_dcol_fields[s] = np.zeros((th, tw), dtype=np.float32)

    with patch("app.services.doppler_service.mrms_dualpol_service.get_flag_at", return_value=3), \
         patch("app.services.doppler_service.mrms_dualpol_service.get_phase_at", return_value="snow"):
        telem_snow = await svc.get_point_telemetry(lat, lon, temp_c=-4.0)

    assert telem_snow.radarPrecipPhase == "snow"
    assert telem_snow.currentDbz == pytest.approx(9.5, abs=0.5)
    assert telem_snow.precipRateMmHr > 0.0

    # Same 9.5 dBZ grid under stratiform rain -> suppressed to 0.0
    with patch("app.services.doppler_service.mrms_dualpol_service.get_flag_at", return_value=1), \
         patch("app.services.doppler_service.mrms_dualpol_service.get_phase_at", return_value="stratiform_rain"):
        telem_rain = await svc.get_point_telemetry(lat, lon, temp_c=10.0)

    assert telem_rain.currentDbz == 0.0
    assert telem_rain.precipRateMmHr == 0.0


@pytest.mark.asyncio
async def test_v3_near_field_narrow_band_min_px_5_gate(monkeypatch):
    """
    For lead_min <= 10, zus_accuracy_v3 lowers min_px from 14 to 5 so narrow 1-2km
    convective lines/bands pass clutter QC instead of being zeroed out.
    """
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "mrms_dualpol_enabled", False)

    svc = DopplerRadarService()
    now = datetime.now(timezone.utc)
    lat, lon = 39.0, -95.0
    r_pt = int(round((svc.LAT_MAX - lat) / svc.STEP_DEG - 0.5))
    c_pt = int(round((lon - svc.LON_MIN) / svc.STEP_DEG - 0.5))

    # Create a narrow 1-pixel-wide, 7-pixel-tall convective band (7 active px: >= 5, < 14)
    # Place it right at (r_pt, c_pt) with zero advection so lead_min = 0..10 samples it directly
    grid = np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8)
    grid[r_pt - 3 : r_pt + 4, c_pt] = 125  # 30.0 dBZ narrow line (7 pixels inside 9x9 patch)

    svc._frames = {
        "ref": DopplerGridFrame("ref", now - timedelta(minutes=15), "-15m", -15, False, grid, 0),
        "live": DopplerGridFrame("live", now, "Live", 0, False, grid, 0),
    }
    th, tw = 110, 245
    for s in range(1, 9):
        svc._cum_drow_fields[s] = np.zeros((th, tw), dtype=np.float32)
        svc._cum_dcol_fields[s] = np.zeros((th, tw), dtype=np.float32)

    monkeypatch.setattr(settings, "zus_accuracy_v3", True)
    telem_v3 = await svc.get_point_telemetry(lat, lon, precip_type="rain")
    assert telem_v3.minuteByMinuteRates[0] > 0.0
    assert telem_v3.minuteByMinuteRates[5] > 0.0

    # With zus_accuracy_v3=False, min_px=14 suppresses the 7-pixel narrow band
    monkeypatch.setattr(settings, "zus_accuracy_v3", False)
    telem_leg = await svc.get_point_telemetry(lat, lon, precip_type="rain")
    assert telem_leg.minuteByMinuteRates[0] == 0.0
    assert telem_leg.minuteByMinuteRates[5] == 0.0


# ==============================================================================
# 2. STEPS FFT CASCADE (WITH SCIPY SHIM) & LEGACY BYPASS
# ==============================================================================


class _NumpyScipyFftShim:
    @staticmethod
    def rfft2(a, workers=1):
        return np.fft.rfft2(a)

    @staticmethod
    def irfft2(a, s=None, workers=1):
        return np.fft.irfft2(a, s=s)

    @staticmethod
    def fftfreq(n, d=1.0):
        return np.fft.fftfreq(n, d=d)

    @staticmethod
    def rfftfreq(n, d=1.0):
        return np.fft.rfftfreq(n, d=d)


def test_v3_steps_fft_cascade_with_shim_and_legacy_bypass(monkeypatch):
    """
    STEPS cascade damps small-scale convective cores faster than broad synoptic shields,
    and ZUS_ACCURACY_V3=False bypasses STEPS returning the original grid unchanged.
    """
    monkeypatch.setattr("app.services.doppler_service.scipy_fft", _NumpyScipyFftShim)

    h, w = 256, 256
    grid = np.zeros((h, w), dtype=np.uint8)
    # Broad synoptic shield on left half (110 idx = ~22.5 dBZ)
    grid[30:220, 20:110] = 115
    # Isolated tiny convective spike on right half (12x12 px, 165 idx = ~50 dBZ)
    grid[120:132, 180:192] = 165

    monkeypatch.setattr(settings, "zus_accuracy_v3", True)
    damped = DopplerRadarService._apply_steps_spectral_cascade(grid, lead_minutes=60.0)
    assert damped is not grid

    syn_ratio = float(damped[100:150, 50:80].mean() - 79.0) / float(grid[100:150, 50:80].mean() - 79.0)
    conv_ratio = float(damped[124:128, 184:188].mean() - 79.0) / float(grid[124:128, 184:188].mean() - 79.0)
    # Convective spike is damped significantly more than broad synoptic shield
    assert conv_ratio < syn_ratio < 1.0

    # Kill-switch ZUS_ACCURACY_V3=False bypasses STEPS completely
    monkeypatch.setattr(settings, "zus_accuracy_v3", False)
    bypassed = DopplerRadarService._apply_steps_spectral_cascade(grid, lead_minutes=60.0)
    assert bypassed is grid
    assert np.array_equal(bypassed, grid)


# ==============================================================================
# 3. MRMS _score_and_buffer_nowcasts & offset_minutes TELEMETRY PROBING
# ==============================================================================


def test_v3_score_and_buffer_nowcasts_csi_pod_far_mae_and_cleanup():
    """
    _score_and_buffer_nowcasts buffers (110, 245) forecast snapshots, computes exact
    CSI/POD/FAR/MAE when verifying live frame arrives, and cleans scored items from buffer.
    """
    svc = DopplerRadarService()
    svc._forecast_verify_buffer.clear()
    svc._last_scored_live_dt = None
    svc._last_verify_issued_at = None

    t0 = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
    live0 = DopplerGridFrame("l0", t0, "Live", 0, False, np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8), 0)

    # Create a pre-baked +15m future frame with 10x10 echo block on (110, 245) subgrid
    fut15_grid = np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8)
    # Fill top-left corner covering [0:250, 0:250] in master grid (~[0:10, 0:10] on 110x245)
    fut15_grid[0:250, 0:250] = 135  # 35.0 dBZ (>= 30 dBZ and >= 18 dBZ)
    fut15 = DopplerGridFrame("f15", t0 + timedelta(minutes=15), "+15m", 15, True, fut15_grid, 0, is_prebaked=True)
    fut30 = DopplerGridFrame("f30", t0 + timedelta(minutes=30), "+30m", 30, True, fut15_grid, 0, is_prebaked=True)

    rows0 = svc._score_and_buffer_nowcasts(live0, [fut15, fut30])
    assert rows0 == []
    assert len(svc._forecast_verify_buffer) == 2

    # Compute exact expected counts on 110x245 grid for fut15
    r_idx = np.round(np.linspace(0, svc.GRID_H - 1, 110)).astype(np.int32)
    c_idx = np.round(np.linspace(0, svc.GRID_W - 1, 245)).astype(np.int32)
    fc_110 = fut15_grid[np.ix_(r_idx, c_idx)]
    fc_count = int(np.sum(fc_110 >= 101))

    # Build verifying frame at t0 + 15m: half overlaps fc (135 -> hit), half shifted east (false alarm),
    # plus a separate unpredicted cell (miss).
    obs_grid = np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8)
    obs_grid[0:125, 0:250] = 135  # hits top half of fc_110
    obs_grid[0:125, 500:750] = 135  # misses (not in fc_110)
    live15 = DopplerGridFrame("l15", t0 + timedelta(minutes=15), "Live", 0, False, obs_grid, 0)

    obs_110 = obs_grid[np.ix_(r_idx, c_idx)]
    exp_hits = int(np.sum((fc_110 >= 101) & (obs_110 >= 101)))
    exp_misses = int(np.sum((fc_110 < 101) & (obs_110 >= 101)))
    exp_fa = int(np.sum((fc_110 >= 101) & (obs_110 < 101)))
    exp_cn = int(np.sum((fc_110 < 101) & (obs_110 < 101)))
    assert exp_hits > 0 and exp_misses > 0 and exp_fa > 0

    rows15 = svc._score_and_buffer_nowcasts(live15, [])
    # Scored 1 snapshot (+15m) across 2 thresholds (18.0 and 30.0 dBZ) -> 2 score rows
    assert len(rows15) == 2
    r18 = [r for r in rows15 if r["threshold_dbz"] == 18.0][0]
    assert r18["hits"] == exp_hits
    assert r18["misses"] == exp_misses
    assert r18["false_alarms"] == exp_fa
    assert r18["correct_negatives"] == exp_cn
    assert r18["csi"] == pytest.approx(exp_hits / (exp_hits + exp_misses + exp_fa), abs=1e-4)
    assert r18["pod"] == pytest.approx(exp_hits / (exp_hits + exp_misses), abs=1e-4)
    assert r18["far"] == pytest.approx(exp_fa / (exp_hits + exp_fa), abs=1e-4)
    assert r18["mae_dbz"] > 0.0

    # Buffer deque cleanup: scored +15m snapshot was removed; +30m snapshot remains (+ newly issued frames if any)
    remaining_leads = [s["lead_minutes"] for s in svc._forecast_verify_buffer]
    assert 15 not in remaining_leads
    assert 30 in remaining_leads


@pytest.mark.asyncio
async def test_v3_get_point_telemetry_offset_minutes_past_and_future(monkeypatch):
    """get_point_telemetry(..., offset_minutes=-30 / +30) probes historical and future frames cleanly."""
    monkeypatch.setattr(settings, "zus_accuracy_v2", True)
    monkeypatch.setattr(settings, "zus_accuracy_v3", True)
    monkeypatch.setattr(settings, "mrms_dualpol_enabled", False)

    svc = DopplerRadarService()
    now = datetime.now(timezone.utc)
    lat, lon = 40.7128, -74.0060
    r_pt = int(round((svc.LAT_MAX - lat) / svc.STEP_DEG - 0.5))
    c_pt = int(round((lon - svc.LON_MIN) / svc.STEP_DEG - 0.5))

    g_past = np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8)
    g_past[r_pt - 6 : r_pt + 7, c_pt - 6 : c_pt + 7] = 120  # 27.5 dBZ at -30m

    g_live = np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8)  # clear at live

    g_fut = np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8)
    g_fut[r_pt - 6 : r_pt + 7, c_pt - 6 : c_pt + 7] = 145  # 40.0 dBZ at +30m (prebaked)

    svc._frames = {
        "m30": DopplerGridFrame("m30", now - timedelta(minutes=30), "-30m", -30, False, g_past, 0),
        "live": DopplerGridFrame("live", now, "Live", 0, False, g_live, 0),
        "p30": DopplerGridFrame("p30", now + timedelta(minutes=30), "+30m", 30, True, g_fut, 0, is_prebaked=True),
    }

    t_past = await svc.get_point_telemetry(lat, lon, offset_minutes=-30)
    t_live = await svc.get_point_telemetry(lat, lon, offset_minutes=0)
    t_fut = await svc.get_point_telemetry(lat, lon, offset_minutes=30)

    assert t_past.currentDbz == pytest.approx(27.5, abs=0.5)
    assert t_live.currentDbz == 0.0
    assert t_fut.currentDbz == pytest.approx(40.0, abs=0.5)
    assert t_fut.precipRateMmHr > t_past.precipRateMmHr > 0.0


# ==============================================================================
# 4. MRMS DUAL-POL SERVICE: GRACEFUL FALLBACK & PRECIP FLAG MAPPING
# ==============================================================================


@pytest.mark.asyncio
async def test_v3_mrms_dualpol_graceful_fallback_and_flag_mapping(monkeypatch):
    """
    When eccodes is absent, MrmsDualPolService reports available=False and gracefully
    returns False/None; get_flag_at / get_phase_at map PrecipFlag codes accurately.
    """
    monkeypatch.setattr("app.services.mrms_dualpol_service.eccodes", None)
    svc = MrmsDualPolService()
    assert svc.available is False
    assert await svc.refresh() is False
    assert svc.parse_grib2_bytes(b"fake_grib2") is None
    assert svc.get_flag_at(40.71, -74.00) is None
    assert svc.get_phase_at(40.71, -74.00) is None

    # Populate synthetic 2km grid and verify PrecipFlag -> phase mapping
    grid = np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8)
    expected_map = {
        1: "stratiform_rain",
        3: "snow",
        6: "convective_rain",
        7: "hail",
        10: "stratiform_rain",
        91: "stratiform_rain",
        96: "convective_rain",
    }
    svc._grid = grid
    lat_probe, lon_probe = 38.0, -92.0
    row = int(round((svc.LAT_FIRST_CENTER - lat_probe) / svc.STEP_DEG))
    col = int(round((lon_probe - svc.LON_FIRST_CENTER) / svc.STEP_DEG))

    for code, expected_phase in expected_map.items():
        grid[row, col] = code
        assert svc.get_flag_at(lat_probe, lon_probe) == code
        assert svc.get_phase_at(lat_probe, lon_probe) == expected_phase

    # Unknown / clear code 0 returns flag=0 and phase=None
    grid[row, col] = 0
    assert svc.get_flag_at(lat_probe, lon_probe) == 0
    assert svc.get_phase_at(lat_probe, lon_probe) is None

    # Out of CONUS returns None
    assert svc.get_flag_at(55.0, -92.0) is None
    assert svc.get_phase_at(55.0, -92.0) is None

    # Test parse_grib2_bytes with shimmed eccodes (gzipped payload, jScansPositively=1 flip)
    raw_full = np.zeros((svc.RAW_NJ, svc.RAW_NI), dtype=np.float32)
    # Since jScansPositively=1 flips vertically, place snow flag=3 at south-mirrored row so after flip it lands at row=500, col=400
    raw_full[svc.RAW_NJ - 1 - svc.CROP_ROW_START, svc.CROP_COL_START] = 3.0

    class _FakeEccodes:
        @staticmethod
        def codes_new_from_message(msg_bytes):
            return 1

        @staticmethod
        def codes_get_array(gid, key):
            return raw_full.ravel()

        @staticmethod
        def codes_get(gid, key):
            if key == "Ni":
                return svc.RAW_NI
            if key == "Nj":
                return svc.RAW_NJ
            if key == "jScansPositively":
                return 1
            return 0

        @staticmethod
        def codes_release(gid):
            return None

    monkeypatch.setattr("app.services.mrms_dualpol_service.eccodes", _FakeEccodes)
    gz_payload = gzip.compress(b"GRIB2_DUMMY")
    parsed_grid = svc.parse_grib2_bytes(gz_payload)
    assert parsed_grid is not None
    assert parsed_grid.shape == (svc.GRID_H, svc.GRID_W)
    assert parsed_grid[0, 0] == 3
