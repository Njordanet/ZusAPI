import io
from datetime import datetime, timezone

import numpy as np
import pytest
from PIL import Image

from app.config import settings
from app.models.weather import RadarManifestResponse
from app.services.doppler_service import (
    ZUS_PALETTE_RGB,
    ZUS_PHASE_PALETTE_RGB,
    DopplerGridFrame,
    DopplerRadarService,
    _encode_phase_palette_png_bytes,
)
from app.services.hrrr_surface_service import (
    GRID_H_4KM,
    GRID_W_4KM,
    PHASE_MIX,
    PHASE_RAIN,
    PHASE_SNOW,
    find_hrrr_surface_ranges,
    gate_hrrr_1km_with_prate,
    parse_hrrr_idx,
)


IDX_SAMPLE = """1:0:d=2026121401:REFC:entire atmosphere:anl:
2:500:d=2026121401:PRATE:surface:anl:
3:1000:d=2026121401:CSNOW:surface:anl:
4:1500:d=2026121401:PRATE:surface:315 min fcst:
5:2000:d=2026121401:CSNOW:surface:315 min fcst:
6:2500:d=2026121401:CICEP:surface:315 min fcst:
7:3000:d=2026121401:CFRZR:surface:315 min fcst:
8:3500:d=2026121401:CRAIN:surface:315 min fcst:
9:4000:d=2026121401:PRATE:surface:6 hour fcst:
10:4500:d=2026121401:CSNOW:surface:6 hour fcst:
11:5000:d=2026121401:CRAIN:surface:6 hour fcst:
"""


def test_parse_hrrr_idx_and_surface_ranges_for_anl_subhourly_and_hourly():
    idx = parse_hrrr_idx(IDX_SAMPLE)
    assert len(idx) == 11

    r0 = find_hrrr_surface_ranges(idx, 0)
    assert r0 == {"PRATE": (500, 999), "CSNOW": (1000, 1499)}

    r315 = find_hrrr_surface_ranges(idx, 315)
    assert r315 == {
        "PRATE": (1500, 1999),
        "CSNOW": (2000, 2499),
        "CICEP": (2500, 2999),
        "CFRZR": (3000, 3499),
        "CRAIN": (3500, 3999),
    }

    r360 = find_hrrr_surface_ranges(idx, 360)
    assert r360 == {
        "PRATE": (4000, 4499),
        "CSNOW": (4500, 4999),
        "CRAIN": (5000, None),
    }


def test_gate_hrrr_1km_with_prate_suppresses_virga_and_preserves_snow():
    h, w = 16, 16
    h4, w4 = 4, 4
    hrrr_1km = np.zeros((h, w), dtype=np.uint8)
    prate_4km = np.zeros((h4, w4), dtype=np.float32)
    phase_4km = np.full((h4, w4), PHASE_RAIN, dtype=np.uint8)

    # Top-left quadrant: 25 dBZ (idx 115) aloft virga with 0.0 mm/hr surface PRATE
    hrrr_1km[0:4, 0:4] = 115

    # Top-right quadrant: 40 dBZ (idx 145) bright-band spike with only 0.30 mm/hr surface rain
    hrrr_1km[0:4, 12:16] = 145
    prate_4km[0, 3] = 0.30

    # Bottom-left quadrant: steady snow 1.5 mm/hr with 24 dBZ (idx 113)
    hrrr_1km[12:16, 0:4] = 113
    prate_4km[3, 0] = 1.50
    phase_4km[3, 0] = PHASE_SNOW

    # Bottom-right quadrant: light surface snow 0.30 mm/hr clipped by IEM refd (<15 dBZ -> 0)
    prate_4km[3, 3] = 0.30
    phase_4km[3, 3] = PHASE_SNOW

    gated = gate_hrrr_1km_with_prate(hrrr_1km, prate_4km, phase_4km)

    # 1. Dry virga completely suppressed
    assert int(gated[0, 0]) == 0
    # 2. Bright-band spike attenuated well below 40 dBZ (idx 145)
    assert 86 <= int(gated[0, 15]) <= 115
    # 3. Real steady snow preserved
    assert int(gated[15, 0]) >= 100
    # 4. Real light snow backfilled so it remains visible
    assert int(gated[15, 15]) >= 88


def test_phase_palette_has_distinct_rain_snow_mix_colors():
    arr = np.array([[105, 105, 105], [135, 135, 135]], dtype=np.uint8)  # 20 dBZ, 35 dBZ
    ph = np.array([[PHASE_RAIN, PHASE_SNOW, PHASE_MIX], [PHASE_RAIN, PHASE_SNOW, PHASE_MIX]], dtype=np.uint8)
    png_bytes = _encode_phase_palette_png_bytes(arr, ph)
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    px = np.asarray(img)

    # Row 0 (20 dBZ): Rain is green-dominant, Snow is blue-dominant, Mix is pink/red+blue
    rain_20, snow_20, mix_20 = px[0, 0, :3], px[0, 1, :3], px[0, 2, :3]
    assert rain_20[1] > rain_20[0] and rain_20[1] > rain_20[2]
    assert snow_20[2] > snow_20[0]
    assert mix_20[0] > mix_20[1] and mix_20[2] > mix_20[1]

    # Palette constants have valid 256-entry RGB lengths
    assert len(ZUS_PHASE_PALETTE_RGB) == 768
    assert len(ZUS_PALETTE_RGB) == 768


def test_slice_conus_tile_sync_respects_phase_kill_switch():
    svc = DopplerRadarService()
    grid = np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8)
    # Place 25 dBZ snow echo over Ann Arbor area
    r_aa = int((svc.LAT_MAX - 42.28) / svc.STEP_DEG)
    c_aa = int((-83.74 - svc.LON_MIN) / svc.STEP_DEG)
    grid[r_aa - 12 : r_aa + 12, c_aa - 12 : c_aa + 12] = 115
    phase = np.full((GRID_H_4KM, GRID_W_4KM), PHASE_SNOW, dtype=np.uint8)

    # WebMercator tile covering (42.28, -83.74) at z=7 -> (34, 47)
    orig_flag = settings.radar_precip_phase_colors
    try:
        settings.radar_precip_phase_colors = True
        png_phase = svc._slice_conus_tile_sync(grid, 7, 34, 47, phase_grid=phase)
        pal_phase = Image.open(io.BytesIO(png_phase)).getpalette()

        settings.radar_precip_phase_colors = False
        png_classic = svc._slice_conus_tile_sync(grid, 7, 34, 47, phase_grid=phase)
        pal_classic = Image.open(io.BytesIO(png_classic)).getpalette()

        assert pal_phase == ZUS_PHASE_PALETTE_RGB
        assert pal_classic == ZUS_PALETTE_RGB
        assert png_phase != png_classic
    finally:
        settings.radar_precip_phase_colors = orig_flag


@pytest.mark.asyncio
async def test_radar_point_accepts_12h_offset_and_manifest_exposes_phase_flag():
    from app.api.v1.endpoints.radar import get_radar_point

    svc = DopplerRadarService()
    dt = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    grid = np.zeros((svc.GRID_H, svc.GRID_W), dtype=np.uint8)
    f = DopplerGridFrame("nowcast_202612141500", dt, "+12h", 720, True, grid, 100, is_prebaked=True)
    assert f.phase_grid is None

    manifest = RadarManifestResponse(frames=[], precipPhasePalette=True)
    assert manifest.precipPhasePalette is True

    # Ensure endpoint query validation allows +720m (+12h)
    from fastapi import Response
    from unittest.mock import AsyncMock, patch

    with patch("app.api.v1.endpoints.radar.doppler_service.get_point_telemetry", new=AsyncMock(return_value={
        "latitude": 42.28,
        "longitude": -83.74,
        "inConusGrid": True,
        "currentDbz": 0.0,
        "maxDbzNearby": 0.0,
        "precipRateMmHr": 0.0,
        "intensityCategory": "Clear",
    })):
        res = await get_radar_point(Response(), lat=42.28, lon=-83.74, offset_minutes=720)
        assert res["inConusGrid"] is True
