import math
from datetime import datetime, timedelta, timezone

import numpy as np

from app.models.weather import WeatherCondition
from app.services.satellite_cloud_service import _AbiCloudGrid
from app.services.station_service import parse_metar_sky_cover
from app.services.weather_provider import (
    _assimilate_observed_cloud_cover,
    _dry_wmo_from_cloud_cover,
)


def _make_synthetic_goes_grid(
    *,
    center_lat: float = 24.8602,
    center_lon: float = -80.7356,
    acm_value: int = 0,
    island_patch: bool = False,
    scan_age_minutes: int = 5,
) -> _AbiCloudGrid:
    r_eq = 6378137.0
    r_pol = 6356752.31414
    h_sat = 35786023.0 + r_eq
    lon0_rad = math.radians(-75.0)
    e2 = (r_eq * r_eq - r_pol * r_pol) / (r_eq * r_eq)

    lat = math.radians(center_lat)
    lon = math.radians(center_lon)
    phi_c = math.atan((r_pol * r_pol / (r_eq * r_eq)) * math.tan(lat))
    rc = r_pol / math.sqrt(1.0 - e2 * (math.cos(phi_c) ** 2))
    sx = h_sat - rc * math.cos(phi_c) * math.cos(lon - lon0_rad)
    sy = -rc * math.cos(phi_c) * math.sin(lon - lon0_rad)
    sz = rc * math.sin(phi_c)
    s_norm = math.sqrt(sx * sx + sy * sy + sz * sz)
    y_c = math.atan(sz / sx)
    x_c = math.asin(-sy / s_norm)

    dx = 0.000056  # ~2km ABI CONUS angular spacing
    dy = -0.000056
    ny, nx = 41, 41
    cy, cx = 20, 20
    x0 = x_c - cx * dx
    y0 = y_c - cy * dy

    acm = np.full((ny, nx), acm_value, dtype=np.uint8)
    if island_patch:
        # ~32% cloud cover in 5x5 dome around center, clear outside
        acm[cy - 1 : cy + 2, cx - 1 : cx + 2] = 2  # 9/25 = 36% of 65% + add 3 cloudy pixels
        acm[cy, cx] = 3
        acm[cy - 1, cx] = 3
        acm[cy + 1, cx] = 2

    return _AbiCloudGrid(
        satellite="GOES-19",
        scan_key="ABI-L2-ACMC/test.nc",
        scan_time=datetime.now(timezone.utc) - timedelta(minutes=scan_age_minutes),
        acm=acm,
        is_binary=False,
        r_eq=r_eq,
        r_pol=r_pol,
        h_sat=h_sat,
        lon0_rad=lon0_rad,
        x0=x0,
        dx=dx,
        y0=y0,
        dy=dy,
    )


def test_parse_metar_sky_cover_layers_and_raw_tokens():
    assert parse_metar_sky_cover(cover="CLR", clouds=[]) == 5
    assert parse_metar_sky_cover(cover="FEW", clouds=[{"cover": "FEW"}]) == 22
    assert parse_metar_sky_cover(
        cover="BKN",
        clouds=[{"cover": "SCT", "base": 1700}, {"cover": "BKN", "base": 2600}],
    ) == 75
    assert parse_metar_sky_cover(raw_metar="METAR KHST 052055Z AUTO 06007KT 10SM SCT020 29/23") == 45
    assert parse_metar_sky_cover(raw_metar="METAR KXYZ 052055Z OVC012 10/10") == 98
    assert parse_metar_sky_cover() is None


def test_abi_cloud_grid_samples_clear_cumulus_and_overcast():
    clear_grid = _make_synthetic_goes_grid(acm_value=0)
    clear_sample = clear_grid.sample(24.8602, -80.7356)
    assert clear_sample is not None
    assert clear_sample["cloud_cover_pct"] == 0

    cumulus_grid = _make_synthetic_goes_grid(acm_value=0, island_patch=True)
    cumulus_sample = cumulus_grid.sample(24.8602, -80.7356)
    assert cumulus_sample is not None
    assert 25 <= cumulus_sample["cloud_cover_pct"] <= 55

    overcast_grid = _make_synthetic_goes_grid(acm_value=3)
    overcast_sample = overcast_grid.sample(24.8602, -80.7356)
    assert overcast_sample is not None
    assert overcast_sample["cloud_cover_pct"] == 100


def test_satellite_cloud_service_rejects_stale_scan(monkeypatch):
    from app.services.satellite_cloud_service import SatelliteCloudService

    svc = SatelliteCloudService()
    svc._east_grid = _make_synthetic_goes_grid(acm_value=3, scan_age_minutes=45)
    assert svc.query_cloud_cover(24.8602, -80.7356) is None

    svc._east_grid = _make_synthetic_goes_grid(acm_value=2, scan_age_minutes=5)
    fresh = svc.query_cloud_cover(24.8602, -80.7356)
    assert fresh is not None
    assert fresh["cloud_cover_pct"] == 65


def test_assimilate_observed_cloud_cover_and_dry_wmo_thresholds():
    # Island cumulus on GOES (32%) + distant clear/few station (>25km) overrides model 9% -> Partly Cloudy
    final_cc, obs_cc = _assimilate_observed_cloud_cover(
        nwp_cloud=9,
        sat_cloud=32,
        station_composite={"sky_cover_pct": 18, "sky_cover_dist_km": 35.0},
        is_nws_fallback=False,
    )
    assert obs_cc == 29
    assert final_cc >= 25
    assert _dry_wmo_from_cloud_cover(final_cc) == 2
    assert WeatherCondition.from_wmo_code(_dry_wmo_from_cloud_cover(final_cc)) == WeatherCondition.PARTLY_CLOUDY

    # Fallback mode uses live satellite+station directly even if fallback had 10%
    fb_cc, fb_obs = _assimilate_observed_cloud_cover(
        nwp_cloud=10,
        sat_cloud=32,
        station_composite=None,
        is_nws_fallback=True,
    )
    assert fb_cc == 32
    assert fb_obs == 32
    assert _dry_wmo_from_cloud_cover(fb_cc) == 2

    # Clear satellite + clear station stays Clear
    clr_cc, _ = _assimilate_observed_cloud_cover(
        nwp_cloud=5,
        sat_cloud=0,
        station_composite={"sky_cover_pct": 5, "sky_cover_dist_km": 12.0},
        is_nws_fallback=False,
    )
    assert _dry_wmo_from_cloud_cover(clr_cc) == 0

    # Overcast satellite yields Overcast (3)
    ovc_cc, _ = _assimilate_observed_cloud_cover(
        nwp_cloud=40,
        sat_cloud=98,
        station_composite={"sky_cover_pct": 98, "sky_cover_dist_km": 10.0},
        is_nws_fallback=False,
    )
    assert ovc_cc >= 82
    assert _dry_wmo_from_cloud_cover(ovc_cc) == 3
