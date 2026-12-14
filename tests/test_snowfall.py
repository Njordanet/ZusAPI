import io
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from PIL import Image

from app.api.v1.endpoints.snowfall import (
    _accumulating_snow_in,
    _liquid_split,
    _point_in_rings,
    _point_summary,
    _tile_template,
    _uncertainty_note,
    get_snowfall_tile,
)
from app.services.snowfall_service import (
    CHANCE_THRESHOLDS_CM,
    CHANCE_THRESHOLDS_IN,
    LambertGrid,
    SNOW_BANDS,
    SNOW_PALETTE_VERSION,
    SnowfallRun,
    SnowfallService,
    chain_hourly,
    chain_six_hour,
    encode_snow_png,
    exceedance_probability,
    find_snow_ranges,
    is_winter_event,
    parse_idx,
    pick_chances,
    snow_character,
    snow_confidence,
    unflip_alternate_rows,
)

# Real 2.5 km CONUS grid parameters (from the forecast GRIB2 messages)
GRID = {
    "Nx": 2345, "Ny": 1597, "Latin1InDegrees": 25.0, "Latin2InDegrees": 25.0, "LoVInDegrees": 265.0,
    "LaDInDegrees": 25.0, "latitudeOfFirstGridPointInDegrees": 19.229,
    "longitudeOfFirstGridPointInDegrees": 233.7234, "DxInMetres": 2539.703, "DyInMetres": 2539.703,
    "jScansPositively": 1, "radius": 6371200.0,
}
RUN = datetime(2026, 12, 13, 21, tzinfo=timezone.utc)
ANN_ARBOR = (42.2808, -83.7430)
# Washtenaw-ish box around Ann Arbor, [lon, lat]
BOX = [[-84.2, 42.0], [-83.4, 42.0], [-83.4, 42.5], [-84.2, 42.5], [-84.2, 42.0]]


def _synthetic_run(hours=None, per_hour_in=0.25):
    """Uniform snowfall of `per_hour_in` every hour; p10 = half, p25 = 0.75x, p75 = 1.3x, p90 = double."""
    hours = hours or list(range(0, 49))
    shape = (GRID["Ny"], GRID["Nx"])
    cums = {}
    for name, mult in (("det", 1.0), ("p10", 0.5), ("p25", 0.75), ("p50", 1.0), ("p75", 1.3), ("p90", 2.0)):
        arr = np.zeros((len(hours), *shape), np.float16)
        for k, h in enumerate(hours):
            arr[k] = h * per_hour_in * mult
        cums[name] = arr
    return SnowfallRun(run=RUN, hours=hours, grid=LambertGrid(GRID), cums=cums)


# ---------------------------------------------------------------------------- projection
def test_lambert_grid_matches_grib_coordinates():
    g = LambertGrid(GRID)
    # (lat, lon) -> (row, col) checked against the GRIB2 message's own lat/lon arrays
    for lat, lon, row, col in [(42.2808, -83.743, 889, 1670), (47.6, -122.3, 1210, 416), (25.8, -80.2, 171, 1870)]:
        fj, fi, ok = g.fractional_index(np.array([lat]), np.array([lon]))
        assert ok[0]
        assert abs(round(fj[0]) - row) <= 1 and abs(round(fi[0]) - col) <= 1


def test_points_outside_grid_are_flagged():
    g = LambertGrid(GRID)
    _, _, ok = g.fractional_index(np.array([64.8, 21.3]), np.array([-147.7, -157.8]))  # Fairbanks, Honolulu
    assert not ok.any()


def test_alternate_row_scanning_is_unflipped():
    raw = np.array([[1, 2, 3], [6, 5, 4], [7, 8, 9]], dtype=np.float32)
    fixed = unflip_alternate_rows(raw, True)
    assert fixed.tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert unflip_alternate_rows(raw, False).tolist() == raw.tolist()


# ---------------------------------------------------------------------------- index parsing
IDX_F024 = """1:0:d=2026121321:TMP:2 m above ground:24 hour fcst:
2:500:d=2026121321:ASNOW:surface:23-24 hour acc@(fcst,dt=1 hour),missing=0:10% level
3:900:d=2026121321:ASNOW:surface:23-24 hour acc@(fcst,dt=1 hour),missing=0:50% level
4:1300:d=2026121321:ASNOW:surface:23-24 hour acc@(fcst,dt=1 hour),missing=0:90% level
5:1700:d=2026121321:ASNOW:surface:23-24 hour acc fcst:
6:2100:d=2026121321:ASNOW:surface:23-24 hour acc fcst:prob >0.0254:prob fcst 255/255
7:2500:d=2026121321:ASNOW:surface:18-24 hour acc@(fcst,dt=6 hour),missing=0:10% level
8:2900:d=2026121321:ASNOW:surface:18-24 hour acc@(fcst,dt=6 hour),missing=0:90% level
9:3300:d=2026121321:APCP:surface:23-24 hour acc fcst:
"""


def test_find_snow_ranges_picks_expected_and_percentiles_only():
    idx = parse_idx(IDX_F024)
    r = find_snow_ranges(idx, 23, 24)
    assert r == {"p10": (500, 899), "p50": (900, 1299), "p90": (1300, 1699), "det": (1700, 2099)}
    six = find_snow_ranges(idx, 18, 24)
    assert six == {"p10": (2500, 2899), "p90": (2900, 3299)}


def test_chains_follow_published_windows():
    def idx_for(a, b, six=False):
        lines = [f"1:0:d=x:ASNOW:surface:{a}-{b} hour acc fcst:", "2:100:d=x:APCP:surface:x"]
        if six:
            lines = [
                f"1:0:d=x:ASNOW:surface:{b-1}-{b} hour acc fcst:",
                f"2:100:d=x:ASNOW:surface:{b-6}-{b} hour acc@(fcst,dt=6 hour),missing=0:10% level",
                f"3:200:d=x:ASNOW:surface:{b-6}-{b} hour acc@(fcst,dt=6 hour),missing=0:90% level",
                "4:300:d=x:APCP:surface:x",
            ]
        return parse_idx("\n".join(lines))

    idxs = {fh: idx_for(fh - 1, fh, six=(fh % 6 == 3 and fh >= 9)) for fh in range(1, 13)}
    steps = chain_hourly(idxs)
    assert [(a, b) for a, b, _ in steps] == [(h - 1, h) for h in range(1, 13)]
    assert [(a, b) for a, b, _ in chain_six_hour(idxs)] == [(3, 9)]


# ---------------------------------------------------------------------------- windows & sampling
def test_window_matches_alert_start_and_end():
    run = _synthetic_run()
    # Winter Weather Advisory: Mon 10 AM EST -> Tue 10 AM EST (15Z -> 15Z)
    w = run.window(datetime(2026, 12, 14, 15, tzinfo=timezone.utc), datetime(2026, 12, 15, 15, tzinfo=timezone.utc))
    assert (w["h0"], w["h1"]) == (18, 42)
    assert not w["truncated"] and not w["startedBeforeForecast"]


def test_window_flags_truncation_and_early_start():
    run = _synthetic_run()
    w = run.window(RUN - timedelta(hours=5), RUN + timedelta(hours=60))
    assert (w["h0"], w["h1"]) == (0, 48)
    assert w["truncated"] and w["startedBeforeForecast"]
    assert run.window(RUN - timedelta(hours=10), RUN - timedelta(hours=1)) is None


def test_point_totals_over_window():
    run = _synthetic_run()
    k0, k1 = run.hour_pos[18], run.hour_pos[42]
    pt = run.point(*ANN_ARBOR, k0, k1)
    assert pt["expected"] == pytest.approx(6.0, abs=0.05)  # 24 h * 0.25"
    assert pt["low"] == pytest.approx(3.0, abs=0.05)
    assert pt["high"] == pytest.approx(12.0, abs=0.1)
    assert run.point(64.8, -147.7, k0, k1) is None


def test_area_stats_inside_polygon():
    run = _synthetic_run()
    stats = run.area_stats([BOX], run.hour_pos[18], run.hour_pos[42])
    assert stats["typicalLowIn"] == pytest.approx(6.0, abs=0.1)
    assert stats["maxIn"] == pytest.approx(6.0, abs=0.1)
    assert stats["bbox"] == [-84.2, 42.0, -83.4, 42.5]


def test_tile_renders_band_colour_and_transparency():
    run = _synthetic_run()
    png = run.render_tile(run.hour_pos[18], run.hour_pos[42], 6, 17, 23)  # z6 tile over SE Michigan
    img = Image.open(io.BytesIO(png))
    assert img.size == (256, 256) and img.mode == "P"
    idx = np.asarray(img)
    assert (idx == 6).mean() > 0.9  # 6.0" -> "6–8" band (index 6)
    ocean = Image.open(io.BytesIO(run.render_tile(0, 48, 6, 0, 0)))  # far outside the grid
    assert np.asarray(ocean).max() == 0


def test_encode_png_bands():
    vals = np.array([[0.0, 0.5, 3.5, 30.0]], dtype=np.float32)
    idx = np.asarray(Image.open(io.BytesIO(encode_snow_png(vals))))
    assert idx.tolist() == [[0, 1, 4, 10]]


# ---------------------------------------------------------------------------- service + endpoint helpers
def test_service_tile_cache_and_unknown_run(tmp_path):
    svc = SnowfallService(root=tmp_path)
    run = _synthetic_run()
    svc.set_run(run)
    a = svc.tile(run.tag, 18, 42, 6, 17, 23)
    assert a is not None and svc.tile(run.tag, 18, 42, 6, 17, 23) is a
    assert svc.tile(run.tag, 18, 99, 6, 17, 23) is None   # hour not in run
    assert svc.tile("2020010100", 18, 42, 6, 17, 23) is None


@pytest.mark.asyncio
async def test_tile_endpoint_404_for_bad_window():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as e:
        await get_snowfall_tile("2026121321", "abc", 6, 17, 23)
    assert e.value.status_code == 404


def test_point_summary_prefers_app_forecast_and_rescales_range():
    run = _synthetic_run()
    start = datetime(2026, 12, 14, 15, tzinfo=timezone.utc)
    end = datetime(2026, 12, 15, 15, tzinfo=timezone.utc)
    win = run.window(start, end)
    hourly = [(start + timedelta(hours=h), 0.2, 0.02) for h in range(-3, 27)]  # 0.2"/h, some outside window
    now = start + timedelta(hours=4)
    pt = _point_summary(run, win, start, end, *ANN_ARBOR, True, hourly, now)
    assert pt.source == "zuscast"
    assert pt.expectedIn == pytest.approx(4.8, abs=0.05)       # 24 h * 0.2" (window only)
    assert pt.fallenIn == pytest.approx(0.8, abs=0.05)
    assert pt.remainingIn == pytest.approx(4.0, abs=0.05)
    assert pt.lowIn == pytest.approx(2.4, abs=0.1)             # regional spread 0.5x
    assert pt.highIn == pytest.approx(9.6, abs=0.1)            # regional spread 2x
    assert pt.regionalExpectedIn == pytest.approx(6.0, abs=0.1)
    assert pt.likelyLowIn == pytest.approx(3.6, abs=0.1)       # 0.75x
    assert pt.likelyHighIn == pytest.approx(6.2, abs=0.1)      # 1.3x
    assert pt.confidence == "medium"                           # (6.2-3.6)/4.8 = 0.55
    assert [c.threshold for c in pt.chancesIn] and all(1 <= c.probability <= 99 for c in pt.chancesIn)
    assert pt.liquid.totalIn == pytest.approx(0.48, abs=0.01) and pt.liquid.snowRatio == pytest.approx(10.0)

    fallback = _point_summary(run, win, start, end, *ANN_ARBOR, True, [], now)
    assert fallback.source == "regional" and fallback.expectedIn == pytest.approx(6.0, abs=0.1)


def test_point_in_rings_and_winter_filter():
    assert _point_in_rings(-83.743, 42.2808, [BOX])
    assert not _point_in_rings(-85.0, 42.2808, [BOX])
    assert is_winter_event("Winter Weather Advisory") and is_winter_event("Lake Effect Snow Warning")
    assert not is_winter_event("Heavy Freezing Spray Warning") and not is_winter_event("Flood Watch")


def test_mixed_hours_above_freezing_do_not_accumulate():
    # Ann Arbor, Dec 14 2026: rain/snow mix near +1 C before the changeover to snow
    assert _accumulating_snow_in(0.25, "sleet", 1.2) == 0.0
    assert _accumulating_snow_in(0.25, "sleet", -0.5) == 0.25
    assert _accumulating_snow_in(0.25, "rain", -1.0) == 0.0
    assert _accumulating_snow_in(0.37, "snow", 0.0) == 0.37
    assert _accumulating_snow_in(0.30, None, 0.5) == 0.30
    mix = [(1.2, 0.15), (1.2, 0.14), (1.2, 0.12), (1.1, 0.15), (0.8, 0.28), (0.6, 0.27), (0.4, 0.25), (0.2, 0.24)]
    snow = [0.37, 0.24, 0.24, 0.30, 0.22, 0.34, 0.33, 0.40, 0.42, 0.35, 0.20, 0.12, 0.07, 0.18, 0.01, 0.01]
    total = sum(_accumulating_snow_in(v, "sleet", t) for t, v in mix) + sum(_accumulating_snow_in(v, "snow", -1.0) for v in snow)
    assert total == pytest.approx(3.8, abs=0.05)


def test_exceedance_and_chances_follow_percentiles():
    q = {"p10": 1.0, "p25": 2.0, "p50": 3.0, "p75": 4.0, "p90": 6.0}
    assert exceedance_probability(0.0, q) == 1.0
    assert exceedance_probability(2.0, q) == pytest.approx(0.75)
    assert exceedance_probability(3.5, q) == pytest.approx(0.375)
    assert exceedance_probability(6.0, q) == pytest.approx(0.10)
    assert 0.0 < exceedance_probability(9.0, q) < 0.05          # tail keeps falling past the high end
    chances = pick_chances(q, CHANCE_THRESHOLDS_IN)
    assert [c["threshold"] for c in chances] == [1, 2, 4, 6]  # 4 informative steps, spread out
    assert [c["probability"] for c in chances] == [90, 75, 25, 10]
    cm = pick_chances(q, CHANCE_THRESHOLDS_CM, per_inch=1 / 2.54)
    assert len(cm) == 4 and all(c["threshold"] in CHANCE_THRESHOLDS_CM for c in cm)
    assert pick_chances({"p10": 0.0, "p90": 0.0}, CHANCE_THRESHOLDS_IN) == []
    assert pick_chances({"p10": 0.0, "p90": 0.01}, CHANCE_THRESHOLDS_IN) == []   # nothing worth showing
    # Ann Arbor, Dec 14 2026: lopsided spread -> sub-inch step dropped, whole inches kept
    aa = {"p10": 0.22, "p25": 0.75, "p50": 1.95, "p75": 4.8, "p90": 7.05}
    assert [c["threshold"] for c in pick_chances(aa, CHANCE_THRESHOLDS_IN)][0] >= 1


def test_confidence_and_character_bands():
    assert snow_confidence(4.0, {"p25": 3.5, "p50": 4.0, "p75": 5.0}) == "high"
    assert snow_confidence(4.0, {"p25": 2.5, "p50": 4.0, "p75": 6.0}) == "medium"
    assert snow_confidence(4.0, {"p25": 1.0, "p50": 4.0, "p75": 8.0}) == "low"
    assert snow_confidence(4.0, {"p10": 1.0, "p90": 8.0}) is None
    assert (snow_character(7.5), snow_character(10.0), snow_character(16.0), snow_character(None)) == ("wet", "typical", "powder", None)


def test_liquid_split_separates_rain_mix_from_snow():
    t = datetime(2026, 12, 14, 15, tzinfo=timezone.utc)
    rows = [(t, 0.0, 0.05), (t, 0.0, 0.04), (t, 0.4, 0.04), (t, 0.6, 0.06)]  # 2 mild mix hours, then snow
    split = _liquid_split(rows)
    assert split.totalIn == pytest.approx(0.19)
    assert split.asRainMixIn == pytest.approx(0.09) and split.asSnowIn == pytest.approx(0.10)
    assert split.snowRatio == pytest.approx(10.0) and split.character == "typical"
    assert _liquid_split([(t, 0.0, 0.0)]) is None
    assert _uncertainty_note("low", split) == "spread"           # only 0.09" falls as rain/mix: below the 0.1" floor
    aa = _liquid_split([(t, 0.0, 0.40), (t, 3.8, 0.39)])        # Ann Arbor: ~half the liquid comes as rain/mix first
    assert _uncertainty_note("low", aa) == "changeover" and _uncertainty_note("medium", aa) == "changeover"
    assert _uncertainty_note("high", aa) is None and _uncertainty_note("medium", split) is None


def test_snow_bands_adjacent_contrast_on_dark_basemap():
    base = (38, 40, 44)  # Esri dark-gray canvas
    alpha = 0.68
    composited = []
    for _, hexc, _ in SNOW_BANDS:
        rgb = tuple(int(hexc[i:i + 2], 16) for i in (1, 3, 5))
        composited.append(tuple(round(c * alpha + b * (1.0 - alpha)) for c, b in zip(rgb, base)))

    for a, b in zip(composited, composited[1:]):
        dist = sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5
        assert dist >= 30.0

    # 3-4" (idx 3) stays pure blue while 4-6" (idx 4) makes a clear jump to violet
    blue_3_4, violet_4_6 = composited[3], composited[4]
    jump = sum((x - y) ** 2 for x, y in zip(blue_3_4, violet_4_6)) ** 0.5
    assert jump >= 65.0
    assert blue_3_4[0] < 50
    assert violet_4_6[0] > 95


def test_tile_template_includes_palette_version():
    run = _synthetic_run()
    url = _tile_template("https://api.zuscast.com", run, 13, 37)
    assert url.endswith(f"?v={SNOW_PALETTE_VERSION}")
