from __future__ import annotations

import asyncio
from collections import OrderedDict
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query, Request, Response

from app.config import settings
from app.models.snowfall import (
    SnowfallAlert,
    SnowfallAlertsResponse,
    SnowfallAreaStats,
    SnowfallLegendItem,
    SnowfallManifest,
    SnowChance,
    SnowfallPoint,
    SnowfallPointResponse,
    SnowfallWindow,
    SnowLiquidSplit,
)
from app.services.http_client import http_pool
from app.services.snowfall_service import (
    CHANCE_THRESHOLDS_CM,
    CHANCE_THRESHOLDS_IN,
    MAX_NATIVE_ZOOM,
    SNOW_BANDS,
    SNOW_PALETTE_VERSION,
    SnowfallRun,
    is_winter_event,
    monotonic_quantiles,
    pick_chances,
    snow_character,
    snow_confidence,
    snowfall_service,
)

router = APIRouter()

CONUS_BBOX = [-125.5, 23.0, -66.0, 50.0]
SUGGESTED_OPACITY = 0.68
_NWS_HEADERS = {"Accept": "application/geo+json"}
_ZONE_TTL_S = 7 * 86400
_MAX_ZONE_CACHE = 512
_zone_cache: "OrderedDict[str, Tuple[float, List[List[List[float]]]]]" = OrderedDict()
_alerts_cache: Dict[str, Tuple[float, SnowfallAlertsResponse]] = {}


def _legend() -> List[SnowfallLegendItem]:
    return [SnowfallLegendItem(minIn=lo, color=c, label=lbl) for lo, c, lbl in SNOW_BANDS]


def _base_url(request: Request) -> str:
    base = str(request.base_url).rstrip("/")
    if request.headers.get("x-forwarded-proto") == "https" and base.startswith("http://"):
        base = "https://" + base[len("http://"):]
    return base


def _tile_template(base: str, run: SnowfallRun, h0: int, h1: int) -> str:
    return f"{base}/api/v1/snowfall/tiles/{run.tag}/{h0}-{h1}/{{z}}/{{x}}/{{y}}.png?v={SNOW_PALETTE_VERSION}"


def _cache(response: Response, max_age: int, s_maxage: int, immutable: bool = False) -> None:
    val = f"public, max-age={max_age}, s-maxage={s_maxage}" + (", immutable" if immutable else ", stale-while-revalidate=60")
    response.headers["Cache-Control"] = val
    response.headers["CDN-Cache-Control"] = val
    response.headers["Cloudflare-CDN-Cache-Control"] = val


def _parse_iso(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _rings(geom: Optional[Dict[str, Any]]) -> List[List[List[float]]]:
    """Outer rings only, [[lon, lat], ...]."""
    if not geom:
        return []
    t, c = geom.get("type"), geom.get("coordinates")
    if t == "Polygon" and c:
        return [c[0]]
    if t == "MultiPolygon" and c:
        return [p[0] for p in c if p]
    if t == "GeometryCollection":
        return [r for g in geom.get("geometries", []) for r in _rings(g)]
    return []


def _point_in_rings(lon: float, lat: float, rings: List[List[List[float]]]) -> bool:
    inside = False
    for ring in rings:
        n = len(ring)
        j = n - 1
        for i in range(n):
            xi, yi = ring[i][0], ring[i][1]
            xj, yj = ring[j][0], ring[j][1]
            if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi:
                inside = not inside
            j = i
    return inside


async def _zone_rings(client, url: str) -> List[List[List[float]]]:
    now = time.time()
    hit = _zone_cache.get(url)
    if hit and now - hit[0] < _ZONE_TTL_S:
        _zone_cache.move_to_end(url)
        return hit[1]
    try:
        r = await client.get(url, headers=_NWS_HEADERS, timeout=10.0)
        rings = _rings(r.json().get("geometry")) if r.status_code == 200 else []
    except Exception:
        rings = []
    if rings:
        _zone_cache[url] = (now, rings)
        _zone_cache.move_to_end(url)
        while len(_zone_cache) > _MAX_ZONE_CACHE:
            _zone_cache.popitem(last=False)
    return rings


async def _alert_rings(client, feature: Dict[str, Any]) -> List[List[List[float]]]:
    rings = _rings(feature.get("geometry"))
    if rings:
        return rings
    zones = (feature.get("properties") or {}).get("affectedZones") or []
    results = await asyncio.gather(*(_zone_rings(client, z) for z in zones[:40]))
    return [r for rs in results for r in rs]


def _accumulating_snow_in(snow_in: float, precip_type: Optional[str], temp_c: Optional[float]) -> float:
    """Snow that builds up on the ground this hour (inches).

    Hours the forecast calls a rain/snow mix (or sleet) still carry snow from the members that see snow,
    but above freezing that mostly melts on contact, so it only counts at or below 0 °C. Rain hours never count.
    """
    pt = (precip_type or "").lower()
    if snow_in <= 0.0 or pt == "rain":
        return 0.0
    if pt in ("", "snow"):
        return snow_in
    return snow_in if temp_c is not None and temp_c <= 0.0 else 0.0


HourRow = Tuple[datetime, float, float]  # (hour, accumulating snow in, liquid in)

# Spread to use around the app's value when the regional run has no percentiles here
_FALLBACK_SPREAD = {"p10": 0.5, "p25": 0.75, "p50": 1.0, "p75": 1.3, "p90": 1.75}


async def _zuscast_hourly_snow(lat: float, lon: float) -> List[HourRow]:
    """The app's own hourly accumulating snow (inches) for this point, from the shared forecast cache."""
    from app.services.weather_provider import weather_service

    try:
        data = await weather_service.get_forecast(latitude=lat, longitude=lon, city_name="Snowfall")
    except Exception:
        return []
    out: List[HourRow] = []
    for h in data.hourly or []:
        t = h.time if isinstance(h.time, datetime) else _parse_iso(str(h.time))
        if t is None:
            continue
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        snow_in = max(0.0, float(h.snowAccumulationCm or 0.0)) / 2.54
        liquid_in = max(0.0, float(getattr(h, "precipMm", 0.0) or 0.0)) / 25.4
        acc = _accumulating_snow_in(snow_in, getattr(h, "precipType", None), getattr(h, "temperature", None))
        out.append((t, acc, liquid_in))
    return out


def _uncertainty(expected: float, q: Dict[str, float]) -> Dict[str, Any]:
    q = monotonic_quantiles(q)
    return {
        "lowIn": round(min(expected, q.get("p10", expected)), 1),
        "highIn": round(max(expected, q.get("p90", expected)), 1),
        "likelyLowIn": round(min(expected, q["p25"]), 1) if "p25" in q else None,
        "likelyHighIn": round(max(expected, q["p75"]), 1) if "p75" in q else None,
        "confidence": snow_confidence(expected, q),
        "chancesIn": [SnowChance(**c) for c in pick_chances(q, CHANCE_THRESHOLDS_IN)],
        "chancesCm": [SnowChance(**c) for c in pick_chances(q, CHANCE_THRESHOLDS_CM, per_inch=1 / 2.54)],
    }


def _uncertainty_note(confidence: Optional[str], liquid: Optional[SnowLiquidSplit]) -> Optional[str]:
    """Plain reason behind a medium/low confidence: rain→snow timing when much of the liquid isn't snow."""
    if confidence not in ("medium", "low"):
        return None
    if liquid and liquid.asRainMixIn >= 0.1 and liquid.asRainMixIn >= 0.25 * liquid.totalIn:
        return "changeover"
    return "spread" if confidence == "low" else None


def _liquid_split(rows: List[HourRow]) -> Optional[SnowLiquidSplit]:
    total = sum(r[2] for r in rows)
    if total < 0.005:
        return None
    as_snow = sum(r[2] for r in rows if r[1] > 0.0)
    snow = sum(r[1] for r in rows)
    ratio = round(snow / as_snow, 1) if as_snow >= 0.05 else None
    return SnowLiquidSplit(
        totalIn=round(total, 2),
        asSnowIn=round(as_snow, 2),
        asRainMixIn=round(max(0.0, total - as_snow), 2),
        snowRatio=ratio,
        character=snow_character(ratio),
    )


def _point_summary(
    run: SnowfallRun,
    win: Dict[str, Any],
    start: datetime,
    end: datetime,
    lat: float,
    lon: float,
    in_area: bool,
    zus_hourly: List[HourRow],
    now: datetime,
) -> Optional[SnowfallPoint]:
    regional = run.point(lat, lon, win["k0"], win["k1"])
    rows = [r for r in zus_hourly if start <= r[0] < end]
    if rows:
        exp = sum(r[1] for r in rows)
        # Range: the regional forecast's percentiles, re-scaled around the app's own value
        rq = (regional or {}).get("quantiles") or {}
        if regional and regional["expected"] >= 0.3 and len(rq) >= 2:
            scale = exp / regional["expected"]
            q = {k: v * scale for k, v in rq.items()}
        else:
            q = {k: exp * f for k, f in _FALLBACK_SPREAD.items()}
        liquid = _liquid_split(rows)
        extra = _uncertainty(exp, q)
        extra["uncertaintyNote"] = _uncertainty_note(extra["confidence"], liquid)
        return SnowfallPoint(
            source="zuscast",
            expectedIn=round(exp, 1),
            fallenIn=round(sum(r[1] for r in rows if r[0] < now), 1),
            remainingIn=round(sum(r[1] for r in rows if r[0] >= now), 1),
            regionalExpectedIn=round(regional["expected"], 1) if regional else None,
            inArea=in_area,
            liquid=liquid,
            **extra,
        )
    if regional is None:
        return None
    exp = regional["expected"]
    q = regional.get("quantiles") or {"p10": regional["low"], "p90": regional["high"]}
    return SnowfallPoint(
        source="regional",
        expectedIn=round(exp, 1),
        remainingIn=round(exp, 1),
        regionalExpectedIn=round(exp, 1),
        inArea=in_area,
        **_uncertainty(exp, q),
    )


@router.get(
    "/snowfall/manifest",
    response_model=SnowfallManifest,
    summary="Regional snowfall forecast: issue time, available forecast hours, legend & tile templates",
)
async def get_snowfall_manifest(request: Request, response: Response):
    run = snowfall_service.current
    if run is None:
        _cache(response, 30, 30)
        return SnowfallManifest(ready=False, legend=_legend(), conusBbox=CONUS_BBOX)
    base = _base_url(request)
    h24 = min(run.hours, key=lambda h: abs(h - 24))
    h48 = min(run.hours, key=lambda h: abs(h - 48))
    _cache(response, 120, 300)
    return SnowfallManifest(
        ready=True,
        issuedAt=run.run.isoformat(),
        forecastHours=run.hours,
        lastForecastHour=run.last_hour,
        legend=_legend(),
        tileUrlTemplate=f"{base}/api/v1/snowfall/tiles/{run.tag}/{{h0}}-{{h1}}/{{z}}/{{x}}/{{y}}.png?v={SNOW_PALETTE_VERSION}",
        next24hTileUrl=_tile_template(base, run, 0, h24),
        next48hTileUrl=_tile_template(base, run, 0, h48),
        suggestedOpacity=SUGGESTED_OPACITY,
        maxNativeZoom=MAX_NATIVE_ZOOM,
        conusBbox=CONUS_BBOX,
    )


@router.get(
    "/snowfall/alerts",
    response_model=SnowfallAlertsResponse,
    summary="Expected snowfall for each active winter alert at a point, totalled over the alert's own start/end",
)
async def get_snowfall_alerts(
    request: Request,
    response: Response,
    lat: float = Query(..., ge=-90.0, le=90.0, description="Latitude"),
    lon: float = Query(..., ge=-180.0, le=180.0, description="Longitude"),
):
    run = snowfall_service.current
    if run is None:
        _cache(response, 30, 30)
        return SnowfallAlertsResponse(ready=False, legend=_legend(), conusBbox=CONUS_BBOX)

    base = _base_url(request)
    key = f"{run.tag}:{lat:.2f}:{lon:.2f}:{base}"
    hit = _alerts_cache.get(key)
    if hit and time.time() - hit[0] < 120:
        _cache(response, 60, 120)
        return hit[1]

    client = http_pool.get_client()
    try:
        r = await client.get(
            f"{settings.nws_base_url}/alerts/active",
            params={"point": f"{lat:.4f},{lon:.4f}"},
            headers=_NWS_HEADERS,
            timeout=8.0,
        )
        features = r.json().get("features", []) if r.status_code == 200 else []
    except Exception:
        features = []
    features = [f for f in features if is_winter_event((f.get("properties") or {}).get("event", ""))]

    now = datetime.now(timezone.utc)
    features = features[:5]
    alerts: List[SnowfallAlert] = []
    if not features:
        zus_hourly, all_rings = [], []
    else:
        # Forecast + outlines in parallel; a slow forecast falls back to the regional value.
        async def _bounded_hourly():
            try:
                # shield: on timeout the forecast keeps running and lands in the shared cache
                return await asyncio.wait_for(asyncio.shield(_zuscast_hourly_snow(lat, lon)), timeout=8.0)
            except asyncio.TimeoutError:
                return []

        zus_hourly, *all_rings = await asyncio.gather(_bounded_hourly(), *(_alert_rings(client, f) for f in features))
    for f, rings in zip(features, all_rings):
        p = f.get("properties") or {}
        start = _parse_iso(p.get("onset") or p.get("effective"))
        end = _parse_iso(p.get("ends")) or _parse_iso(p.get("expires"))
        if start is None or end is None or end <= now:
            continue
        win = run.window(start, end)
        if win is None:
            continue
        area = await asyncio.to_thread(run.area_stats, rings, win["k0"], win["k1"]) if rings else None
        in_area = _point_in_rings(lon, lat, rings) if rings else True
        point = _point_summary(run, win, start, end, lat, lon, in_area, zus_hourly, now)
        bbox = area["bbox"] if area else [lon - 1.5, lat - 1.0, lon + 1.5, lat + 1.0]
        alerts.append(
            SnowfallAlert(
                alertId=str(p.get("id") or f.get("id") or ""),
                event=str(p.get("event") or "Winter Weather"),
                severity=p.get("severity"),
                onset=p.get("onset"),
                ends=p.get("ends") or p.get("expires"),
                window=SnowfallWindow(
                    start=start.isoformat(),
                    end=end.isoformat(),
                    forecastStart=win["start"].isoformat(),
                    forecastEnd=win["end"].isoformat(),
                    truncated=win["truncated"],
                    startedBeforeForecast=win["startedBeforeForecast"],
                ),
                tileUrl=_tile_template(base, run, win["h0"], win["h1"]),
                bbox=bbox,
                outline={
                    "type": "MultiPolygon",
                    "coordinates": [[[[round(x, 4), round(y, 4)] for x, y in ring]] for ring in rings],
                } if rings else None,
                area=SnowfallAreaStats(
                    typicalLowIn=area["typicalLowIn"], typicalHighIn=area["typicalHighIn"], maxIn=area["maxIn"]
                ) if area else None,
                point=point,
            )
        )

    result = SnowfallAlertsResponse(
        ready=True,
        issuedAt=run.run.isoformat(),
        legend=_legend(),
        suggestedOpacity=SUGGESTED_OPACITY,
        maxNativeZoom=MAX_NATIVE_ZOOM,
        conusBbox=CONUS_BBOX,
        alerts=alerts,
    )
    _alerts_cache[key] = (time.time(), result)
    if len(_alerts_cache) > 2000:
        for k in list(_alerts_cache)[:500]:
            _alerts_cache.pop(k, None)
    _cache(response, 60, 120)
    return result


@router.get(
    "/snowfall/point",
    response_model=SnowfallPointResponse,
    summary="Regional expected snowfall (with low/high range) at a point between two times",
)
async def get_snowfall_point(
    response: Response,
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    start: Optional[str] = Query(None, description="ISO-8601 start (default: now)"),
    end: Optional[str] = Query(None, description="ISO-8601 end (default: +24 h)"),
):
    run = snowfall_service.current
    if run is None:
        return SnowfallPointResponse(ready=False)
    now = datetime.now(timezone.utc)
    s = _parse_iso(start) or now
    e = _parse_iso(end) or (s + timedelta(hours=24))
    if e <= s:
        raise HTTPException(status_code=422, detail="end must be after start")
    win = run.window(s, e)
    if win is None:
        return SnowfallPointResponse(ready=True, issuedAt=run.run.isoformat())
    pt = run.point(lat, lon, win["k0"], win["k1"])
    _cache(response, 120, 300)
    return SnowfallPointResponse(
        ready=True,
        issuedAt=run.run.isoformat(),
        window=SnowfallWindow(
            start=s.isoformat(),
            end=e.isoformat(),
            forecastStart=win["start"].isoformat(),
            forecastEnd=win["end"].isoformat(),
            truncated=win["truncated"],
            startedBeforeForecast=win["startedBeforeForecast"],
        ),
        expectedIn=round(pt["expected"], 1) if pt else None,
        lowIn=round(pt["low"], 1) if pt else None,
        highIn=round(pt["high"], 1) if pt else None,
    )


@router.get(
    "/snowfall/tiles/{run_tag}/{window}/{z}/{x}/{y}.png",
    summary="Snowfall total tile for a forecast window (immutable per issue time and window)",
    responses={200: {"content": {"image/png": {}}}},
)
async def get_snowfall_tile(run_tag: str, window: str, z: int, x: int, y: int):
    try:
        h0_s, h1_s = window.split("-", 1)
        h0, h1 = int(h0_s), int(h1_s)
    except ValueError:
        raise HTTPException(status_code=404, detail="bad window")
    if not (0 <= z <= MAX_NATIVE_ZOOM) or not (0 <= x < 2 ** z) or not (0 <= y < 2 ** z):
        raise HTTPException(status_code=404, detail="tile out of range")
    png = await asyncio.to_thread(snowfall_service.tile, run_tag, h0, h1, z, x, y)
    if png is None:
        raise HTTPException(status_code=404, detail="forecast run or window no longer available")
    cache = "public, max-age=86400, s-maxage=86400, immutable"
    return Response(
        content=png,
        media_type="image/png",
        headers={"Cache-Control": cache, "CDN-Cache-Control": cache, "Cloudflare-CDN-Cache-Control": cache},
    )
