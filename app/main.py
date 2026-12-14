import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, List, Set, Tuple
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from contextlib import asynccontextmanager
from app.config import settings
from app.api.v1.router import api_router
from app.api.v1.endpoints import standard
from app.services.db import db_manager
from app.services.weather_provider import weather_service
from app.services.doppler_service import doppler_service
from app.services.mrms_dualpol_service import mrms_dualpol_service
from app.services.lightning_service import lightning_service
from app.services.satellite_cloud_service import satellite_cloud_service
from app.services.http_client import http_pool
from app.services.snowfall_service import snowfall_service
from app.services.weather_event_log import weather_event_log
from app.services.live_activity_push import apns_live_activity_client, run_live_activity_push_cycle

BENCHMARK_CELLS: List[Tuple[str, float, float, str]] = [
    ("Seattle", 47.6062, -122.3321, "marine_pnw"),
    ("San Francisco", 37.7749, -122.4194, "coastal_marine_layer"),
    ("Denver", 39.7392, -104.9903, "high_plains_terrain"),
    ("Phoenix", 33.4484, -112.0740, "desert_uhi"),
    ("Miami", 25.7617, -80.1918, "tropical_convective"),
    ("Oklahoma City", 35.4676, -97.5164, "southern_plains_severe"),
    ("Chicago", 41.8781, -87.6298, "great_lakes_continental"),
    ("Buffalo", 42.8864, -78.8784, "lake_effect"),
    ("New York City", 40.7128, -74.0060, "urban_coastal"),
    ("Boston", 42.3601, -71.0589, "new_england_coastal"),
    ("Minneapolis", 44.9778, -93.2650, "upper_midwest_cold"),
    ("Salt Lake City", 40.7608, -111.8910, "mountain_valley_inversion"),
]


async def _background_doppler_loop():
    """
    Refreshes the CONUS 1km MRMS Surface-QC Doppler Grid & +2h Nowcast Cube every 2 minutes,
    and periodically detects & backfills historical gaps from when the server was offline.
    """
    await asyncio.sleep(1)
    cycle = 0
    while True:
        try:
            if settings.zus_accuracy_v3 and settings.mrms_dualpol_enabled:
                try:
                    await mrms_dualpol_service.refresh()
                except Exception as e:
                    print(f"⚠️ MRMS dual-pol ingestion loop warning: {e}")
            await doppler_service.refresh_dataset()
            if cycle % 6 == 0:
                await doppler_service.backfill_offline_gaps(lookback_hours=24, max_batch=16)
            # Phase 3: Spatial push notification evaluation & anti-spam dispatch (every 2 minutes)
            if cycle % 2 == 0:
                try:
                    from app.services.push_worker import push_worker
                    await push_worker.evaluate_and_dispatch()
                except Exception as e:
                    print(f"⚠️ Push notification worker loop warning: {e}")
            cycle += 1
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"⚠️ Doppler ingestion/backfill loop warning: {e}")
        await asyncio.sleep(60)


async def _background_lightning_loop():
    """
    Refreshes NOAA GOES GLM L2 LCFA lightning flashes every 60 seconds when enabled.
    """
    await asyncio.sleep(2)
    while True:
        try:
            if settings.zus_accuracy_v3 and settings.glm_enabled:
                await lightning_service.refresh()
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"⚠️ Lightning ingestion loop warning: {e}")
        await asyncio.sleep(60)


async def _background_satellite_cloud_loop():
    """
    Refreshes NOAA GOES-East / GOES-West 2km Clear Sky Mask (ABI-L2-ACMC) every 5 minutes
    so live overhead cloud cover reflects island and coastal cumulus streets.
    """
    await asyncio.sleep(2)
    while True:
        try:
            if settings.satellite_cloud_enabled:
                await satellite_cloud_service.refresh_latest_clouds()
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"⚠️ Satellite cloud ingestion loop warning: {e}")
        await asyncio.sleep(300)


async def _background_snowfall_loop():
    """
    Keeps the regional snowfall forecast current: reloads the last run from disk on boot,
    then checks for a newer issue every `snowfall_refresh_minutes` (download + decode run
    off the event loop).
    """
    await asyncio.sleep(3)
    if settings.snowfall_enabled:
        try:
            await asyncio.to_thread(snowfall_service.load_latest_from_disk)
        except Exception as e:
            print(f"⚠️ Snowfall warm-start warning: {e}")
    while True:
        try:
            if settings.snowfall_enabled:
                await snowfall_service.refresh()
        except asyncio.CancelledError:
            break
        except Exception as e:
            snowfall_service.last_error = str(e)
            print(f"⚠️ Snowfall ingestion loop warning: {e}")
        await asyncio.sleep(max(5, settings.snowfall_refresh_minutes) * 60)


async def sync_weather_event_log() -> Dict[str, Any]:
    """One pass: record every active US alert, then the snowfall forecast for winter ones (once per issue)."""
    from app.api.v1.endpoints.snowfall import _alert_rings, _parse_iso
    from app.services.snowfall_service import is_winter_event

    client = http_pool.get_client()
    r = await client.get(
        f"{settings.nws_base_url}/alerts/active",
        headers={"Accept": "application/geo+json"},
        timeout=30.0,
    )
    r.raise_for_status()
    features = r.json().get("features", [])
    new = await asyncio.to_thread(weather_event_log.record_alerts, features)

    run = snowfall_service.current
    snow_logged = 0
    if run is not None:
        now = datetime.now(timezone.utc)
        for f in features:
            p = f.get("properties") or {}
            if not is_winter_event(p.get("event", "")) or snow_logged >= 25:
                continue
            alert_id = str(p.get("id") or f.get("id") or "")
            series = await asyncio.to_thread(weather_event_log.series_of, alert_id)
            if not series or await asyncio.to_thread(weather_event_log.has_snowfall, series, run.tag):
                continue
            start = _parse_iso(p.get("onset") or p.get("effective"))
            end = _parse_iso(p.get("ends")) or _parse_iso(p.get("expires"))
            if start is None or end is None or end <= now:
                continue
            win = run.window(start, end)
            if win is None:
                continue
            rings = await _alert_rings(client, f)
            stats = await asyncio.to_thread(run.area_stats, rings, win["k0"], win["k1"]) if rings else None
            if not stats:
                continue
            await asyncio.to_thread(
                weather_event_log.record_snowfall,
                series, run.tag, alert_id, start.isoformat(), end.isoformat(), stats,
            )
            snow_logged += 1
    return {"alerts": len(features), "new": new, "snowfallLogged": snow_logged}


async def _background_event_log_loop():
    """Keeps the permanent weather-event log (year-end recap) current."""
    await asyncio.sleep(20)
    while True:
        try:
            if settings.event_log_enabled:
                await sync_weather_event_log()
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"⚠️ Weather event log warning: {e}")
        await asyncio.sleep(max(5, settings.event_log_minutes) * 60)


async def _background_live_activity_loop():
    """Pushes APNs updates for active iOS Live Activities and chains past the 8h cap."""
    await asyncio.sleep(15)
    while True:
        try:
            if settings.live_activity_enabled:
                await run_live_activity_push_cycle()
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"⚠️ Live Activity push loop warning: {e}")
        sleep_s = (
            max(10, min(60, settings.live_activity_test_seconds))
            if settings.live_activity_test_seconds > 0
            else max(5, settings.live_activity_refresh_minutes) * 60
        )
        await asyncio.sleep(sleep_s)


async def _background_verification_loop():
    """
    Continuously refreshes active "Follow-the-User" grid cells every 2 hours
    so panda captures forecast snapshots and grades models against live PWS/METAR stations 24/7.
    """
    await asyncio.sleep(5)
    bench_offset = 0
    benchmarks_seeded = False
    while True:
        try:
            if weather_service.is_open_meteo_cooling_down():
                await asyncio.sleep(settings.verification_interval_seconds)
                continue
            if db_manager.pool:
                async with db_manager.pool.acquire() as conn:
                    active_cells = await conn.fetch(
                        """
                        SELECT cell_id, city_name, latitude, longitude
                        FROM tracked_cells
                        WHERE last_requested_at >= NOW() - INTERVAL '24 hours'
                          AND is_benchmark = FALSE
                        ORDER BY last_requested_at DESC
                        LIMIT 6;
                        """
                    )

                cells_to_verify: List[Tuple[str, str, float, float]] = []
                seen_cell_ids: Set[str] = set()
                for c in active_cells:
                    cid = str(c["cell_id"])
                    if cid in seen_cell_ids:
                        continue
                    seen_cell_ids.add(cid)
                    cells_to_verify.append(
                        (cid, str(c["city_name"]), float(c["latitude"]), float(c["longitude"]))
                    )

                if settings.zus_accuracy_v3 and settings.benchmark_panel_enabled:
                    if not benchmarks_seeded:
                        seeded_rows = await db_manager.ensure_benchmark_cells(BENCHMARK_CELLS)
                        if seeded_rows:
                            benchmarks_seeded = True
                    n_bench = len(BENCHMARK_CELLS)
                    if n_bench > 0:
                        for i in range(4):
                            b_city, b_lat, b_lon, _ = BENCHMARK_CELLS[(bench_offset + i) % n_bench]
                            b_cid = db_manager.make_cell_id(float(b_lat), float(b_lon))
                            if b_cid not in seen_cell_ids:
                                seen_cell_ids.add(b_cid)
                                cells_to_verify.append((b_cid, b_city, float(b_lat), float(b_lon)))
                        bench_offset = (bench_offset + 4) % n_bench

                for _, city_name, lat_val, lon_val in cells_to_verify:
                    try:
                        await weather_service.get_forecast(
                            latitude=lat_val,
                            longitude=lon_val,
                            city_name=city_name,
                            sync_verify=True,
                            bypass_cache=True,
                        )
                        await asyncio.sleep(2)
                    except Exception as cell_err:
                        if "429" in str(cell_err):
                            print("⚠️ Background verification hit upstream 429 rate limit; skipping remaining cells this cycle.")
                            break
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"⚠️ Background verification loop warning: {e}")

        await asyncio.sleep(settings.verification_interval_seconds)


async def _background_widget_warm_loop():
    """
    Proactively warms active widget cells every 15 minutes so WidgetKit timelines
    receive instant cache hits without exhausting upstream Open-Meteo quotas.
    """
    await asyncio.sleep(15)
    while True:
        try:
            if not weather_service.is_open_meteo_cooling_down():
                from app.api.v1.endpoints.notifications import warm_active_widget_caches
                await warm_active_widget_caches()
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"⚠️ Background widget warm loop warning: {e}")

        await asyncio.sleep(900)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"⚡️ {settings.app_name} v{settings.app_version} starting up on {settings.host}:{settings.port}...")
    http_pool.get_client()
    await db_manager.connect()
    doppler_task = asyncio.create_task(_background_doppler_loop())
    lightning_task = asyncio.create_task(_background_lightning_loop())
    sat_cloud_task = asyncio.create_task(_background_satellite_cloud_loop())
    bg_task = asyncio.create_task(_background_verification_loop())
    widget_warm_task = asyncio.create_task(_background_widget_warm_loop())
    snowfall_task = asyncio.create_task(_background_snowfall_loop())
    event_log_task = asyncio.create_task(_background_event_log_loop())
    live_activity_task = asyncio.create_task(_background_live_activity_loop())
    yield
    live_activity_task.cancel()
    event_log_task.cancel()
    snowfall_task.cancel()
    doppler_task.cancel()
    lightning_task.cancel()
    sat_cloud_task.cancel()
    bg_task.cancel()
    widget_warm_task.cancel()
    await apns_live_activity_client.aclose()
    await http_pool.close()
    await db_manager.disconnect()
    print(f"⚡️ {settings.app_name} shutting down...")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Foundational Multi-Model Consensus, Dynamic Accuracy Weighting, "
        "& Hyperlocal Station Assimilation Engine for Züs Weather & Universal Weather Clients."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_private_network_access_header(request, call_next):
    response = await call_next(request)
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    response.headers["Access-Control-Allow-Origin"] = "*"
    if request.url.path.startswith("/api/v1/radar/tiles/") or request.url.path.startswith("/v2/radar/"):
        if "vary" in response.headers:
            del response.headers["vary"]
    return response


app.include_router(api_router, prefix="/api/v1")
app.include_router(standard.router)


@app.get("/", summary="Root Index")
async def root():
    return {
        "message": f"Welcome to {settings.app_name} v{settings.app_version} - Universal Multi-Model Consensus & Hyperlocal Core",
        "docs": "/docs",
        "health": "/api/v1/health",
        "inventory": "/api/v1/dataset/inventory",
        "standard_endpoints": {
            "zus_native": "/api/v1/weather?lat={lat}&lon={lon}&units={metric|imperial|si}&exclude={blocks}",
            "darksky_pirateweather": "/forecast/{api_key}/{lat},{lon}",
            "darksky_keyless": "/api/v1/darksky/{lat},{lon}",
            "darksky_standard": "/api/v1/standard/darksky/{lat},{lon}",
            "open_meteo_v1": "/v1/forecast?latitude={lat}&longitude={lon}",
            "owm_onecall_3_0": "/data/3.0/onecall?lat={lat}&lon={lon}&units={metric|imperial|standard}",
            "owm_current_2_5": "/data/2.5/weather?lat={lat}&lon={lon}&units={metric|imperial|standard}",
            "rainviewer_manifest": "/public/weather-maps.json",
            "tilejson_3_0": "/api/v1/radar/tilejson.json",
            "xyz_radar_tiles": "/api/v1/radar/tiles/{frame_id}/{z}/{x}/{y}.png",
        },
    }
