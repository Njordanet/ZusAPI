from datetime import datetime, timezone
from typing import List, Optional
from fastapi import APIRouter, Query, Response
from app.config import settings
from app.models.weather import LightningStrike, LightningTelemetryResponse
from app.services.weather_provider import weather_service
from app.services.lightning_service import lightning_service
from app.services.http_client import http_pool

router = APIRouter()


@router.get(
    "/lightning",
    response_model=LightningTelemetryResponse,
    summary="Get localized convective instability (CAPE) & lightning threat level",
)
async def get_lightning(
    response: Response,
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    radius_km: float = Query(50.0, ge=1.0, le=500.0),
):
    """
    Evaluates atmospheric convective potential (CAPE J/kg and Lifted Index)
    and active thunderstorm codes around the queried coordinates.
    Reuses the in-memory WeatherProviderService cache when available for 0ms response.
    """
    cape = 0.0
    lifted_idx = 2.0
    wmo_code = 0

    key = weather_service._cache_key(lat, lon)
    now = datetime.now(timezone.utc)
    cached_entry = weather_service._cache.get(key)
    if cached_entry and (now - cached_entry["cached_at"]).total_seconds() < settings.cache_ttl_seconds:
        w_resp = cached_entry["data"]
        wmo_code = int(w_resp.current.observedWeatherCode or 0)
        cape = float(w_resp.current.capeJkg or 0.0)
        lifted_idx = float(w_resp.current.liftedIndex if w_resp.current.liftedIndex is not None else 2.0)
    elif not weather_service.is_open_meteo_cooling_down():
        try:
            client = http_pool.get_client()
            forecast_url = (
                "https://customer-api.open-meteo.com/v1/forecast"
                if settings.open_meteo_api_key
                else settings.open_meteo_forecast_url
            )
            params = {
                "latitude": lat,
                "longitude": lon,
                "current": "weather_code",
                "hourly": "cape,lifted_index",
                "forecast_days": 1,
            }
            if settings.open_meteo_api_key:
                params["apikey"] = settings.open_meteo_api_key
            resp = await client.get(
                forecast_url,
                params=params,
                timeout=5.0,
            )
            if resp.status_code == 429:
                weather_service._record_open_meteo_429(resp.headers.get("Retry-After"))
            elif resp.status_code == 200:
                data = resp.json()
                wmo_code = int(data.get("current", {}).get("weather_code") or 0)
                hourly_blk = data.get("hourly", {})
                cape_arr = hourly_blk.get("cape") or [0.0]
                li_arr = hourly_blk.get("lifted_index") or [2.0]
                if settings.zus_accuracy_v2:
                    times_arr = hourly_blk.get("time") or []
                    target_hour_str = now.strftime("%Y-%m-%dT%H:00")
                    if target_hour_str in times_arr:
                        h_idx = times_arr.index(target_hour_str)
                    else:
                        h_idx = min(now.hour, max(0, len(cape_arr) - 1))
                else:
                    h_idx = 0
                if cape_arr and 0 <= h_idx < len(cape_arr) and cape_arr[h_idx] is not None:
                    cape = float(cape_arr[h_idx])
                if li_arr and 0 <= h_idx < len(li_arr) and li_arr[h_idx] is not None:
                    lifted_idx = float(li_arr[h_idx])
        except Exception:
            pass

    strikes_24h: int = 0
    nearest_strike: Optional[LightningStrike] = None
    recent_strikes: List[LightningStrike] = []
    if settings.zus_accuracy_v3 and settings.glm_enabled:
        strikes_24h, nearest_strike, recent_strikes = lightning_service.query_nearby(
            lat=lat,
            lon=lon,
            radius_km=radius_km,
            window_minutes=60,
            max_strikes=60,
        )

    if wmo_code in (96, 99) or cape >= 2500 or (nearest_strike and nearest_strike.distanceKm <= 15.0):
        threat = "Divine Wrath (Severe)"
    elif wmo_code == 95 or cape >= 1000 or (nearest_strike and nearest_strike.distanceKm <= 40.0):
        threat = "High"
    elif cape >= 300 or lifted_idx < 0 or strikes_24h > 0:
        threat = "Moderate"
    elif cape >= 100:
        threat = "Low"
    else:
        threat = "Calm"

    response.headers["Cache-Control"] = "public, max-age=30, s-maxage=60, stale-while-revalidate=30"
    response.headers["CDN-Cache-Control"] = "public, max-age=60, stale-while-revalidate=30"
    response.headers["Cloudflare-CDN-Cache-Control"] = "public, max-age=60, stale-while-revalidate=30"
    return LightningTelemetryResponse(
        strikesCount24h=strikes_24h,
        nearestStrike=nearest_strike,
        stormThreatLevel=threat,
        capeJkg=round(cape, 1),
        liftedIndex=round(lifted_idx, 2),
        strikes=recent_strikes,
    )
