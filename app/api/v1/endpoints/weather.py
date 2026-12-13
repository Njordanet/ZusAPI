import asyncio
from typing import List, Optional
from fastapi import APIRouter, Query, HTTPException, Response
from app.models.weather import (
    BatchLocationItem,
    BatchWeatherCard,
    BatchWeatherRequest,
    BatchWeatherResponse,
    WeatherResponse,
)
from app.services.weather_provider import weather_service

router = APIRouter()


def _c_to_f(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    return round(val * 9.0 / 5.0 + 32.0, 1)


def _kmh_to_unit(val: Optional[float], unit_mode: str) -> Optional[float]:
    if val is None:
        return None
    if unit_mode in ("imperial", "us"):
        return round(val * 0.621371, 1)  # mph
    if unit_mode == "si":
        return round(val / 3.6, 2)       # m/s
    return val


def _convert_or_keep(converted: Optional[float], fallback: float) -> float:
    return converted if converted is not None else fallback


def _apply_weather_transforms(
    resp: WeatherResponse,
    units: str,
    exclude: Optional[str],
    hours: Optional[int],
) -> WeatherResponse:
    unit_mode = units.lower().strip()
    excluded = {s.strip().lower() for s in (exclude or "").split(",") if s.strip()}

    if unit_mode in ("metric", "ca", "") and not excluded and hours is None:
        return resp

    data = resp.model_copy(deep=True)

    if hours is not None and hours > 0:
        data.hourly = data.hourly[:hours]

    if "nearbystations" in excluded or "stations" in excluded:
        data.nearbyStations = []
    if "modelweights" in excluded or "weights" in excluded:
        data.modelWeights = []
    if "alerts" in excluded:
        data.alerts = []
    if "hourly" in excluded:
        data.hourly = []
    if "daily" in excluded:
        data.daily = []
    if "doppler" in excluded or "dopplertelemetry" in excluded:
        data.dopplerTelemetry = None

    if unit_mode in ("imperial", "us", "si"):
        is_us = unit_mode in ("imperial", "us")
        c = data.current
        if is_us:
            c.temperature = _convert_or_keep(_c_to_f(c.temperature), c.temperature)
            c.feelsLike = _convert_or_keep(_c_to_f(c.feelsLike), c.feelsLike)
            c.tempMin = _convert_or_keep(_c_to_f(c.tempMin), c.tempMin)
            c.tempMax = _convert_or_keep(_c_to_f(c.tempMax), c.tempMax)
            c.dewPoint = _c_to_f(c.dewPoint)
            c.wetBulbTemperature = _c_to_f(c.wetBulbTemperature)
            c.visibility = round(c.visibility * 0.621371, 1)
        c.windSpeed = _convert_or_keep(_kmh_to_unit(c.windSpeed, unit_mode), 0.0)
        c.windGust = _kmh_to_unit(c.windGust, unit_mode)

        for h in data.hourly:
            if is_us:
                h.temperature = _convert_or_keep(_c_to_f(h.temperature), h.temperature)
                h.tempMin = _c_to_f(h.tempMin)
                h.tempMax = _c_to_f(h.tempMax)
                h.feelsLike = _c_to_f(h.feelsLike)
                h.feelsMin = _c_to_f(h.feelsMin)
                h.feelsMax = _c_to_f(h.feelsMax)
                h.dewPoint = _c_to_f(h.dewPoint)
                h.dewMin = _c_to_f(h.dewMin)
                h.dewMax = _c_to_f(h.dewMax)
                h.wetBulbTemperature = _c_to_f(h.wetBulbTemperature)
                if h.visibilityKm is not None:
                    h.visibilityKm = round(h.visibilityKm * 0.621371, 2)
            h.windSpeed = _convert_or_keep(_kmh_to_unit(h.windSpeed, unit_mode), 0.0)
            h.windMin = _kmh_to_unit(h.windMin, unit_mode)
            h.windMax = _kmh_to_unit(h.windMax, unit_mode)
            h.windGusts = _kmh_to_unit(h.windGusts, unit_mode)
            h.gustMin = _kmh_to_unit(h.gustMin, unit_mode)
            h.gustMax = _kmh_to_unit(h.gustMax, unit_mode)

        for d in data.daily:
            if is_us:
                d.minTemperature = _convert_or_keep(_c_to_f(d.minTemperature), d.minTemperature)
                d.maxTemperature = _convert_or_keep(_c_to_f(d.maxTemperature), d.maxTemperature)
            d.windSpeedMax = _convert_or_keep(_kmh_to_unit(d.windSpeedMax, unit_mode), 0.0)

    return data


def _has_active_or_nearby_precip(resp: WeatherResponse) -> bool:
    cur = resp.current
    if (cur.precipIntensityMmHr or 0.0) >= 0.05 or (cur.observedWeatherCode or 0) >= 51 or (cur.lightningStrikes1h or 0) > 0:
        return True
    dt = resp.dopplerTelemetry
    if dt is not None:
        if (
            float(dt.currentDbz or 0.0) >= 12.0
            or float(dt.precipRateMmHr or 0.0) >= 0.05
            or (dt.nearestEchoKm is not None and float(dt.nearestEchoKm) <= 35.0)
            or any(float(r or 0.0) >= 0.08 for r in (dt.minuteByMinuteRates or []))
        ):
            return True
    nc = resp.nowcast
    if nc is not None and any(float(p.precipIntensityMmHr or 0.0) >= 0.08 for p in (nc.points or [])):
        return True
    return False


@router.get(
    "/weather",
    response_model=WeatherResponse,
    summary="Get aggregated current weather & forecasts (supports metric/imperial/si units & block filtering)",
)
async def get_weather(
    response: Response,
    lat: float = Query(..., ge=-90.0, le=90.0, description="Latitude"),
    lon: float = Query(..., ge=-180.0, le=180.0, description="Longitude"),
    city: str = Query("Unknown Location", description="City or Region Name"),
    units: str = Query("metric", description="Units: metric (default °C, km/h), imperial/us (°F, mph), or si (°C, m/s)"),
    exclude: Optional[str] = Query(None, description="Comma-separated blocks to omit (e.g. nearbyStations,modelWeights,hourly,daily,alerts)"),
    hours: Optional[int] = Query(None, ge=1, le=240, description="Optional limit on number of hourly forecast points returned"),
):
    try:
        data = await weather_service.get_forecast(latitude=lat, longitude=lon, city_name=city)
        result = _apply_weather_transforms(data, units=units, exclude=exclude, hours=hours)
        if _has_active_or_nearby_precip(result):
            response.headers["Cache-Control"] = "public, max-age=0, s-maxage=30, stale-while-revalidate=15"
            cdn_val = "public, max-age=30, stale-while-revalidate=15"
        else:
            response.headers["Cache-Control"] = "public, max-age=30, s-maxage=90, stale-while-revalidate=30"
            cdn_val = "public, max-age=90, stale-while-revalidate=30"
        response.headers["CDN-Cache-Control"] = cdn_val
        response.headers["Cloudflare-CDN-Cache-Control"] = cdn_val
        return result
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to fetch meteorological data: {str(e)}")


@router.post(
    "/weather/batch",
    response_model=BatchWeatherResponse,
    summary="Fetch compact weather cards for up to 15 locations concurrently",
)
async def get_weather_batch(req: BatchWeatherRequest):
    if not req.locations:
        return BatchWeatherResponse(items=[])

    sem = asyncio.Semaphore(5)

    async def _fetch_one(loc: BatchLocationItem) -> BatchWeatherCard:
        async with sem:
            raw = await weather_service.get_forecast(
                latitude=loc.lat,
                longitude=loc.lon,
                city_name=loc.city,
            )
            transformed = _apply_weather_transforms(
                raw,
                units=req.units,
                exclude=None,
                hours=1,
            )
            cur = transformed.current
            wmo_code = (
                cur.observedWeatherCode
                if cur.observedWeatherCode is not None
                else (transformed.hourly[0].wmoCode if transformed.hourly else 0)
            )
            return BatchWeatherCard(
                id=loc.id,
                lat=loc.lat,
                lon=loc.lon,
                cityName=cur.cityName or loc.city,
                temperature=cur.temperature,
                feelsLike=cur.feelsLike,
                tempMin=cur.tempMin,
                tempMax=cur.tempMax,
                condition=cur.condition,
                wmoCode=wmo_code,
                isDay=cur.isDay,
                timezone=transformed.timezone,
                utcOffsetSeconds=transformed.utcOffsetSeconds,
                precipIntensityMmHr=cur.precipIntensityMmHr,
                precipType=cur.precipType,
                nowcastSummary=cur.nowcastSummary,
                alertsCount=len(transformed.alerts),
                localStationName=cur.localStationName,
                nearestLightningKm=cur.nearestLightningKm,
                cached=transformed.cached,
            )

    results = await asyncio.gather(
        *(_fetch_one(loc) for loc in req.locations),
        return_exceptions=True,
    )
    cards: List[BatchWeatherCard] = []
    first_err: Optional[Exception] = None
    for res in results:
        if isinstance(res, Exception):
            if first_err is None:
                first_err = res
            continue
        cards.append(res)

    if not cards and first_err is not None:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch meteorological data: {str(first_err)}",
        )

    return BatchWeatherResponse(items=cards)
