from __future__ import annotations

from typing import Any, Dict, Literal, Optional
from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from app.services.live_activity_payload import build_live_activity_payload_from_weather_response
from app.services.live_activity_push import (
    apns_live_activity_client,
    end_superseded_live_activity,
)
from app.services.live_activity_store import live_activity_store
from app.services.weather_provider import weather_service

router = APIRouter(prefix="/live-activities", tags=["Live Activities"])


class LiveActivityUnits(BaseModel):
    temp: Literal["F", "C"] = "F"
    precip: Literal["in", "mm"] = "in"


class LiveActivityRegisterRequest(BaseModel):
    activityToken: str = Field(..., min_length=8, max_length=512)
    pushToStartToken: Optional[str] = Field(default=None, max_length=512)
    kind: Literal["alert", "precip"] = "alert"
    alertId: Optional[str] = Field(default=None, max_length=256)
    alertEnd: str = Field(..., min_length=4, max_length=64)
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    locationName: Optional[str] = Field(default="Current Location", max_length=120)
    units: LiveActivityUnits = Field(default_factory=LiveActivityUnits)
    platform: Literal["ios", "android"] = "ios"
    appVersion: Optional[str] = Field(default=None, max_length=32)


class LiveActivityUnregisterRequest(BaseModel):
    activityToken: str = Field(..., min_length=8, max_length=512)


@router.post("/register")
async def register_live_activity(req: LiveActivityRegisterRequest) -> Dict[str, Any]:
    token = req.activityToken.strip()
    pts = req.pushToStartToken.strip() if req.pushToStartToken else None
    if live_activity_store.is_recently_ended(token):
        return {"status": "ignored_ended", "activityToken": token}

    superseded = (
        live_activity_store.list_by_push_to_start_token(pts, exclude_activity_token=token)
        if pts
        else []
    )
    saved = live_activity_store.upsert(
        activity_token=token,
        push_to_start_token=pts,
        kind=req.kind,
        alert_id=req.alertId.strip() if req.alertId else None,
        alert_end=req.alertEnd.strip(),
        lat=req.lat,
        lon=req.lon,
        location_name=req.locationName,
        temp_unit=req.units.temp,
        precip_unit=req.units.precip,
        platform=req.platform,
        app_version=req.appVersion,
    )
    for old_reg in superseded:
        await end_superseded_live_activity(
            str(old_reg["activity_token"]),
            old_reg,
            store=live_activity_store,
            apns_client=apns_live_activity_client,
        )
    return {"status": "registered", **saved, "superseded": len(superseded)}


@router.post("/unregister")
async def unregister_live_activity(req: LiveActivityUnregisterRequest) -> Dict[str, Any]:
    deleted = live_activity_store.mark_ended(req.activityToken.strip())
    return {"status": "unregistered", "deleted": deleted}


@router.get("/payload")
async def get_live_activity_payload(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    alertId: Optional[str] = Query(default=None, max_length=256),
    kind: Optional[str] = Query(default=None),
    tempUnit: str = Query(default="F"),
    precipUnit: str = Query(default="in"),
    locationName: str = Query(default="Current Location", max_length=120),
) -> Dict[str, Any]:
    lat2 = round(lat, 2)
    lon2 = round(lon, 2)
    resp = await weather_service.get_forecast(
        latitude=lat2,
        longitude=lon2,
        city_name=locationName,
    )
    payload = build_live_activity_payload_from_weather_response(
        resp=resp,
        location_name=locationName,
        lat=lat2,
        lon=lon2,
        units={
            "temp": "C" if tempUnit.upper() == "C" else "F",
            "precip": "mm" if precipUnit.lower() == "mm" else "in",
        },
        preferred_alert_id=alertId,
    )
    if payload is None:
        return {"active": False}
    if kind and payload.get("kind") != kind:
        return {"active": False}
    return {"active": True, "payload": payload}
