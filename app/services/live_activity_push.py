"""
APNs HTTP/2 client and background refresh / chaining loop for iOS Live Activities.

Sends `apns-push-type: liveactivity` pushes to `api.push.apple.com` using an
ES256 JWT signed with the Apple APNs Auth Key (.p8). Automatically chains past
ActivityKit's 8-hour active limit via push-to-start (iOS 17.2+) at 7h 30m, and
cleans up ended/cancelled/invalid-token registrations immediately.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple

import httpx
import jwt

from app.config import settings
from app.services.http_client import http_pool
from app.services.live_activity_payload import (
    build_live_activity_payload_from_weather_response,
    sanitize_minute_rates,
    to_apns_content_state,
)
from app.services.live_activity_store import LiveActivityStore, live_activity_store
from app.services.weather_provider import weather_service

logger = logging.getLogger("zus.live_activity_push")

APNS_PROD_HOST = "https://api.push.apple.com"
APNS_SANDBOX_HOST = "https://api.sandbox.push.apple.com"
APNS_JWT_TTL_SECONDS = 50 * 60
APNS_MAX_PAYLOAD_BYTES = 4096
INVALID_TOKEN_REASONS = {"BadDeviceToken", "Unregistered", "DeviceTokenNotForTopic"}


def _redact_token(token: Optional[str]) -> str:
    if not token:
        return "<none>"
    t = str(token).strip()
    if len(t) <= 10:
        return t[:4] + "..."
    return f"{t[:8]}...{t[-4:]}"


def _parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00").replace("z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


@dataclass
class ApnsSendResult:
    ok: bool
    status_code: int
    reason: Optional[str] = None
    invalid_token: bool = False
    payload_bytes: int = 0


class ApnsLiveActivityClient:
    def __init__(
        self,
        *,
        key_path: Optional[str] = None,
        key_id: Optional[str] = None,
        team_id: Optional[str] = None,
        bundle_id: Optional[str] = None,
        use_sandbox: Optional[bool] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self._key_path_override = key_path
        self._key_id_override = key_id
        self._team_id_override = team_id
        self._bundle_id_override = bundle_id
        self._use_sandbox_override = use_sandbox
        self._transport = transport

        self._private_key_pem: Optional[str] = None
        self._cached_jwt: Optional[str] = None
        self._cached_jwt_iat: float = 0.0
        self._client: Optional[httpx.AsyncClient] = None

    @property
    def key_path(self) -> str:
        return self._key_path_override if self._key_path_override is not None else settings.apns_key_path

    @property
    def key_id(self) -> str:
        return self._key_id_override if self._key_id_override is not None else settings.apns_key_id

    @property
    def team_id(self) -> str:
        return self._team_id_override if self._team_id_override is not None else settings.apns_team_id

    @property
    def bundle_id(self) -> str:
        return self._bundle_id_override if self._bundle_id_override is not None else settings.apns_bundle_id

    @property
    def use_sandbox(self) -> bool:
        return (
            self._use_sandbox_override
            if self._use_sandbox_override is not None
            else settings.apns_use_sandbox
        )

    @property
    def host(self) -> str:
        return APNS_SANDBOX_HOST if self.use_sandbox else APNS_PROD_HOST

    def is_configured(self) -> bool:
        return bool(
            self.key_path
            and self.key_id
            and self.team_id
            and self.bundle_id
            and Path(self.key_path).is_file()
        )

    def _load_private_key(self) -> str:
        if self._private_key_pem is None:
            path = Path(self.key_path)
            if not path.is_file():
                raise FileNotFoundError(f"APNs key file not found at configured APNS_KEY_PATH")
            self._private_key_pem = path.read_text(encoding="utf-8")
        return self._private_key_pem

    def get_auth_jwt(self, now: Optional[float] = None) -> str:
        now_ts = float(now if now is not None else time.time())
        if (
            self._cached_jwt
            and (now_ts - self._cached_jwt_iat) < APNS_JWT_TTL_SECONDS
        ):
            return self._cached_jwt

        iat = int(now_ts)
        token = jwt.encode(
            {"iss": self.team_id, "iat": iat},
            self._load_private_key(),
            algorithm="ES256",
            headers={"alg": "ES256", "kid": self.key_id},
        )
        if isinstance(token, bytes):
            token = token.decode("utf-8")
        self._cached_jwt = token
        self._cached_jwt_iat = float(iat)
        return token

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                http2=True,
                timeout=httpx.Timeout(connect=5.0, read=20.0, write=10.0, pool=5.0),
                limits=httpx.Limits(
                    max_connections=20,
                    max_keepalive_connections=10,
                    keepalive_expiry=60.0,
                ),
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    @staticmethod
    def build_update_payload(
        content_state: Dict[str, Any],
        *,
        timestamp: int,
        stale_date: int,
    ) -> Dict[str, Any]:
        return {
            "aps": {
                "timestamp": int(timestamp),
                "event": "update",
                "content-state": to_apns_content_state(content_state),
                "stale-date": int(stale_date),
            }
        }

    @staticmethod
    def build_end_payload(
        content_state: Dict[str, Any],
        *,
        timestamp: int,
        dismissal_date: int,
    ) -> Dict[str, Any]:
        return {
            "aps": {
                "timestamp": int(timestamp),
                "event": "end",
                "content-state": to_apns_content_state(content_state),
                "dismissal-date": int(dismissal_date),
            }
        }

    @staticmethod
    def build_start_payload(
        content_state: Dict[str, Any],
        *,
        location_name: str,
        alert_title: str,
        alert_body: str,
        timestamp: int,
        stale_date: int,
    ) -> Dict[str, Any]:
        return {
            "aps": {
                "timestamp": int(timestamp),
                "event": "start",
                "attributes-type": "ZusWeatherActivityAttributes",
                "attributes": {
                    "locationName": location_name or "Current Location",
                },
                "content-state": to_apns_content_state(content_state),
                "stale-date": int(stale_date),
                "alert": {
                    "title": alert_title,
                    "body": alert_body,
                },
            }
        }

    @staticmethod
    def serialize_payload(payload: Dict[str, Any], max_bytes: int = APNS_MAX_PAYLOAD_BYTES) -> bytes:
        working = json.loads(json.dumps(payload))
        aps = working.get("aps") or {}
        cs = aps.get("content-state") or {}
        if isinstance(cs.get("minuteRates"), list):
            cs["minuteRates"] = sanitize_minute_rates(cs["minuteRates"], max_points=48)

        raw = json.dumps(working, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(raw) <= max_bytes:
            return raw

        for cap in (30, 16, 8, 0):
            if isinstance(cs.get("minuteRates"), list):
                cs["minuteRates"] = sanitize_minute_rates(cs["minuteRates"], max_points=cap) if cap > 0 else []
            raw = json.dumps(working, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if len(raw) <= max_bytes:
                return raw

        if isinstance(aps.get("alert"), dict) and isinstance(aps["alert"].get("body"), str):
            aps["alert"]["body"] = aps["alert"]["body"][:80]
            raw = json.dumps(working, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return raw

    async def send_push(
        self,
        device_token: str,
        payload: Dict[str, Any],
        *,
        priority: int = 5,
    ) -> ApnsSendResult:
        if not self.is_configured():
            return ApnsSendResult(ok=False, status_code=0, reason="APNsNotConfigured")

        body_bytes = self.serialize_payload(payload)
        if len(body_bytes) > APNS_MAX_PAYLOAD_BYTES:
            logger.warning(
                "APNs Live Activity payload exceeded %d bytes (%d bytes) for token %s",
                APNS_MAX_PAYLOAD_BYTES,
                len(body_bytes),
                _redact_token(device_token),
            )
            return ApnsSendResult(
                ok=False,
                status_code=0,
                reason="PayloadTooLarge",
                payload_bytes=len(body_bytes),
            )

        jwt_token = self.get_auth_jwt()
        url = f"{self.host}/3/device/{device_token}"
        event_type = str(((payload.get("aps") or {}).get("event")) or "unknown")
        headers = {
            "authorization": f"bearer {jwt_token}",
            "apns-push-type": "liveactivity",
            "apns-topic": f"{self.bundle_id}.push-type.liveactivity",
            "apns-priority": str(priority),
            "apns-id": str(uuid.uuid4()),
            "content-type": "application/json",
        }
        client = await self._get_client()
        t0 = time.monotonic()
        try:
            resp = await client.post(url, content=body_bytes, headers=headers)
        except Exception as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            logger.warning(
                "APNs push error event=%s token=%s err=%s: %r (%.0fms)",
                event_type,
                _redact_token(device_token),
                type(exc).__name__,
                exc,
                elapsed_ms,
            )
            if self._transport is None:
                await self.aclose()
            return ApnsSendResult(ok=False, status_code=0, reason=type(exc).__name__, payload_bytes=len(body_bytes))

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        reason: Optional[str] = None
        if resp.status_code != 200:
            try:
                reason = resp.json().get("reason")
            except Exception:
                reason = resp.text[:120] if resp.text else None

        invalid = resp.status_code == 410 or (reason in INVALID_TOKEN_REASONS)
        if resp.status_code == 200:
            if event_type in ("start", "end"):
                logger.warning(
                    "APNs %s OK token=%s apns_id=%s (%.0fms)",
                    event_type,
                    _redact_token(device_token),
                    resp.headers.get("apns-id", ""),
                    elapsed_ms,
                )
            return ApnsSendResult(ok=True, status_code=200, payload_bytes=len(body_bytes))

        logger.warning(
            "APNs event=%s status=%d reason=%s token=%s invalid=%s (%.0fms)",
            event_type,
            resp.status_code,
            reason,
            _redact_token(device_token),
            invalid,
            elapsed_ms,
        )
        return ApnsSendResult(
            ok=False,
            status_code=resp.status_code,
            reason=reason,
            invalid_token=invalid,
            payload_bytes=len(body_bytes),
        )


apns_live_activity_client = ApnsLiveActivityClient()


async def _fetch_active_nws_alerts_index() -> Optional[Tuple[Set[str], Dict[str, Optional[datetime]]]]:
    """
    Returns (active_or_referenced_ids, ends_by_id) from NWS /alerts/active,
    or None if NWS is unreachable so transient outages never cancel active activities.
    """
    try:
        client = http_pool.get_client()
        resp = await client.get(
            f"{settings.nws_base_url}/alerts/active",
            headers={"Accept": "application/geo+json"},
            timeout=20.0,
        )
        if resp.status_code != 200:
            return None
        features = resp.json().get("features", [])
    except Exception:
        return None

    active_ids: Set[str] = set()
    ends_by_id: Dict[str, Optional[datetime]] = {}
    for feat in features:
        props = feat.get("properties") or {}
        aid = str(props.get("id") or feat.get("id") or "").strip()
        if not aid:
            continue
        end_dt = _parse_iso_dt(props.get("ends")) or _parse_iso_dt(props.get("expires"))
        active_ids.add(aid)
        ends_by_id[aid] = end_dt
        for ref in props.get("references") or []:
            ref_id = str(ref.get("identifier") or "").strip()
            if ref_id:
                active_ids.add(ref_id)
                ends_by_id[ref_id] = end_dt
    return active_ids, ends_by_id


def _fallback_content_state(reg: Dict[str, Any], subtitle: str) -> Dict[str, Any]:
    return {
        "kind": reg.get("kind") or "alert",
        "title": "Weather Alert",
        "subtitle": subtitle,
        "symbolName": "cloud.bolt.fill",
        "accentHex": "38BDF8",
        "accentTone": "sky",
        "tempDisplay": "--°",
        "precipBadge": "WEATHER",
        "compactBadge": "Weather",
        "progress": 1.0,
        "minuteRates": [],
        "timelineStartLabel": "Ended",
        "timelineEndLabel": subtitle,
        "timelineAxisLabels": [],
    }


def _material_change_hash(content_state: Dict[str, Any], alert_end_iso: str) -> str:
    sig_obj = {
        "title": content_state.get("title"),
        "precipBadge": content_state.get("precipBadge"),
        "alertEnd": alert_end_iso,
    }
    return hashlib.sha256(json.dumps(sig_obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]


async def end_superseded_live_activity(
    activity_token: str,
    reg: Dict[str, Any],
    *,
    store: Optional[LiveActivityStore] = None,
    apns_client: Optional[ApnsLiveActivityClient] = None,
    now: Optional[datetime] = None,
) -> None:
    st = store or live_activity_store
    client = apns_client or apns_live_activity_client
    now_dt = now or datetime.now(timezone.utc)
    now_ts = int(now_dt.timestamp())

    st.mark_ended(activity_token, now=now_dt)
    if not client.is_configured():
        return

    end_state = _fallback_content_state(reg, "Updated")
    end_state["progress"] = 1.0
    end_state["timelineStartLabel"] = "Ended"
    end_payload = client.build_end_payload(
        end_state, timestamp=now_ts, dismissal_date=now_ts
    )
    try:
        await client.send_push(activity_token, end_payload, priority=10)
    except Exception as exc:
        logger.warning(
            "Failed to send end push for superseded Live Activity %s: %r",
            _redact_token(activity_token),
            exc,
        )
    finally:
        if client._transport is None:
            await client.aclose()


async def run_live_activity_push_cycle(
    *,
    store: Optional[LiveActivityStore] = None,
    apns_client: Optional[ApnsLiveActivityClient] = None,
    now: Optional[datetime] = None,
    fetch_forecast: Optional[Callable[[float, float, str], Awaitable[Any]]] = None,
    fetch_active_alerts: Optional[Callable[[], Awaitable[Optional[Tuple[Set[str], Dict[str, Optional[datetime]]]]]]] = None,
) -> Dict[str, int]:
    st = store or live_activity_store
    client = apns_client or apns_live_activity_client
    now_dt = now or datetime.now(timezone.utc)
    now_ts = int(now_dt.timestamp())
    now_ms = now_dt.timestamp() * 1000.0

    regs = st.list_all()
    if not regs:
        return {"registrations": 0, "updated": 0, "ended": 0, "chained": 0, "deleted": 0}

    if not client.is_configured():
        return {"registrations": len(regs), "updated": 0, "ended": 0, "chained": 0, "deleted": 0}

    stats = {"registrations": len(regs), "updated": 0, "ended": 0, "chained": 0, "deleted": 0}

    try:
        # 0. Deduplicate by push_to_start_token (keep newest row, end & remove older duplicates)
        pts_groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in regs:
            pts = str(r.get("push_to_start_token") or "").strip()
            if pts:
                pts_groups.setdefault(pts, []).append(r)

        deduped_tokens: Set[str] = set()
        for group in pts_groups.values():
            if len(group) > 1:
                group.sort(key=lambda r: (str(r.get("created_at") or ""), str(r["activity_token"])))
                for dup in group[:-1]:
                    dup_token = str(dup["activity_token"])
                    deduped_tokens.add(dup_token)
                    st.mark_ended(dup_token, now=now_dt)
                    dup_end_state = _fallback_content_state(dup, "Updated")
                    dup_end_state["progress"] = 1.0
                    dup_end_state["timelineStartLabel"] = "Ended"
                    dup_end_payload = client.build_end_payload(
                        dup_end_state, timestamp=now_ts, dismissal_date=now_ts
                    )
                    await client.send_push(dup_token, dup_end_payload, priority=10)
                    stats["ended"] += 1
                    stats["deleted"] += 1

        if deduped_tokens:
            regs = [r for r in regs if str(r["activity_token"]) not in deduped_tokens]

        has_alerts = any(r.get("kind") == "alert" and r.get("alert_id") for r in regs)
        alerts_index: Optional[Tuple[Set[str], Dict[str, Optional[datetime]]]] = None
        if has_alerts:
            alert_fetcher = fetch_active_alerts or _fetch_active_nws_alerts_index
            alerts_index = await alert_fetcher()

        forecast_fetcher = fetch_forecast or (
            lambda lat, lon, city: weather_service.get_forecast(latitude=lat, longitude=lon, city_name=city)
        )
        forecasts_by_coord: Dict[Tuple[float, float], Any] = {}
        for reg in regs:
            coord = (round(float(reg["lat"]), 2), round(float(reg["lon"]), 2))
            if coord not in forecasts_by_coord:
                try:
                    forecasts_by_coord[coord] = await forecast_fetcher(
                        coord[0], coord[1], str(reg.get("location_name") or "Current Location")
                    )
                except Exception as exc:
                    logger.warning("Live Activity forecast fetch failed for %s: %s", coord, exc)
                    forecasts_by_coord[coord] = None

        chain_threshold_s = (
            settings.live_activity_test_seconds
            if settings.live_activity_test_seconds > 0
            else settings.live_activity_chain_after_seconds
        )
        hard_cap_s = max(chain_threshold_s + 1800, 28800)
        is_test_mode = settings.live_activity_test_seconds > 0

        for reg in regs:
            activity_token = str(reg["activity_token"])
            push_to_start_token = reg.get("push_to_start_token")
            kind = str(reg.get("kind") or "alert")
            alert_id = reg.get("alert_id")
            alert_end_dt = _parse_iso_dt(reg.get("alert_end"))
            created_dt = _parse_iso_dt(reg.get("created_at")) or now_dt
            coord = (round(float(reg["lat"]), 2), round(float(reg["lon"]), 2))
            location_name = str(reg.get("location_name") or "Current Location")
            units = {
                "temp": str(reg.get("temp_unit") or "F"),
                "precip": str(reg.get("precip_unit") or "in"),
            }

            cancelled = False
            if kind == "alert" and alert_id and alerts_index is not None:
                active_ids, ends_by_id = alerts_index
                if alert_id not in active_ids:
                    cancelled = True
                elif ends_by_id.get(alert_id) is not None:
                    alert_end_dt = ends_by_id[alert_id]

            resp = forecasts_by_coord.get(coord)
            built_payload = (
                build_live_activity_payload_from_weather_response(
                    resp,
                    location_name=location_name,
                    lat=coord[0],
                    lon=coord[1],
                    units=units,
                    now_ms=now_ms,
                    preferred_alert_id=alert_id,
                )
                if resp is not None
                else None
            )

            # 1. Ended or cancelled
            if cancelled or (alert_end_dt is not None and now_dt >= alert_end_dt):
                end_state = (
                    to_apns_content_state(built_payload)
                    if built_payload
                    else _fallback_content_state(reg, "Ended")
                )
                end_state["progress"] = 1.0
                end_state["timelineStartLabel"] = "Ended"
                dismiss_at = (
                    int((now_dt + timedelta(minutes=15)).timestamp())
                    if cancelled or alert_end_dt is None
                    else int((alert_end_dt + timedelta(minutes=15)).timestamp())
                )
                end_payload = client.build_end_payload(
                    end_state, timestamp=now_ts, dismissal_date=dismiss_at
                )
                await client.send_push(activity_token, end_payload, priority=10)
                st.mark_ended(activity_token, now=now_dt)
                stats["ended"] += 1
                stats["deleted"] += 1
                continue

            if built_payload is None:
                continue

            content_state = to_apns_content_state(built_payload)
            effective_end_iso = str(built_payload.get("alertEndIso") or reg.get("alert_end") or "")
            effective_end_dt = _parse_iso_dt(effective_end_iso) or alert_end_dt
            stale_dt = (
                min(effective_end_dt, now_dt + timedelta(minutes=75))
                if effective_end_dt is not None
                else now_dt + timedelta(minutes=75)
            )
            stale_ts = int(stale_dt.timestamp())

            # 2. Chaining past 8h ActivityKit limit via push-to-start (iOS 17.2+)
            if push_to_start_token and st.has_newer_for_push_to_start_token(
                str(push_to_start_token),
                after_created_at=str(reg.get("created_at") or ""),
                exclude_activity_token=activity_token,
            ):
                end_state = dict(content_state)
                end_state["progress"] = 1.0
                end_state["timelineStartLabel"] = "Ended"
                end_payload = client.build_end_payload(
                    end_state, timestamp=now_ts, dismissal_date=now_ts
                )
                await client.send_push(activity_token, end_payload, priority=10)
                st.mark_ended(activity_token, now=now_dt)
                stats["ended"] += 1
                stats["deleted"] += 1
                continue

            age_seconds = (now_dt - created_dt).total_seconds()
            remaining_seconds = (effective_end_dt - now_dt).total_seconds() if effective_end_dt else 0.0
            extends_past_cap = (
                remaining_seconds > 60
                if is_test_mode
                else (age_seconds + remaining_seconds) > hard_cap_s
            )
            if (
                push_to_start_token
                and age_seconds >= chain_threshold_s
                and extends_past_cap
                and not reg.get("chain_attempted_at")
            ):
                start_payload = client.build_start_payload(
                    content_state,
                    location_name=location_name,
                    alert_title=str(content_state.get("title") or "Weather Alert"),
                    alert_body=str(content_state.get("subtitle") or "Live update continues"),
                    timestamp=now_ts,
                    stale_date=stale_ts,
                )
                start_res = await client.send_push(str(push_to_start_token), start_payload, priority=10)
                if start_res.ok:
                    end_payload = client.build_end_payload(
                        content_state, timestamp=now_ts, dismissal_date=now_ts
                    )
                    await client.send_push(activity_token, end_payload, priority=10)
                    st.mark_ended(activity_token, now=now_dt)
                    stats["chained"] += 1
                    stats["deleted"] += 1
                    continue
                elif start_res.invalid_token:
                    st.clear_push_to_start_token(activity_token)
                elif start_res.status_code == 0:
                    already_ended = st.is_recently_ended(activity_token, now=now_dt)
                    has_newer = st.has_newer_for_push_to_start_token(
                        str(push_to_start_token),
                        after_created_at=str(reg.get("created_at") or ""),
                        exclude_activity_token=activity_token,
                    )
                    if already_ended or has_newer:
                        if not already_ended:
                            end_payload = client.build_end_payload(
                                content_state, timestamp=now_ts, dismissal_date=now_ts
                            )
                            await client.send_push(activity_token, end_payload, priority=10)
                            st.mark_ended(activity_token, now=now_dt)
                        stats["chained"] += 1
                        stats["deleted"] += 1
                        continue
                    elif start_res.reason not in ("ConnectTimeout", "ConnectError", "PoolTimeout"):
                        st.mark_chain_attempted(activity_token, now_dt)

            # 3. Routine update
            content_hash = _material_change_hash(content_state, effective_end_iso)
            prev_hash = reg.get("last_content_hash")
            priority = 10 if (prev_hash is not None and content_hash != prev_hash) else 5

            update_payload = client.build_update_payload(
                content_state, timestamp=now_ts, stale_date=stale_ts
            )
            res = await client.send_push(activity_token, update_payload, priority=priority)
            if res.invalid_token:
                st.mark_ended(activity_token, now=now_dt)
                stats["deleted"] += 1
            elif res.ok:
                st.mark_pushed(
                    activity_token,
                    pushed_at=now_dt,
                    content_hash=content_hash,
                    alert_end=effective_end_iso or None,
                )
                stats["updated"] += 1
    finally:
        if client._transport is None:
            await client.aclose()

    return stats
