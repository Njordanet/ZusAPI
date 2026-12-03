import asyncio
import io
import logging
import math
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from app.models.weather import LightningStrike
from app.services.http_client import http_pool

try:
    import h5py

    _H5PY_AVAILABLE = True
except (ImportError, OSError, RuntimeError):
    h5py = None  # type: ignore[assignment]
    _H5PY_AVAILABLE = False

logger = logging.getLogger("zus.lightning")

_ISO_UTC_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:?\d{2})?$"
)

_UNSIGNED_DTYPE_MAP: Dict[np.dtype, Any] = {
    np.dtype(np.int8): np.uint8,
    np.dtype(np.int16): np.uint16,
    np.dtype(np.int32): np.uint32,
    np.dtype(np.int64): np.uint64,
}


def _is_true_attr(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, np.ndarray):
        if val.size != 1:
            return False
        val = val.item()
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return bytes(val).decode("utf-8", errors="ignore").strip().lower() == "true"
    if isinstance(val, str):
        return val.strip().lower() == "true"
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val) != 0
    return False


def _unpack_cf_array(ds: Any) -> np.ndarray:
    """
    Unpacks a NetCDF4/CF-packed h5py dataset into float64 values.

    Handles GOES GLM L2 integer datasets packed with `_Unsigned = b'true'`
    (reinterpreting signed integer bits as matching-width unsigned ints),
    `_FillValue`, `scale_factor`, and `add_offset`.
    """
    try:
        raw = np.asarray(ds[...])
    except Exception:
        raw = np.asarray(ds)

    attrs = getattr(ds, "attrs", None) or {}
    is_unsigned = _is_true_attr(attrs.get("_Unsigned"))

    if is_unsigned and raw.dtype in _UNSIGNED_DTYPE_MAP:
        raw = raw.astype(_UNSIGNED_DTYPE_MAP[raw.dtype])

    fill_mask: Optional[np.ndarray] = None
    if "_FillValue" in attrs:
        fill_arr = np.asarray(attrs["_FillValue"])
        if fill_arr.size == 1:
            if is_unsigned and fill_arr.dtype in _UNSIGNED_DTYPE_MAP:
                fill_arr = fill_arr.astype(_UNSIGNED_DTYPE_MAP[fill_arr.dtype])
            fill_scalar = fill_arr.item()
            if isinstance(fill_scalar, (int, np.integer)) or (
                isinstance(fill_scalar, (float, np.floating)) and math.isfinite(float(fill_scalar))
            ):
                fill_mask = raw == fill_scalar

    scale = 1.0
    if "scale_factor" in attrs:
        scale_arr = np.asarray(attrs["scale_factor"])
        if scale_arr.size >= 1:
            scale = float(scale_arr.reshape(-1)[0])

    offset = 0.0
    if "add_offset" in attrs:
        offset_arr = np.asarray(attrs["add_offset"])
        if offset_arr.size >= 1:
            offset = float(offset_arr.reshape(-1)[0])

    out = raw.astype(np.float64) * scale + offset
    if fill_mask is not None and np.any(fill_mask):
        out[fill_mask] = np.nan
    return out


def _parse_iso_utc_epoch(raw_val: Any) -> Optional[float]:
    """Parses CF ISO-8601 timestamp attributes (Python 3.9+ safe with 1-digit fractional seconds)."""
    if raw_val is None:
        return None
    if isinstance(raw_val, np.ndarray):
        if raw_val.size == 0:
            return None
        raw_val = raw_val.reshape(-1)[0]
    if isinstance(raw_val, (bytes, bytearray, np.bytes_)):
        s = bytes(raw_val).decode("utf-8", errors="ignore").strip()
    else:
        s = str(raw_val).strip()
    if not s:
        return None

    m = _ISO_UTC_RE.match(s)
    if m:
        year, month, day, hour, minute, second, frac, tz_str = m.groups()
        micro = int((frac or "").ljust(6, "0")[:6])
        if not tz_str or tz_str == "Z":
            tz = timezone.utc
        else:
            tz_clean = tz_str.replace(":", "")
            sign = 1 if tz_clean[0] == "+" else -1
            tz_h = int(tz_clean[1:3])
            tz_m = int(tz_clean[3:5])
            tz = timezone(sign * timedelta(hours=tz_h, minutes=tz_m))
        dt = datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second), micro, tzinfo=tz
        )
        return dt.timestamp()

    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).timestamp()
    except Exception:
        return None


class LightningService:
    """
    Polls NOAA AWS S3 GOES-East (GOES-19 primary, GOES-16 fallback) and GOES-West (GOES-18)
    GLM L2 LCFA lightning flash datasets, unpacks CF-encoded NetCDF4 arrays, deduplicates
    dual-satellite overlap, maintains a 24h rolling NumPy ring buffer, and serves fast
    bounding-box + haversine proximity queries.
    """

    GOES_EAST_PRIMARY_URL = "https://noaa-goes19.s3.amazonaws.com"
    GOES_EAST_FALLBACK_URL = "https://noaa-goes16.s3.amazonaws.com"
    GOES_WEST_URL = "https://noaa-goes18.s3.amazonaws.com"
    PRODUCT_PREFIX = "GLM-L2-LCFA"

    MAX_SEEN_KEYS = 4000
    MAX_FILES_PER_SAT = 4
    MAX_LIST_PAGES = 4
    DEFAULT_MAX_FLASHES = 60000
    RETENTION_SECONDS = 86400.0
    DEDUP_LAT_DEG = 0.05
    DEDUP_LON_DEG = 0.05
    DEDUP_TIME_SEC = 2.0
    HTTP_TIMEOUT_SECONDS = 6.0
    COOLDOWN_SECONDS = 15.0
    EARTH_RADIUS_KM = 6371.0

    def __init__(
        self,
        max_flashes: int = DEFAULT_MAX_FLASHES,
        cooldown_seconds: float = COOLDOWN_SECONDS,
    ) -> None:
        self._available_override: Optional[bool] = None
        self._max_flashes: int = max(1, int(max_flashes))
        self._cooldown_seconds: float = float(cooldown_seconds)
        self._seen_keys: OrderedDict[str, float] = OrderedDict()
        self._last_refresh: float = 0.0
        self._lock: asyncio.Lock = asyncio.Lock()

        empty = np.empty(0, dtype=np.float64)
        self._lats: np.ndarray = empty
        self._lons: np.ndarray = empty
        self._timestamps: np.ndarray = empty
        self._ka: np.ndarray = empty
        self._buffer: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] = (
            empty,
            empty,
            empty,
            empty,
        )

    @property
    def available(self) -> bool:
        if self._available_override is not None:
            return self._available_override
        return h5py is not None

    @available.setter
    def available(self, value: bool) -> None:
        self._available_override = bool(value)

    @staticmethod
    def _empty_parsed() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        empty = np.empty(0, dtype=np.float64)
        return (empty, empty, empty, empty)

    @staticmethod
    def _parse_s3_list_xml(xml_bytes: bytes) -> Tuple[List[str], Optional[str]]:
        """Parses S3 ListObjectsV2 XML (namespaced or bare) into matching NetCDF4 keys."""
        keys: List[str] = []
        is_truncated = False
        next_token: Optional[str] = None

        root = ET.fromstring(xml_bytes)
        for elem in root:
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag == "IsTruncated" and elem.text:
                is_truncated = elem.text.strip().lower() == "true"
            elif tag == "NextContinuationToken" and elem.text:
                next_token = elem.text.strip()
            elif tag == "Contents":
                for child in elem:
                    if child.tag.rsplit("}", 1)[-1] == "Key" and child.text:
                        key = child.text.strip()
                        if key.lower().endswith(".nc"):
                            keys.append(key)

        return keys, (next_token if is_truncated and next_token else None)

    def _mark_key_seen(self, key: str, seen_at: float) -> None:
        if key in self._seen_keys:
            self._seen_keys.move_to_end(key)
        self._seen_keys[key] = seen_at
        while len(self._seen_keys) > self.MAX_SEEN_KEYS:
            self._seen_keys.popitem(last=False)

    async def _list_satellite_keys(self, base_url: str, hour_dts: List[datetime]) -> List[str]:
        """Lists GLM L2 LCFA NetCDF keys for the specified UTC hour(s) from an S3 bucket."""
        client = http_pool.get_client()
        keys: List[str] = []

        for dt in hour_dts:
            prefix = f"{self.PRODUCT_PREFIX}/{dt.year:04d}/{dt.timetuple().tm_yday:03d}/{dt.hour:02d}/"
            continuation_token: Optional[str] = None
            for _ in range(self.MAX_LIST_PAGES):
                params: Dict[str, str] = {"list-type": "2", "prefix": prefix}
                if continuation_token:
                    params["continuation-token"] = continuation_token
                try:
                    resp = await client.get(
                        f"{base_url}/",
                        params=params,
                        timeout=self.HTTP_TIMEOUT_SECONDS,
                    )
                except Exception as exc:
                    logger.debug("GLM list error on %s (%s): %s", base_url, prefix, exc)
                    break
                if resp.status_code != 200 or not resp.content:
                    break
                try:
                    page_keys, continuation_token = self._parse_s3_list_xml(resp.content)
                except Exception as exc:
                    logger.debug("GLM XML parse error on %s (%s): %s", base_url, prefix, exc)
                    break
                keys.extend(page_keys)
                if not continuation_token:
                    break

        return sorted(keys)

    @staticmethod
    def _unpack_cf_array(ds: Any) -> np.ndarray:
        return _unpack_cf_array(ds)

    @classmethod
    def _extract_glm_arrays(cls, ds: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extracts and validates flash arrays from an open h5py GLM L2 LCFA File handle."""
        if "flash_lat" not in ds or "flash_lon" not in ds:
            return cls._empty_parsed()

        lats = _unpack_cf_array(ds["flash_lat"]).ravel()
        lons = _unpack_cf_array(ds["flash_lon"]).ravel()
        n = lats.size
        if n == 0 or lons.size != n:
            return cls._empty_parsed()

        base_epoch = _parse_iso_utc_epoch(ds.attrs.get("time_coverage_start"))
        if base_epoch is None or not math.isfinite(base_epoch):
            return cls._empty_parsed()

        if "flash_time_offset_of_first_event" in ds:
            offsets = _unpack_cf_array(ds["flash_time_offset_of_first_event"]).ravel()
            if offsets.size != n:
                return cls._empty_parsed()
            timestamps = base_epoch + offsets
        else:
            timestamps = np.full(n, base_epoch, dtype=np.float64)

        valid = (
            np.isfinite(lats)
            & np.isfinite(lons)
            & np.isfinite(timestamps)
            & (lats >= -90.0)
            & (lats <= 90.0)
            & (lons >= -180.0)
            & (lons <= 180.0)
        )

        if "flash_quality_flag" in ds:
            try:
                qf = np.asarray(ds["flash_quality_flag"][...]).ravel()
            except Exception:
                qf = np.asarray(ds["flash_quality_flag"]).ravel()
            if qf.size == n:
                valid &= qf == 0

        if not np.any(valid):
            return cls._empty_parsed()

        if "flash_energy" in ds:
            energy = _unpack_cf_array(ds["flash_energy"]).ravel()
            if energy.size != n:
                return cls._empty_parsed()
            safe_e = np.where(np.isfinite(energy), np.maximum(1e-16, energy), 1e-16)
            ka_values = np.round(
                np.clip(12.0 + np.log10(safe_e / 1e-14 + 1.0) * 18.0, 5.0, 250.0),
                1,
            )
        else:
            ka_values = np.full(n, 12.0, dtype=np.float64)

        return (
            np.ascontiguousarray(lats[valid], dtype=np.float64),
            np.ascontiguousarray(lons[valid], dtype=np.float64),
            np.ascontiguousarray(timestamps[valid], dtype=np.float64),
            np.ascontiguousarray(ka_values[valid], dtype=np.float64),
        )

    def parse_glm_bytes(self, nc_bytes: bytes) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Synchronously parses a GOES GLM L2 LCFA NetCDF4 payload into
        `(lats, lons, timestamps_utc_epoch, peak_current_ka)` float64 NumPy arrays.
        """
        if h5py is None or not nc_bytes:
            return self._empty_parsed()

        try:
            with h5py.File(io.BytesIO(nc_bytes), "r") as ds:
                return self._extract_glm_arrays(ds)
        except Exception as mem_exc:
            tmp_path: Optional[str] = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
                    tmp.write(nc_bytes)
                    tmp_path = tmp.name
                with h5py.File(tmp_path, "r") as ds:
                    return self._extract_glm_arrays(ds)
            except Exception as tmp_exc:
                logger.debug("GLM NetCDF4 parse failed (mem=%s, tmp=%s)", mem_exc, tmp_exc)
                return self._empty_parsed()
            finally:
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

    def ingest_flashes(
        self,
        lats: Union[np.ndarray, Sequence[float]],
        lons: Union[np.ndarray, Sequence[float]],
        timestamps: Union[np.ndarray, Sequence[float]],
        ka_values: Union[np.ndarray, Sequence[float]],
        now_ts: Optional[float] = None,
    ) -> int:
        """
        Prunes flashes older than 24h, deduplicates incoming flashes against existing
        flashes and each other within (0.05° lat, 0.05° lon, 2.0s), merges into the
        sorted rolling ring buffer capped at `max_flashes`, and returns the number of
        newly ingested unique flashes.
        """
        in_lat = np.asarray(lats, dtype=np.float64).ravel()
        in_lon = np.asarray(lons, dtype=np.float64).ravel()
        in_ts = np.asarray(timestamps, dtype=np.float64).ravel()
        in_ka = np.asarray(ka_values, dtype=np.float64).ravel()

        n = min(in_lat.size, in_lon.size, in_ts.size, in_ka.size)
        if n == 0:
            # Still prune stale buffer entries if a reference timestamp was supplied
            if now_ts is not None and self._timestamps.size > 0:
                cutoff = float(now_ts) - self.RETENTION_SECONDS
                keep_start = int(np.searchsorted(self._timestamps, cutoff, side="left"))
                if keep_start > 0:
                    new_buf = (
                        self._lats[keep_start:],
                        self._lons[keep_start:],
                        self._timestamps[keep_start:],
                        self._ka[keep_start:],
                    )
                    self._lats, self._lons, self._timestamps, self._ka = new_buf
                    self._buffer = new_buf
            return 0

        in_lat = in_lat[:n]
        in_lon = in_lon[:n]
        in_ts = in_ts[:n]
        in_ka = in_ka[:n]

        valid_in = (
            np.isfinite(in_lat)
            & np.isfinite(in_lon)
            & np.isfinite(in_ts)
            & np.isfinite(in_ka)
            & (in_lat >= -90.0)
            & (in_lat <= 90.0)
            & (in_lon >= -180.0)
            & (in_lon <= 180.0)
        )
        if not np.any(valid_in):
            return 0

        in_lat = in_lat[valid_in]
        in_lon = in_lon[valid_in]
        in_ts = in_ts[valid_in]
        in_ka = in_ka[valid_in]

        buf_lat, buf_lon, buf_ts, buf_ka = self._buffer

        # Determine 24h retention anchor cleanly for both live wall-clock and fixed test epochs
        max_in_ts = float(np.max(in_ts))
        max_all_ts = max(max_in_ts, float(buf_ts[-1])) if buf_ts.size > 0 else max_in_ts
        if now_ts is not None:
            ref_now = float(now_ts)
        else:
            wall_now = time.time()
            if abs(wall_now - max_all_ts) <= 7.0 * self.RETENTION_SECONDS:
                ref_now = max(wall_now, max_all_ts)
            else:
                ref_now = max_all_ts
        cutoff_24h = ref_now - self.RETENTION_SECONDS

        # Prune existing buffer >24h old (O(log N) on timestamp-sorted buffer)
        if buf_ts.size > 0:
            keep_start = int(np.searchsorted(buf_ts, cutoff_24h, side="left"))
            if keep_start > 0:
                buf_lat = buf_lat[keep_start:]
                buf_lon = buf_lon[keep_start:]
                buf_ts = buf_ts[keep_start:]
                buf_ka = buf_ka[keep_start:]

        # Drop incoming flashes already older than 24h retention window
        fresh_mask = in_ts >= cutoff_24h
        if not np.any(fresh_mask):
            new_buf = (buf_lat, buf_lon, buf_ts, buf_ka)
            self._lats, self._lons, self._timestamps, self._ka = new_buf
            self._buffer = new_buf
            return 0

        in_lat = in_lat[fresh_mask]
        in_lon = in_lon[fresh_mask]
        in_ts = in_ts[fresh_mask]
        in_ka = in_ka[fresh_mask]

        # Sort incoming batch ascending by timestamp for efficient window dedup
        if in_ts.size > 1:
            in_order = np.argsort(in_ts, kind="mergesort")
            in_lat = in_lat[in_order]
            in_lon = in_lon[in_order]
            in_ts = in_ts[in_order]
            in_ka = in_ka[in_order]

        # 1. Deduplicate incoming flashes against overlapping time slice in existing buffer
        if buf_ts.size > 0:
            b0 = int(np.searchsorted(buf_ts, float(in_ts[0]) - self.DEDUP_TIME_SEC, side="left"))
            b1 = int(np.searchsorted(buf_ts, float(in_ts[-1]) + self.DEDUP_TIME_SEC, side="right"))
            if b1 > b0:
                c_lat = buf_lat[b0:b1]
                c_lon = buf_lon[b0:b1]
                c_ts = buf_ts[b0:b1]
                keep_vs_buf = np.ones(in_ts.size, dtype=bool)
                if in_ts.size * c_ts.size <= 200_000:
                    dlon = np.abs(in_lon[:, None] - c_lon[None, :])
                    dlon = np.minimum(dlon, 360.0 - dlon)
                    dup_mat = (
                        (np.abs(in_ts[:, None] - c_ts[None, :]) <= self.DEDUP_TIME_SEC)
                        & (np.abs(in_lat[:, None] - c_lat[None, :]) <= self.DEDUP_LAT_DEG)
                        & (dlon <= self.DEDUP_LON_DEG)
                    )
                    keep_vs_buf = ~np.any(dup_mat, axis=1)
                else:
                    los = np.searchsorted(c_ts, in_ts - self.DEDUP_TIME_SEC, side="left")
                    his = np.searchsorted(c_ts, in_ts + self.DEDUP_TIME_SEC, side="right")
                    for idx in range(in_ts.size):
                        lo = int(los[idx])
                        hi = int(his[idx])
                        if hi > lo:
                            dlon = np.abs(c_lon[lo:hi] - in_lon[idx])
                            dlon = np.minimum(dlon, 360.0 - dlon)
                            if np.any(
                                (np.abs(c_lat[lo:hi] - in_lat[idx]) <= self.DEDUP_LAT_DEG)
                                & (dlon <= self.DEDUP_LON_DEG)
                            ):
                                keep_vs_buf[idx] = False

                in_lat = in_lat[keep_vs_buf]
                in_lon = in_lon[keep_vs_buf]
                in_ts = in_ts[keep_vs_buf]
                in_ka = in_ka[keep_vs_buf]

        if in_ts.size == 0:
            new_buf = (buf_lat, buf_lon, buf_ts, buf_ka)
            self._lats, self._lons, self._timestamps, self._ka = new_buf
            self._buffer = new_buf
            return 0

        # 2. Deduplicate within incoming batch itself using sliding 2.0s window
        acc_lats: List[float] = []
        acc_lons: List[float] = []
        acc_ts: List[float] = []
        acc_ka: List[float] = []
        win_start = 0

        for idx in range(in_ts.size):
            t_val = float(in_ts[idx])
            lat_val = float(in_lat[idx])
            lon_val = float(in_lon[idx])
            ka_val = float(in_ka[idx])

            while win_start < len(acc_ts) and (t_val - acc_ts[win_start]) > self.DEDUP_TIME_SEC:
                win_start += 1

            is_dup = False
            for j in range(win_start, len(acc_ts)):
                if abs(lat_val - acc_lats[j]) <= self.DEDUP_LAT_DEG:
                    dlon = abs(lon_val - acc_lons[j])
                    if dlon > 180.0:
                        dlon = 360.0 - dlon
                    if dlon <= self.DEDUP_LON_DEG:
                        is_dup = True
                        break

            if not is_dup:
                acc_lats.append(lat_val)
                acc_lons.append(lon_val)
                acc_ts.append(t_val)
                acc_ka.append(ka_val)

        added = len(acc_ts)
        if added == 0:
            new_buf = (buf_lat, buf_lon, buf_ts, buf_ka)
            self._lats, self._lons, self._timestamps, self._ka = new_buf
            self._buffer = new_buf
            return 0

        add_lat = np.asarray(acc_lats, dtype=np.float64)
        add_lon = np.asarray(acc_lons, dtype=np.float64)
        add_ts = np.asarray(acc_ts, dtype=np.float64)
        add_ka = np.asarray(acc_ka, dtype=np.float64)

        if buf_ts.size == 0:
            merged_lat, merged_lon, merged_ts, merged_ka = add_lat, add_lon, add_ts, add_ka
        else:
            merged_lat = np.concatenate((buf_lat, add_lat))
            merged_lon = np.concatenate((buf_lon, add_lon))
            merged_ts = np.concatenate((buf_ts, add_ts))
            merged_ka = np.concatenate((buf_ka, add_ka))
            if float(add_ts[0]) < float(buf_ts[-1]):
                order = np.argsort(merged_ts, kind="mergesort")
                merged_lat = merged_lat[order]
                merged_lon = merged_lon[order]
                merged_ts = merged_ts[order]
                merged_ka = merged_ka[order]

        if merged_ts.size > self._max_flashes:
            trim = merged_ts.size - self._max_flashes
            merged_lat = np.ascontiguousarray(merged_lat[trim:], dtype=np.float64)
            merged_lon = np.ascontiguousarray(merged_lon[trim:], dtype=np.float64)
            merged_ts = np.ascontiguousarray(merged_ts[trim:], dtype=np.float64)
            merged_ka = np.ascontiguousarray(merged_ka[trim:], dtype=np.float64)

        new_buf = (merged_lat, merged_lon, merged_ts, merged_ka)
        self._lats, self._lons, self._timestamps, self._ka = new_buf
        self._buffer = new_buf
        return added

    async def _fetch_satellite_unseen(
        self,
        base_url: str,
        keys: List[str],
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Downloads and parses up to MAX_FILES_PER_SAT latest unseen GLM NetCDF files."""
        unseen = [k for k in keys if k not in self._seen_keys]
        targets = unseen[-self.MAX_FILES_PER_SAT :]
        if not targets:
            return []

        client = http_pool.get_client()

        async def _download_and_parse(
            key: str,
        ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
            url = f"{base_url}/{key.lstrip('/')}"
            try:
                resp = await client.get(url, timeout=self.HTTP_TIMEOUT_SECONDS)
            except Exception as exc:
                logger.debug("GLM download error for %s: %s", url, exc)
                return None

            if resp.status_code == 404:
                self._mark_key_seen(key, time.time())
                return None
            if resp.status_code != 200 or not resp.content:
                return None

            self._mark_key_seen(key, time.time())
            return await asyncio.to_thread(self.parse_glm_bytes, resp.content)

        results = await asyncio.gather(*(_download_and_parse(k) for k in targets))
        return [r for r in results if r is not None and r[0].size > 0]

    async def refresh(self, force: bool = False) -> int:
        """
        Polls GOES-East (GOES-19 primary, GOES-16 fallback) and GOES-West (GOES-18)
        on NOAA AWS S3, parses unseen GLM L2 LCFA files, and ingests new flashes.
        Returns the number of newly ingested unique flashes.
        """
        if not self.available:
            return 0

        async with self._lock:
            now_mono = time.monotonic()
            if (
                not force
                and self._last_refresh > 0.0
                and (now_mono - self._last_refresh) < self._cooldown_seconds
            ):
                return 0

            now_utc = datetime.now(timezone.utc)
            hour_dts = [now_utc - timedelta(hours=1), now_utc] if now_utc.minute < 3 else [now_utc]

            east_keys, west_keys = await asyncio.gather(
                self._list_satellite_keys(self.GOES_EAST_PRIMARY_URL, hour_dts),
                self._list_satellite_keys(self.GOES_WEST_URL, hour_dts),
            )

            east_url = self.GOES_EAST_PRIMARY_URL
            if not east_keys:
                east_keys = await self._list_satellite_keys(self.GOES_EAST_FALLBACK_URL, hour_dts)
                east_url = self.GOES_EAST_FALLBACK_URL

            east_batches, west_batches = await asyncio.gather(
                self._fetch_satellite_unseen(east_url, east_keys),
                self._fetch_satellite_unseen(self.GOES_WEST_URL, west_keys),
            )

            self._last_refresh = time.monotonic()

            all_batches = east_batches + west_batches
            if not all_batches:
                return 0

            all_lats = np.concatenate([b[0] for b in all_batches])
            all_lons = np.concatenate([b[1] for b in all_batches])
            all_ts = np.concatenate([b[2] for b in all_batches])
            all_ka = np.concatenate([b[3] for b in all_batches])

            return self.ingest_flashes(all_lats, all_lons, all_ts, all_ka)

    def query_nearby(
        self,
        lat: float,
        lon: float,
        radius_km: float = 50.0,
        window_minutes: int = 60,
        max_strikes: int = 60,
        now_ts: Optional[float] = None,
    ) -> Tuple[int, Optional[LightningStrike], List[LightningStrike]]:
        """
        Queries flashes within `radius_km` using a vectorized bounding-box pre-filter
        followed by exact vectorized haversine distance and forward azimuth bearing.

        Returns `(strikes_count_24h_within_radius, nearest_recent_strike, sorted_recent_strikes_within_window)`.
        """
        lats, lons, ts_arr, ka_arr = self._buffer
        if (
            ts_arr.size == 0
            or radius_km <= 0.0
            or not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(radius_km))
        ):
            return (0, None, [])

        ref_now = float(now_ts) if now_ts is not None else time.time()
        upper_ts = ref_now if now_ts is not None else (ref_now + 60.0)
        cutoff_24h = ref_now - self.RETENTION_SECONDS
        cutoff_win = ref_now - (max(0.0, float(window_minutes)) * 60.0)

        i0 = int(np.searchsorted(ts_arr, cutoff_24h, side="left"))
        i1 = int(np.searchsorted(ts_arr, upper_ts, side="right"))
        if i1 <= i0:
            return (0, None, [])

        lat_24 = lats[i0:i1]
        lon_24 = lons[i0:i1]
        ts_24 = ts_arr[i0:i1]
        ka_24 = ka_arr[i0:i1]

        # Vectorized bounding-box pre-filter
        alpha_rad = min(math.pi, float(radius_km) / self.EARTH_RADIUS_KM)
        dlat_deg = math.degrees(alpha_rad) + 1e-6
        cos_lat = math.cos(math.radians(lat))
        if abs(lat) + dlat_deg >= 89.9 or cos_lat <= 1e-4:
            dlon_deg = 180.0
        else:
            sin_ratio = min(1.0, math.sin(alpha_rad) / cos_lat)
            dlon_deg = min(180.0, math.degrees(math.asin(sin_ratio)) + 1e-6)

        dlon_abs = np.abs(lon_24 - lon)
        dlon_abs = np.minimum(dlon_abs, 360.0 - dlon_abs)
        bbox_mask = (np.abs(lat_24 - lat) <= dlat_deg) & (dlon_abs <= dlon_deg)
        if not np.any(bbox_mask):
            return (0, None, [])

        b_lat = lat_24[bbox_mask]
        b_lon = lon_24[bbox_mask]
        b_ts = ts_24[bbox_mask]
        b_ka = ka_24[bbox_mask]

        # Exact vectorized haversine distance (km)
        lat1_r = math.radians(lat)
        lon1_r = math.radians(lon)
        lat2_r = np.radians(b_lat)
        lon2_r = np.radians(b_lon)
        dphi = lat2_r - lat1_r
        dlam = lon2_r - lon1_r
        hav = np.sin(dphi * 0.5) ** 2 + math.cos(lat1_r) * np.cos(lat2_r) * (np.sin(dlam * 0.5) ** 2)
        hav = np.clip(hav, 0.0, 1.0)
        dist_km = 2.0 * self.EARTH_RADIUS_KM * np.arctan2(np.sqrt(hav), np.sqrt(1.0 - hav))

        in_radius = dist_km <= radius_km
        strikes_count_24h = int(np.count_nonzero(in_radius))
        if strikes_count_24h == 0:
            return (0, None, [])

        r_lat = b_lat[in_radius]
        r_lon = b_lon[in_radius]
        r_ts = b_ts[in_radius]
        r_ka = b_ka[in_radius]
        r_dist = dist_km[in_radius]
        r_lat_r = lat2_r[in_radius]
        r_lon_r = lon2_r[in_radius]

        win_mask = r_ts >= cutoff_win
        if not np.any(win_mask):
            return (strikes_count_24h, None, [])

        w_lat = r_lat[win_mask]
        w_lon = r_lon[win_mask]
        w_ts = r_ts[win_mask]
        w_ka = r_ka[win_mask]
        w_dist = r_dist[win_mask]
        w_lat_r = r_lat_r[win_mask]
        w_lon_r = r_lon_r[win_mask]

        # Nearest strike across all in-window strikes (tie-broken by most recent)
        nearest_idx = int(np.lexsort((-w_ts, w_dist))[0])

        # Recent strikes sorted newest-first (tie-broken by closest)
        cap = max(0, int(max_strikes))
        sorted_indices = np.lexsort((w_dist, -w_ts))[:cap] if cap > 0 else np.empty(0, dtype=np.int64)

        # Vectorized forward bearing only for returned subset + nearest strike
        calc_indices = np.unique(
            np.append(sorted_indices, nearest_idx) if sorted_indices.size else np.array([nearest_idx])
        )
        c_lat_r = w_lat_r[calc_indices]
        c_dlon_r = w_lon_r[calc_indices] - lon1_r
        y = np.sin(c_dlon_r) * np.cos(c_lat_r)
        x = math.cos(lat1_r) * np.sin(c_lat_r) - math.sin(lat1_r) * np.cos(c_lat_r) * np.cos(c_dlon_r)
        c_bearings = (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0

        bearing_map: Dict[int, float] = {
            int(idx): float(b) for idx, b in zip(calc_indices, c_bearings)
        }

        def _make_strike(idx: int) -> LightningStrike:
            return LightningStrike(
                latitude=round(float(w_lat[idx]), 5),
                longitude=round(float(w_lon[idx]), 5),
                distanceKm=round(float(w_dist[idx]), 2),
                bearingDegrees=round(bearing_map[idx], 1),
                intensityKa=round(float(w_ka[idx]), 1),
                timestamp=datetime.fromtimestamp(float(w_ts[idx]), tz=timezone.utc),
            )

        nearest_strike = _make_strike(nearest_idx)
        recent_strikes: List[LightningStrike] = [
            nearest_strike if int(idx) == nearest_idx else _make_strike(int(idx))
            for idx in sorted_indices
        ]

        return (strikes_count_24h, nearest_strike, recent_strikes)


lightning_service = LightningService()
