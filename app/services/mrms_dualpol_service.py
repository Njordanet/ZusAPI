import asyncio
import ctypes
import gc
import gzip
import logging
import math
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.services.http_client import http_pool

try:
    import eccodes

    _ECCODES_AVAILABLE = True
except (ImportError, OSError, RuntimeError):
    eccodes = None  # type: ignore[assignment]
    _ECCODES_AVAILABLE = False

logger = logging.getLogger("zus.mrms_dualpol")

try:
    _LIBC = ctypes.CDLL("libc.so.6")
except Exception:
    _LIBC = None


def _trim_process_heap() -> None:
    """Releases freed glibc heap pages back to the OS inside memory-bounded Linux containers."""
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


class MrmsDualPolService:
    """
    Polls NOAA AWS S3 MRMS Dual-Pol PrecipFlag_00.00 (2-min cadence, 0.01° CONUS GRIB2)
    and maintains a decimated 2km (1350 x 3050 uint8, ~4.1 MB) CONUS surface precipitation
    phase grid aligned to the Züs master domain (50.0..23.0°N, -126.0..-65.0°W).
    """

    S3_BASE_URL = "https://noaa-mrms-pds.s3.amazonaws.com"
    PRODUCT_PREFIX = "CONUS/PrecipFlag_00.00"

    # Master CONUS domain bounds (matching DopplerRadarService)
    LAT_MIN = 23.0
    LAT_MAX = 50.0
    LON_MIN = -126.0
    LON_MAX = -65.0

    # Raw NOAA MRMS GRIB2 layout (Ni=7000, Nj=3500, north-up jScanNeg=0)
    RAW_NJ = 3500
    RAW_NI = 7000
    CROP_ROW_START = 500
    CROP_ROW_END = 3200
    CROP_COL_START = 400
    CROP_COL_END = 6500

    # Decimated 2km (0.02°) output grid dimensions
    GRID_H = 1350
    GRID_W = 3050
    STEP_DEG = 0.02
    LAT_FIRST_CENTER = 49.995
    LON_FIRST_CENTER = -125.995

    COOLDOWN_SECONDS = 110.0
    HTTP_TIMEOUT_SECONDS = 8.0
    MAX_LIST_PAGES = 5

    # NOAA MRMS PrecipFlag code -> Züs precipitation phase
    PRECIP_FLAG_PHASE_MAP: Dict[int, str] = {
        1: "stratiform_rain",
        3: "snow",
        6: "convective_rain",
        7: "hail",
        10: "stratiform_rain",
        91: "stratiform_rain",
        96: "convective_rain",
    }

    def __init__(self, cooldown_seconds: float = COOLDOWN_SECONDS) -> None:
        self._available_override: Optional[bool] = None
        self._grid: Optional[np.ndarray] = None
        self._last_key: Optional[str] = None
        self._last_refresh: float = 0.0
        self._last_updated_utc: Optional[datetime] = None
        self._cooldown_seconds: float = float(cooldown_seconds)
        self._lock: asyncio.Lock = asyncio.Lock()

    @property
    def available(self) -> bool:
        if self._available_override is not None:
            return self._available_override
        return eccodes is not None

    @available.setter
    def available(self, value: bool) -> None:
        self._available_override = bool(value)

    @staticmethod
    def _parse_s3_list_xml(xml_bytes: bytes) -> Tuple[List[str], Optional[str]]:
        """Parses S3 ListObjectsV2 XML (namespaced or bare) into matching GRIB2 keys."""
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
                        if key.lower().endswith((".grib2.gz", ".grib2")):
                            keys.append(key)

        return keys, (next_token if is_truncated and next_token else None)

    async def _list_date_keys(self, date_str: str) -> List[str]:
        """Lists MRMS PrecipFlag GRIB2 keys for a UTC date (YYYYMMDD)."""
        client = http_pool.get_client()
        prefix = f"{self.PRODUCT_PREFIX}/{date_str}/"
        all_keys: List[str] = []
        continuation_token: Optional[str] = None

        for _ in range(self.MAX_LIST_PAGES):
            params: Dict[str, str] = {"list-type": "2", "prefix": prefix}
            if continuation_token:
                params["continuation-token"] = continuation_token
            resp = await client.get(
                f"{self.S3_BASE_URL}/",
                params=params,
                timeout=self.HTTP_TIMEOUT_SECONDS,
            )
            if resp.status_code != 200 or not resp.content:
                break
            page_keys, continuation_token = self._parse_s3_list_xml(resp.content)
            all_keys.extend(page_keys)
            if not continuation_token:
                break

        return sorted(all_keys)

    async def _find_latest_key(self, now_utc: datetime) -> Optional[str]:
        """Finds the latest MRMS PrecipFlag key for today UTC, falling back to yesterday UTC."""
        today_str = now_utc.strftime("%Y%m%d")
        keys = await self._list_date_keys(today_str)
        if not keys:
            yesterday_str = (now_utc - timedelta(days=1)).strftime("%Y%m%d")
            keys = await self._list_date_keys(yesterday_str)
        return keys[-1] if keys else None

    @staticmethod
    def parse_grib2_bytes(raw_grib_or_gz: bytes) -> Optional[np.ndarray]:
        """
        Decodes raw or gzip-compressed NOAA MRMS PrecipFlag GRIB2 bytes, crops to master
        CONUS [500:3200, 400:6500], and decimates [::2, ::2] into a contiguous
        (1350, 3050) uint8 grid mapping values < 0 (and non-finite) to 0.
        """
        if eccodes is None or not raw_grib_or_gz:
            return None

        grib_bytes = raw_grib_or_gz
        if raw_grib_or_gz[:2] == b"\x1f\x8b":
            try:
                grib_bytes = gzip.decompress(raw_grib_or_gz)
            except Exception as exc:
                logger.warning("Failed to gunzip MRMS PrecipFlag payload: %s", exc)
                return None

        gid = None
        try:
            gid = eccodes.codes_new_from_message(grib_bytes)
            if gid is None:
                return None

            values = np.asarray(eccodes.codes_get_array(gid, "values"))
            nj = MrmsDualPolService.RAW_NJ
            ni = MrmsDualPolService.RAW_NI
            j_scans_pos = 0

            if hasattr(eccodes, "codes_get"):
                try:
                    g_ni = int(eccodes.codes_get(gid, "Ni"))
                    g_nj = int(eccodes.codes_get(gid, "Nj"))
                    if g_ni > 0 and g_nj > 0:
                        ni, nj = g_ni, g_nj
                except Exception:
                    pass
                try:
                    j_scans_pos = int(eccodes.codes_get(gid, "jScansPositively"))
                except Exception:
                    j_scans_pos = 0

            if values.size != nj * ni:
                if values.size == MrmsDualPolService.RAW_NJ * MrmsDualPolService.RAW_NI:
                    nj = MrmsDualPolService.RAW_NJ
                    ni = MrmsDualPolService.RAW_NI
                else:
                    logger.warning(
                        "Unexpected MRMS PrecipFlag GRIB2 array size %d (expected %dx%d)",
                        values.size,
                        nj,
                        ni,
                    )
                    return None

            arr2d = values.reshape((nj, ni))
            if j_scans_pos == 1:
                arr2d = arr2d[::-1, :]

            if (
                arr2d.shape[0] < MrmsDualPolService.CROP_ROW_END
                or arr2d.shape[1] < MrmsDualPolService.CROP_COL_END
            ):
                logger.warning("MRMS PrecipFlag grid shape %s smaller than CONUS crop", arr2d.shape)
                return None

            sub = arr2d[
                MrmsDualPolService.CROP_ROW_START : MrmsDualPolService.CROP_ROW_END,
                MrmsDualPolService.CROP_COL_START : MrmsDualPolService.CROP_COL_END,
            ][::2, ::2]

            if sub.shape != (MrmsDualPolService.GRID_H, MrmsDualPolService.GRID_W):
                return None

            if np.issubdtype(sub.dtype, np.floating):
                valid = np.isfinite(sub) & (sub >= 0.0)
                clean = np.where(valid, np.minimum(sub, 255.0), 0.0)
                out = np.rint(clean).astype(np.uint8)
            else:
                valid = sub >= 0
                out = np.where(valid, np.minimum(sub, 255), 0).astype(np.uint8)

            return np.ascontiguousarray(out, dtype=np.uint8)
        except Exception as exc:
            logger.warning("Failed to decode MRMS PrecipFlag GRIB2 bytes: %s", exc)
            return None
        finally:
            if gid is not None:
                try:
                    eccodes.codes_release(gid)
                except Exception:
                    pass

    async def refresh(self, force: bool = False) -> bool:
        """
        Polls NOAA AWS S3 for the latest CONUS PrecipFlag_00.00 GRIB2.gz file and updates
        the in-memory 2km grid. Returns True if a new grid was downloaded and decoded.
        """
        if not self.available:
            return False

        async with self._lock:
            now_mono = time.monotonic()
            if (
                not force
                and self._last_refresh > 0.0
                and (now_mono - self._last_refresh) < self._cooldown_seconds
            ):
                return False

            try:
                latest_key = await self._find_latest_key(datetime.now(timezone.utc))
            except Exception as exc:
                logger.warning("MRMS PrecipFlag S3 list failed: %s", exc)
                return False

            if not latest_key:
                self._last_refresh = time.monotonic()
                return False

            if latest_key == self._last_key and self._grid is not None:
                self._last_refresh = time.monotonic()
                return False

            try:
                client = http_pool.get_client()
                object_url = f"{self.S3_BASE_URL}/{latest_key.lstrip('/')}"
                resp = await client.get(object_url, timeout=self.HTTP_TIMEOUT_SECONDS)
                if resp.status_code != 200 or not resp.content:
                    logger.warning(
                        "MRMS PrecipFlag fetch failed (%s) for key %s",
                        resp.status_code,
                        latest_key,
                    )
                    return False
                raw_bytes = resp.content
            except Exception as exc:
                logger.warning("MRMS PrecipFlag S3 download error for %s: %s", latest_key, exc)
                return False

            grid = await asyncio.to_thread(self.parse_grib2_bytes, raw_bytes)
            del raw_bytes
            _trim_process_heap()
            if grid is None:
                return False

            self._grid = grid
            self._last_key = latest_key
            self._last_refresh = time.monotonic()
            self._last_updated_utc = datetime.now(timezone.utc)
            return True

    def get_flag_at(self, lat: float, lon: float) -> Optional[int]:
        """Returns the raw NOAA PrecipFlag code at the nearest 2km CONUS pixel, or None."""
        grid = self._grid
        if grid is None:
            return None
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return None
        if not (self.LAT_MIN <= lat <= self.LAT_MAX and self.LON_MIN <= lon <= self.LON_MAX):
            return None

        row = max(0, min(self.GRID_H - 1, int(round((self.LAT_FIRST_CENTER - lat) / self.STEP_DEG))))
        col = max(0, min(self.GRID_W - 1, int(round((lon - self.LON_FIRST_CENTER) / self.STEP_DEG))))
        return int(grid[row, col])

    def get_phase_at(self, lat: float, lon: float) -> Optional[str]:
        """Maps the NOAA PrecipFlag code at (lat, lon) to a Züs precipitation phase label."""
        flag = self.get_flag_at(lat, lon)
        if flag is None:
            return None
        return self.PRECIP_FLAG_PHASE_MAP.get(flag)


mrms_dualpol_service = MrmsDualPolService()
