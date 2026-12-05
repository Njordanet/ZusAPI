import asyncio
import io
import logging
import math
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import settings
from app.services.http_client import http_pool

try:
    import h5py

    _H5PY_AVAILABLE = True
except (ImportError, OSError, RuntimeError):
    h5py = None  # type: ignore[assignment]
    _H5PY_AVAILABLE = False

logger = logging.getLogger("zus.satellite_cloud")


class _AbiCloudGrid:
    """Compact uint8 GOES ABI 2km Clear Sky Mask (ACM) grid with O(1) projection lookup."""

    __slots__ = (
        "satellite",
        "scan_key",
        "scan_time",
        "fetched_at_mono",
        "acm",
        "is_binary",
        "r_eq",
        "r_pol",
        "e2",
        "h_sat",
        "lon0_rad",
        "x0",
        "dx",
        "y0",
        "dy",
        "ny",
        "nx",
    )

    def __init__(
        self,
        *,
        satellite: str,
        scan_key: str,
        scan_time: datetime,
        acm: np.ndarray,
        is_binary: bool,
        r_eq: float,
        r_pol: float,
        h_sat: float,
        lon0_rad: float,
        x0: float,
        dx: float,
        y0: float,
        dy: float,
    ):
        self.satellite = satellite
        self.scan_key = scan_key
        self.scan_time = scan_time
        self.fetched_at_mono = time.monotonic()
        self.acm = acm
        self.is_binary = is_binary
        self.r_eq = r_eq
        self.r_pol = r_pol
        self.e2 = (r_eq * r_eq - r_pol * r_pol) / (r_eq * r_eq)
        self.h_sat = h_sat
        self.lon0_rad = lon0_rad
        self.x0 = x0
        self.dx = dx
        self.y0 = y0
        self.dy = dy
        self.ny, self.nx = int(acm.shape[0]), int(acm.shape[1])

    def _latlon_to_ij(self, lat_deg: float, lon_deg: float) -> Optional[Tuple[int, int]]:
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        if abs(lon - self.lon0_rad) > math.radians(78.0):
            return None
        phi_c = math.atan((self.r_pol * self.r_pol / (self.r_eq * self.r_eq)) * math.tan(lat))
        cos_phi = math.cos(phi_c)
        rc = self.r_pol / math.sqrt(1.0 - self.e2 * cos_phi * cos_phi)
        dlon = lon - self.lon0_rad
        sx = self.h_sat - rc * cos_phi * math.cos(dlon)
        if sx <= 0.0:
            return None
        sy = -rc * cos_phi * math.sin(dlon)
        sz = rc * math.sin(phi_c)
        s_norm = math.sqrt(sx * sx + sy * sy + sz * sz)
        if s_norm <= 0.0:
            return None
        ratio_sq = (self.r_eq / self.r_pol) ** 2
        if self.h_sat * (self.h_sat - sx) < (sy * sy + ratio_sq * sz * sz):
            return None
        y_rad = math.atan(sz / sx)
        x_rad = math.asin(max(-1.0, min(1.0, -sy / s_norm)))
        ix = int(round((x_rad - self.x0) / self.dx))
        iy = int(round((y_rad - self.y0) / self.dy))
        if 0 <= iy < self.ny and 0 <= ix < self.nx:
            return iy, ix
        return None

    def _patch_cloud_pct(self, iy: int, ix: int, radius_px: int) -> Optional[float]:
        y1 = max(0, iy - radius_px)
        y2 = min(self.ny, iy + radius_px + 1)
        x1 = max(0, ix - radius_px)
        x2 = min(self.nx, ix + radius_px + 1)
        patch = self.acm[y1:y2, x1:x2]
        if self.is_binary:
            valid = patch[(patch == 0) | (patch == 1)]
            if valid.size == 0:
                return None
            return float(np.mean(valid == 1) * 100.0)
        valid = patch[patch <= 3]
        if valid.size == 0:
            return None
        # ACM classes: 0=Clear (0%), 1=Probably Clear / sub-pixel cumulus (35%), 2=Probably Cloudy (65%), 3=Cloudy (100%)
        lut = np.array([0.0, 35.0, 65.0, 100.0], dtype=np.float32)
        return float(np.mean(lut[valid]))

    def sample(self, lat_deg: float, lon_deg: float) -> Optional[Dict[str, Any]]:
        ij = self._latlon_to_ij(lat_deg, lon_deg)
        if ij is None:
            return None
        iy, ix = ij
        zenith_pct = self._patch_cloud_pct(iy, ix, radius_px=1)  # 3x3 (~6x6 km overhead)
        dome_pct = self._patch_cloud_pct(iy, ix, radius_px=2)  # 5x5 (~10x10 km sky dome)
        horizon_pct = self._patch_cloud_pct(iy, ix, radius_px=4)  # 9x9 (~18x18 km horizon)
        vals = [v for v in (zenith_pct, dome_pct, horizon_pct) if v is not None]
        if not vals:
            return None
        if zenith_pct is not None and dome_pct is not None and horizon_pct is not None:
            combined = max(zenith_pct, dome_pct, 0.45 * zenith_pct + 0.35 * dome_pct + 0.20 * horizon_pct)
        else:
            combined = max(vals)
        return {
            "cloud_cover_pct": int(max(0, min(100, round(combined)))),
            "dome_pct": round(dome_pct, 1) if dome_pct is not None else None,
            "horizon_pct": round(horizon_pct, 1) if horizon_pct is not None else None,
            "satellite": self.satellite,
            "scan_time": self.scan_time.isoformat(),
        }


class SatelliteCloudService:
    """
    Zero-latency O(1) real-time 2km CONUS satellite cloud-cover service backed by
    NOAA GOES-East (GOES-19 primary / GOES-16 fallback) and GOES-West (GOES-18)
    ABI-L2-ACMC (Clear Sky Mask, day & night, 5-minute cadence).
    """

    GOES_EAST_BUCKETS = (
        ("GOES-19", "https://noaa-goes19.s3.amazonaws.com"),
        ("GOES-16", "https://noaa-goes16.s3.amazonaws.com"),
    )
    GOES_WEST_BUCKETS = (
        ("GOES-18", "https://noaa-goes18.s3.amazonaws.com"),
    )
    MAX_SCAN_AGE_SECONDS = 2100.0  # 35 minutes

    def __init__(self) -> None:
        self._east_grid: Optional[_AbiCloudGrid] = None
        self._west_grid: Optional[_AbiCloudGrid] = None
        self._refresh_lock = asyncio.Lock()

    @staticmethod
    def _parse_s3_keys(xml_bytes: bytes) -> List[str]:
        try:
            root = ET.fromstring(xml_bytes)
            ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
            return [el.text for el in root.findall(".//s3:Contents/s3:Key", ns) if el.text]
        except Exception:
            return []

    @staticmethod
    def _parse_scan_time_from_key(key: str) -> datetime:
        # Format: ..._sYYYYJJJHHMMSS...
        try:
            idx = key.find("_s")
            if idx != -1 and len(key) >= idx + 15:
                stamp = key[idx + 2 : idx + 15]
                return datetime.strptime(stamp, "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
        except Exception:
            pass
        return datetime.now(timezone.utc)

    @staticmethod
    def _decode_acmc_bytes(raw_bytes: bytes, satellite: str, scan_key: str) -> Optional[_AbiCloudGrid]:
        if not _H5PY_AVAILABLE or h5py is None:
            return None

        def _sc(val: Any) -> float:
            return float(np.asarray(val).flat[0])

        with h5py.File(io.BytesIO(raw_bytes), "r") as f:
            if "goes_imager_projection" not in f or "x" not in f or "y" not in f:
                return None
            proj = f["goes_imager_projection"]
            r_eq = _sc(proj.attrs["semi_major_axis"])
            r_pol = _sc(proj.attrs["semi_minor_axis"])
            h_sat = _sc(proj.attrs["perspective_point_height"]) + r_eq
            lon0_rad = math.radians(_sc(proj.attrs["longitude_of_projection_origin"]))

            x_ds = f["x"]
            y_ds = f["y"]
            x_sf = _sc(x_ds.attrs.get("scale_factor", 1.0))
            x_ao = _sc(x_ds.attrs.get("add_offset", 0.0))
            y_sf = _sc(y_ds.attrs.get("scale_factor", 1.0))
            y_ao = _sc(y_ds.attrs.get("add_offset", 0.0))
            x_first = float(x_ds[0]) * x_sf + x_ao
            x_second = float(x_ds[1]) * x_sf + x_ao
            y_first = float(y_ds[0]) * y_sf + y_ao
            y_second = float(y_ds[1]) * y_sf + y_ao
            dx = x_second - x_first
            dy = y_second - y_first
            if abs(dx) < 1e-12 or abs(dy) < 1e-12:
                return None

            if "ACM" in f:
                acm_arr = np.asarray(f["ACM"][:], dtype=np.uint8)
                is_binary = False
            elif "BCM" in f:
                acm_arr = np.asarray(f["BCM"][:], dtype=np.uint8)
                is_binary = True
            else:
                return None

            return _AbiCloudGrid(
                satellite=satellite,
                scan_key=scan_key,
                scan_time=SatelliteCloudService._parse_scan_time_from_key(scan_key),
                acm=acm_arr,
                is_binary=is_binary,
                r_eq=r_eq,
                r_pol=r_pol,
                h_sat=h_sat,
                lon0_rad=lon0_rad,
                x0=x_first,
                dx=dx,
                y0=y_first,
                dy=dy,
            )

    async def _fetch_latest_for_sector(
        self,
        buckets: Tuple[Tuple[str, str], ...],
        current_grid: Optional[_AbiCloudGrid],
    ) -> Optional[_AbiCloudGrid]:
        if not _H5PY_AVAILABLE:
            return current_grid
        client = http_pool.get_client()
        now = datetime.now(timezone.utc)
        hours_to_check = [now, now - timedelta(hours=1)]

        for sat_name, base_url in buckets:
            for dt_chk in hours_to_check:
                doy = dt_chk.timetuple().tm_yday
                prefix = f"ABI-L2-ACMC/{dt_chk.year}/{doy:03d}/{dt_chk.hour:02d}/"
                try:
                    list_resp = await client.get(
                        f"{base_url}/",
                        params={"list-type": "2", "prefix": prefix},
                        timeout=8.0,
                    )
                    if list_resp.status_code != 200:
                        continue
                    keys = [k for k in self._parse_s3_keys(list_resp.content) if k.endswith(".nc")]
                    if not keys:
                        continue
                    latest_key = sorted(keys)[-1]
                    if current_grid is not None and current_grid.scan_key == latest_key:
                        current_grid.fetched_at_mono = time.monotonic()
                        return current_grid
                    nc_resp = await client.get(f"{base_url}/{latest_key}", timeout=20.0)
                    if nc_resp.status_code != 200 or not nc_resp.content:
                        continue
                    grid = await asyncio.to_thread(
                        self._decode_acmc_bytes, nc_resp.content, sat_name, latest_key
                    )
                    if grid is not None:
                        return grid
                except Exception as exc:
                    logger.debug("GOES ACMC fetch warning (%s %s): %s", sat_name, prefix, exc)
                    continue
        return current_grid

    async def refresh_latest_clouds(self) -> Dict[str, Any]:
        if not settings.satellite_cloud_enabled or not _H5PY_AVAILABLE:
            return {"enabled": False}
        async with self._refresh_lock:
            east_grid, west_grid = await asyncio.gather(
                self._fetch_latest_for_sector(self.GOES_EAST_BUCKETS, self._east_grid),
                self._fetch_latest_for_sector(self.GOES_WEST_BUCKETS, self._west_grid),
            )
            self._east_grid = east_grid
            self._west_grid = west_grid
            return {
                "east": east_grid.scan_key if east_grid else None,
                "west": west_grid.scan_key if west_grid else None,
            }

    def query_cloud_cover(self, lat: float, lon: float) -> Optional[Dict[str, Any]]:
        if not settings.satellite_cloud_enabled:
            return None
        now_utc = datetime.now(timezone.utc)
        # Prefer GOES-West west of -106° longitude, GOES-East east of -106°, with cross-fallback
        ordered = (
            (self._west_grid, self._east_grid)
            if lon < -106.0
            else (self._east_grid, self._west_grid)
        )
        for grid in ordered:
            if grid is None:
                continue
            age_sec = (now_utc - grid.scan_time).total_seconds()
            if age_sec > self.MAX_SCAN_AGE_SECONDS:
                continue
            sample = grid.sample(lat, lon)
            if sample is not None:
                return sample
        return None


satellite_cloud_service = SatelliteCloudService()
