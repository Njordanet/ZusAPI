"""
NOAA HRRR Surface Precipitation Rate (PRATE) & Precipitation Type (CSNOW/CICEP/CFRZR/CRAIN)
ingestion via AWS S3 GRIB2 .idx byte-range requests.

Used by DopplerRadarService to:
1. Gate future HRRR 1km-aloft reflectivity (`refd`) by ground-level `PRATE` so dry virga
   and melting-layer bright-banding do not paint phantom storms over dry hourly forecasts.
2. Provide surface Rain / Snow / Wintry-Mix phase grids (4km, ~1.03 MB/frame) for
   8-bit indexed phase-colored radar tiles and live-edge sleet/mix fallback.
"""
from __future__ import annotations

import asyncio
import math
import os
import re
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.services.snowfall_service import LambertGrid, unflip_alternate_rows

try:  # GRIB2 decoder (installed in production image & .venv)
    import eccodes  # type: ignore
except Exception:  # pragma: no cover - optional locally
    eccodes = None  # type: ignore[assignment]

HRRR_S3_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"

PHASE_RAIN = 0
PHASE_SNOW = 1
PHASE_MIX = 2

GRID_H_4KM = 675
GRID_W_4KM = 1525
LAT_MAX = 50.0
LON_MIN = -126.0
STEP_4KM = 0.04

_VARS_WANTED = ("PRATE", "CSNOW", "CICEP", "CFRZR", "CRAIN")
_IDX_VAR_RE = re.compile(r":(PRATE|CSNOW|CICEP|CFRZR|CRAIN):surface:([^:]+):")


def parse_hrrr_idx(text: str) -> List[Tuple[int, str]]:
    """Parse a GRIB2 .idx inventory into [(byte_offset, description), ...]."""
    out: List[Tuple[int, str]] = []
    for line in (text or "").strip().splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[1].isdigit():
            out.append((int(parts[1]), parts[2]))
    return out


def _matches_lead_time(time_field: str, lead_min: int) -> bool:
    tf = (time_field or "").strip()
    if lead_min == 0:
        return tf in ("anl", "0 hour fcst", "0 min fcst")
    if tf == f"{lead_min} min fcst":
        return True
    if lead_min % 60 == 0 and tf == f"{lead_min // 60} hour fcst":
        return True
    return False


def find_hrrr_surface_ranges(
    idx: List[Tuple[int, str]], lead_min: int
) -> Dict[str, Tuple[int, Optional[int]]]:
    """Find byte ranges for PRATE + CSNOW/CICEP/CFRZR/CRAIN at an exact forecast minute."""
    found: Dict[str, Tuple[int, Optional[int]]] = {}
    for i, (off, desc) in enumerate(idx):
        m = _IDX_VAR_RE.search(desc)
        if not m:
            continue
        var_name, time_field = m.group(1), m.group(2)
        if var_name not in _VARS_WANTED or not _matches_lead_time(time_field, lead_min):
            continue
        end = idx[i + 1][0] - 1 if i + 1 < len(idx) else None
        found[var_name] = (off, end)
    return found


def decode_hrrr_grib2_message(buf: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode a single HRRR GRIB2 message into (2D float32 grid, Lambert projection metadata)."""
    if eccodes is None:
        raise RuntimeError("eccodes is not installed")
    gid = eccodes.codes_new_from_message(buf)
    try:
        nx = int(eccodes.codes_get(gid, "Nx"))
        ny = int(eccodes.codes_get(gid, "Ny"))
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float32)
        miss = eccodes.codes_get(gid, "missingValue")
        vals[vals == miss] = 0.0
        alt = bool(
            eccodes.codes_is_defined(gid, "alternativeRowScanning")
            and eccodes.codes_get(gid, "alternativeRowScanning")
        )
        meta = {
            k: eccodes.codes_get(gid, k)
            for k in (
                "Nx",
                "Ny",
                "Latin1InDegrees",
                "Latin2InDegrees",
                "LoVInDegrees",
                "LaDInDegrees",
                "latitudeOfFirstGridPointInDegrees",
                "longitudeOfFirstGridPointInDegrees",
                "DxInMetres",
                "DyInMetres",
                "jScansPositively",
                "radius",
            )
            if eccodes.codes_is_defined(gid, k)
        }
    finally:
        eccodes.codes_release(gid)

    grid = unflip_alternate_rows(vals.reshape(ny, nx), alt)
    if meta.get("jScansPositively", 1) == 0:
        grid = grid[::-1]
    return grid, meta


def _smooth_3x3_4km(arr: np.ndarray) -> np.ndarray:
    """Gentle 3x3 smoothing to soften 4km grid boundaries while keeping dry air at 0."""
    p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    mean3 = (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    ) * (1.0 / 9.0)
    return 0.55 * arr + 0.45 * mean3


def gate_hrrr_1km_with_prate(
    hrrr_1km: np.ndarray,
    prate_mmhr_4km: np.ndarray,
    phase_4km: np.ndarray,
) -> np.ndarray:
    """
    Gate 1km-aloft HRRR reflectivity (`uint8`, -32.5 + idx*0.5 dBZ) against surface PRATE (mm/hr):
    - Suppresses dry aloft virga (`PRATE < 0.05 mm/hr`) to 0.
    - Softly ramps light onset (`0.05..0.25 mm/hr`).
    - Caps melting-layer bright-banding spikes to a realistic `+6 dBZ` allowance above
      phase-aware surface Z-R reflectivity.
    - Backfills genuine light surface snow (`PRATE >= 0.15 mm/hr`) that fell below IEM's 15 dBZ cutoff.
    """
    prate_s = _smooth_3x3_4km(np.clip(prate_mmhr_4km.astype(np.float32), 0.0, 650.0))

    # Phase-aware Z-R: snow echoes are ~1.2 dBZ lower than rain at identical liquid-equivalent rate
    a_coef = np.where(phase_4km == PHASE_SNOW, 21.8, 23.0).astype(np.float32)
    safe_rate = np.maximum(prate_s, 1e-4)
    sfc_dbz_4km = a_coef + 16.0 * np.log10(safe_rate)
    sfc_idx_4km = np.clip(np.round((sfc_dbz_4km + 32.5) * 2.0), 0, 210).astype(np.uint8)

    h1, w1 = hrrr_1km.shape
    prate_1km = np.repeat(np.repeat(prate_s, 4, axis=0), 4, axis=1)[:h1, :w1]
    sfc_idx_1km = np.repeat(np.repeat(sfc_idx_4km, 4, axis=0), 4, axis=1)[:h1, :w1]
    phase_1km = np.repeat(np.repeat(phase_4km, 4, axis=0), 4, axis=1)[:h1, :w1]

    out = hrrr_1km.copy()

    # 1. Suppress virga where surface precipitation is dry (< 0.05 mm/hr)
    out[prate_1km < 0.05] = 0

    # 2. Smooth onset ramp for very light surface precip (0.05 .. 0.25 mm/hr)
    ramp_mask = (prate_1km >= 0.05) & (prate_1km < 0.25) & (out >= 86)
    if np.any(ramp_mask):
        w = np.clip((prate_1km[ramp_mask] - 0.05) / 0.20, 0.0, 1.0)
        blended = 84.0 + w * (out[ramp_mask].astype(np.float32) - 84.0)
        out[ramp_mask] = np.clip(np.round(blended), 0, 254).astype(np.uint8)

    # 3. Cap melting-layer bright-band spikes (+6 dBZ = +12 indices above surface-rate Z-R)
    active_mask = (prate_1km >= 0.05) & (out > 0)
    if np.any(active_mask):
        cap_idx = np.maximum(sfc_idx_1km[active_mask].astype(np.int16) + 12, 98)
        out[active_mask] = np.minimum(out[active_mask].astype(np.int16), cap_idx).astype(np.uint8)

    # 4. Backfill genuine light surface snow clipped by IEM's 15 dBZ refd threshold
    snow_fill_mask = (phase_1km == PHASE_SNOW) & (prate_1km >= 0.15) & (out < 88)
    if np.any(snow_fill_mask):
        fill_idx = np.clip(sfc_idx_1km[snow_fill_mask], 88, 125)
        out[snow_fill_mask] = np.maximum(out[snow_fill_mask], fill_idx)

    return out


class HrrrSurfaceService:
    """Downloads, decodes, remaps, and caches HRRR surface PRATE & precip-phase grids on 4km CONUS."""

    _MAX_SURFACE_CACHE = 4

    def __init__(self) -> None:
        self._lut_row: Optional[np.ndarray] = None
        self._lut_col: Optional[np.ndarray] = None
        self._lut_ok: Optional[np.ndarray] = None
        self._idx_cache: "OrderedDict[str, List[Tuple[int, str]]]" = OrderedDict()
        self._idx_locks: Dict[str, asyncio.Lock] = {}
        self._surface_cache: "OrderedDict[str, Tuple[np.ndarray, np.ndarray]]" = OrderedDict()

    def _ensure_lut(self, meta: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._lut_row is not None and self._lut_col is not None and self._lut_ok is not None:
            return self._lut_row, self._lut_col, self._lut_ok
        grid = LambertGrid(meta)
        lats = LAT_MAX - (np.arange(GRID_H_4KM, dtype=np.float64) + 0.5) * STEP_4KM
        lons = LON_MIN + (np.arange(GRID_W_4KM, dtype=np.float64) + 0.5) * STEP_4KM
        la, lo = np.meshgrid(lats, lons, indexing="ij")
        fj, fi, ok = grid.fractional_index(la, lo)
        self._lut_row = np.clip(np.round(fj).astype(np.int32), 0, grid.ny - 1)
        self._lut_col = np.clip(np.round(fi).astype(np.int32), 0, grid.nx - 1)
        self._lut_ok = ok
        return self._lut_row, self._lut_col, self._lut_ok

    def _remap_to_4km(self, arr: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
        row, col, ok = self._ensure_lut(meta)
        out = arr[row, col]
        if not ok.all():
            out = np.where(ok, out, 0)
        return out

    def _decode_surface_sync(
        self, prate_buf: bytes, ptype_buf: Optional[bytes], ranges: Dict[str, Tuple[int, Optional[int]]], span_s: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        prate_raw, meta = decode_hrrr_grib2_message(prate_buf)
        prate_4km = np.clip(self._remap_to_4km(prate_raw, meta) * 3600.0, 0.0, 650.0).astype(np.float32)

        def _ptype_4km(name: str) -> Optional[np.ndarray]:
            if ptype_buf is None or name not in ranges:
                return None
            s, e = ranges[name]
            sub = ptype_buf[s - span_s : (None if e is None else e - span_s + 1)]
            if not sub:
                return None
            raw, pmeta = decode_hrrr_grib2_message(sub)
            return self._remap_to_4km(raw, pmeta)

        csnow = _ptype_4km("CSNOW")
        cicep = _ptype_4km("CICEP")
        cfrzr = _ptype_4km("CFRZR")
        crain = _ptype_4km("CRAIN")

        zeros = np.zeros((GRID_H_4KM, GRID_W_4KM), dtype=np.float32)
        sn = (csnow if csnow is not None else zeros) >= 0.5
        ic = (cicep if cicep is not None else zeros) >= 0.5
        fz = (cfrzr if cfrzr is not None else zeros) >= 0.5
        rn = (crain if crain is not None else zeros) >= 0.5

        is_mix = fz | ic | (sn & rn)
        is_snow = sn & (~is_mix)
        phase_4km = np.where(is_mix, PHASE_MIX, np.where(is_snow, PHASE_SNOW, PHASE_RAIN)).astype(np.uint8)
        return prate_4km, phase_4km

    @staticmethod
    def _read_npz_sync(path: Path) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not path.exists():
            return None
        try:
            with np.load(path) as data:
                prate_mmhr = data["prate_c"].astype(np.float32) * 0.01
                phase = data["phase"].astype(np.uint8)
                if prate_mmhr.shape == (GRID_H_4KM, GRID_W_4KM) and phase.shape == (GRID_H_4KM, GRID_W_4KM):
                    return prate_mmhr, phase
        except Exception:
            pass
        return None

    @staticmethod
    def _write_npz_sync(path: Path, prate_mmhr: np.ndarray, phase: np.ndarray) -> None:
        try:
            prate_c = np.clip(np.round(prate_mmhr * 100.0), 0, 65535).astype(np.uint16)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, prate_c=prate_c, phase=phase.astype(np.uint8))
            os.replace(tmp, path)
        except Exception:
            pass

    async def _get_idx(
        self, client: Any, grib_url: str, cache_key: str
    ) -> List[Tuple[int, str]]:
        hit = self._idx_cache.get(cache_key)
        if hit is not None:
            self._idx_cache.move_to_end(cache_key)
            return hit
        lock = self._idx_locks.setdefault(cache_key, asyncio.Lock())
        async with lock:
            hit = self._idx_cache.get(cache_key)
            if hit is not None:
                return hit
            try:
                resp = await client.get(f"{grib_url}.idx", timeout=15.0)
                parsed = parse_hrrr_idx(resp.text) if resp.status_code == 200 else []
            except Exception:
                parsed = []
            if parsed:
                self._idx_cache[cache_key] = parsed
                while len(self._idx_cache) > 48:
                    self._idx_cache.popitem(last=False)
                while len(self._idx_locks) > 96:
                    oldest_k = next(iter(self._idx_locks))
                    if oldest_k not in self._idx_cache and not self._idx_locks[oldest_k].locked():
                        self._idx_locks.pop(oldest_k, None)
                    else:
                        break
            return parsed

    async def fetch_surface_4km(
        self,
        client: Any,
        h_init_dt: datetime,
        lead_min: int,
        archive_dir: Path,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Fetch (prate_mmhr_4km, phase_4km) for a given HRRR init & lead minute."""
        if eccodes is None or lead_min < 0 or lead_min > 1080:
            return None

        init_tag = f"{h_init_dt:%Y%m%d%H%M}"
        ck = f"{init_tag}:{lead_min}"
        mem_hit = self._surface_cache.get(ck)
        if mem_hit is not None:
            self._surface_cache.move_to_end(ck)
            return mem_hit

        disk_path = archive_dir / f"hrrr_sfc_{init_tag}_{lead_min:04d}.npz"
        disk_hit = await asyncio.to_thread(self._read_npz_sync, disk_path)
        if disk_hit is not None:
            self._surface_cache[ck] = disk_hit
            while len(self._surface_cache) > self._MAX_SURFACE_CACHE:
                self._surface_cache.popitem(last=False)
            return disk_hit

        d, h = h_init_dt.strftime("%Y%m%d"), h_init_dt.strftime("%H")
        if lead_min == 0:
            candidates = [(f"sfcf00", f"{HRRR_S3_BASE}/hrrr.{d}/conus/hrrr.t{h}z.wrfsfcf00.grib2")]
        else:
            fh = (lead_min + 59) // 60
            candidates = [(f"subhf{fh:02d}", f"{HRRR_S3_BASE}/hrrr.{d}/conus/hrrr.t{h}z.wrfsubhf{fh:02d}.grib2")]
            if lead_min % 60 == 0:
                candidates.append((f"sfcf{fh:02d}", f"{HRRR_S3_BASE}/hrrr.{d}/conus/hrrr.t{h}z.wrfsfcf{fh:02d}.grib2"))

        grib_url = ""
        ranges: Dict[str, Tuple[int, Optional[int]]] = {}
        for fkey, url in candidates:
            idx = await self._get_idx(client, url, f"{init_tag}:{fkey}")
            if not idx:
                continue
            r = find_hrrr_surface_ranges(idx, lead_min)
            if "PRATE" in r:
                grib_url = url
                ranges = r
                break

        if not grib_url or "PRATE" not in ranges:
            return None

        try:
            ps, pe = ranges["PRATE"]
            prate_coro = client.get(
                grib_url,
                headers={"Range": f"bytes={ps}-{'' if pe is None else pe}"},
                timeout=20.0,
            )

            ptype_keys = [k for k in ("CSNOW", "CICEP", "CFRZR", "CRAIN") if k in ranges]
            if ptype_keys:
                span_s = min(ranges[k][0] for k in ptype_keys)
                ends = [ranges[k][1] for k in ptype_keys]
                span_e = None if any(e is None for e in ends) else max(e for e in ends if e is not None)
                ptype_coro = client.get(
                    grib_url,
                    headers={"Range": f"bytes={span_s}-{'' if span_e is None else span_e}"},
                    timeout=20.0,
                )
                prate_resp, ptype_resp = await asyncio.gather(prate_coro, ptype_coro)
            else:
                span_s = 0
                prate_resp = await prate_coro
                ptype_resp = None

            if prate_resp.status_code not in (200, 206) or not prate_resp.content:
                return None

            ptype_bytes = (
                ptype_resp.content
                if ptype_resp is not None and ptype_resp.status_code in (200, 206) and ptype_resp.content
                else None
            )
            result = await asyncio.to_thread(
                self._decode_surface_sync,
                prate_resp.content,
                ptype_bytes,
                ranges,
                span_s,
            )
            self._surface_cache[ck] = result
            while len(self._surface_cache) > self._MAX_SURFACE_CACHE:
                self._surface_cache.popitem(last=False)
            await asyncio.to_thread(self._write_npz_sync, disk_path, result[0], result[1])
            return result
        except Exception:
            return None


hrrr_surface_service = HrrrSurfaceService()
