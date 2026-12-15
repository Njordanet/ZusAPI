import asyncio
import base64
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import weakref

import httpx
import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    from scipy import fft as scipy_fft
except ImportError:
    scipy_fft = None  # type: ignore[assignment]

from app.config import settings
from app.models.weather import (
    RadarFrameModel,
    RadarLocalTelemetry,
    RadarManifestResponse,
)
from app.services.dataset_service import dataset_service
from app.services.db import db_manager
from app.services.hrrr_surface_service import (
    PHASE_MIX,
    PHASE_RAIN,
    PHASE_SNOW,
    gate_hrrr_1km_with_prate,
    hrrr_surface_service,
)
from app.services.http_client import http_pool
from app.services.mrms_dualpol_service import _trim_process_heap, mrms_dualpol_service


def _build_zus_palette() -> Tuple[List[int], bytes]:
    """
    Pre-computes the 256-entry 8-bit Indexed Palette (PLTE RGB + tRNS alpha)
    for IEM NEXRAD N0Q reflectivity indices:
      idx = 0       -> No data / clear sky
      idx = 1..255  -> dBZ = -32.5 + (idx * 0.5)
      idx = 80      -> +7.5 dBZ (light mist threshold)
      idx = 100     -> +17.5 dBZ (light rain)
      idx = 125     -> +30.0 dBZ (moderate-to-heavy rain)
      idx = 145     -> +40.0 dBZ (heavy storm core - Züs Gold)
      idx = 165     -> +50.0 dBZ (severe convective core - Crimson)
      idx = 180+    -> +57.5+ dBZ (hail / mesocyclone - Electric Violet)
    """
    rgb: List[int] = [0] * (256 * 3)
    alpha = bytearray(256)

    # Key color control stops: (index, R, G, B, Alpha)
    stops = [
        (82, 56, 189, 248, 0),      # 8.5 dBZ: feathered anti-aliased outer boundary
        (86, 56, 189, 248, 58),     # 10.5 dBZ: soft cyan outer contour feather
        (91, 28, 178, 242, 128),    # 13.0 dBZ: crisp sky-cyan mist transition
        (96, 14, 165, 233, 185),    # 15.5 dBZ: light rain sky blue
        (112, 37, 99, 235, 218),    # 23.5 dBZ: moderate electric blue
        (124, 52, 211, 153, 234),   # 29.5 dBZ: intense emerald-cyan transition
        (134, 250, 204, 21, 246),   # 34.5 dBZ: Züs Storm Gold (#FACC15)
        (146, 245, 158, 11, 252),   # 40.5 dBZ: deep amber gold
        (158, 239, 68, 68, 255),    # 46.5 dBZ: crimson storm core
        (172, 217, 70, 239, 255),   # 53.5 dBZ: electric violet hail core
        (195, 240, 171, 252, 255),  # 65.0 dBZ: white-hot magenta
        (255, 255, 255, 255, 255),
    ]

    for i in range(len(stops) - 1):
        idx0, r0, g0, b0, a0 = stops[i]
        idx1, r1, g1, b1, a1 = stops[i + 1]
        span = max(1, idx1 - idx0)
        for idx in range(idx0, idx1 + 1):
            t = (idx - idx0) / span
            rgb[idx * 3 + 0] = int(round(r0 + (r1 - r0) * t))
            rgb[idx * 3 + 1] = int(round(g0 + (g1 - g0) * t))
            rgb[idx * 3 + 2] = int(round(b0 + (b1 - b0) * t))
            alpha[idx] = int(round(a0 + (a1 - a0) * t))

    return rgb, bytes(alpha)


ZUS_PALETTE_RGB, ZUS_PALETTE_ALPHA = _build_zus_palette()


def _encode_palette_png_bytes(arr_u8: np.ndarray, optimize: bool = False) -> bytes:
    """Encodes an 8-bit uint8 reflectivity grid into a Züs-paletted PNG without Pillow mode deprecation warnings."""
    contig = np.ascontiguousarray(arr_u8, dtype=np.uint8)
    h, w = contig.shape[:2]
    img = Image.frombytes("P", (w, h), contig.tobytes())
    img.putpalette(ZUS_PALETTE_RGB)
    img.info["transparency"] = ZUS_PALETTE_ALPHA
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=optimize)
    return buf.getvalue()


def _build_zus_phase_palette() -> Tuple[List[int], bytes, np.ndarray]:
    """
    256-slot 8-bit Indexed Rain / Snow / Mix palette + (3, 256) uint8 lookup table:
      - Slot 0: transparent
      - Slots 1..85:   Rain (emerald -> green -> gold -> orange -> crimson -> magenta)
      - Slots 86..170: Snow (pale ice-cyan -> sky -> arctic blue -> deep cobalt)
      - Slots 171..255: Wintry Mix / Sleet / Ice (blush pink -> rose -> orchid)
    """
    rgb: List[int] = [0] * (256 * 3)
    alpha = bytearray(256)
    lut = np.zeros((3, 256), dtype=np.uint8)

    def _fill_ramp(
        phase_id: int,
        slot_base: int,
        slot_count: int,
        raw_max: int,
        stops: List[Tuple[int, int, int, int, int]],
    ) -> None:
        raw_min = 82
        last_slot = slot_base + slot_count - 1
        # Map raw reflectivity index (82..raw_max) -> palette slots (slot_base..last_slot)
        for raw_idx in range(raw_min, 256):
            frac = min(1.0, max(0.0, (raw_idx - raw_min) / max(1, raw_max - raw_min)))
            lut[phase_id, raw_idx] = slot_base + int(round(frac * (slot_count - 1)))

        # Interpolate RGBA stops directly across palette slots
        for i in range(len(stops) - 1):
            r0_idx, r0, g0, b0, a0 = stops[i]
            r1_idx, r1, g1, b1, a1 = stops[i + 1]
            s0 = slot_base + int(round(min(1.0, max(0.0, (r0_idx - raw_min) / max(1, raw_max - raw_min))) * (slot_count - 1)))
            s1 = slot_base + int(round(min(1.0, max(0.0, (r1_idx - raw_min) / max(1, raw_max - raw_min))) * (slot_count - 1)))
            span = max(1, s1 - s0)
            for s in range(s0, min(last_slot + 1, s1 + 1)):
                t = (s - s0) / span
                rgb[s * 3 + 0] = int(round(r0 + (r1 - r0) * t))
                rgb[s * 3 + 1] = int(round(g0 + (g1 - g0) * t))
                rgb[s * 3 + 2] = int(round(b0 + (b1 - b0) * t))
                alpha[s] = int(round(a0 + (a1 - a0) * t))

    _fill_ramp(
        PHASE_RAIN,
        1,
        85,
        200,
        [
            (82, 52, 211, 153, 0),
            (86, 52, 211, 153, 64),
            (96, 34, 197, 94, 185),
            (114, 22, 163, 74, 218),
            (130, 250, 204, 21, 240),
            (146, 249, 115, 22, 250),
            (160, 239, 68, 68, 255),
            (180, 232, 121, 249, 255),
            (200, 245, 208, 254, 255),
        ],
    )
    _fill_ramp(
        PHASE_SNOW,
        86,
        85,
        170,
        [
            (82, 186, 230, 253, 0),
            (86, 186, 230, 253, 72),
            (96, 125, 211, 252, 192),
            (110, 96, 182, 255, 224),
            (126, 37, 99, 235, 240),
            (144, 29, 78, 216, 250),
            (170, 67, 56, 202, 255),
        ],
    )
    _fill_ramp(
        PHASE_MIX,
        171,
        85,
        170,
        [
            (82, 249, 168, 212, 0),
            (86, 249, 168, 212, 70),
            (96, 244, 114, 182, 190),
            (114, 236, 72, 153, 224),
            (132, 192, 38, 211, 242),
            (150, 168, 85, 247, 252),
            (170, 217, 70, 239, 255),
        ],
    )

    return rgb, bytes(alpha), lut


ZUS_PHASE_PALETTE_RGB, ZUS_PHASE_PALETTE_ALPHA, _PHASE_INDEX_LUT = _build_zus_phase_palette()


def _encode_phase_palette_png_bytes(
    arr_u8: np.ndarray, phase_u8: np.ndarray, optimize: bool = False
) -> bytes:
    """Encodes reflectivity + phase grids into a single 8-bit Rain/Snow/Mix indexed PNG."""
    ph = np.clip(np.asarray(phase_u8, dtype=np.uint8), 0, 2)
    mapped = np.ascontiguousarray(_PHASE_INDEX_LUT[ph, np.asarray(arr_u8, dtype=np.uint8)], dtype=np.uint8)
    h, w = mapped.shape[:2]
    img = Image.frombytes("P", (w, h), mapped.tobytes())
    img.putpalette(ZUS_PHASE_PALETTE_RGB)
    img.info["transparency"] = ZUS_PHASE_PALETTE_ALPHA
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=optimize)
    return buf.getvalue()


def _create_empty_transparent_tile() -> bytes:
    """Pre-encoded 256x256 transparent 8-bit indexed PNG (~310 bytes)."""
    return _encode_palette_png_bytes(np.zeros((256, 256), dtype=np.uint8), optimize=True)


EMPTY_TILE_PNG: bytes = _create_empty_transparent_tile()


def _dbz_from_index(idx: int, min_idx: int = 92) -> float:
    if idx < min_idx:
        return 0.0
    return round(-32.5 + (idx * 0.5), 1)


def _mmhr_from_dbz(
    dbz: float,
    precip_type: Optional[str] = None,
    temp_c: Optional[float] = None,
    cape_jkg: Optional[float] = None,
) -> float:
    """
    Phase-aware Z-R relationship with a smooth onset ramp:
    - Rain / sleet / unknown: 14.5..18.0 dBZ ramp so clear-air returns (<14.5 dBZ) stay zero.
    - Snow (v3 enabled): accepts dry winter echoes down to 8.0 dBZ with a smooth 8.0..14.0 dBZ ramp.
    - Hail: convective 300/1.4 capped at 45.0 dBZ liquid-equivalent unless severe (>=55.0 dBZ).
    """
    if not settings.zus_accuracy_v2:
        if dbz < 15.0:
            return 0.0
        z_linear = 10.0 ** (dbz / 10.0)
        r = (z_linear / 200.0) ** (1.0 / 1.6)
        if dbz < 18.0:
            ramp = (dbz - 14.5) / 3.5
            r *= max(0.35, min(1.0, ramp))
        return round(min(100.0, max(0.0, r)), 2)

    is_snow_v3 = bool(settings.zus_accuracy_v3 and precip_type == "snow")
    if is_snow_v3:
        if dbz < 8.0:
            return 0.0
    elif dbz < 14.5:
        return 0.0

    eff_dbz = dbz
    if precip_type == "hail":
        eff_dbz = min(dbz, 45.0) if dbz < 55.0 else min(dbz, 52.0)

    z_linear = 10.0 ** (eff_dbz / 10.0)
    if precip_type == "snow":
        a, b = (75.0, 2.0) if (temp_c is not None and temp_c <= -2.0) else (130.0, 2.0)
    elif precip_type == "sleet":
        a, b = 150.0, 1.8
    elif precip_type in ("convective_rain", "hail"):
        a, b = 300.0, 1.4
    elif precip_type == "stratiform_rain":
        a, b = 200.0, 1.6
    elif cape_jkg is not None and cape_jkg >= 1000.0 and eff_dbz >= 35.0:
        a, b = 300.0, 1.4
    else:
        a, b = 200.0, 1.6

    r = (z_linear / a) ** (1.0 / b)
    if is_snow_v3:
        if eff_dbz < 14.0:
            ramp = (eff_dbz - 7.5) / 6.5
            r *= max(0.0, min(1.0, ramp))
    elif eff_dbz < 18.0:
        ramp = (eff_dbz - 14.5) / 3.5
        r *= max(0.0, min(1.0, ramp))
    return round(min(100.0, max(0.0, r)), 2)


def _apply_bright_band_attenuation(
    dbz: float,
    radar_phase: Optional[str],
    temp_c: Optional[float],
    freezing_level_m: Optional[float],
    elevation_m: Optional[float],
    cape_jkg: Optional[float] = None,
) -> float:
    """
    Smoothly attenuates melting-layer bright-band enhancement (>28 dBZ, up to -4.5 dBZ)
    in stratiform regimes when the freezing level sits 200-1200m AGL and surface temp is 0.5-4.5C.
    """
    if not settings.zus_accuracy_v3 or dbz <= 28.0:
        return dbz
    if freezing_level_m is None or temp_c is None:
        return dbz
    if radar_phase not in ("stratiform_rain", None):
        return dbz
    if cape_jkg is not None and cape_jkg >= 1000.0 and dbz >= 35.0:
        return dbz

    fz_agl = float(freezing_level_m) - float(elevation_m or 0.0)
    if not (200.0 <= fz_agl <= 1200.0 and 0.5 <= temp_c <= 4.5):
        return dbz

    h_w = max(0.15, min(1.0, 1.0 - abs(fz_agl - 700.0) / 580.0))
    t_w = max(0.15, min(1.0, 1.0 - abs(temp_c - 2.5) / 2.35))
    excess = dbz - 28.0
    atten = min(4.5, excess * 0.40) * h_w * t_w
    return round(max(28.0, dbz - atten), 1)


def _classify_dbz(dbz: float, precip_type: Optional[str] = None) -> str:
    if settings.zus_accuracy_v3 and precip_type == "snow":
        if dbz < 8.0:
            return "Clear"
        if dbz < 15.0:
            return "Light Flurries"
        if dbz < 22.0:
            return "Light Snow"
        if dbz < 30.0:
            return "Moderate Snow"
        return "Heavy Snow"
    if dbz < 15.0:
        return "Clear"
    if dbz < 20.0:
        return "Light Drizzle"
    if dbz < 28.0:
        return "Light Rain"
    if dbz < 36.0:
        return "Moderate Rain"
    if dbz < 46.0:
        return "Heavy Storm"
    return "Severe Hail Core"


def _compass_from_degrees(deg: float) -> str:
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    ix = int(round((deg % 360) / 22.5)) % 16
    return dirs[ix]


class DopplerGridFrame:
    """Holds a single 1km CONUS uint8 reflectivity matrix (2700 x 6100 = 16.47 MB) or zero-copy advected view."""
    __slots__ = (
        "frame_id",
        "timestamp",
        "dt",
        "label",
        "offset_minutes",
        "is_future",
        "is_prebaked",
        "grid",
        "advect_drow",
        "advect_dcol",
        "decay_indices",
        "max_dbz",
        "echo_coverage_pct",
        "storm_cells_count",
        "raw_bytes",
        "phase_grid",
    )

    def __init__(
        self,
        frame_id: str,
        dt: datetime,
        label: str,
        offset_minutes: int,
        is_future: bool,
        grid: np.ndarray,
        raw_bytes: int,
        advect_drow: int = 0,
        advect_dcol: int = 0,
        decay_indices: int = 0,
        is_prebaked: bool = False,
        phase_grid: Optional[np.ndarray] = None,
    ):
        self.frame_id = frame_id
        self.dt = dt
        self.timestamp = int(dt.timestamp())
        self.label = label
        self.offset_minutes = offset_minutes
        self.is_future = is_future
        self.is_prebaked = bool(is_prebaked)
        self.grid = grid  # shape (2700, 6100), dtype uint8, step 0.01 deg
        self.advect_drow = int(advect_drow)
        self.advect_dcol = int(advect_dcol)
        self.decay_indices = int(decay_indices)
        self.raw_bytes = raw_bytes
        self.phase_grid = phase_grid

        # Compute summary stats on decimated slice for speed (<1ms)
        sample = grid[::4, ::4]
        max_idx = max(0, int(sample.max()) - self.decay_indices) if sample.size else 0
        self.max_dbz = _dbz_from_index(max_idx)
        active_mask = sample >= (85 + self.decay_indices)  # >= 10 dBZ
        self.echo_coverage_pct = round(float(active_mask.sum()) / max(1, sample.size) * 100.0, 2)
        severe_mask = sample >= (145 + self.decay_indices)  # >= 40 dBZ
        self.storm_cells_count = int(severe_mask.sum() // 6)


class DopplerRadarService:
    """
    High-efficiency CONUS 1km Master Grid + 8-Bit Indexed Tile Slicer & Nowcast Engine.
    - CONUS Bounds: 23.0°N .. 50.0°N, -126.0°W .. -65.0°W (0.01° resolution = 2700 x 6100 uint8)
    - Memory footprint: ~131 MB for 8 frames (6 past/live + 2 advected nowcast frames)
    - Tile rendering: <0.4ms per 256x256 8-bit PNG tile via vectorized numpy slicing
    """
    LAT_MAX = 50.0
    LAT_MIN = 23.0
    LON_MIN = -126.0
    LON_MAX = -65.0
    STEP_DEG = 0.01
    GRID_H = 2700
    GRID_W = 6100

    def __init__(self):
        self.doppler_dir: Path = settings.data_dir / "doppler"
        self.archive_dir: Path = self.doppler_dir / "archive"
        self._frames: OrderedDict[str, DopplerGridFrame] = OrderedDict()
        self._tile_cache: OrderedDict[str, bytes] = OrderedDict()
        self._max_cached_tiles = 4000
        self._inflight_locks: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
        self._ingest_lock = asyncio.Lock()
        self._backfill_lock = asyncio.Lock()
        self._last_ingested_at: Optional[datetime] = None
        self._last_backfill_at: Optional[datetime] = None
        self._total_backfilled_frames: int = 0
        self._global_motion_drow_15m: int = 2   # default synoptic drift
        self._global_motion_dcol_15m: int = 8
        self._motion_field_drow_15m: Optional[np.ndarray] = None  # shape (55, 123) float32
        self._motion_field_dcol_15m: Optional[np.ndarray] = None  # shape (55, 123) float32
        self._cum_drow_fields: Dict[int, np.ndarray] = {}         # fut_mult (1..8) -> shape (110, 245) float32
        self._cum_dcol_fields: Dict[int, np.ndarray] = {}         # fut_mult (1..8) -> shape (110, 245) float32
        self._hrrr_trend_fields: Dict[int, np.ndarray] = {}       # fut_mult (1..8) -> shape (110, 245) float32
        self._hrrr_1km_cache: Dict[str, np.ndarray] = {}          # "{init_tag}:{lead}:{gate_tag}" -> (2700, 6100) uint8
        self._hrrr_flow_raw_cache: Dict[str, np.ndarray] = {}     # "{init_tag}:{lead}" -> (1340, 3050) uint8
        self._hrrr_phase_4km_cache: Dict[str, np.ndarray] = {}    # "{init_tag}:{lead}" -> (675, 1525) uint8
        self._hrrr_active_init_tag: str = ""
        self._cone_kernel_cache: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._pack_executor: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=4)
        self._forecast_verify_buffer: deque = deque(maxlen=40)
        self._last_verify_issued_at: Optional[datetime] = None
        self._last_scored_live_dt: Optional[datetime] = None
        self._active_flow_engine: str = "zncc_rk2_v2"
        self._rainviewer_frames: List[Dict[str, Any]] = []
        self._rainviewer_host: str = "https://tilecache.rainviewer.com"

    @staticmethod
    def _read_file_if_valid_sync(path: Path, min_size: int) -> Optional[bytes]:
        try:
            if path.exists() and path.stat().st_size > min_size:
                return path.read_bytes()
        except Exception:
            pass
        return None

    @staticmethod
    def _write_bytes_sync(path: Path, data: bytes) -> None:
        try:
            path.write_bytes(data)
        except Exception:
            pass

    @staticmethod
    def _decode_png_u8_sync(raw_bytes: bytes) -> np.ndarray:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return np.asarray(img, dtype=np.uint8)

    def _ensure_dir(self):
        try:
            self.doppler_dir.mkdir(parents=True, exist_ok=True)
            self.archive_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    def _prune_disk_archive(self, max_age_hours: int = 24) -> None:
        try:
            cutoff_ts = datetime.now(timezone.utc).timestamp() - (max_age_hours * 3600)
            for pattern in ("mrms_*.png", "n0q_*.png", "hrrr_*.png", "hrrr_*.npz"):
                for p in self.archive_dir.glob(pattern):
                    if p.stat().st_mtime < cutoff_ts:
                        p.unlink(missing_ok=True)
        except Exception:
            pass

    @staticmethod
    def _box_sum_2d(mask: np.ndarray, radius: int) -> np.ndarray:
        """Exact O(1)-per-pixel (2*radius+1)x(2*radius+1) neighborhood sum via 2D int32 integral image."""
        win = 2 * radius + 1
        h, w = mask.shape
        cs = np.zeros((h + win, w + win), dtype=np.int32)
        cs[radius + 1 : radius + 1 + h, radius + 1 : radius + 1 + w] = mask
        np.cumsum(cs, axis=0, dtype=np.int32, out=cs)
        np.cumsum(cs, axis=1, dtype=np.int32, out=cs)
        out = cs[win:, win:].copy()
        out -= cs[:-win, win:]
        out -= cs[win:, :-win]
        out += cs[:-win, :-win]
        return out

    @classmethod
    def _decode_mrms_to_1km_grid(
        cls, lcref_bytes: bytes, a2m_bytes: Optional[bytes] = None
    ) -> np.ndarray:
        """
        Decodes NOAA NCEP MRMS 2-minute Quality-Controlled Lowest-Altitude Reflectivity (`lcref`,
        3500x7000 at 0.01° covering 55°N..20°N, -130°W..-60°W) fused with MRMS 2-minute Surface
        Precipitation Accumulation (`a2m`, 0.02mm units) into the 2700x6100 (1km) Züs master grid.

        Eliminates elevated virga rings, bright-band beam overshoot, biological/lake chaff, and
        anomalous propagation while preserving true surface-reaching rain and snow gradients.
        """
        with Image.open(io.BytesIO(lcref_bytes)) as lc_img:
            lc_full = np.asarray(lc_img, dtype=np.uint8)
            # Exact 1:1 0.01° slice for 50.0°N..23.0°N, -126.0°W..-65.0°W
            lc_sub = lc_full[500:3200, 400:6500]

        # MRMS lcref lookup: 0 = clear, 255 = nodata, 1..254 -> dBZ = -32.0 + idx * 0.5
        # Züs master grid lookup: dBZ = -32.5 + zus_idx * 0.5  =>  zus_idx = lcref_idx + 1
        valid_lc = (lc_sub > 0) & (lc_sub < 255)
        grid = np.zeros_like(lc_sub, dtype=np.uint8)
        grid[valid_lc] = np.minimum(lc_sub[valid_lc], np.uint8(253)) + np.uint8(1)
        del lc_sub, valid_lc

        dp_snow: Optional[np.ndarray] = None
        if settings.zus_accuracy_v3 and settings.mrms_dualpol_enabled:
            dp_grid = getattr(mrms_dualpol_service, "_grid", None)
            if isinstance(dp_grid, np.ndarray) and dp_grid.shape == (cls.GRID_H // 2, cls.GRID_W // 2):
                dp_snow = np.repeat(np.repeat(dp_grid == 3, 2, axis=0), 2, axis=1)

        if a2m_bytes is not None:
            try:
                with Image.open(io.BytesIO(a2m_bytes)) as a2_img:
                    a2_full = np.asarray(a2_img, dtype=np.uint8)
                    a2_sub = a2_full[500:3200, 400:6500]
                # Confirmed surface QPE (>= 0.02mm / 2min = 0.6 mm/hr) within 8km radius
                wet_qpe = (a2_sub >= 1) & (a2_sub < 255)
                del a2_full, a2_sub
                near_qpe = cls._box_sum_2d(wet_qpe, radius=8) > 0
                del wet_qpe
                # Near active surface precip: preserve smooth outer rain fringes down to 14.5 dBZ (idx 94).
                # Dry surface QPE (>8km from any a2m>=1): require >= 18.0 dBZ (idx 101) unless Dual-Pol flags snow (>=8.0 dBZ / idx 81).
                if dp_snow is not None:
                    keep = np.where(dp_snow, grid >= 81, np.where(near_qpe, grid >= 94, grid >= 101))
                else:
                    keep = np.where(near_qpe, grid >= 94, grid >= 101)
                grid[~keep] = 0
                del near_qpe, keep
            except Exception:
                if dp_snow is not None:
                    grid[~np.where(dp_snow, grid >= 81, grid >= 95)] = 0
                else:
                    grid[grid < 95] = 0
        else:
            if dp_snow is not None:
                grid[~np.where(dp_snow, grid >= 81, grid >= 95)] = 0
            else:
                grid[grid < 95] = 0
        del dp_snow

        # Morphological despeckle: 3x3 (>=3 active) + 5x5 (>=8 active) spatial continuity
        active3 = cls._box_sum_2d(grid > 0, radius=1)
        grid[active3 < 3] = 0
        active5 = cls._box_sum_2d(grid > 0, radius=2)
        grid[active5 < 8] = 0
        return grid

    @classmethod
    def _decode_iem_png_to_1km_grid(cls, png_bytes: bytes) -> np.ndarray:
        """
        Fallback decoder for IEM 5400x12200 8-bit N0Q PNG into a 2700x6100 (1km) uint8 numpy array,
        filtering out clear-air ground clutter (<15.5 dBZ / idx < 96) and isolated AP speckles.
        """
        with Image.open(io.BytesIO(png_bytes)) as img:
            arr = np.asarray(img, dtype=np.uint8)
            h, w = arr.shape[:2]
            h2 = (h // 2) * 2
            w2 = (w // 2) * 2

            p00 = arr[0:h2:2, 0:w2:2]
            p01 = arr[0:h2:2, 1:w2:2]
            p10 = arr[1:h2:2, 0:w2:2]
            p11 = arr[1:h2:2, 1:w2:2]

            active_sub = (
                (p00 >= 96).astype(np.uint8)
                + (p01 >= 96).astype(np.uint8)
                + (p10 >= 96).astype(np.uint8)
                + (p11 >= 96).astype(np.uint8)
            )
            pooled = np.maximum(np.maximum(p00, p01), np.maximum(p10, p11))
            pooled[active_sub < 2] = 0
            pooled[pooled < 96] = 0

            pooled[cls._box_sum_2d(pooled >= 96, radius=1) < 3] = 0
            pooled[cls._box_sum_2d(pooled >= 96, radius=2) < 9] = 0
            return pooled

    @classmethod
    def _decode_hrrr_to_1km_grid(cls, h_arr_2km: np.ndarray) -> np.ndarray:
        """
        Upsamples NOAA HRRR 2km (0.02°, 1340x3050, 50.0°N..23.2°N, -126.0°W..-65.0°W)
        simulated surface reflectivity (`refd`) into the 2700x6100 (1km, 0.01°) master grid
        via 4-slice bilinear interpolation (~6ms), filtering non-precipitating echoes (<15 dBZ).
        """
        clean = np.where((h_arr_2km >= 95) & (h_arr_2km < 255), h_arr_2km, 0).astype(np.uint8)
        clean[cls._box_sum_2d(clean >= 95, radius=1) < 2] = 0

        out = np.zeros((cls.GRID_H, cls.GRID_W), dtype=np.uint8)
        if int(clean.max()) < 95:
            return out

        hf = np.where(clean > 0, clean.astype(np.float32), 80.0)
        hp = np.pad(hf, ((0, 1), (0, 1)), mode="edge")
        h00 = hp[:-1, :-1]
        h01 = hp[:-1, 1:]
        h10 = hp[1:, :-1]
        h11 = hp[1:, 1:]

        up_h = min(cls.GRID_H, h00.shape[0] * 2)
        up_w = min(cls.GRID_W, h00.shape[1] * 2)
        sh, sw = up_h // 2, up_w // 2

        sub_f = np.empty((sh * 2, sw * 2), dtype=np.float32)
        sub_f[0::2, 0::2] = h00[:sh, :sw]
        sub_f[0::2, 1::2] = (h00[:sh, :sw] + h01[:sh, :sw]) * 0.5
        sub_f[1::2, 0::2] = (h00[:sh, :sw] + h10[:sh, :sw]) * 0.5
        sub_f[1::2, 1::2] = (h00[:sh, :sw] + h01[:sh, :sw] + h10[:sh, :sw] + h11[:sh, :sw]) * 0.25

        out[: sh * 2, : sw * 2] = np.where(
            sub_f >= 94.0, np.clip(np.round(sub_f), 0, 254), 0
        ).astype(np.uint8)
        return out

    @classmethod
    def _apply_steps_spectral_cascade(
        cls, grid_u8: np.ndarray, lead_minutes: float
    ) -> np.ndarray:
        """
        STEPS scale-dependent spectral cascade damping on a 4km (675x1525) reflectivity field
        with 3 radial wavelength bands: convective <16km (tau=22m), mesoscale 16-64km (tau=55m),
        synoptic >64km (tau=140m). Smoothly damps short-lived convective cells while preserving broad shields.
        """
        if not settings.zus_accuracy_v3 or scipy_fft is None or lead_minutes <= 0.0:
            return grid_u8
        if int(grid_u8[::4, ::4].max()) < 86:
            return grid_u8

        h, w = grid_u8.shape
        h4, w4 = h // 4, w // 4
        if h4 < 8 or w4 < 8:
            return grid_u8

        sub_u8 = grid_u8[: h4 * 4, : w4 * 4].reshape(h4, 4, w4, 4)
        sub_f = np.where(sub_u8 > 0, sub_u8.astype(np.float32) - 79.0, 0.0).mean(axis=(1, 3))
        if float(sub_f.max()) <= 1.0:
            return grid_u8

        spec = scipy_fft.rfft2(sub_f, workers=2)
        fy = scipy_fft.fftfreq(h4, d=4.0).astype(np.float32)[:, None]
        fx = scipy_fft.rfftfreq(w4, d=4.0).astype(np.float32)[None, :]
        k_freq = np.hypot(fy, fx)

        w_syn = np.clip((0.022 - k_freq) / 0.012, 0.0, 1.0)
        w_conv = np.clip((k_freq - 0.045) / 0.030, 0.0, 1.0)
        w_meso = np.clip(1.0 - w_syn - w_conv, 0.0, 1.0)

        d_conv = math.exp(-lead_minutes / 22.0)
        d_meso = math.exp(-lead_minutes / 55.0)
        d_syn = math.exp(-lead_minutes / 140.0)
        damp = (w_syn * d_syn + w_meso * d_meso + w_conv * d_conv).astype(np.float32)
        damp[0, 0] = d_syn

        damped_4k = scipy_fft.irfft2(spec * damp, s=(h4, w4), workers=2)
        ratio_4k = np.where(
            sub_f >= 1.5,
            np.clip(damped_4k / np.maximum(sub_f, 1.5), d_conv, 1.0),
            d_meso,
        ).astype(np.float32)

        fy_u = np.clip((np.arange(h, dtype=np.float32) - 1.5) * 0.25, 0.0, h4 - 1.001)
        fx_u = np.clip((np.arange(w, dtype=np.float32) - 1.5) * 0.25, 0.0, w4 - 1.001)
        iy = fy_u.astype(np.int32)
        ix = fx_u.astype(np.int32)
        dy = (fy_u - iy)[:, None]
        dx = (fx_u - ix)[None, :]
        ix0 = ix[None, :]
        ix1 = (ix + 1)[None, :]

        out = grid_u8.copy()
        chunk_h = 270
        for r_start in range(0, h, chunk_h):
            r_end = min(h, r_start + chunk_h)
            iy_c = iy[r_start:r_end]
            dy_c = dy[r_start:r_end]
            iy0 = iy_c[:, None]
            iy1 = (iy_c + 1)[:, None]
            ratio_c = (
                ratio_4k[iy0, ix0] * (1.0 - dy_c) * (1.0 - dx)
                + ratio_4k[iy0, ix1] * (1.0 - dy_c) * dx
                + ratio_4k[iy1, ix0] * dy_c * (1.0 - dx)
                + ratio_4k[iy1, ix1] * dy_c * dx
            )
            chunk_u8 = out[r_start:r_end]
            active_c = chunk_u8 >= 84
            if np.any(active_c):
                adj = 79.0 + (chunk_u8.astype(np.float32) - 79.0) * ratio_c
                adj_r = np.round(adj)
                out[r_start:r_end] = np.where(
                    active_c & (adj_r >= 84.0),
                    np.clip(adj_r, 0, 254),
                    0,
                ).astype(np.uint8)
        return out

    def _warp_and_blend_mrms_hrrr_sync(
        self,
        live_grid: np.ndarray,
        step_idx: int,
        hrrr_1km: Optional[np.ndarray],
        w_hrrr: float,
    ) -> np.ndarray:
        """
        Warps `live_grid` along the RK2 curved optical-flow field at `step_idx` (with STEPS
        scale-dependent spectral damping when enabled) and smoothly cross-fades into `hrrr_1km`
        with weight `w_hrrr` (0..1).
        """
        src_grid = (
            self._apply_steps_spectral_cascade(live_grid, float(step_idx * 15))
            if (settings.zus_accuracy_v3 and settings.zus_accuracy_v2 and scipy_fft is not None)
            else live_grid
        )
        if step_idx in self._cum_drow_fields and step_idx in self._cum_dcol_fields:
            cum_dr = self._cum_drow_fields[step_idx]
            cum_dc = self._cum_dcol_fields[step_idx]
            th, tw = cum_dr.shape
            fy = np.linspace(0.0, th - 1.001, self.GRID_H, dtype=np.float32)
            fx = np.linspace(0.0, tw - 1.001, self.GRID_W, dtype=np.float32)
            iy = fy.astype(np.int32)
            ix = fx.astype(np.int32)
            dy = (fy - iy)
            dx = (fx - ix)

            if not settings.zus_accuracy_v2:
                iy0, iy1 = iy[:, None], (iy + 1)[:, None]
                ix0, ix1 = ix[None, :], (ix + 1)[None, :]
                dy2, dx2 = dy[:, None], dx[None, :]
                drow_2d = (
                    cum_dr[iy0, ix0] * (1.0 - dy2) * (1.0 - dx2)
                    + cum_dr[iy0, ix1] * (1.0 - dy2) * dx2
                    + cum_dr[iy1, ix0] * dy2 * (1.0 - dx2)
                    + cum_dr[iy1, ix1] * dy2 * dx2
                )
                dcol_2d = (
                    cum_dc[iy0, ix0] * (1.0 - dy2) * (1.0 - dx2)
                    + cum_dc[iy0, ix1] * (1.0 - dy2) * dx2
                    + cum_dc[iy1, ix0] * dy2 * (1.0 - dx2)
                    + cum_dc[iy1, ix1] * dy2 * dx2
                )
                rows_2d = np.round(np.arange(self.GRID_H, dtype=np.float32)[:, None] - drow_2d).astype(np.int32)
                cols_2d = np.round(np.arange(self.GRID_W, dtype=np.float32)[None, :] - dcol_2d).astype(np.int32)
                valid = (rows_2d >= 0) & (rows_2d < self.GRID_H) & (cols_2d >= 0) & (cols_2d < self.GRID_W)
                adv_mrms = src_grid[
                    np.clip(rows_2d, 0, self.GRID_H - 1),
                    np.clip(cols_2d, 0, self.GRID_W - 1),
                ].copy()
                adv_mrms[~valid] = 0
                if hrrr_1km is None or w_hrrr <= 0.0:
                    return adv_mrms
                m_f = np.where(adv_mrms > 0, adv_mrms.astype(np.float32), 80.0)
                h_f = np.where(hrrr_1km > 0, hrrr_1km.astype(np.float32), 80.0)
                mix = (1.0 - w_hrrr) * m_f + w_hrrr * h_f
                return np.where(mix >= 94.0, np.clip(np.round(mix), 0, 254), 0).astype(np.uint8)

            # Row-chunked vectorized bilinear warping (keeps temporary RAM <50 MB on 2700x6100 grids)
            out_grid = np.zeros((self.GRID_H, self.GRID_W), dtype=np.uint8)
            cols_base = np.arange(self.GRID_W, dtype=np.float32)[None, :]
            ix0, ix1 = ix[None, :], (ix + 1)[None, :]
            dx2 = dx[None, :]
            chunk_h = 270
            for r_start in range(0, self.GRID_H, chunk_h):
                r_end = min(self.GRID_H, r_start + chunk_h)
                iy_c = iy[r_start:r_end]
                dy_c = dy[r_start:r_end, None]
                iy0, iy1 = iy_c[:, None], (iy_c + 1)[:, None]

                drow_c = (
                    cum_dr[iy0, ix0] * (1.0 - dy_c) * (1.0 - dx2)
                    + cum_dr[iy0, ix1] * (1.0 - dy_c) * dx2
                    + cum_dr[iy1, ix0] * dy_c * (1.0 - dx2)
                    + cum_dr[iy1, ix1] * dy_c * dx2
                )
                dcol_c = (
                    cum_dc[iy0, ix0] * (1.0 - dy_c) * (1.0 - dx2)
                    + cum_dc[iy0, ix1] * (1.0 - dy_c) * dx2
                    + cum_dc[iy1, ix0] * dy_c * (1.0 - dx2)
                    + cum_dc[iy1, ix1] * dy_c * dx2
                )
                f_rows = np.arange(r_start, r_end, dtype=np.float32)[:, None] - drow_c
                f_cols = cols_base - dcol_c
                valid = (
                    (f_rows >= 0.0)
                    & (f_rows <= self.GRID_H - 1.0)
                    & (f_cols >= 0.0)
                    & (f_cols <= self.GRID_W - 1.0)
                )
                fr_cl = np.clip(f_rows, 0.0, self.GRID_H - 1.001)
                fc_cl = np.clip(f_cols, 0.0, self.GRID_W - 1.001)
                r0 = fr_cl.astype(np.int32)
                c0 = fc_cl.astype(np.int32)
                r1 = np.minimum(r0 + 1, self.GRID_H - 1)
                c1 = np.minimum(c0 + 1, self.GRID_W - 1)
                w_r = fr_cl - r0
                w_c = fc_cl - c0

                def _b_val(raw_u8: np.ndarray) -> np.ndarray:
                    return np.where(raw_u8 > 0, raw_u8.astype(np.float32), 79.0)

                adv_f = (
                    _b_val(src_grid[r0, c0]) * (1.0 - w_r) * (1.0 - w_c)
                    + _b_val(src_grid[r0, c1]) * (1.0 - w_r) * w_c
                    + _b_val(src_grid[r1, c0]) * w_r * (1.0 - w_c)
                    + _b_val(src_grid[r1, c1]) * w_r * w_c
                )
                adv_f = np.where(valid & (adv_f >= 94.0), adv_f, 79.0)
                if hrrr_1km is not None and w_hrrr > 0.0:
                    h_chunk = hrrr_1km[r_start:r_end]
                    h_f = np.where(h_chunk > 0, h_chunk.astype(np.float32), 79.0)
                    mix_c = (1.0 - w_hrrr) * adv_f + w_hrrr * h_f
                    out_grid[r_start:r_end] = np.where(
                        mix_c >= 94.0, np.clip(np.round(mix_c), 0, 254), 0
                    ).astype(np.uint8)
                else:
                    out_grid[r_start:r_end] = np.where(
                        adv_f >= 94.0, np.clip(np.round(adv_f), 0, 254), 0
                    ).astype(np.uint8)
            return out_grid
        else:
            adv_mrms = self._advect_grid(
                src_grid,
                self._global_motion_drow_15m * step_idx,
                self._global_motion_dcol_15m * step_idx,
                decay_indices=step_idx,
            )

        if hrrr_1km is None or w_hrrr <= 0.0:
            return adv_mrms

        m_f = np.where(adv_mrms > 0, adv_mrms.astype(np.float32), 80.0)
        h_f = np.where(hrrr_1km > 0, hrrr_1km.astype(np.float32), 80.0)
        mix = (1.0 - w_hrrr) * m_f + w_hrrr * h_f
        return np.where(mix >= 94.0, np.clip(np.round(mix), 0, 254), 0).astype(np.uint8)

    @staticmethod
    def _zncc_block_motion_15m(
        sub1: np.ndarray,
        sub2: np.ndarray,
        step_km: float,
        minutes_apart: float,
        fallback_drow: int,
        fallback_dcol: int,
        min_active_pixels: int = 20,
    ) -> Tuple[int, int]:
        """
        Estimates 15-minute storm displacement (drow_1km, dcol_1km) between `sub1` (older)
        and `sub2` (newer) using Zero-Mean Normalized Cross-Correlation (ZNCC) on the
        high-pass spatial reflectivity gradient so flat stratiform shields never bias
        the motion vector toward zero shift.
        Enforces a realistic synoptic propagation speed of 30..80 km/h (7.5..20 km per 15m).
        """
        if minutes_apart <= 0 or sub1.shape != sub2.shape:
            return (fallback_drow, fallback_dcol)

        active1 = sub1 >= 80
        active2 = sub2 >= 80
        if int(active1.sum()) < min_active_pixels or int(active2.sum()) < min_active_pixels:
            return (fallback_drow, fallback_dcol)

        # Continuous reflectivity above threshold (0..110)
        f1 = np.clip(sub1.astype(np.float32) - 78.0, 0.0, 110.0)
        f2 = np.clip(sub2.astype(np.float32) - 78.0, 0.0, 110.0)

        # Subtract 5x5 local mean (high-pass edge/core filter) so interior plateaus don't dominate
        p1 = np.pad(f1, 2, mode="edge")
        p2 = np.pad(f2, 2, mode="edge")
        smooth1 = (
            p1[:-4, :-4] + p1[:-4, 2:-2] + p1[:-4, 4:]
            + p1[2:-2, :-4] + p1[2:-2, 2:-2] * 2.0 + p1[2:-2, 4:]
            + p1[4:, :-4] + p1[4:, 2:-2] + p1[4:, 4:]
        ) / 10.0
        smooth2 = (
            p2[:-4, :-4] + p2[:-4, 2:-2] + p2[:-4, 4:]
            + p2[2:-2, :-4] + p2[2:-2, 2:-2] * 2.0 + p2[2:-2, 4:]
            + p2[4:, :-4] + p2[4:, 2:-2] + p2[4:, 4:]
        ) / 10.0

        hp1 = np.maximum(0.0, f1 - smooth1 * 0.72)
        hp2 = np.maximum(0.0, f2 - smooth2 * 0.72)

        h, w = hp1.shape
        scale_to_15m = 15.0 / max(5.0, minutes_apart)

        # Search candidate shifts whose 15-minute equivalent speed is 0..25 km / 15m (0..100 km/h)
        # in all 360° directions so cyclonic pivots and westward wrap-around bands are accurately tracked
        max_shift = max(5, int(round(25.0 / (step_km * scale_to_15m))) + 1)
        max_shift = min(max_shift, min(h, w) // 3)

        best_score = -1.0
        best_drow_15m = fallback_drow
        best_dcol_15m = fallback_dcol

        for dr in range(-max_shift, max_shift + 1):
            for dc in range(-max_shift, max_shift + 1):
                drow_15m_flt = dr * step_km * scale_to_15m
                dcol_15m_flt = dc * step_km * scale_to_15m
                dist_15m_km = math.hypot(drow_15m_flt, dcol_15m_flt)
                if dist_15m_km > 25.0:
                    continue

                r1_s = max(0, -dr)
                r1_e = min(h, h - dr)
                c1_s = max(0, -dc)
                c1_e = min(w, w - dc)
                if (r1_e - r1_s) < 12 or (c1_e - c1_s) < 12:
                    continue

                patch1 = hp1[r1_s:r1_e, c1_s:c1_e]
                patch2 = hp2[r1_s + dr : r1_e + dr, c1_s + dc : c1_e + dc]

                n1 = float(np.sqrt((patch1 * patch1).sum()))
                n2 = float(np.sqrt((patch2 * patch2).sum()))
                if n1 < 15.0 or n2 < 15.0:
                    continue

                score = float((patch1 * patch2).sum()) / (n1 * n2 + 1e-5)

                if score > best_score:
                    best_score = score
                    best_drow_15m = int(round(drow_15m_flt))
                    best_dcol_15m = int(round(dcol_15m_flt))

        if best_score < 0.12:
            return (fallback_drow, fallback_dcol)
        return (best_drow_15m, best_dcol_15m)

    def _estimate_regional_motion_15m(
        self, row: int, col: int
    ) -> Tuple[int, int]:
        """
        Estimates local/regional storm displacement (d_row, d_col) per 15 minutes
        Around (row, col). Uses precomputed smoothed 2D regional velocity field when available,
        or computes high-pass ZNCC over a ±140km window between the -30m/-45m frame and LIVE.
        """
        if (
            self._motion_field_drow_15m is not None
            and self._motion_field_dcol_15m is not None
        ):
            fh, fw = self._motion_field_drow_15m.shape
            fy = np.clip((row / max(1, self.GRID_H - 1)) * (fh - 1), 0.0, fh - 1.001)
            fx = np.clip((col / max(1, self.GRID_W - 1)) * (fw - 1), 0.0, fw - 1.001)
            iy = int(fy)
            ix = int(fx)
            dy = fy - iy
            dx = fx - ix
            dr_val = (
                self._motion_field_drow_15m[iy, ix] * (1 - dy) * (1 - dx)
                + self._motion_field_drow_15m[iy, ix + 1] * (1 - dy) * dx
                + self._motion_field_drow_15m[iy + 1, ix] * dy * (1 - dx)
                + self._motion_field_drow_15m[iy + 1, ix + 1] * dy * dx
            )
            dc_val = (
                self._motion_field_dcol_15m[iy, ix] * (1 - dy) * (1 - dx)
                + self._motion_field_dcol_15m[iy, ix + 1] * (1 - dy) * dx
                + self._motion_field_dcol_15m[iy + 1, ix] * dy * (1 - dx)
                + self._motion_field_dcol_15m[iy + 1, ix + 1] * dy * dx
            )
            return (int(round(float(dr_val))), int(round(float(dc_val))))

        past_frames = [f for f in self._frames.values() if not f.is_future]
        if len(past_frames) < 2:
            return (self._global_motion_drow_15m, self._global_motion_dcol_15m)

        live_f = past_frames[-1]
        # Prefer -30m frame (past_frames[1]) for a clean 30-minute baseline
        ref_f = past_frames[1] if len(past_frames) >= 4 else past_frames[0]
        minutes_apart = max(5.0, (live_f.dt - ref_f.dt).total_seconds() / 60.0)

        rad = 140
        r0, r1 = max(0, row - rad), min(self.GRID_H, row + rad)
        c0, c1 = max(0, col - rad), min(self.GRID_W, col + rad)
        if (r1 - r0) < 60 or (c1 - c0) < 60:
            return (self._global_motion_drow_15m, self._global_motion_dcol_15m)

        sub1 = ref_f.grid[r0:r1:2, c0:c1:2]
        sub2 = live_f.grid[r0:r1:2, c0:c1:2]
        return self._zncc_block_motion_15m(
            sub1,
            sub2,
            step_km=2.0,
            minutes_apart=minutes_apart,
            fallback_drow=self._global_motion_drow_15m,
            fallback_dcol=self._global_motion_dcol_15m,
            min_active_pixels=18,
        )

    @classmethod
    def _estimate_motion_vector_15m(
        cls, older_grid: np.ndarray, newer_grid: np.ndarray, minutes_apart: float
    ) -> Tuple[int, int]:
        """
        Estimates dominant CONUS storm displacement (d_row, d_col) per 15 minutes
        using 4km high-pass ZNCC across active precipitation bands.
        """
        sub1 = older_grid[::4, ::4]
        sub2 = newer_grid[::4, ::4]
        return cls._zncc_block_motion_15m(
            sub1,
            sub2,
            step_km=4.0,
            minutes_apart=minutes_apart,
            fallback_drow=3,
            fallback_dcol=11,
            min_active_pixels=50,
        )

    @staticmethod
    def _compute_mesoscale_flow_grid(
        g1: np.ndarray,
        g2: np.ndarray,
        minutes_apart: float,
        step_dec: int = 4,
        grid_step_km: float = 1.0,
        fh: int = 55,
        fw: int = 123,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes a high-resolution (55, 123) mesoscale storm velocity field (~50km spacing across CONUS)
        using vectorized exact-overlap ZNCC across active precipitation patches with zero speed clamp
        and zero directional bias, followed by confidence-weighted spatial diffusion so cyclonic
        vortices, stationary pivots, and wrap-around bands are preserved with full fidelity.
        """
        s1 = np.clip(g1[::step_dec, ::step_dec].astype(np.float32) - 78.0, 0.0, 110.0)
        s2 = np.clip(g2[::step_dec, ::step_dec].astype(np.float32) - 78.0, 0.0, 110.0)
        H, W = s1.shape
        eff_km = float(step_dec) * grid_step_km
        rad = max(10, int(round(76.0 / eff_km)))
        r_cs = np.round(np.linspace(rad, H - rad - 1, fh)).astype(np.int32)
        c_cs = np.round(np.linspace(rad, W - rad - 1, fw)).astype(np.int32)

        patches1, patches2, coords = [], [], []
        for iy, rc in enumerate(r_cs):
            for ix, cc in enumerate(c_cs):
                p1 = s1[rc - rad : rc + rad, cc - rad : cc + rad]
                p2 = s2[rc - rad : rc + rad, cc - rad : cc + rad]
                if (p1 > 2.0).sum() >= 12 and (p2 > 2.0).sum() >= 12:
                    patches1.append(p1 - p1.mean())
                    patches2.append(p2 - p2.mean())
                    coords.append((iy, ix))

        drow_15m = np.zeros((fh, fw), dtype=np.float32)
        dcol_15m = np.zeros((fh, fw), dtype=np.float32)
        conf = np.zeros((fh, fw), dtype=np.float32)

        if patches1:
            P1 = np.stack(patches1, axis=0)
            P2 = np.stack(patches2, axis=0)
            N, ph, pw = P1.shape
            scale_15m = (15.0 / max(5.0, minutes_apart)) * eff_km
            if settings.zus_accuracy_v2:
                max_sh = min(22, max(4, int(math.ceil(30.0 / max(0.25, scale_15m)))))
                max_vec = 30.0
            else:
                max_sh = min(10, max(4, int(round(24.0 / scale_15m))))
                max_vec = 25.0

            best_sc = np.full(N, -1.0, dtype=np.float32)
            best_r = np.zeros(N, dtype=np.float32)
            best_c = np.zeros(N, dtype=np.float32)
            best_dr_px = np.zeros(N, dtype=np.int32)
            best_dc_px = np.zeros(N, dtype=np.int32)

            coarse_step = 2 if (settings.zus_accuracy_v2 and max_sh > 10) else 1
            for dr in range(-max_sh, max_sh + 1, coarse_step):
                for dc in range(-max_sh, max_sh + 1, coarse_step):
                    if math.hypot(dr * scale_15m, dc * scale_15m) > max_vec:
                        continue
                    r1s, r1e = max(0, -dr), min(ph, ph - dr)
                    c1s, c1e = max(0, -dc), min(pw, pw - dc)
                    if r1e <= r1s or c1e <= c1s:
                        continue
                    sub1 = P1[:, r1s:r1e, c1s:c1e]
                    sub2 = P2[:, r1s + dr : r1e + dr, c1s + dc : c1e + dc]
                    if settings.zus_accuracy_v2:
                        sub1 = sub1 - sub1.mean(axis=(1, 2), keepdims=True)
                        sub2 = sub2 - sub2.mean(axis=(1, 2), keepdims=True)
                    e1 = (sub1 * sub1).sum(axis=(1, 2))
                    e2 = (sub2 * sub2).sum(axis=(1, 2))
                    cross = (sub1 * sub2).sum(axis=(1, 2))
                    denom = np.sqrt(e1 * e2) + 1e-5
                    sc = np.where((e1 > 30.0) & (e2 > 30.0), cross / denom, -1.0)
                    better = sc > best_sc
                    best_sc = np.where(better, sc, best_sc)
                    best_r = np.where(better, dr * scale_15m, best_r)
                    best_c = np.where(better, dc * scale_15m, best_c)
                    best_dr_px = np.where(better, dr, best_dr_px)
                    best_dc_px = np.where(better, dc, best_dc_px)

            if coarse_step == 2:
                # Stage 2 fine refinement around coarse winners grouped by (dr, dc)
                fine_groups: Dict[Tuple[int, int], List[int]] = {}
                for k in range(N):
                    if best_sc[k] < 0.05:
                        continue
                    cr_0, cc_0 = int(best_dr_px[k]), int(best_dc_px[k])
                    for off_r in (-1, 0, 1):
                        for off_c in (-1, 0, 1):
                            if off_r == 0 and off_c == 0:
                                continue
                            dr_f = cr_0 + off_r
                            dc_f = cc_0 + off_c
                            if abs(dr_f) > max_sh or abs(dc_f) > max_sh:
                                continue
                            if math.hypot(dr_f * scale_15m, dc_f * scale_15m) > max_vec:
                                continue
                            fine_groups.setdefault((dr_f, dc_f), []).append(k)
                for (dr_f, dc_f), k_list in fine_groups.items():
                    r1s, r1e = max(0, -dr_f), min(ph, ph - dr_f)
                    c1s, c1e = max(0, -dc_f), min(pw, pw - dc_f)
                    if r1e <= r1s or c1e <= c1s:
                        continue
                    k_idx = np.array(k_list, dtype=np.int32)
                    sub1 = P1[k_idx, r1s:r1e, c1s:c1e]
                    sub2 = P2[k_idx, r1s + dr_f : r1e + dr_f, c1s + dc_f : c1e + dc_f]
                    if settings.zus_accuracy_v2:
                        sub1 = sub1 - sub1.mean(axis=(1, 2), keepdims=True)
                        sub2 = sub2 - sub2.mean(axis=(1, 2), keepdims=True)
                    e1 = (sub1 * sub1).sum(axis=(1, 2))
                    e2 = (sub2 * sub2).sum(axis=(1, 2))
                    cross = (sub1 * sub2).sum(axis=(1, 2))
                    denom = np.sqrt(e1 * e2) + 1e-5
                    sc = np.where((e1 > 30.0) & (e2 > 30.0), cross / denom, -1.0)
                    for j, k_val in enumerate(k_list):
                        if sc[j] > best_sc[k_val]:
                            best_sc[k_val] = float(sc[j])
                            best_r[k_val] = float(dr_f * scale_15m)
                            best_c[k_val] = float(dc_f * scale_15m)

            for k, (iy, ix) in enumerate(coords):
                if best_sc[k] >= 0.15:
                    drow_15m[iy, ix] = float(best_r[k])
                    dcol_15m[iy, ix] = float(best_c[k])
                    conf[iy, ix] = float(best_sc[k])

        return DopplerRadarService._diffuse_flow_field(drow_15m, dcol_15m, conf, passes=7)

    @staticmethod
    def _diffuse_flow_field(
        drow_15m: np.ndarray,
        dcol_15m: np.ndarray,
        conf: np.ndarray,
        passes: int = 7,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Confidence-weighted 3x3 Gaussian spatial diffusion over (fh, fw) velocity grids."""
        w = np.maximum(conf, 1e-4)
        wr = drow_15m * w
        wc = dcol_15m * w
        keep = np.clip(conf * 1.35, 0.0, 0.82)
        for _ in range(passes):
            pw_pad = np.pad(w, 1, mode="edge")
            pr_pad = np.pad(wr, 1, mode="edge")
            pc_pad = np.pad(wc, 1, mode="edge")
            w_nbr = (
                pw_pad[:-2, :-2] + pw_pad[:-2, 1:-1] * 2.0 + pw_pad[:-2, 2:]
                + pw_pad[1:-1, :-2] * 2.0 + pw_pad[1:-1, 1:-1] * 4.0 + pw_pad[1:-1, 2:] * 2.0
                + pw_pad[2:, :-2] + pw_pad[2:, 1:-1] * 2.0 + pw_pad[2:, 2:]
            ) / 16.0
            wr_nbr = (
                pr_pad[:-2, :-2] + pr_pad[:-2, 1:-1] * 2.0 + pr_pad[:-2, 2:]
                + pr_pad[1:-1, :-2] * 2.0 + pr_pad[1:-1, 1:-1] * 4.0 + pr_pad[1:-1, 2:] * 2.0
                + pr_pad[2:, :-2] + pr_pad[2:, 1:-1] * 2.0 + pr_pad[2:, 2:]
            ) / 16.0
            wc_nbr = (
                pc_pad[:-2, :-2] + pc_pad[:-2, 1:-1] * 2.0 + pc_pad[:-2, 2:]
                + pc_pad[1:-1, :-2] * 2.0 + pc_pad[1:-1, 1:-1] * 4.0 + pc_pad[1:-1, 2:] * 2.0
                + pc_pad[2:, :-2] + pc_pad[2:, 1:-1] * 2.0 + pc_pad[2:, 2:]
            ) / 16.0
            wr = keep * (drow_15m * w) + (1.0 - keep) * wr_nbr
            wc = keep * (dcol_15m * w) + (1.0 - keep) * wc_nbr
            w = keep * w + (1.0 - keep) * np.maximum(w_nbr, 1e-4)

        smooth_dr = (wr / np.maximum(w, 1e-4)).astype(np.float32)
        smooth_dc = (wc / np.maximum(w, 1e-4)).astype(np.float32)
        return (smooth_dr, smooth_dc, conf)

    @classmethod
    def _compute_farneback_flow_grid(
        cls,
        g1: np.ndarray,
        g2: np.ndarray,
        minutes_apart: float,
        step_dec: int = 5,
        grid_step_km: float = 1.0,
        fh: int = 55,
        fw: int = 123,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Multi-scale pyramidal Farneback dense optical flow (cv2.calcOpticalFlowFarneback)
        downsampled 5x onto (540, 1220) float32 with <88 clutter masked, velocity magnitude
        clamped to <=33.75 master units/15m (~135 km/h), and diffused onto (55, 123).
        """
        if cv2 is None or minutes_apart <= 0.0 or g1.shape != g2.shape:
            z = np.zeros((fh, fw), dtype=np.float32)
            return (z, z.copy(), z.copy())

        sub1 = g1[::step_dec, ::step_dec]
        sub2 = g2[::step_dec, ::step_dec]
        s1 = np.where(sub1 >= 88, np.clip(sub1.astype(np.float32) - 78.0, 0.0, 120.0), 0.0)
        s2 = np.where(sub2 >= 88, np.clip(sub2.astype(np.float32) - 78.0, 0.0, 120.0), 0.0)
        if float(s1.max()) < 4.0 or float(s2.max()) < 4.0:
            z = np.zeros((fh, fw), dtype=np.float32)
            return (z, z.copy(), z.copy())

        f1 = cv2.GaussianBlur(s1, (5, 5), 1.1)
        f2 = cv2.GaussianBlur(s2, (5, 5), 1.1)
        flow = cv2.calcOpticalFlowFarneback(
            f1,
            f2,
            None,
            pyr_scale=0.5,
            levels=4,
            winsize=15,
            iterations=3,
            poly_n=7,
            poly_sigma=1.5,
            flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN,
        )

        scale_15m = (15.0 / max(5.0, minutes_apart)) * float(step_dec) * float(grid_step_km)
        raw_dc = flow[..., 0].astype(np.float32) * scale_15m
        raw_dr = flow[..., 1].astype(np.float32) * scale_15m
        mag = np.hypot(raw_dr, raw_dc)
        clip_scale = np.where(mag > 33.75, 33.75 / np.maximum(mag, 1e-6), 1.0)
        raw_dr *= clip_scale
        raw_dc *= clip_scale

        active = np.where((s1 > 0.0) | (s2 > 0.0), np.maximum(s1, s2), 0.0).astype(np.float32)
        w_cell = cv2.resize(active, (fw, fh), interpolation=cv2.INTER_AREA)
        dr_sum = cv2.resize(raw_dr * active, (fw, fh), interpolation=cv2.INTER_AREA)
        dc_sum = cv2.resize(raw_dc * active, (fw, fh), interpolation=cv2.INTER_AREA)

        valid_c = w_cell > 0.5
        drow_15m = np.where(valid_c, dr_sum / np.maximum(w_cell, 1e-4), 0.0).astype(np.float32)
        dcol_15m = np.where(valid_c, dc_sum / np.maximum(w_cell, 1e-4), 0.0).astype(np.float32)
        conf = np.where(valid_c, np.clip(w_cell / 25.0, 0.25, 0.92), 0.0).astype(np.float32)
        return DopplerRadarService._diffuse_flow_field(drow_15m, dcol_15m, conf, passes=7)

    def _build_curved_trajectories_sync(
        self,
        past_frames: List[DopplerGridFrame],
        hrrr_grids: Dict[int, np.ndarray],
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        Dict[int, np.ndarray],
        Dict[int, np.ndarray],
        Dict[int, np.ndarray],
    ]:
        """
        Combines dual-baseline observed NEXRAD/MRMS optical flow (-45m/LIVE and -30m/LIVE,
        using Pyramidal Farneback + ZNCC peak tracking when v3 & OpenCV are available) with
        NOAA HRRR 15-minute Subhourly Forecast reflectivity velocity & intensity evolution, and
        integrates 16-step RK2 curved backward trajectories across CONUS on a (110, 245) grid
        for each of the 8 future frames (+15m .. +2h).
        """
        fh, fw = 55, 123
        live_f = past_frames[-1]
        ref_a = past_frames[0]
        ref_b = past_frames[1] if len(past_frames) >= 4 else past_frames[0]

        mins_a = max(5.0, (live_f.dt - ref_a.dt).total_seconds() / 60.0)
        mins_b = max(5.0, (live_f.dt - ref_b.dt).total_seconds() / 60.0)

        dr_a, dc_a, conf_a = self._compute_mesoscale_flow_grid(ref_a.grid, live_f.grid, mins_a, step_dec=4, grid_step_km=1.0, fh=fh, fw=fw)
        if ref_b is not ref_a:
            dr_b, dc_b, conf_b = self._compute_mesoscale_flow_grid(ref_b.grid, live_f.grid, mins_b, step_dec=4, grid_step_km=1.0, fh=fh, fw=fw)
            obs_dr = (0.45 * dr_a + 0.55 * dr_b).astype(np.float32)
            obs_dc = (0.45 * dc_a + 0.55 * dc_b).astype(np.float32)
            obs_conf = np.maximum(conf_a, conf_b)
        else:
            obs_dr, obs_dc, obs_conf = dr_a, dc_a, conf_a

        if settings.zus_accuracy_v3 and settings.zus_accuracy_v2 and cv2 is not None:
            fb_dr_a, fb_dc_a, fb_conf_a = self._compute_farneback_flow_grid(
                ref_a.grid, live_f.grid, mins_a, step_dec=5, grid_step_km=1.0, fh=fh, fw=fw
            )
            if ref_b is not ref_a:
                fb_dr_b, fb_dc_b, fb_conf_b = self._compute_farneback_flow_grid(
                    ref_b.grid, live_f.grid, mins_b, step_dec=5, grid_step_km=1.0, fh=fh, fw=fw
                )
                fb_dr = (0.45 * fb_dr_a + 0.55 * fb_dr_b).astype(np.float32)
                fb_dc = (0.45 * fb_dc_a + 0.55 * fb_dc_b).astype(np.float32)
                fb_conf = np.maximum(fb_conf_a, fb_conf_b)
            else:
                fb_dr, fb_dc, fb_conf = fb_dr_a, fb_dc_a, fb_conf_a

            # Blend dense multi-scale Farneback with ZNCC peak tracking (protect sharp isolated blobs)
            w_zncc = np.where(obs_conf >= 0.85, 0.80, np.where(fb_conf > 0.0, 0.35, 1.0))
            w_fb = np.where(fb_conf > 0.0, 1.0 - w_zncc, 0.0)
            w_tot = np.maximum(w_zncc + w_fb, 1e-4)
            blend_dr = ((w_zncc * obs_dr + w_fb * fb_dr) / w_tot).astype(np.float32)
            blend_dc = ((w_zncc * obs_dc + w_fb * fb_dc) / w_tot).astype(np.float32)
            comb_conf = np.maximum(obs_conf, fb_conf).astype(np.float32)
            obs_dr, obs_dc, obs_conf = self._diffuse_flow_field(blend_dr, blend_dc, comb_conf, passes=4)
            self._active_flow_engine = "farneback_steps_v3"
        else:
            self._active_flow_engine = "zncc_rk2_v2"

        # Compute NOAA HRRR forecast flow fields for 0..+30/+60m and +60m..+90/+120m when available
        def _pad_hrrr_to_conus(h_grid: np.ndarray) -> np.ndarray:
            # HRRR spans 50.0..23.2°N (1340 rows at 0.02°); pad 10 bottom rows so it aligns with 50.0..23.0°N MRMS
            if (settings.zus_accuracy_v3 or settings.zus_accuracy_v2) and h_grid.shape[0] == 1340:
                return np.pad(h_grid, ((0, 10), (0, 0)), mode="constant", constant_values=0)
            return h_grid

        hrrr_dr_1, hrrr_dc_1, hrrr_conf_1 = obs_dr, obs_dc, np.zeros_like(obs_conf)
        hrrr_dr_2, hrrr_dc_2, hrrr_conf_2 = obs_dr, obs_dc, np.zeros_like(obs_conf)
        if settings.zus_accuracy_v2 and 0 in hrrr_grids and 30 in hrrr_grids:
            hrrr_dr_1, hrrr_dc_1, hrrr_conf_1 = self._compute_mesoscale_flow_grid(
                _pad_hrrr_to_conus(hrrr_grids[0]),
                _pad_hrrr_to_conus(hrrr_grids[30]),
                30.0,
                step_dec=2,
                grid_step_km=2.0,
                fh=fh,
                fw=fw,
            )
        elif 0 in hrrr_grids and 60 in hrrr_grids:
            hrrr_dr_1, hrrr_dc_1, hrrr_conf_1 = self._compute_mesoscale_flow_grid(
                _pad_hrrr_to_conus(hrrr_grids[0]),
                _pad_hrrr_to_conus(hrrr_grids[60]),
                60.0,
                step_dec=2,
                grid_step_km=2.0,
                fh=fh,
                fw=fw,
            )
        if settings.zus_accuracy_v2 and 60 in hrrr_grids and 90 in hrrr_grids:
            hrrr_dr_2, hrrr_dc_2, hrrr_conf_2 = self._compute_mesoscale_flow_grid(
                _pad_hrrr_to_conus(hrrr_grids[60]),
                _pad_hrrr_to_conus(hrrr_grids[90]),
                30.0,
                step_dec=2,
                grid_step_km=2.0,
                fh=fh,
                fw=fw,
            )
        elif 60 in hrrr_grids and 120 in hrrr_grids:
            hrrr_dr_2, hrrr_dc_2, hrrr_conf_2 = self._compute_mesoscale_flow_grid(
                _pad_hrrr_to_conus(hrrr_grids[60]),
                _pad_hrrr_to_conus(hrrr_grids[120]),
                60.0,
                step_dec=2,
                grid_step_km=2.0,
                fh=fh,
                fw=fw,
            )
        elif (0 in hrrr_grids and 30 in hrrr_grids) or (0 in hrrr_grids and 60 in hrrr_grids):
            hrrr_dr_2, hrrr_dc_2, hrrr_conf_2 = hrrr_dr_1, hrrr_dc_1, hrrr_conf_1

        lats_row = self.LAT_MAX - (np.arange(fh, dtype=np.float32) / (fh - 1)) * (self.LAT_MAX - self.LAT_MIN)
        cos_lats = np.clip(np.cos(np.radians(lats_row)), 0.55, 0.95)[:, None]

        # Build time-indexed velocity fields V(step) for step = 1..8 (in 0.01-deg grid units per 15m)
        v_dr_steps: Dict[int, np.ndarray] = {}
        v_dc_steps: Dict[int, np.ndarray] = {}
        for step in range(1, 9):
            if step <= 4:
                # Ramp HRRR guidance weight from 0.15 at +15m to 0.45 at +60m where HRRR has active signal
                w_h = (0.10 + 0.085 * step) * np.clip(hrrr_conf_1 * 2.2, 0.0, 1.0)
                dr_s = (1.0 - w_h) * obs_dr + w_h * hrrr_dr_1
                dc_s = (1.0 - w_h) * obs_dc + w_h * hrrr_dc_1
            else:
                # Ramp HRRR guidance weight from 0.50 at +75m to 0.70 at +120m
                w_h = (0.45 + 0.06 * (step - 4)) * np.clip(hrrr_conf_2 * 2.2, 0.0, 1.0)
                dr_s = (1.0 - w_h) * obs_dr + w_h * hrrr_dr_2
                dc_s = (1.0 - w_h) * obs_dc + w_h * hrrr_dc_2
            v_dr_steps[step] = dr_s.astype(np.float32)
            # _compute_mesoscale_flow_grid already outputs 0.01-deg master grid columns per 15m
            v_dc_steps[step] = dc_s.astype(np.float32) if settings.zus_accuracy_v2 else (dc_s / cos_lats).astype(np.float32)

        obs_dc_deg = obs_dc.astype(np.float32) if settings.zus_accuracy_v2 else (obs_dc / cos_lats).astype(np.float32)

        # Helper to bilinearly sample a (fh, fw) velocity grid at arbitrary (r_grid, c_grid) coordinates
        def _sample_v(v_r_grid: np.ndarray, v_c_grid: np.ndarray, r_pts: np.ndarray, c_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            fy = np.clip((r_pts / (self.GRID_H - 1)) * (fh - 1), 0.0, fh - 1.001)
            fx = np.clip((c_pts / (self.GRID_W - 1)) * (fw - 1), 0.0, fw - 1.001)
            iy = fy.astype(np.int32)
            ix = fx.astype(np.int32)
            dy = fy - iy
            dx = fx - ix
            vr = (
                v_r_grid[iy, ix] * (1.0 - dy) * (1.0 - dx)
                + v_r_grid[iy, ix + 1] * (1.0 - dy) * dx
                + v_r_grid[iy + 1, ix] * dy * (1.0 - dx)
                + v_r_grid[iy + 1, ix + 1] * dy * dx
            )
            vc = (
                v_c_grid[iy, ix] * (1.0 - dy) * (1.0 - dx)
                + v_c_grid[iy, ix + 1] * (1.0 - dy) * dx
                + v_c_grid[iy + 1, ix] * dy * (1.0 - dx)
                + v_c_grid[iy + 1, ix + 1] * dy * dx
            )
            return vr, vc

        # Integrate curved backward trajectories on a (110, 245) grid (~25km spacing) across CONUS using RK2
        th, tw = 110, 245
        base_r = np.linspace(0.0, float(self.GRID_H - 1), th, dtype=np.float32)[:, None]
        base_c = np.linspace(0.0, float(self.GRID_W - 1), tw, dtype=np.float32)[None, :]
        base_r_2d = np.broadcast_to(base_r, (th, tw)).copy()
        base_c_2d = np.broadcast_to(base_c, (th, tw)).copy()

        cum_drow: Dict[int, np.ndarray] = {}
        cum_dcol: Dict[int, np.ndarray] = {}
        hrrr_trends: Dict[int, np.ndarray] = {}

        # Pre-smooth HRRR 2km grids on (110, 245) for Lagrangian intensity trend modulation
        hrrr_coarse: Dict[int, np.ndarray] = {}
        for m_min, raw_h_grid in hrrr_grids.items():
            # Pad HRRR 1340->1350 rows to match 50.0..23.0°N CONUS grid before sampling (fixes ~22 km south stretch)
            h_grid = _pad_hrrr_to_conus(raw_h_grid)
            hr_idx = np.clip(np.round(np.linspace(0, h_grid.shape[0] - 1, th)).astype(np.int32), 0, h_grid.shape[0] - 1)
            hc_idx = np.clip(np.round(np.linspace(0, h_grid.shape[1] - 1, tw)).astype(np.int32), 0, h_grid.shape[1] - 1)
            sub_h = h_grid[np.ix_(hr_idx, hc_idx)].astype(np.float32)
            ph_pad = np.pad(sub_h, 1, mode="edge")
            hrrr_coarse[m_min] = (
                ph_pad[:-2, :-2] + ph_pad[:-2, 1:-1] * 2.0 + ph_pad[:-2, 2:]
                + ph_pad[1:-1, :-2] * 2.0 + ph_pad[1:-1, 1:-1] * 4.0 + ph_pad[1:-1, 2:] * 2.0
                + ph_pad[2:, :-2] + ph_pad[2:, 1:-1] * 2.0 + ph_pad[2:, 2:]
            ) / 16.0

        for target_step in range(1, 9):
            cur_r = base_r_2d.copy()
            cur_c = base_c_2d.copy()
            # Step backwards from t = target_step to t = 0 in half-steps (dt = 0.5 = 7.5 min) using RK2 midpoint
            for sub in range(target_step * 2, 0, -1):
                step_idx = max(1, min(8, (sub + 1) // 2))
                vr_grid = v_dr_steps[step_idx]
                vc_grid = v_dc_steps[step_idx]
                vr1, vc1 = _sample_v(vr_grid, vc_grid, cur_r, cur_c)
                mid_r = cur_r - 0.25 * vr1
                mid_c = cur_c - 0.25 * vc1
                vr2, vc2 = _sample_v(vr_grid, vc_grid, mid_r, mid_c)
                cur_r = cur_r - 0.5 * vr2
                cur_c = cur_c - 0.5 * vc2

            cum_drow[target_step] = (base_r_2d - cur_r).astype(np.float32)
            cum_dcol[target_step] = (base_c_2d - cur_c).astype(np.float32)

            # Compute subtle HRRR Lagrangian intensity trend along the parcel trajectory (clamped to [-5, +6] index units)
            fut_min = target_step * 15
            near_hrrr_min = min(hrrr_coarse.keys(), key=lambda k: abs(k - fut_min)) if hrrr_coarse else -1
            if 0 in hrrr_coarse and near_hrrr_min > 0:
                h_end = hrrr_coarse[near_hrrr_min]
                # Sample hrrr_coarse[0] at the parcel origin (cur_r, cur_c)
                oy = np.clip(np.round((cur_r / (self.GRID_H - 1)) * (th - 1)).astype(np.int32), 0, th - 1)
                ox = np.clip(np.round((cur_c / (self.GRID_W - 1)) * (tw - 1)).astype(np.int32), 0, tw - 1)
                h_start = hrrr_coarse[0][oy, ox]
                raw_diff = (h_end - h_start) * 0.35
                hrrr_trends[target_step] = np.clip(raw_diff, -5.0, 6.0).astype(np.float32)
            else:
                hrrr_trends[target_step] = np.zeros((th, tw), dtype=np.float32)

        return (obs_dr, obs_dc_deg, cum_drow, cum_dcol, hrrr_trends)

    @staticmethod
    def _advect_grid(grid: np.ndarray, drow: int, dcol: int, decay_indices: int = 2) -> np.ndarray:
        """Shifts the 1km reflectivity matrix by (drow, dcol) and applies slight intensity decay."""
        out = np.zeros_like(grid)
        h, w = grid.shape
        src_r0 = max(0, -drow)
        src_r1 = min(h, h - drow)
        src_c0 = max(0, -dcol)
        src_c1 = min(w, w - dcol)

        dst_r0 = src_r0 + drow
        dst_r1 = src_r1 + drow
        dst_c0 = src_c0 + dcol
        dst_c1 = src_c1 + dcol

        if src_r1 > src_r0 and src_c1 > src_c0:
            shifted = grid[src_r0:src_r1, src_c0:src_c1].copy()
            active = shifted >= (78 + decay_indices)
            shifted[active] -= decay_indices
            shifted[~active] = 0
            out[dst_r0:dst_r1, dst_c0:dst_c1] = shifted
        return out

    async def _persist_verify_rows(self, rows: List[Dict[str, Any]]) -> None:
        try:
            await db_manager.record_radar_nowcast_verification(rows)
        except Exception as exc:
            print(f"⚠️ Radar nowcast verification persistence warning: {exc}")

    def _score_and_buffer_nowcasts(
        self,
        live_frame: DopplerGridFrame,
        future_frames: List[DopplerGridFrame],
    ) -> List[Dict[str, Any]]:
        """
        Wave 2 zero-API-cost MRMS self-scoring:
        - Decimates `live_frame.grid` to (110, 245) and scores buffered forecasts whose
          `valid_at` falls within +-3 min of `live_frame.dt` at 18.0 dBZ and 30.0 dBZ.
        - Buffers new decimated (110, 245) forecast snapshots for leads (15, 30, 45, 60)
          roughly every 10 minutes so 60-min forecasts are never evicted before verification.
        """
        th, tw = 110, 245
        r_idx = np.round(np.linspace(0, self.GRID_H - 1, th)).astype(np.int32)
        c_idx = np.round(np.linspace(0, self.GRID_W - 1, tw)).astype(np.int32)
        obs_110 = live_frame.grid[np.ix_(r_idx, c_idx)]

        score_rows: List[Dict[str, Any]] = []
        if self._last_scored_live_dt != live_frame.dt and self._forecast_verify_buffer:
            remaining: List[Dict[str, Any]] = []
            obs_dbz = np.where(obs_110 >= 92, -32.5 + obs_110.astype(np.float32) * 0.5, 0.0)
            for snap in self._forecast_verify_buffer:
                delta_s = (live_frame.dt - snap["valid_at"]).total_seconds()
                if abs(delta_s) <= 180.0:
                    fc_110 = snap["grid_u8"]
                    active_mae = (fc_110 >= 94) | (obs_110 >= 94)
                    if np.any(active_mae):
                        fc_dbz = np.where(fc_110 >= 92, -32.5 + fc_110.astype(np.float32) * 0.5, 0.0)
                        mae_dbz = round(float(np.mean(np.abs(fc_dbz[active_mae] - obs_dbz[active_mae]))), 3)
                    else:
                        mae_dbz = 0.0

                    for thr_dbz, thr_idx in ((18.0, 101), (30.0, 125)):
                        fc_yes = fc_110 >= thr_idx
                        obs_yes = obs_110 >= thr_idx
                        hits = int(np.sum(fc_yes & obs_yes))
                        misses = int(np.sum((~fc_yes) & obs_yes))
                        false_alarms = int(np.sum(fc_yes & (~obs_yes)))
                        correct_negatives = int(np.sum((~fc_yes) & (~obs_yes)))
                        denom_csi = hits + misses + false_alarms
                        denom_pod = hits + misses
                        denom_far = hits + false_alarms
                        score_rows.append(
                            {
                                "issued_at": snap["issued_at"],
                                "valid_at": snap["valid_at"],
                                "lead_minutes": int(snap["lead_minutes"]),
                                "threshold_dbz": float(thr_dbz),
                                "hits": hits,
                                "misses": misses,
                                "false_alarms": false_alarms,
                                "correct_negatives": correct_negatives,
                                "csi": round(hits / denom_csi, 4) if denom_csi > 0 else 0.0,
                                "pod": round(hits / denom_pod, 4) if denom_pod > 0 else 0.0,
                                "far": round(false_alarms / denom_far, 4) if denom_far > 0 else 0.0,
                                "bias_score": (
                                    round((hits + false_alarms) / denom_pod, 4)
                                    if denom_pod > 0
                                    else (1.0 if false_alarms == 0 else 0.0)
                                ),
                                "mae_dbz": mae_dbz,
                                "flow_engine": str(snap.get("flow_engine") or self._active_flow_engine),
                            }
                        )
                elif delta_s <= 600.0:
                    remaining.append(snap)

            self._forecast_verify_buffer.clear()
            self._forecast_verify_buffer.extend(remaining)
            self._last_scored_live_dt = live_frame.dt

        should_issue = (
            self._last_verify_issued_at is None
            or abs((live_frame.dt - self._last_verify_issued_at).total_seconds()) >= 540.0
        )
        if should_issue:
            base_r_2d = r_idx[:, None].astype(np.float32)
            base_c_2d = c_idx[None, :].astype(np.float32)
            for fut_obj in future_frames:
                if fut_obj.offset_minutes not in (15, 30, 45, 60):
                    continue
                if fut_obj.is_prebaked:
                    fc_110 = fut_obj.grid[np.ix_(r_idx, c_idx)].copy()
                else:
                    step_idx = max(1, min(8, int(round(fut_obj.offset_minutes / 15.0))))
                    if step_idx in self._cum_drow_fields and step_idx in self._cum_dcol_fields:
                        src_r = np.rint(base_r_2d - self._cum_drow_fields[step_idx]).astype(np.int32)
                        src_c = np.rint(base_c_2d - self._cum_dcol_fields[step_idx]).astype(np.int32)
                    else:
                        src_r = r_idx[:, None] - fut_obj.advect_drow
                        src_c = c_idx[None, :] - fut_obj.advect_dcol
                    valid_rc = (
                        (src_r >= 0)
                        & (src_r < self.GRID_H)
                        & (src_c >= 0)
                        & (src_c < self.GRID_W)
                    )
                    fc_110 = np.where(
                        valid_rc,
                        fut_obj.grid[
                            np.clip(src_r, 0, self.GRID_H - 1),
                            np.clip(src_c, 0, self.GRID_W - 1),
                        ],
                        0,
                    ).astype(np.uint8)
                    if fut_obj.decay_indices > 0:
                        act = fc_110 >= (78 + fut_obj.decay_indices)
                        fc_110 = np.where(act, fc_110 - fut_obj.decay_indices, 0).astype(np.uint8)

                self._forecast_verify_buffer.append(
                    {
                        "issued_at": live_frame.dt,
                        "valid_at": fut_obj.dt,
                        "lead_minutes": int(fut_obj.offset_minutes),
                        "flow_engine": self._active_flow_engine,
                        "grid_u8": fc_110,
                    }
                )
            self._last_verify_issued_at = live_frame.dt

        return score_rows

    async def refresh_dataset(self, force: bool = False) -> None:
        """
        Downloads the latest NOAA NCEP MRMS 2-minute Quality-Controlled Surface Reflectivity (`lcref`)
        and 2-minute Surface QPE (`a2m`) grids (with automatic NEXRAD N0Q fallback), builds the +15m..+10h
        Lagrangian advected nowcast + HRRR cube, self-scores prior MRMS nowcasts, and logs telemetry.
        """
        now = datetime.now(timezone.utc)
        if (
            not force
            and self._last_ingested_at
            and (now - self._last_ingested_at).total_seconds() < 55
            and len(self._frames) >= 4
        ):
            return

        async with self._ingest_lock:
            if (
                not force
                and self._last_ingested_at
                and (datetime.now(timezone.utc) - self._last_ingested_at).total_seconds() < 55
                and len(self._frames) >= 4
            ):
                return

            await asyncio.to_thread(self._ensure_dir)
            try:
                client = http_pool.get_client()

                async def _refresh_dualpol_safe() -> None:
                    if settings.zus_accuracy_v3 and settings.mrms_dualpol_enabled and mrms_dualpol_service.available:
                        try:
                            await mrms_dualpol_service.refresh()
                        except Exception:
                            pass

                dp_task = asyncio.create_task(_refresh_dualpol_safe())

                # 1. Also refresh RainViewer manifest for global fallback outside North America
                try:
                    rv_resp = await client.get("https://api.rainviewer.com/public/weather-maps.json", timeout=15.0)
                    if rv_resp.status_code == 200:
                        rv_json = rv_resp.json()
                        self._rainviewer_host = rv_json.get("host", "https://tilecache.rainviewer.com")
                        past = rv_json.get("radar", {}).get("past", [])
                        nowcast = rv_json.get("radar", {}).get("nowcast", [])
                        self._rainviewer_frames = past[-6:] + nowcast[:2]
                except Exception:
                    pass

                # 2. Check IEM's live 2-minute MRMS lcref valid timestamp (with N0Q fallback)
                base_dt: Optional[datetime] = None
                use_mrms = True
                try:
                    mrms_meta_resp = await client.get(
                        "https://mesonet.agron.iastate.edu/data/gis/images/4326/mrms/lcref.json",
                        timeout=15.0,
                    )
                    if mrms_meta_resp.status_code == 200:
                        meta_obj = mrms_meta_resp.json().get("meta", {})
                        valid_str = meta_obj.get("end_valid") or meta_obj.get("start_valid")
                        if valid_str:
                            base_dt = datetime.strptime(valid_str, "%Y-%m-%dT%H:%M:%SZ").replace(
                                tzinfo=timezone.utc
                            )
                except Exception:
                    pass

                if base_dt is not None:
                    base_dt = base_dt.replace(minute=(base_dt.minute // 2) * 2, second=0, microsecond=0)
                else:
                    use_mrms = False
                    try:
                        meta_resp = await client.get(
                            "https://mesonet.agron.iastate.edu/data/gis/images/4326/USCOMP/n0q_0.json",
                            timeout=15.0,
                        )
                        if meta_resp.status_code == 200:
                            valid_str = meta_resp.json().get("meta", {}).get("valid")
                            if valid_str:
                                base_dt = datetime.strptime(valid_str, "%Y-%m-%dT%H:%M:%SZ").replace(
                                    tzinfo=timezone.utc
                                )
                    except Exception:
                        pass

                    if base_dt is None:
                        head_resp = await client.head(
                            "https://mesonet.agron.iastate.edu/data/gis/images/4326/USCOMP/n0q_0.png",
                            timeout=15.0,
                        )
                        lm_str = head_resp.headers.get("Last-Modified")
                        if lm_str:
                            base_dt = datetime.strptime(lm_str, "%a, %d %b %Y %H:%M:%S %Z").replace(
                                tzinfo=timezone.utc
                            )
                        else:
                            base_dt = now
                    base_dt = base_dt.replace(minute=(base_dt.minute // 5) * 5, second=0, microsecond=0)

                await dp_task

                # Short-circuit when IEM's live frame timestamp has not advanced yet
                live_prefix = "mrms" if use_mrms else "n0q"
                live_frame_id = f"{live_prefix}_{base_dt:%Y%m%d%H%M}"
                non_future_frames = [f for f in self._frames.values() if not f.is_future]
                if (
                    not force
                    and len(self._frames) >= 10
                    and non_future_frames
                    and non_future_frames[-1].frame_id == live_frame_id
                    and live_frame_id in self._frames
                    and not self._frames[live_frame_id].is_future
                ):
                    self._last_ingested_at = datetime.now(timezone.utc)
                    return

                # Even-minute MRMS offsets mapped to canonical UI timeline slots (-45m..LIVE)
                mrms_slots = [
                    (-44, -45, "-45m"),
                    (-30, -30, "-30m"),
                    (-20, -20, "-20m"),
                    (-10, -10, "-10m"),
                    (-4, -5, "-5m"),
                    (0, 0, "LIVE"),
                ]
                n0q_slots = [
                    (-45, -45, "-45m"),
                    (-30, -30, "-30m"),
                    (-20, -20, "-20m"),
                    (-10, -10, "-10m"),
                    (-5, -5, "-5m"),
                    (0, 0, "LIVE"),
                ]
                target_slots = mrms_slots if use_mrms else n0q_slots
                slot_sem = asyncio.Semaphore(4)
                decode_sem = asyncio.Semaphore(1)

                async def _fetch_slot(
                    fetch_off_min: int, semantic_off_min: int, label: str
                ) -> Tuple[Optional[DopplerGridFrame], bool, bool]:
                    frame_dt = base_dt + timedelta(minutes=fetch_off_min)
                    prefix = "mrms" if use_mrms else "n0q"
                    frame_id = f"{prefix}_{frame_dt:%Y%m%d%H%M}"

                    # Reuse if already decoded in memory
                    if frame_id in self._frames and not self._frames[frame_id].is_future:
                        existing_f = self._frames[frame_id]
                        existing_f.label = label
                        existing_f.offset_minutes = semantic_off_min
                        return (existing_f, False, False)

                    try:
                        grid_1km: Optional[np.ndarray] = None
                        raw_len = 0
                        was_backfilled = fetch_off_min < 0

                        if use_mrms:
                            lc_file = self.archive_dir / f"mrms_lcref_{frame_dt:%Y%m%d%H%M}.png"
                            a2_file = self.archive_dir / f"mrms_a2m_{frame_dt:%Y%m%d%H%M}.png"
                            lc_bytes = await asyncio.to_thread(self._read_file_if_valid_sync, lc_file, 20_000)
                            a2_bytes: Optional[bytes] = None

                            if lc_bytes is not None:
                                was_backfilled = False
                                a2_bytes = await asyncio.to_thread(self._read_file_if_valid_sync, a2_file, 10_000)
                            else:
                                if fetch_off_min == 0:
                                    lc_url = "https://mesonet.agron.iastate.edu/data/gis/images/4326/mrms/lcref.png"
                                    a2_url = "https://mesonet.agron.iastate.edu/data/gis/images/4326/mrms/a2m.png"
                                else:
                                    lc_url = (
                                        f"https://mesonet.agron.iastate.edu/archive/data/"
                                        f"{frame_dt:%Y/%m/%d}/GIS/mrms/lcref_{frame_dt:%Y%m%d%H%M}.png"
                                    )
                                    a2_url = (
                                        f"https://mesonet.agron.iastate.edu/archive/data/"
                                        f"{frame_dt:%Y/%m/%d}/GIS/mrms/a2m_{frame_dt:%Y%m%d%H%M}.png"
                                    )
                                async with slot_sem:
                                    lc_resp, a2_resp = await asyncio.gather(
                                        client.get(lc_url, timeout=15.0),
                                        client.get(a2_url, timeout=15.0),
                                        return_exceptions=True,
                                    )
                                if (
                                    not isinstance(lc_resp, Exception)
                                    and lc_resp.status_code == 200
                                    and len(lc_resp.content) > 20_000
                                ):
                                    lc_bytes = lc_resp.content
                                    await asyncio.to_thread(self._write_bytes_sync, lc_file, lc_bytes)
                                if (
                                    not isinstance(a2_resp, Exception)
                                    and a2_resp.status_code == 200
                                    and len(a2_resp.content) > 10_000
                                ):
                                    a2_bytes = a2_resp.content
                                    await asyncio.to_thread(self._write_bytes_sync, a2_file, a2_bytes)

                            if lc_bytes is not None:
                                async with decode_sem:
                                    grid_1km = await asyncio.to_thread(
                                        self._decode_mrms_to_1km_grid, lc_bytes, a2_bytes
                                    )
                                raw_len = len(lc_bytes) + (len(a2_bytes) if a2_bytes else 0)
                                if fetch_off_min == 0:
                                    await asyncio.to_thread(
                                        self._write_bytes_sync,
                                        self.doppler_dir / "latest_conus_mrms_lcref.png",
                                        lc_bytes,
                                    )

                        # Per-frame fallback to NEXRAD N0Q if MRMS unavailable
                        if grid_1km is None:
                            n0q_dt = frame_dt.replace(minute=(frame_dt.minute // 5) * 5, second=0, microsecond=0)
                            frame_id = f"n0q_{n0q_dt:%Y%m%d%H%M}"
                            archive_file = self.archive_dir / f"{frame_id}.png"
                            raw_bytes = await asyncio.to_thread(self._read_file_if_valid_sync, archive_file, 50_000)
                            if raw_bytes is not None:
                                was_backfilled = False
                            else:
                                n0q_url = (
                                    "https://mesonet.agron.iastate.edu/data/gis/images/4326/USCOMP/n0q_0.png"
                                    if fetch_off_min == 0
                                    else f"https://mesonet.agron.iastate.edu/archive/data/{n0q_dt:%Y/%m/%d}/GIS/uscomp/n0q_{n0q_dt:%Y%m%d%H%M}.png"
                                )
                                async with slot_sem:
                                    resp = await client.get(n0q_url, timeout=15.0)
                                if resp.status_code == 200 and len(resp.content) > 50_000:
                                    raw_bytes = resp.content
                                    await asyncio.to_thread(self._write_bytes_sync, archive_file, raw_bytes)
                            if raw_bytes is not None:
                                async with decode_sem:
                                    grid_1km = await asyncio.to_thread(self._decode_iem_png_to_1km_grid, raw_bytes)
                                raw_len = len(raw_bytes)
                                frame_dt = n0q_dt

                        if grid_1km is not None:
                            frame_obj = DopplerGridFrame(
                                frame_id=frame_id,
                                dt=frame_dt,
                                label=label,
                                offset_minutes=semantic_off_min,
                                is_future=False,
                                grid=grid_1km,
                                raw_bytes=raw_len,
                            )
                            return (frame_obj, True, was_backfilled)
                    except Exception as e:
                        print(f"⚠️ Doppler frame {frame_id} fetch warning: {e}")
                    return (None, False, False)

                slot_results = await asyncio.gather(
                    *(_fetch_slot(f_off, s_off, lbl) for f_off, s_off, lbl in target_slots)
                )

                new_past_frames: List[DopplerGridFrame] = []
                for frame_obj, needs_db, was_backfilled in slot_results:
                    if frame_obj is None:
                        continue
                    new_past_frames.append(frame_obj)
                    if needs_db:
                        await db_manager.record_doppler_frame(
                            frame_id=frame_obj.frame_id,
                            frame_time=frame_obj.dt,
                            grid_shape=f"{frame_obj.grid.shape[0]}x{frame_obj.grid.shape[1]}",
                            resolution_km=1.0,
                            max_dbz=frame_obj.max_dbz,
                            echo_coverage_pct=frame_obj.echo_coverage_pct,
                            storm_cells_detected=frame_obj.storm_cells_count,
                            raw_bytes=frame_obj.raw_bytes,
                            is_nowcast=False,
                            backfilled=was_backfilled,
                        )

                if not new_past_frames:
                    return

                # Ensure Dual-Pol surface phase grid refresh has landed before building live phase mask
                try:
                    await dp_task
                except Exception:
                    pass

                live_frame = new_past_frames[-1]

                # Fetch NOAA HRRR Subhourly Forecast Reflectivity + Surface PRATE/Phase out to +12h (+720m)
                future_steps = [
                    (15, "+15m"),
                    (30, "+30m"),
                    (45, "+45m"),
                    (60, "+1h"),
                    (90, "+1h 30m"),
                    (120, "+2h"),
                    (150, "+2h 30m"),
                    (180, "+3h"),
                    (210, "+3h 30m"),
                    (240, "+4h"),
                    (270, "+4h 30m"),
                    (300, "+5h"),
                    (330, "+5h 30m"),
                    (360, "+6h"),
                    (390, "+6h 30m"),
                    (420, "+7h"),
                    (450, "+7h 30m"),
                    (480, "+8h"),
                    (510, "+8h 30m"),
                    (540, "+9h"),
                    (570, "+9h 30m"),
                    (600, "+10h"),
                    (630, "+10h 30m"),
                    (660, "+11h"),
                    (690, "+11h 30m"),
                    (720, "+12h"),
                ]
                needed_hrrr_offs = [0] + [m for m, _ in future_steps if m >= 30]
                hrrr_grids: Dict[int, np.ndarray] = {}
                hrrr_1km_map: Dict[int, np.ndarray] = {}
                hrrr_phase_map: Dict[int, np.ndarray] = {}
                blended_hrrr_1km_keys: List[str] = []
                gate_tag = f"g{int(settings.radar_hrrr_surface_gate)}"
                try:
                    hrrr_base = "https://mesonet.agron.iastate.edu/data/gis/images/4326/hrrr"
                    h_meta_resp = await client.get(f"{hrrr_base}/refd_0000.json", timeout=15.0)
                    if h_meta_resp.status_code == 200:
                        init_str = h_meta_resp.json().get("model_init_utc")
                        if init_str:
                            h_init_dt = datetime.strptime(init_str, "%Y-%m-%dT%H:%M:%SZ").replace(
                                tzinfo=timezone.utc
                            )
                            lead0 = max(
                                0,
                                int(round((live_frame.dt - h_init_dt).total_seconds() / 60.0 / 15.0)) * 15,
                            )
                            init_tag = f"{h_init_dt:%Y%m%d%H%M}"
                            if init_tag != self._hrrr_active_init_tag:
                                self._hrrr_1km_cache.clear()
                                self._hrrr_flow_raw_cache.clear()
                                self._hrrr_phase_4km_cache.clear()
                                self._hrrr_active_init_tag = init_tag

                            sem = asyncio.Semaphore(6)

                            async def _load_hrrr_offset(h_off: int) -> None:
                                lead = lead0 + h_off
                                if lead > 1080:
                                    return
                                ck_1km = f"{init_tag}:{lead}:{gate_tag}"
                                ck_ph = f"{init_tag}:{lead}"
                                h_file = self.archive_dir / f"hrrr_{init_tag}_{lead:04d}.png"
                                arr2k: Optional[np.ndarray] = None

                                # Fetch surface PRATE + Rain/Snow/Mix phase when gating or phase colors enabled
                                sfc_prate: Optional[np.ndarray] = None
                                sfc_phase: Optional[np.ndarray] = self._hrrr_phase_4km_cache.get(ck_ph)
                                need_sfc = (
                                    (settings.radar_hrrr_surface_gate and h_off >= 30 and ck_1km not in self._hrrr_1km_cache)
                                    or (settings.radar_precip_phase_colors and sfc_phase is None)
                                )
                                if need_sfc:
                                    async with sem:
                                        sfc_res = await hrrr_surface_service.fetch_surface_4km(
                                            client, h_init_dt, lead, self.archive_dir
                                        )
                                    if sfc_res is not None:
                                        sfc_prate, sfc_phase = sfc_res
                                        self._hrrr_phase_4km_cache[ck_ph] = sfc_phase

                                if sfc_phase is not None:
                                    hrrr_phase_map[h_off] = sfc_phase

                                if h_off in (0, 30, 60, 90, 120) and ck_ph in self._hrrr_flow_raw_cache:
                                    arr2k = self._hrrr_flow_raw_cache[ck_ph]
                                    hrrr_grids[h_off] = arr2k
                                    if h_off >= 30 and ck_1km not in self._hrrr_1km_cache:
                                        async with decode_sem:
                                            raw_1km = await asyncio.to_thread(
                                                self._decode_hrrr_to_1km_grid, arr2k
                                            )
                                            if settings.radar_hrrr_surface_gate and sfc_prate is not None and sfc_phase is not None:
                                                raw_1km = await asyncio.to_thread(
                                                    gate_hrrr_1km_with_prate, raw_1km, sfc_prate, sfc_phase
                                                )
                                            self._hrrr_1km_cache[ck_1km] = raw_1km
                                else:
                                    need_decode = (h_off <= 120) or (ck_1km not in self._hrrr_1km_cache)
                                    h_bytes: Optional[bytes] = None
                                    if need_decode:
                                        h_bytes = await asyncio.to_thread(
                                            self._read_file_if_valid_sync, h_file, 15_000
                                        )
                                        if h_bytes is None:
                                            async with sem:
                                                h_resp = await client.get(
                                                    f"{hrrr_base}/refd_{lead:04d}.png", timeout=15.0
                                                )
                                                if h_resp.status_code == 200 and len(h_resp.content) > 15_000:
                                                    h_bytes = h_resp.content
                                                    await asyncio.to_thread(
                                                        self._write_bytes_sync, h_file, h_bytes
                                                    )
                                    if h_bytes is not None:
                                        arr2k = await asyncio.to_thread(self._decode_png_u8_sync, h_bytes)
                                        if h_off in (0, 30, 60, 90, 120):
                                            self._hrrr_flow_raw_cache[ck_ph] = arr2k
                                            hrrr_grids[h_off] = arr2k
                                        if h_off >= 30 and ck_1km not in self._hrrr_1km_cache:
                                            async with decode_sem:
                                                raw_1km = await asyncio.to_thread(
                                                    self._decode_hrrr_to_1km_grid, arr2k
                                                )
                                                if settings.radar_hrrr_surface_gate and sfc_prate is not None and sfc_phase is not None:
                                                    raw_1km = await asyncio.to_thread(
                                                        gate_hrrr_1km_with_prate, raw_1km, sfc_prate, sfc_phase
                                                    )
                                                self._hrrr_1km_cache[ck_1km] = raw_1km
                                if h_off >= 30 and ck_1km in self._hrrr_1km_cache:
                                    hrrr_1km_map[h_off] = self._hrrr_1km_cache[ck_1km]

                            await asyncio.gather(*(_load_hrrr_offset(o) for o in needed_hrrr_offs))

                            # Prune stale intra-hour lead0 entries from HRRR caches so only the active cycle is kept
                            active_1km_keys = {
                                f"{init_tag}:{lead0 + o}:{gate_tag}"
                                for o in needed_hrrr_offs
                                if o >= 30 and lead0 + o <= 1080
                            }
                            for stale_ck in [k for k in self._hrrr_1km_cache if k not in active_1km_keys]:
                                self._hrrr_1km_cache.pop(stale_ck, None)

                            active_flow_keys = {
                                f"{init_tag}:{lead0 + o}"
                                for o in (0, 30, 60, 90, 120)
                                if lead0 + o <= 1080
                            }
                            for stale_ck in [k for k in self._hrrr_flow_raw_cache if k not in active_flow_keys]:
                                self._hrrr_flow_raw_cache.pop(stale_ck, None)

                            active_phase_keys = {
                                f"{init_tag}:{lead0 + o}"
                                for o in needed_hrrr_offs
                                if lead0 + o <= 1080
                            }
                            for stale_ck in [k for k in self._hrrr_phase_4km_cache if k not in active_phase_keys]:
                                self._hrrr_phase_4km_cache.pop(stale_ck, None)

                            blended_hrrr_1km_keys = [
                                f"{init_tag}:{lead0 + o}:{gate_tag}"
                                for o in (30, 45, 60, 90)
                                if lead0 + o <= 1080
                            ]
                except Exception as e:
                    print(f"⚠️ HRRR 12h reflectivity guidance fetch warning: {e}")

                live_phase_4km: Optional[np.ndarray] = None
                if settings.radar_precip_phase_colors:
                    live_phase_4km = await asyncio.to_thread(
                        self._build_live_phase_4km_sync, hrrr_phase_map.get(0)
                    )
                    for pf in new_past_frames:
                        pf.phase_grid = live_phase_4km

                # Compute mesoscale storm motion field + 16-step RK2 curved backward trajectories
                if len(new_past_frames) >= 2:
                    ref_frame = new_past_frames[1] if len(new_past_frames) >= 4 else new_past_frames[0]
                    mins_diff = max(4.0, (live_frame.dt - ref_frame.dt).total_seconds() / 60.0)
                    drow, dcol = await asyncio.to_thread(
                        self._estimate_motion_vector_15m,
                        ref_frame.grid,
                        live_frame.grid,
                        mins_diff,
                    )
                    self._global_motion_drow_15m = drow
                    self._global_motion_dcol_15m = dcol
                    (
                        f_drow,
                        f_dcol,
                        cum_dr,
                        cum_dc,
                        hrrr_trends,
                    ) = await asyncio.to_thread(
                        self._build_curved_trajectories_sync,
                        new_past_frames,
                        hrrr_grids,
                    )
                    self._motion_field_drow_15m = f_drow
                    self._motion_field_dcol_15m = f_dcol
                    self._cum_drow_fields = cum_dr
                    self._cum_dcol_fields = cum_dc
                    self._hrrr_trend_fields = hrrr_trends

                # 3. Synthesize 12-Hour (+15m .. +12h) Seamless MRMS Optical-Flow -> Surface-Gated HRRR Forecast Radar Cube
                blend_weights = {15: 0.0, 30: 0.22, 45: 0.45, 60: 0.70, 90: 0.88}
                future_frames: List[DopplerGridFrame] = []
                for fut_min, fut_label in future_steps:
                    fut_dt = live_frame.dt + timedelta(minutes=fut_min)
                    fut_id = f"nowcast_{fut_dt:%Y%m%d%H%M}"
                    h_grid_1k = hrrr_1km_map.get(fut_min)
                    fut_phase = hrrr_phase_map.get(fut_min) if fut_min >= 30 else None
                    if fut_phase is None:
                        fut_phase = live_phase_4km

                    if fut_min == 15:
                        # Pure live MRMS sub-pixel RK2 optical-flow nowcast
                        fut_obj = DopplerGridFrame(
                            frame_id=fut_id,
                            dt=fut_dt,
                            label=fut_label,
                            offset_minutes=fut_min,
                            is_future=True,
                            grid=live_frame.grid,
                            raw_bytes=live_frame.raw_bytes,
                            advect_drow=self._global_motion_drow_15m,
                            advect_dcol=self._global_motion_dcol_15m,
                            decay_indices=1,
                            is_prebaked=False,
                            phase_grid=live_phase_4km,
                        )
                    elif fut_min in blend_weights:
                        w_h = blend_weights[fut_min]
                        step_idx = max(1, min(8, fut_min // 15))
                        blended_grid = await asyncio.to_thread(
                            self._warp_and_blend_mrms_hrrr_sync,
                            live_frame.grid,
                            step_idx,
                            h_grid_1k,
                            w_h,
                        )
                        fut_obj = DopplerGridFrame(
                            frame_id=fut_id,
                            dt=fut_dt,
                            label=fut_label,
                            offset_minutes=fut_min,
                            is_future=True,
                            grid=blended_grid,
                            raw_bytes=live_frame.raw_bytes,
                            advect_drow=0,
                            advect_dcol=0,
                            decay_indices=0,
                            is_prebaked=True,
                            phase_grid=fut_phase,
                        )
                    elif h_grid_1k is not None:
                        # +2h .. +12h: Pure 1km upsampled surface-gated NOAA HRRR radar
                        fut_obj = DopplerGridFrame(
                            frame_id=fut_id,
                            dt=fut_dt,
                            label=fut_label,
                            offset_minutes=fut_min,
                            is_future=True,
                            grid=h_grid_1k,
                            raw_bytes=h_grid_1k.nbytes,
                            advect_drow=0,
                            advect_dcol=0,
                            decay_indices=0,
                            is_prebaked=True,
                            phase_grid=fut_phase,
                        )
                    else:
                        # Graceful advection fallback if HRRR lead unavailable
                        step_mult = max(1, fut_min // 15)
                        fut_obj = DopplerGridFrame(
                            frame_id=fut_id,
                            dt=fut_dt,
                            label=fut_label,
                            offset_minutes=fut_min,
                            is_future=True,
                            grid=live_frame.grid,
                            raw_bytes=live_frame.raw_bytes,
                            advect_drow=self._global_motion_drow_15m * step_mult,
                            advect_dcol=self._global_motion_dcol_15m * step_mult,
                            decay_indices=min(8, step_mult),
                            is_prebaked=False,
                            phase_grid=live_phase_4km,
                        )
                    future_frames.append(fut_obj)

                # Drop unblended +30..+90m HRRR 1km grids now that their blended frames are built
                for b_ck in blended_hrrr_1km_keys:
                    self._hrrr_1km_cache.pop(b_ck, None)

                # Evict any stale nowcast/alias tiles from cache on refresh
                stale_keys = [k for k in self._tile_cache if k.startswith("nowcast_") or k.startswith("latest:")]
                for k in stale_keys:
                    self._tile_cache.pop(k, None)

                # Evict stale regional packs from previous live_fid cycles
                if hasattr(self, "_regional_pack_cache") and self._regional_pack_cache:
                    live_marker = f":{live_frame.frame_id}:"
                    stale_packs = [k for k in self._regional_pack_cache if live_marker not in k]
                    for k in stale_packs:
                        self._regional_pack_cache.pop(k, None)

                # Rebuild ordered ring buffer
                updated_map: OrderedDict[str, DopplerGridFrame] = OrderedDict()
                for f in new_past_frames + future_frames:
                    updated_map[f.frame_id] = f
                self._frames = updated_map
                self._last_ingested_at = datetime.now(timezone.utc)

                # Wave 2 zero-API-cost MRMS self-scoring + forecast verification ring buffer
                if live_frame.frame_id.startswith("mrms_"):
                    verify_rows = self._score_and_buffer_nowcasts(live_frame, future_frames)
                    if verify_rows:
                        asyncio.create_task(self._persist_verify_rows(verify_rows))

                # Update dataset inventory metadata on disk off the event loop
                await asyncio.to_thread(self._update_dataset_catalog, live_frame, len(updated_map))
                await asyncio.to_thread(_trim_process_heap)
            except Exception as e:
                print(f"⚠️ Doppler dataset refresh warning: {e}")
            finally:
                _trim_process_heap()

    async def backfill_offline_gaps(self, lookback_hours: int = 24, max_batch: int = 24) -> Dict[str, Any]:
        """
        Detects any missing historical Doppler radar checkpoints in PostGIS over the past
        `lookback_hours` (caused by server power-off, reboot, or network outage) and
        automatically backfills them from local NVMe archive or Iowa State Mesonet's MRMS archive.
        """
        async with self._backfill_lock:
            await asyncio.to_thread(self._ensure_dir)
            await asyncio.to_thread(self._prune_disk_archive, max(24, lookback_hours))

            now = datetime.now(timezone.utc)
            base_dt = now.replace(minute=(now.minute // 15) * 15, second=0, microsecond=0)
            if self._frames:
                live_candidates = [f for f in self._frames.values() if not f.is_future]
                if live_candidates:
                    l_dt = live_candidates[-1].dt
                    base_dt = l_dt.replace(minute=(l_dt.minute // 15) * 15, second=0, microsecond=0)

            since_dt = base_dt - timedelta(hours=lookback_hours)
            existing_ids = await db_manager.get_existing_doppler_frame_ids(since_dt)

            missing_dts: List[datetime] = []
            steps = int((lookback_hours * 60) // 15)
            for step in range(1, steps + 1):
                cand_dt = base_dt - timedelta(minutes=step * 15)
                mrms_dt = cand_dt.replace(minute=(cand_dt.minute // 2) * 2, second=0, microsecond=0)
                if (
                    f"mrms_{mrms_dt:%Y%m%d%H%M}" not in existing_ids
                    and f"n0q_{cand_dt:%Y%m%d%H%M}" not in existing_ids
                ):
                    missing_dts.append(mrms_dt)

            recovered = 0
            checked = len(missing_dts)
            if missing_dts:
                client = http_pool.get_client()
                for frame_dt in missing_dts[:max_batch]:
                    frame_id = f"mrms_{frame_dt:%Y%m%d%H%M}"
                    lc_file = self.archive_dir / f"mrms_lcref_{frame_dt:%Y%m%d%H%M}.png"
                    a2_file = self.archive_dir / f"mrms_a2m_{frame_dt:%Y%m%d%H%M}.png"
                    lc_bytes: Optional[bytes] = None
                    a2_bytes: Optional[bytes] = None

                    try:
                        lc_bytes = await asyncio.to_thread(self._read_file_if_valid_sync, lc_file, 20_000)
                        if lc_bytes is not None:
                            a2_bytes = await asyncio.to_thread(self._read_file_if_valid_sync, a2_file, 10_000)
                        else:
                            lc_url = (
                                f"https://mesonet.agron.iastate.edu/archive/data/"
                                f"{frame_dt:%Y/%m/%d}/GIS/mrms/lcref_{frame_dt:%Y%m%d%H%M}.png"
                            )
                            a2_url = (
                                f"https://mesonet.agron.iastate.edu/archive/data/"
                                f"{frame_dt:%Y/%m/%d}/GIS/mrms/a2m_{frame_dt:%Y%m%d%H%M}.png"
                            )
                            lc_resp, a2_resp = await asyncio.gather(
                                client.get(lc_url, timeout=15.0),
                                client.get(a2_url, timeout=15.0),
                                return_exceptions=True,
                            )
                            if (
                                not isinstance(lc_resp, Exception)
                                and lc_resp.status_code == 200
                                and len(lc_resp.content) > 20_000
                            ):
                                lc_bytes = lc_resp.content
                                if (base_dt - frame_dt).total_seconds() <= 6 * 3600:
                                    await asyncio.to_thread(self._write_bytes_sync, lc_file, lc_bytes)
                            if (
                                not isinstance(a2_resp, Exception)
                                and a2_resp.status_code == 200
                                and len(a2_resp.content) > 10_000
                            ):
                                a2_bytes = a2_resp.content
                                if (base_dt - frame_dt).total_seconds() <= 6 * 3600:
                                    await asyncio.to_thread(self._write_bytes_sync, a2_file, a2_bytes)

                        if lc_bytes is not None:
                            grid_1km = await asyncio.to_thread(
                                self._decode_mrms_to_1km_grid, lc_bytes, a2_bytes
                            )
                            raw_len = len(lc_bytes) + (len(a2_bytes) if a2_bytes else 0)
                            frame_obj = DopplerGridFrame(
                                frame_id=frame_id,
                                dt=frame_dt,
                                label="ARCHIVE",
                                offset_minutes=-int((base_dt - frame_dt).total_seconds() // 60),
                                is_future=False,
                                grid=grid_1km,
                                raw_bytes=raw_len,
                            )
                            await db_manager.record_doppler_frame(
                                frame_id=frame_id,
                                frame_time=frame_dt,
                                grid_shape=f"{grid_1km.shape[0]}x{grid_1km.shape[1]}",
                                resolution_km=1.0,
                                max_dbz=frame_obj.max_dbz,
                                echo_coverage_pct=frame_obj.echo_coverage_pct,
                                storm_cells_detected=frame_obj.storm_cells_count,
                                raw_bytes=raw_len,
                                is_nowcast=False,
                                backfilled=True,
                            )
                            recovered += 1
                            self._total_backfilled_frames += 1
                            await asyncio.sleep(0.15)
                    except Exception as e:
                        print(f"⚠️ Doppler backfill frame {frame_id} warning: {e}")

            self._last_backfill_at = datetime.now(timezone.utc)
            _trim_process_heap()
            return {
                "lookbackHours": lookback_hours,
                "missingDetected": checked,
                "backfilledNow": recovered,
                "remainingGaps": max(0, checked - recovered),
                "totalBackfilledSession": self._total_backfilled_frames,
                "checkedAt": self._last_backfill_at.isoformat(),
            }

    def _update_dataset_catalog(self, live_frame: DopplerGridFrame, frame_count: int) -> None:
        try:
            meta_path = settings.data_dir / "datasets_meta.json"
            catalog = dataset_service.get_dataset_inventory()
            datasets = catalog.get("datasets", [])
            datasets = [d for d in datasets if d.get("id") != "zus-conus-doppler-1km"]
            datasets.insert(
                0,
                {
                    "id": "zus-conus-doppler-1km",
                    "name": "Züs CONUS 1km Multi-Radar Base Reflectivity + Nowcast Cube",
                    "type": "uint8_dbz_raster_cube",
                    "grid_shape": f"{self.GRID_H}x{self.GRID_W}",
                    "resolution_km": 1.0,
                    "frames_in_memory": frame_count,
                    "max_dbz": live_frame.max_dbz,
                    "echo_coverage_pct": live_frame.echo_coverage_pct,
                    "storm_cells_detected": live_frame.storm_cells_count,
                    "updated_at": live_frame.dt.isoformat(),
                    "status": "active_streaming",
                },
            )
            catalog["datasets"] = datasets
            with open(meta_path, "w") as f:
                json.dump(catalog, f, indent=2)
        except Exception:
            pass

    @staticmethod
    def _tile_bounds_latlon(z: int, x: int, y: int) -> Tuple[float, float, float, float]:
        """Returns (lat_north, lon_west, lat_south, lon_east) for WebMercator XYZ tile."""
        n = 2.0 ** z
        lon_west = x / n * 360.0 - 180.0
        lon_east = (x + 1) / n * 360.0 - 180.0
        lat_north = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
        lat_south = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1) / n))))
        return (lat_north, lon_west, lat_south, lon_east)

    def _sample_bilinear_smooth(
        self,
        grid: np.ndarray,
        f_rows: np.ndarray,
        f_cols: np.ndarray,
        valid_mask: np.ndarray,
        smooth_contours: bool = True,
    ) -> Optional[np.ndarray]:
        """
        Vectorized sub-pixel 2D bilinear sampler + separable 3x3 Gaussian contour anti-aliaser.
        Short-circuits in <0.02ms when the bounding box contains no active precipitation.
        """
        r_min = max(0, int(np.floor(np.min(f_rows))) - 1)
        r_max = min(self.GRID_H - 1, int(np.ceil(np.max(f_rows))) + 2)
        c_min = max(0, int(np.floor(np.min(f_cols))) - 1)
        c_max = min(self.GRID_W - 1, int(np.ceil(np.max(f_cols))) + 2)
        if r_max <= r_min or c_max <= c_min:
            return None

        win_u8 = grid[r_min : r_max + 1, c_min : c_max + 1]
        if int(win_u8.max()) < 90:
            return None

        # Map clear pixels (0) to sub-threshold base index 79.0 (7.0 dBZ, below alpha=0 stop 82)
        # so storm edges feather smoothly along curved iso-contours without attenuating storm interiors.
        win_f = np.where(win_u8 > 0, win_u8.astype(np.float32), 79.0)
        wh, ww = win_f.shape

        lr = np.clip(f_rows.astype(np.float32) - r_min, 0.0, max(0.0, wh - 1.001))
        lc = np.clip(f_cols.astype(np.float32) - c_min, 0.0, max(0.0, ww - 1.001))

        r0 = lr.astype(np.int32)
        c0 = lc.astype(np.int32)
        dr = lr - r0
        dc = lc - c0
        r1 = np.minimum(r0 + 1, wh - 1)
        c1 = np.minimum(c0 + 1, ww - 1)

        if lr.ndim == 1 and lc.ndim == 1:
            r0_2, r1_2, dr_2 = r0[:, None], r1[:, None], dr[:, None]
            c0_2, c1_2, dc_2 = c0[None, :], c1[None, :], dc[None, :]
            val = (
                win_f[r0_2, c0_2] * (1.0 - dr_2) * (1.0 - dc_2)
                + win_f[r0_2, c1_2] * (1.0 - dr_2) * dc_2
                + win_f[r1_2, c0_2] * dr_2 * (1.0 - dc_2)
                + win_f[r1_2, c1_2] * dr_2 * dc_2
            )
        else:
            val = (
                win_f[r0, c0] * (1.0 - dr) * (1.0 - dc)
                + win_f[r0, c1] * (1.0 - dr) * dc
                + win_f[r1, c0] * dr * (1.0 - dc)
                + win_f[r1, c1] * dr * dc
            )

        if smooth_contours:
            pad = np.pad(val, 1, mode="edge")
            h_blur = (pad[:, :-2] + 2.0 * pad[:, 1:-1] + pad[:, 2:]) * 0.25
            val = (h_blur[:-2, :] + 2.0 * h_blur[1:-1, :] + h_blur[2:, :]) * 0.25

        out = np.where(val >= 83.0, np.clip(np.round(val), 0, 254), 0).astype(np.uint8)
        if not np.all(valid_mask):
            out[~valid_mask] = 0
        if int(out.max()) < 86:
            return None
        return out

    @staticmethod
    def _build_live_phase_4km_sync(
        hrrr_phase_lead0: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """Builds a 4km (675x1525) Rain/Snow/Mix phase mask from Dual-Pol + HRRR lead0 fallback."""
        dp = getattr(mrms_dualpol_service, "_grid", None)
        if dp is None and hrrr_phase_lead0 is None:
            return None
        phase = (
            hrrr_phase_lead0.copy()
            if hrrr_phase_lead0 is not None
            else np.zeros((675, 1525), dtype=np.uint8)
        )
        if dp is not None and dp.shape == (1350, 3050):
            dp4 = dp[::2, ::2]
            phase = np.where(dp4 == 3, PHASE_SNOW, np.where(dp4 > 0, PHASE_RAIN, phase)).astype(np.uint8)
            if hrrr_phase_lead0 is not None:
                # MRMS PrecipFlag lacks an explicit sleet/mix code; preserve HRRR surface mix/ice zones
                phase = np.where(hrrr_phase_lead0 == PHASE_MIX, PHASE_MIX, phase).astype(np.uint8)
        return phase

    @staticmethod
    def _sample_phase_4km(
        phase_grid: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
    ) -> np.ndarray:
        """Nearest-neighbor samples a 4km (675x1525) phase grid at 1km row/col coordinates."""
        ph_h, ph_w = phase_grid.shape
        pr = np.clip(np.round(rows * 0.25).astype(np.int32), 0, ph_h - 1)
        pc = np.clip(np.round(cols * 0.25).astype(np.int32), 0, ph_w - 1)
        if pr.ndim == 1 and pc.ndim == 1:
            return phase_grid[pr[:, None], pc[None, :]]
        return phase_grid[pr, pc]

    def _slice_conus_tile_sync(
        self,
        grid: np.ndarray,
        z: int,
        x: int,
        y: int,
        advect_drow: int = 0,
        advect_dcol: int = 0,
        decay_indices: int = 0,
        fut_mult: float = 0.0,
        phase_grid: Optional[np.ndarray] = None,
    ) -> bytes:
        """
        Slices a 256x256 WebMercator tile from the 2700x6100 uint8 MRMS master grid
        using sub-pixel bilinear contour anti-aliasing and Lagrangian advection.
        """
        n = 2.0 ** z
        px = (np.arange(256, dtype=np.float64) + 0.5) / 256.0
        py = (np.arange(256, dtype=np.float64) + 0.5) / 256.0

        lons = (x + px) / n * 360.0 - 180.0
        merc_y = math.pi * (1.0 - 2.0 * (y + py) / n)
        lats = np.degrees(np.arctan(np.sinh(merc_y)))

        base_cols = (lons - self.LON_MIN) / self.STEP_DEG - 0.5
        base_rows = (self.LAT_MAX - lats) / self.STEP_DEG - 0.5

        ph_rows: np.ndarray
        ph_cols: np.ndarray
        step_idx = max(1, min(8, int(round(fut_mult)))) if (0.0 < fut_mult <= (8.5 if settings.zus_accuracy_v2 else 1e9)) else 0
        if (
            step_idx > 0
            and step_idx in self._cum_drow_fields
            and step_idx in self._cum_dcol_fields
        ):
            cum_dr_grid = self._cum_drow_fields[step_idx]
            cum_dc_grid = self._cum_dcol_fields[step_idx]
            th, tw = cum_dr_grid.shape
            fy = np.clip((base_rows / (self.GRID_H - 1)) * (th - 1), 0.0, th - 1.001)
            fx = np.clip((base_cols / (self.GRID_W - 1)) * (tw - 1), 0.0, tw - 1.001)
            iy = fy.astype(np.int32)
            ix = fx.astype(np.int32)
            dy = (fy - iy)[:, None]
            dx = (fx - ix)[None, :]

            iy0 = iy[:, None]
            iy1 = (iy + 1)[:, None]
            ix0 = ix[None, :]
            ix1 = (ix + 1)[None, :]

            drow_2d = (
                cum_dr_grid[iy0, ix0] * (1.0 - dy) * (1.0 - dx)
                + cum_dr_grid[iy0, ix1] * (1.0 - dy) * dx
                + cum_dr_grid[iy1, ix0] * dy * (1.0 - dx)
                + cum_dr_grid[iy1, ix1] * dy * dx
            )
            dcol_2d = (
                cum_dc_grid[iy0, ix0] * (1.0 - dy) * (1.0 - dx)
                + cum_dc_grid[iy0, ix1] * (1.0 - dy) * dx
                + cum_dc_grid[iy1, ix0] * dy * (1.0 - dx)
                + cum_dc_grid[iy1, ix1] * dy * dx
            )

            rows_2d = base_rows[:, None] - drow_2d
            cols_2d = base_cols[None, :] - dcol_2d
            ph_rows, ph_cols = rows_2d, cols_2d
            valid_mask = (
                (rows_2d >= 0.0)
                & (rows_2d <= self.GRID_H - 1)
                & (cols_2d >= 0.0)
                & (cols_2d <= self.GRID_W - 1)
            )
            if not np.any(valid_mask):
                return EMPTY_TILE_PNG

            tile = self._sample_bilinear_smooth(
                grid, rows_2d, cols_2d, valid_mask, smooth_contours=(z >= 5)
            )
            if tile is None:
                return EMPTY_TILE_PNG

            if step_idx in self._hrrr_trend_fields:
                tr_grid = self._hrrr_trend_fields[step_idx]
                trend_2d = (
                    tr_grid[iy0, ix0] * (1.0 - dy) * (1.0 - dx)
                    + tr_grid[iy0, ix1] * (1.0 - dy) * dx
                    + tr_grid[iy1, ix0] * dy * (1.0 - dx)
                    + tr_grid[iy1, ix1] * dy * dx
                )
                active_echo = tile >= 86
                if np.any(active_echo):
                    mod = np.clip(tile.astype(np.float32) + trend_2d, 84.0, 195.0).astype(np.uint8)
                    tile = np.where(active_echo, mod, tile)
        else:
            f_rows = base_rows - float(advect_drow)
            f_cols = base_cols - float(advect_dcol)
            ph_rows, ph_cols = f_rows, f_cols
            valid_r = (f_rows >= 0.0) & (f_rows <= self.GRID_H - 1)
            valid_c = (f_cols >= 0.0) & (f_cols <= self.GRID_W - 1)
            if not np.any(valid_r) or not np.any(valid_c):
                return EMPTY_TILE_PNG

            valid_mask = valid_r[:, None] & valid_c[None, :]
            tile = self._sample_bilinear_smooth(
                grid, f_rows, f_cols, valid_mask, smooth_contours=(z >= 5)
            )
            if tile is None:
                return EMPTY_TILE_PNG

        if decay_indices > 0:
            core_mask = tile > 130
            if np.any(core_mask):
                tile[core_mask] = np.maximum(126, tile[core_mask].astype(np.int16) - decay_indices * 2).astype(np.uint8)

        if int(tile.max()) < 86:
            return EMPTY_TILE_PNG

        if settings.radar_precip_phase_colors and phase_grid is not None:
            ph_sub = self._sample_phase_4km(phase_grid, ph_rows, ph_cols)
            return _encode_phase_palette_png_bytes(tile, ph_sub, optimize=False)

        return _encode_palette_png_bytes(tile, optimize=False)

    @staticmethod
    def _remap_rainviewer_tile_sync(raw_png: bytes) -> bytes:
        """Remaps a global RainViewer RGBA tile into the 8-bit Züs Storm Palette."""
        with Image.open(io.BytesIO(raw_png)).convert("RGBA") as img:
            arr = np.asarray(img, dtype=np.uint8)
            alpha = arr[:, :, 3]
            if int(alpha.max()) == 0:
                return EMPTY_TILE_PNG
            # Estimate intensity from luminance + alpha of RainViewer raw scheme
            r = arr[:, :, 0].astype(np.uint16)
            g = arr[:, :, 1].astype(np.uint16)
            b = arr[:, :, 2].astype(np.uint16)
            lum = (r * 3 + g * 4 + b * 2) // 9
            idx = np.where(alpha > 15, np.clip(80 + (lum * 95 // 255), 80, 190), 0).astype(np.uint8)
            return _encode_palette_png_bytes(idx, optimize=False)

    async def get_tile_png(self, frame_id: str, z: int, x: int, y: int) -> bytes:
        """
        Returns a 256x256 8-bit Züs-styled Doppler PNG tile.
        Uses LRU RAM cache + WeakValueDictionary asyncio.Lock request coalescing.
        """
        if z < 0 or z > 12:
            return EMPTY_TILE_PNG

        if not self._frames:
            await self.refresh_dataset()

        # Resolve exact frame_id, semantic offset aliases (past_45m, nowcast_p15m, latest), or fallback to latest live frame
        frame = self._frames.get(frame_id)
        if frame is None and self._frames:
            target_off: Optional[int] = None
            if frame_id == "latest":
                target_off = 0
            elif frame_id.startswith("past_") and frame_id.endswith("m"):
                try:
                    target_off = -int(frame_id[len("past_") : -1])
                except ValueError:
                    target_off = None
            elif frame_id.startswith("nowcast_p") and frame_id.endswith("m"):
                try:
                    target_off = int(frame_id[len("nowcast_p") : -1])
                except ValueError:
                    target_off = None

            if target_off is not None:
                best_f = min(self._frames.values(), key=lambda f: abs(f.offset_minutes - target_off))
                frame = best_f
                frame_id = best_f.frame_id
            else:
                live_candidates = [f for f in self._frames.values() if not f.is_future]
                frame = live_candidates[-1] if live_candidates else list(self._frames.values())[-1]
                frame_id = frame.frame_id

        cache_key = f"p{int(settings.radar_precip_phase_colors)}:{frame_id}:{z}:{x}:{y}"
        if cache_key in self._tile_cache:
            self._tile_cache.move_to_end(cache_key)
            return self._tile_cache[cache_key]

        lock = self._inflight_locks.get(cache_key)
        if lock is None:
            lock = asyncio.Lock()
            self._inflight_locks[cache_key] = lock
        async with lock:
            if cache_key in self._tile_cache:
                self._tile_cache.move_to_end(cache_key)
                return self._tile_cache[cache_key]

            lat_n, lon_w, lat_s, lon_e = self._tile_bounds_latlon(z, x, y)
            intersects_conus = not (
                lat_s > self.LAT_MAX
                or lat_n < self.LAT_MIN
                or lon_e < self.LON_MIN
                or lon_w > self.LON_MAX
            )

            png_bytes = EMPTY_TILE_PNG
            if intersects_conus and frame is not None:
                fut_mult = (
                    0.0
                    if frame.is_prebaked
                    else ((frame.offset_minutes / 15.0) if (frame.is_future and frame.offset_minutes > 0) else 0.0)
                )
                png_bytes = await asyncio.to_thread(
                    self._slice_conus_tile_sync,
                    frame.grid,
                    z,
                    x,
                    y,
                    frame.advect_drow,
                    frame.advect_dcol,
                    frame.decay_indices,
                    fut_mult,
                    frame.phase_grid,
                )
            elif self._rainviewer_frames and z <= 7:
                # Global fallback outside CONUS (RainViewer supports z <= 7; z >= 8 returns a 1370-byte error tile)
                target_ts = (
                    frame.timestamp
                    if frame is not None
                    else int(datetime.now(timezone.utc).timestamp())
                )
                if settings.zus_accuracy_v2:
                    rv_candidates = [
                        rf for rf in self._rainviewer_frames if isinstance(rf, dict) and rf.get("path")
                    ]
                    rv_frame = (
                        min(
                            rv_candidates,
                            key=lambda rf: abs(int(rf.get("time") or target_ts) - target_ts),
                        )
                        if rv_candidates
                        else self._rainviewer_frames[-1]
                    )
                else:
                    rv_frame = self._rainviewer_frames[-1]
                rv_url = f"{self._rainviewer_host}{rv_frame['path']}/256/{z}/{x}/{y}/2/1_1.png"
                try:
                    client = http_pool.get_client()
                    resp = await client.get(rv_url, timeout=6.0)
                    if (
                        resp.status_code == 200
                        and len(resp.content) > 400
                        and len(resp.content) != 1370
                    ):
                        png_bytes = await asyncio.to_thread(self._remap_rainviewer_tile_sync, resp.content)
                except Exception:
                    png_bytes = EMPTY_TILE_PNG

            self._tile_cache[cache_key] = png_bytes
            if len(self._tile_cache) > self._max_cached_tiles:
                self._tile_cache.popitem(last=False)

        return png_bytes

    def _get_cone_kernel(self, lat: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Caches 9x9km spatial cone kernels and 61-minute Gaussian weights per 5-degree latitude band."""
        lat_band = round(lat / 5.0) * 5.0
        cached = self._cone_kernel_cache.get(lat_band)
        if cached is not None:
            return cached

        k_rad = 4
        yy, xx = np.mgrid[-k_rad : k_rad + 1, -k_rad : k_rad + 1]
        cos_band = math.cos(math.radians(lat_band))
        k_dist_km = np.hypot(yy * 1.11, xx * 1.11 * cos_band).astype(np.float32)
        idx_penalty = np.where(k_dist_km <= 1.2, 0, np.round((k_dist_km - 0.8) * 3.6)).astype(np.int32)
        leads = np.arange(61, dtype=np.float32)[:, None, None]
        sigmas = 1.5 + 0.045 * leads
        g_w_by_lead = np.exp(-0.5 * (k_dist_km[None, :, :] / sigmas) ** 2).astype(np.float32)
        entry = (k_dist_km, idx_penalty, g_w_by_lead)
        self._cone_kernel_cache[lat_band] = entry
        return entry

    def _sample_cone_stats_batch(
        self,
        target_grid: np.ndarray,
        r_arr: np.ndarray,
        c_arr: np.ndarray,
        lead_arr: np.ndarray,
        k_dist_km: np.ndarray,
        idx_penalty: np.ndarray,
        g_w_by_lead: np.ndarray,
        zr_a: float,
        zr_b: float,
        min_echo_idx: int = 92,
        wet_idx: int = 94,
        min_echo_dbz: float = 13.5,
        wet_dbz: float = 14.5,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized batch evaluation of bilinear Z reflectivity, cone envelope, wet fraction, and rate std."""
        n_pts = len(r_arr)
        out_dbz = np.zeros(n_pts, dtype=np.float64)
        wet_frac = np.zeros(n_pts, dtype=np.float64)
        rate_std = np.zeros(n_pts, dtype=np.float64)
        if n_pts == 0:
            return (out_dbz, wet_frac, rate_std)

        r0 = np.floor(r_arr).astype(np.int32)
        c0 = np.floor(c_arr).astype(np.int32)
        in_bilin = (r0 >= 0) & (r0 < self.GRID_H - 1) & (c0 >= 0) & (c0 < self.GRID_W - 1)
        if not np.any(in_bilin):
            return (out_dbz, wet_frac, rate_std)

        r0_m = r0[in_bilin]
        c0_m = c0[in_bilin]
        dr = r_arr[in_bilin] - r0_m
        dc = c_arr[in_bilin] - c0_m

        i00 = target_grid[r0_m, c0_m]
        i01 = target_grid[r0_m, c0_m + 1]
        i10 = target_grid[r0_m + 1, c0_m]
        i11 = target_grid[r0_m + 1, c0_m + 1]

        d00 = np.where(i00 >= min_echo_idx, np.round(-32.5 + i00.astype(np.float64) * 0.5, 1), 0.0)
        d01 = np.where(i01 >= min_echo_idx, np.round(-32.5 + i01.astype(np.float64) * 0.5, 1), 0.0)
        d10 = np.where(i10 >= min_echo_idx, np.round(-32.5 + i10.astype(np.float64) * 0.5, 1), 0.0)
        d11 = np.where(i11 >= min_echo_idx, np.round(-32.5 + i11.astype(np.float64) * 0.5, 1), 0.0)

        if settings.zus_accuracy_v2:
            z00 = np.where(d00 >= min_echo_dbz, np.power(10.0, d00 / 10.0), 0.0)
            z01 = np.where(d01 >= min_echo_dbz, np.power(10.0, d01 / 10.0), 0.0)
            z10 = np.where(d10 >= min_echo_dbz, np.power(10.0, d10 / 10.0), 0.0)
            z11 = np.where(d11 >= min_echo_dbz, np.power(10.0, d11 / 10.0), 0.0)
            z_bilin = (
                z00 * (1.0 - dr) * (1.0 - dc)
                + z01 * (1.0 - dr) * dc
                + z10 * dr * (1.0 - dc)
                + z11 * dr * dc
            )
            bilin_dbz = np.where(z_bilin > 1.0, np.maximum(0.0, 10.0 * np.log10(np.maximum(z_bilin, 1e-12))), 0.0)
        else:
            bilin_dbz = (
                d00 * (1.0 - dr) * (1.0 - dc)
                + d01 * (1.0 - dr) * dc
                + d10 * dr * (1.0 - dc)
                + d11 * dr * dc
            )

        k_rad = 4
        cr = np.rint(r_arr[in_bilin]).astype(np.int32)
        cc = np.rint(c_arr[in_bilin]).astype(np.int32)
        in_patch = (cr >= k_rad) & (cr < self.GRID_H - k_rad) & (cc >= k_rad) & (cc < self.GRID_W - k_rad)

        m_out = np.round(bilin_dbz, 1)
        m_wet = np.where(bilin_dbz >= wet_dbz, 1.0, 0.0)
        m_std = np.zeros_like(bilin_dbz)

        if np.any(in_patch):
            offs = np.arange(-k_rad, k_rad + 1, dtype=np.int32)
            pr = cr[in_patch][:, None, None] + offs[None, :, None]
            pc = cc[in_patch][:, None, None] + offs[None, None, :]
            patches = target_grid[pr, pc].astype(np.int32)

            leads_p = np.clip(lead_arr[in_bilin][in_patch], 0, 60)
            active_px = (patches >= min_echo_idx).sum(axis=(1, 2))
            if settings.zus_accuracy_v3:
                min_px = np.where(leads_p <= 10, 5, np.maximum(5, 5 + (leads_p - 10) // 4))
            else:
                min_px = np.full(len(leads_p), 14, dtype=np.int32)
            pass_clutter = active_px >= min_px

            gw = g_w_by_lead[leads_p]
            gw_sum = np.maximum(1e-6, gw.sum(axis=(1, 2)))
            wet_mask = patches >= wet_idx
            p_wet_frac = (gw * wet_mask).sum(axis=(1, 2)) / gw_sum

            has_wet = wet_mask.any(axis=(1, 2))
            log10_a_10 = 10.0 * math.log10(zr_a)
            patch_dbz = np.where(wet_mask, -32.5 + patches.astype(np.float32) * 0.5, 0.0)
            p_rates = np.where(wet_mask, np.power(10.0, (patch_dbz - log10_a_10) / (10.0 * zr_b)), 0.0)
            mu_r = (gw * p_rates).sum(axis=(1, 2)) / gw_sum
            var_r = np.maximum(0.0, (gw * ((p_rates - mu_r[:, None, None]) ** 2)).sum(axis=(1, 2)) / gw_sum)
            p_rate_std = np.where(has_wet, np.sqrt(var_r), 0.0)

            cone_relax = np.minimum(1.4, leads_p * 0.025)
            relax_idx = np.rint(cone_relax * 2.0).astype(np.int32)[:, None, None]
            eff_patches = np.where(
                patches >= min_echo_idx,
                patches - np.maximum(0, idx_penalty[None, :, :] - relax_idx),
                0,
            )
            eff_idx = eff_patches.max(axis=(1, 2))
            cone_max_dbz = np.where(eff_idx >= min_echo_idx, np.round(-32.5 + eff_idx.astype(np.float64) * 0.5, 1), 0.0)

            alpha_bilin = np.maximum(0.40, 0.65 - (leads_p / 60.0) * 0.25)
            bilin_p = bilin_dbz[in_patch]
            boost_thresh = (min_px + 6) if settings.zus_accuracy_v3 else 24
            p_out_dbz = np.where(
                bilin_p >= min_echo_dbz,
                np.round(alpha_bilin * bilin_p + (1.0 - alpha_bilin) * cone_max_dbz, 1),
                np.where(
                    (active_px >= boost_thresh) & ((leads_p >= 10) | (cone_max_dbz >= 26.0)),
                    np.round(cone_max_dbz * 0.85, 1),
                    0.0,
                ),
            )
            p_out_dbz = np.where(pass_clutter, p_out_dbz, 0.0)
            p_wet_frac = np.where(pass_clutter, p_wet_frac, 0.0)
            p_rate_std = np.where(pass_clutter, p_rate_std, 0.0)

            m_out[in_patch] = p_out_dbz
            m_wet[in_patch] = p_wet_frac
            m_std[in_patch] = p_rate_std

        out_dbz[in_bilin] = m_out
        wet_frac[in_bilin] = m_wet
        rate_std[in_bilin] = m_std
        return (out_dbz, wet_frac, rate_std)

    def _compute_regional_box_stats(
        self,
        grid: np.ndarray,
        row: int,
        col: int,
        cos_lat: float,
        dry_ground_truth_gate: bool,
        is_snow_v3: bool,
    ) -> Tuple[float, float, Optional[float], Optional[str]]:
        """Computes 35km regional max dBZ, echo coverage %, and nearest echo distance/bearing."""
        rad = 35
        row_c = max(0, min(self.GRID_H - 1, row))
        col_c = max(0, min(self.GRID_W - 1, col))
        br0, br1 = max(0, row_c - rad), min(self.GRID_H, row_c + rad + 1)
        bc0, bc1 = max(0, col_c - rad), min(self.GRID_W, col_c + rad + 1)
        raw_box = grid[br0:br1, bc0:bc1]
        echo_thr = 85 if is_snow_v3 else 95
        if raw_box.size > 0:
            b_mask = (raw_box >= echo_thr).astype(np.uint8)
            b_pad = np.pad(b_mask, 2, mode="constant", constant_values=0)
            b_nbr5 = sum(
                b_pad[dr : dr + b_mask.shape[0], dc : dc + b_mask.shape[1]]
                for dr in range(5)
                for dc in range(5)
            )
            box = np.where(b_nbr5 >= 10, raw_box, 0)
        else:
            box = raw_box

        max_box_idx = int(box.max()) if box.size else 0
        max_dbz_nearby = _dbz_from_index(max_box_idx, min_idx=(81 if is_snow_v3 else 92))
        active_echoes = box >= echo_thr
        coverage_pct = round(float(active_echoes.sum()) / max(1, box.size) * 100.0, 1)

        min_regional_coverage = 8.0 if dry_ground_truth_gate else 2.0
        if coverage_pct < min_regional_coverage:
            return (0.0, 0.0, None, None)

        nearest_km: Optional[float] = None
        nearest_compass: Optional[str] = None
        sig_rows, sig_cols = np.where(box >= echo_thr)
        if sig_rows.size > 0:
            dy_km = (sig_rows - (row_c - br0)) * 1.11
            dx_km = (sig_cols - (col_c - bc0)) * (1.11 * cos_lat)
            dists = np.hypot(dx_km, dy_km)
            min_i = int(np.argmin(dists))
            nearest_km = round(float(dists[min_i]), 1)
            bearing_deg = (math.degrees(math.atan2(float(dx_km[min_i]), float(-dy_km[min_i]))) + 360.0) % 360.0
            nearest_compass = _compass_from_degrees(bearing_deg)
        return (max_dbz_nearby, coverage_pct, nearest_km, nearest_compass)

    @staticmethod
    def _sample_field_at_pt(field_grid: np.ndarray, r_val: float, c_val: float, grid_h: int, grid_w: int) -> float:
        th, tw = field_grid.shape
        fy = max(0.0, min(float(th - 1.001), (r_val / (grid_h - 1)) * (th - 1)))
        fx = max(0.0, min(float(tw - 1.001), (c_val / (grid_w - 1)) * (tw - 1)))
        iy = int(fy)
        ix = int(fx)
        dy = fy - iy
        dx = fx - ix
        return float(
            field_grid[iy, ix] * (1.0 - dy) * (1.0 - dx)
            + field_grid[iy, ix + 1] * (1.0 - dy) * dx
            + field_grid[iy + 1, ix] * dy * (1.0 - dx)
            + field_grid[iy + 1, ix + 1] * dy * dx
        )

    def _compute_point_trajectory(
        self, row: int, col: int, f_row: float, f_col: float, cos_lat: float
    ) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float], float, int, str]:
        has_curved = bool(
            self._cum_drow_fields
            and self._cum_dcol_fields
            and all(s in self._cum_drow_fields and s in self._cum_dcol_fields for s in (1, 2, 3, 4))
        )
        step_cum_dr: Dict[int, float] = {0: 0.0}
        step_cum_dc: Dict[int, float] = {0: 0.0}
        step_trend: Dict[int, float] = {0: 0.0}
        if has_curved:
            for s in range(1, 5):
                step_cum_dr[s] = self._sample_field_at_pt(self._cum_drow_fields[s], f_row, f_col, self.GRID_H, self.GRID_W)
                step_cum_dc[s] = self._sample_field_at_pt(self._cum_dcol_fields[s], f_row, f_col, self.GRID_H, self.GRID_W)
                step_trend[s] = (
                    self._sample_field_at_pt(self._hrrr_trend_fields[s], f_row, f_col, self.GRID_H, self.GRID_W)
                    if (self._hrrr_trend_fields and s in self._hrrr_trend_fields)
                    else 0.0
                )
            if 5 in self._cum_drow_fields and 5 in self._cum_dcol_fields:
                step_cum_dr[5] = self._sample_field_at_pt(self._cum_drow_fields[5], f_row, f_col, self.GRID_H, self.GRID_W)
                step_cum_dc[5] = self._sample_field_at_pt(self._cum_dcol_fields[5], f_row, f_col, self.GRID_H, self.GRID_W)
            else:
                step_cum_dr[5] = 2.0 * step_cum_dr[4] - step_cum_dr[3]
                step_cum_dc[5] = 2.0 * step_cum_dc[4] - step_cum_dc[3]
            step_trend[5] = (
                self._sample_field_at_pt(self._hrrr_trend_fields[5], f_row, f_col, self.GRID_H, self.GRID_W)
                if (self._hrrr_trend_fields and 5 in self._hrrr_trend_fields)
                else step_trend[4]
            )
        else:
            drow_15m, dcol_15m = self._estimate_regional_motion_15m(row, col)
            for s in range(1, 6):
                step_cum_dr[s] = float(drow_15m * s)
                step_cum_dc[s] = float(dcol_15m * s)
                step_trend[s] = 0.0

        tan_dr_15m = step_cum_dr[1]
        tan_dc_15m = step_cum_dc[1]
        vy_km_15m = -tan_dr_15m * 1.11
        vx_km_15m = tan_dc_15m * (1.11 * cos_lat)
        speed_kmh = round(math.hypot(vx_km_15m, vy_km_15m) * 4.0, 1)
        motion_deg = int(round((math.degrees(math.atan2(vx_km_15m, vy_km_15m)) + 360.0) % 360.0))
        motion_compass = _compass_from_degrees(motion_deg)
        return (step_cum_dr, step_cum_dc, step_trend, speed_kmh, motion_deg, motion_compass)

    async def get_point_nowcast(
        self,
        lat: float,
        lon: float,
        temp_c: Optional[float] = None,
        dewpoint_c: Optional[float] = None,
        station_wet: bool = False,
        radar_zr_factor: float = 1.0,
        station_checked: bool = False,
        cloud_cover_low: Optional[float] = None,
        nwp_precip_active: bool = True,
        precip_type: Optional[str] = None,
        cape_jkg: Optional[float] = None,
        offset_minutes: int = 0,
        freezing_level_m: Optional[float] = None,
        elevation_m: Optional[float] = None,
    ) -> RadarLocalTelemetry:
        """
        O(1) in-memory radar nowcast alias for get_point_telemetry.
        """
        return await self.get_point_telemetry(
            lat=lat,
            lon=lon,
            temp_c=temp_c,
            dewpoint_c=dewpoint_c,
            station_wet=station_wet,
            radar_zr_factor=radar_zr_factor,
            station_checked=station_checked,
            cloud_cover_low=cloud_cover_low,
            nwp_precip_active=nwp_precip_active,
            precip_type=precip_type,
            cape_jkg=cape_jkg,
            offset_minutes=offset_minutes,
            freezing_level_m=freezing_level_m,
            elevation_m=elevation_m,
        )

    async def get_point_telemetry(
        self,
        lat: float,
        lon: float,
        temp_c: Optional[float] = None,
        dewpoint_c: Optional[float] = None,
        station_wet: bool = False,
        radar_zr_factor: float = 1.0,
        station_checked: bool = False,
        cloud_cover_low: Optional[float] = None,
        nwp_precip_active: bool = True,
        precip_type: Optional[str] = None,
        cape_jkg: Optional[float] = None,
        offset_minutes: int = 0,
        freezing_level_m: Optional[float] = None,
        elevation_m: Optional[float] = None,
    ) -> RadarLocalTelemetry:
        """
        1-minute sub-pixel Lagrangian CONUS 1km Doppler ray-caster:
        - Traces 61 1-minute steps (0..60m) upstream along the regional optical-flow storm vector
        - Uses linear-Z bilinear sub-pixel interpolation + cached Gaussian spatial-cone batch sampling
        - Queries MRMS Dual-Pol PrecipFlag + melting-layer bright-band attenuation + snow 8.0 dBZ QC
        - Supports `offset_minutes` historical/future frame probing cleanly from RAM
        """
        if not self._frames:
            await self.refresh_dataset()

        in_conus = (self.LAT_MIN <= lat <= self.LAT_MAX) and (self.LON_MIN <= lon <= self.LON_MAX)
        if not in_conus or not self._frames:
            return RadarLocalTelemetry(
                inConusGrid=False,
                currentDbz=0.0,
                maxDbzNearby=0.0,
                precipRateMmHr=0.0,
                intensityCategory="Clear",
                echoCoveragePercent=0.0,
                stormMotionKmh=38.0,
                stormMotionDegrees=68,
                stormMotionCompass="ENE",
                echoTrendDbzPer10m=0.0,
                virgaFactor=1.0,
                minuteRates60m=[0.0] * 13,
                minuteByMinuteRates=[0.0] * 61,
                minuteProbabilities60m=[0.0] * 61,
                minuteIntensityErrors60m=[0.0] * 61,
                radarPrecipPhase=None,
                minutePrecipTypes60m=(["none"] * 61 if settings.zus_accuracy_v3 else []),
            )

        if settings.zus_accuracy_v2:
            f_row = max(0.0, min(float(self.GRID_H - 1), (self.LAT_MAX - lat) / self.STEP_DEG - 0.5))
            f_col = max(0.0, min(float(self.GRID_W - 1), (lon - self.LON_MIN) / self.STEP_DEG - 0.5))
        else:
            f_row = (self.LAT_MAX - lat) / self.STEP_DEG
            f_col = (lon - self.LON_MIN) / self.STEP_DEG
        row = max(0, min(self.GRID_H - 1, int(round(f_row))))
        col = max(0, min(self.GRID_W - 1, int(round(f_col))))
        cos_lat = math.cos(math.radians(lat))

        # Dual-Pol surface phase classification + physical Z-R constants
        radar_phase: Optional[str] = None
        if settings.zus_accuracy_v3 and settings.mrms_dualpol_enabled:
            _ = mrms_dualpol_service.get_flag_at(lat, lon)
            radar_phase = mrms_dualpol_service.get_phase_at(lat, lon)

        if radar_phase in ("hail", "convective_rain"):
            resolved_phase: Optional[str] = radar_phase
        elif radar_phase == "snow" and (temp_c is None or temp_c < 4.5):
            resolved_phase = "snow"
        elif precip_type in ("snow", "sleet"):
            resolved_phase = precip_type
        elif radar_phase is not None:
            resolved_phase = radar_phase
        else:
            resolved_phase = precip_type

        is_snow_v3 = bool(settings.zus_accuracy_v3 and resolved_phase == "snow")
        min_echo_idx = 81 if is_snow_v3 else 92
        wet_idx = 81 if is_snow_v3 else 94
        min_echo_dbz = 8.0 if is_snow_v3 else 13.5
        wet_dbz = 8.0 if is_snow_v3 else 14.5

        if resolved_phase == "snow":
            zr_a, zr_b = (75.0, 2.0) if (temp_c is not None and temp_c <= -2.0) else (130.0, 2.0)
        elif resolved_phase == "sleet":
            zr_a, zr_b = 150.0, 1.8
        elif resolved_phase in ("convective_rain", "hail") or (cape_jkg is not None and cape_jkg >= 1000.0):
            zr_a, zr_b = 300.0, 1.4
        else:
            zr_a, zr_b = 200.0, 1.6

        # Sub-cloud Dewpoint Depression (LCL) & Ground-Truth METAR/Ceiling Virga Filter
        virga_factor = max(0.45, min(1.50, float(radar_zr_factor or 1.0)))
        if not station_wet and temp_c is not None and dewpoint_c is not None:
            dp_spread = max(0.0, float(temp_c) - float(dewpoint_c))
            if resolved_phase == "snow" and dp_spread >= 3.5:
                virga_factor = round(min(1.0, virga_factor), 3)
            elif dp_spread > 6.0:
                evap_mult = max(0.20, min(1.0, 1.0 - 0.065 * (dp_spread - 6.0)))
                virga_factor = round(min(1.0, virga_factor) * evap_mult, 3)

        dry_ground_truth_gate = bool(
            station_checked
            and not station_wet
            and (not nwp_precip_active or (cloud_cover_low is not None and cloud_cover_low < 35.0))
        )
        if dry_ground_truth_gate:
            virga_factor = round(min(virga_factor, 0.30 if (cloud_cover_low is not None and cloud_cover_low < 35.0) else 0.45), 3)

        k_dist_km, idx_penalty, g_w_by_lead = self._get_cone_kernel(lat)
        step_cum_dr, step_cum_dc, step_trend, speed_kmh, motion_deg, motion_compass = self._compute_point_trajectory(
            row, col, f_row, f_col, cos_lat
        )

        # Optional frame probing mode for arbitrary past/future offsets
        if offset_minutes != 0:
            target_frame = min(self._frames.values(), key=lambda f: abs(f.offset_minutes - offset_minutes))
            eval_r, eval_c = f_row, f_col
            if target_frame.is_future and not target_frame.is_prebaked:
                fut_mult = (target_frame.offset_minutes / 15.0) if target_frame.offset_minutes > 0 else 0.0
                s_idx = max(1, min(8, int(round(fut_mult)))) if (0.0 < fut_mult <= (8.5 if settings.zus_accuracy_v2 else 1e9)) else 0
                if s_idx > 0 and s_idx in self._cum_drow_fields and s_idx in self._cum_dcol_fields:
                    eval_r = f_row - self._sample_field_at_pt(self._cum_drow_fields[s_idx], f_row, f_col, self.GRID_H, self.GRID_W)
                    eval_c = f_col - self._sample_field_at_pt(self._cum_dcol_fields[s_idx], f_row, f_col, self.GRID_H, self.GRID_W)
                else:
                    eval_r = f_row - float(target_frame.advect_drow)
                    eval_c = f_col - float(target_frame.advect_dcol)

            probe_lead = max(0, min(60, abs(target_frame.offset_minutes)))
            p_dbz_arr, _, _ = self._sample_cone_stats_batch(
                target_frame.grid,
                np.array([eval_r], dtype=np.float64),
                np.array([eval_c], dtype=np.float64),
                np.array([probe_lead], dtype=np.int32),
                k_dist_km,
                idx_penalty,
                g_w_by_lead,
                zr_a,
                zr_b,
                min_echo_idx=min_echo_idx,
                wet_idx=wet_idx,
                min_echo_dbz=min_echo_dbz,
                wet_dbz=wet_dbz,
            )
            probe_dbz = float(p_dbz_arr[0])
            if target_frame.decay_indices > 0 and probe_dbz >= min_echo_dbz:
                probe_dbz = round(max(0.0, probe_dbz - target_frame.decay_indices * 0.5), 1)
                if probe_dbz < min_echo_dbz:
                    probe_dbz = 0.0

            eff_probe_dbz = _apply_bright_band_attenuation(
                probe_dbz, radar_phase, temp_c, freezing_level_m, elevation_m, cape_jkg
            )
            probe_mmhr = round(
                _mmhr_from_dbz(eff_probe_dbz, precip_type=resolved_phase, temp_c=temp_c, cape_jkg=cape_jkg),
                2,
            )
            max_dbz_nearby, coverage_pct, nearest_km, nearest_compass = self._compute_regional_box_stats(
                target_frame.grid,
                int(round(eval_r)),
                int(round(eval_c)),
                cos_lat,
                dry_ground_truth_gate=False,
                is_snow_v3=is_snow_v3,
            )
            active_type = resolved_phase or (
                "convective_rain" if (cape_jkg is not None and cape_jkg >= 1000.0 and probe_dbz >= 35.0) else "rain"
            )
            probe_types_61 = (
                ([active_type] * 61 if probe_mmhr > 0.0 else ["none"] * 61)
                if settings.zus_accuracy_v3
                else []
            )
            return RadarLocalTelemetry(
                inConusGrid=True,
                currentDbz=probe_dbz,
                maxDbzNearby=max_dbz_nearby,
                precipRateMmHr=probe_mmhr,
                intensityCategory=_classify_dbz(
                    probe_dbz if probe_mmhr >= (0.02 if is_snow_v3 else 0.08) else 0.0,
                    precip_type=resolved_phase,
                ),
                echoCoveragePercent=coverage_pct,
                nearestEchoKm=nearest_km,
                nearestEchoCompass=nearest_compass,
                stormMotionKmh=speed_kmh,
                stormMotionDegrees=motion_deg,
                stormMotionCompass=motion_compass,
                echoTrendDbzPer10m=0.0,
                virgaFactor=virga_factor,
                minuteRates60m=[0.0] * 13,
                minuteByMinuteRates=[0.0] * 61,
                minuteProbabilities60m=[0.0] * 61,
                minuteIntensityErrors60m=[0.0] * 61,
                radarPrecipPhase=(resolved_phase if settings.zus_accuracy_v3 else None),
                minutePrecipTypes60m=probe_types_61,
            )

        live_candidates = [f for f in self._frames.values() if not f.is_future]
        live_frame = live_candidates[-1] if live_candidates else list(self._frames.values())[-1]
        ref_frame = (
            live_candidates[-3]
            if len(live_candidates) >= 3
            else (live_candidates[0] if len(live_candidates) >= 2 else None)
        )
        ref_dt_mins = (
            max(5.0, (live_frame.dt - ref_frame.dt).total_seconds() / 60.0)
            if (ref_frame and ref_frame is not live_frame)
            else 10.0
        )
        grid = live_frame.grid
        ref_grid = ref_frame.grid if (ref_frame and ref_frame is not live_frame) else None

        # Compensate for MRMS scan ingest latency by advecting live_frame forward to wall-clock now
        live_dt = live_frame.dt if live_frame.dt.tzinfo else live_frame.dt.replace(tzinfo=timezone.utc)
        raw_lag_min = (datetime.now(timezone.utc) - live_dt).total_seconds() / 60.0
        lag_min = min(15.0, raw_lag_min) if 0.05 < raw_lag_min <= 25.0 else 0.0

        # Vectorized 61-step coordinate construction (t_min = 0..60; shifted by lag_min into +75m)
        leads_61 = np.arange(61, dtype=np.int32)
        eval_min_61 = leads_61.astype(np.float64) + lag_min
        step_flt_61 = eval_min_61 / 15.0
        s0_61 = np.minimum(4, np.floor(step_flt_61).astype(np.int32))
        s1_61 = np.minimum(5, s0_61 + 1)
        frac_61 = np.clip(step_flt_61 - s0_61, 0.0, 1.0)

        arr_dr = np.array([step_cum_dr[s] for s in range(6)], dtype=np.float64)
        arr_dc = np.array([step_cum_dc[s] for s in range(6)], dtype=np.float64)
        arr_tr = np.array([step_trend[s] for s in range(6)], dtype=np.float64)

        dr_t_61 = (1.0 - frac_61) * arr_dr[s0_61] + frac_61 * arr_dr[s1_61]
        dc_t_61 = (1.0 - frac_61) * arr_dc[s0_61] + frac_61 * arr_dc[s1_61]
        trend_t_61 = (1.0 - frac_61) * arr_tr[s0_61] + frac_61 * arr_tr[s1_61]

        up_r_61 = f_row - dr_t_61
        up_c_61 = f_col - dc_t_61

        live_dbzs, wet_fracs, rate_stds = self._sample_cone_stats_batch(
            grid,
            up_r_61,
            up_c_61,
            leads_61,
            k_dist_km,
            idx_penalty,
            g_w_by_lead,
            zr_a,
            zr_b,
            min_echo_idx=min_echo_idx,
            wet_idx=wet_idx,
            min_echo_dbz=min_echo_dbz,
            wet_dbz=wet_dbz,
        )

        current_dbz = float(live_dbzs[0])
        if dry_ground_truth_gate and current_dbz < 26.0:
            current_dbz = 0.0
        eff_curr_dbz = _apply_bright_band_attenuation(
            current_dbz, radar_phase, temp_c, freezing_level_m, elevation_m, cape_jkg
        )
        raw_curr_mmhr = _mmhr_from_dbz(eff_curr_dbz, precip_type=resolved_phase, temp_c=temp_c, cape_jkg=cape_jkg)
        current_mmhr = round(raw_curr_mmhr * (virga_factor if current_dbz < 26.0 else max(0.75, virga_factor)), 2)

        adv_row = int(round(float(up_r_61[0]))) if (0.0 <= up_r_61[0] < self.GRID_H) else row
        adv_col = int(round(float(up_c_61[0]))) if (0.0 <= up_c_61[0] < self.GRID_W) else col
        max_dbz_nearby, coverage_pct, nearest_km, nearest_compass = self._compute_regional_box_stats(
            grid,
            adv_row,
            adv_col,
            cos_lat,
            dry_ground_truth_gate=dry_ground_truth_gate,
            is_snow_v3=is_snow_v3,
        )

        # Batch sample previous frame along upstream tangent for Lagrangian growth/decay
        tan_step_r_1m = step_cum_dr[1] / 15.0
        tan_step_c_1m = step_cum_dc[1] / 15.0
        in_grid_61 = (up_r_61 >= 0.0) & (up_r_61 < (self.GRID_H - 1)) & (up_c_61 >= 0.0) & (up_c_61 < (self.GRID_W - 1))
        prev_r_61 = up_r_61 - tan_step_r_1m * ref_dt_mins
        prev_c_61 = up_c_61 - tan_step_c_1m * ref_dt_mins
        prev_dbzs_61 = np.zeros(61, dtype=np.float64)
        need_ref_mask = (
            in_grid_61
            & (live_dbzs >= 7.5)
            & (prev_r_61 >= 0.0)
            & (prev_r_61 < (self.GRID_H - 1))
            & (prev_c_61 >= 0.0)
            & (prev_c_61 < (self.GRID_W - 1))
        )
        has_ref_mask = np.zeros(61, dtype=bool)
        if ref_grid is not None and np.any(need_ref_mask):
            p_dbz_sub, _, _ = self._sample_cone_stats_batch(
                ref_grid,
                prev_r_61[need_ref_mask],
                prev_c_61[need_ref_mask],
                leads_61[need_ref_mask],
                k_dist_km,
                idx_penalty,
                g_w_by_lead,
                zr_a,
                zr_b,
                min_echo_idx=min_echo_idx,
                wet_idx=wet_idx,
                min_echo_dbz=min_echo_dbz,
                wet_dbz=wet_dbz,
            )
            prev_dbzs_61[need_ref_mask] = p_dbz_sub
            has_ref_mask = need_ref_mask

        minute_by_minute: List[float] = []
        step_wet_fracs: List[float] = []
        step_proj_dbzs: List[float] = []
        step_rate_stds: List[float] = []
        step_eff_vfs: List[float] = []
        trend_samples: List[float] = []

        for t_min in range(61):
            if in_grid_61[t_min]:
                live_dbz = float(live_dbzs[t_min])
                wet_frac = float(wet_fracs[t_min])
                rate_std = float(rate_stds[t_min])
                proj_dbz = live_dbz
                if has_ref_mask[t_min]:
                    prev_dbz = float(prev_dbzs_61[t_min])
                    max_pos_rate = 0.15 if (settings.zus_accuracy_v2 and prev_dbz < min_echo_dbz) else 0.45
                    rate_per_min = max(-0.45, min(max_pos_rate, (live_dbz - prev_dbz) / ref_dt_mins))
                    trend_samples.append(rate_per_min * 10.0)
                    tau = 20.0
                    eval_t = float(eval_min_61[t_min])
                    delta_dbz = rate_per_min * tau * (1.0 - math.exp(-eval_t / tau))
                    proj_dbz = max(0.0, min(65.0, live_dbz + delta_dbz))

                dist_km = math.hypot(-dr_t_61[t_min] * 1.11, dc_t_61[t_min] * 1.11 * cos_lat)
                damp_factor = 1.0 / (1.0 + (dist_km / 60.0))
                trend_t = float(trend_t_61[t_min])

                if proj_dbz >= min_echo_dbz and abs(trend_t) > 1e-4:
                    eff_hrrr_dbz = (trend_t * 0.5) * damp_factor
                    proj_dbz = max(0.0, min(65.0, proj_dbz + eff_hrrr_dbz))
                elif settings.zus_accuracy_v2 and proj_dbz < min_echo_dbz and t_min >= 20 and trend_t >= 3.0:
                    proj_dbz = min(35.0, 14.5 + (trend_t - 2.0) * 1.2 * damp_factor)
                    wet_frac = max(wet_frac, min(0.65, 0.25 + (trend_t - 3.0) * 0.1))

                if dry_ground_truth_gate and proj_dbz < 26.0:
                    proj_dbz = 0.0
                    wet_frac = 0.0

                eff_proj_dbz = _apply_bright_band_attenuation(
                    proj_dbz, radar_phase, temp_c, freezing_level_m, elevation_m, cape_jkg
                )
                raw_rate = _mmhr_from_dbz(eff_proj_dbz, precip_type=resolved_phase, temp_c=temp_c, cape_jkg=cape_jkg)
                eff_vf = virga_factor if proj_dbz < 26.0 else max(0.75, virga_factor)
                minute_by_minute.append(round(raw_rate * eff_vf, 2))
                step_wet_fracs.append(wet_frac)
                step_proj_dbzs.append(proj_dbz)
                step_rate_stds.append(rate_std)
                step_eff_vfs.append(eff_vf)
            else:
                minute_by_minute.append(0.0)
                step_wet_fracs.append(0.0)
                step_proj_dbzs.append(0.0)
                step_rate_stds.append(0.0)
                step_eff_vfs.append(1.0)

        # Light 3-point [0.25, 0.50, 0.25] temporal filter across 1-min steps to remove stairsteps
        min_rate_keep = 0.01 if is_snow_v3 else 0.04
        smoothed_61: List[float] = []
        for i in range(61):
            if i == 0 or i == 60:
                smoothed_61.append(minute_by_minute[i])
            else:
                v = 0.25 * minute_by_minute[i - 1] + 0.50 * minute_by_minute[i] + 0.25 * minute_by_minute[i + 1]
                smoothed_61.append(round(v, 2) if v >= min_rate_keep else 0.0)

        int_conf_base = 8.0 if is_snow_v3 else 14.0
        minute_probs_61: List[float] = []
        minute_errs_61: List[float] = []
        minute_types_61: List[str] = []
        for t_min in range(61):
            f_rate = smoothed_61[t_min]
            w_frac = step_wet_fracs[t_min]
            p_dbz = step_proj_dbzs[t_min]
            r_std = step_rate_stds[t_min]
            e_vf = step_eff_vfs[t_min]

            int_conf = min(1.0, max(0.0, (p_dbz - int_conf_base) / 14.0))
            raw_prob = (0.65 * w_frac + 0.35 * int_conf) if (w_frac > 0.0 or int_conf > 0.0) else 0.0
            if dry_ground_truth_gate:
                raw_prob *= min(1.0, virga_factor)
            if f_rate < min_rate_keep and w_frac < 0.08:
                raw_prob = 0.0
            prob_val = round(max(0.0, min(1.0, raw_prob)), 2)

            if f_rate == 0.0 and prob_val == 0.0:
                err_val = 0.0
            else:
                err_val = round(max(r_std * e_vf, f_rate * (0.10 + 0.0035 * t_min)), 3)

            minute_probs_61.append(prob_val)
            minute_errs_61.append(err_val)

            if settings.zus_accuracy_v3:
                if f_rate <= 0.0:
                    minute_types_61.append("none")
                elif resolved_phase == "hail":
                    minute_types_61.append("hail" if p_dbz >= 44.0 else "convective_rain")
                elif resolved_phase:
                    minute_types_61.append(resolved_phase)
                elif cape_jkg is not None and cape_jkg >= 1000.0 and p_dbz >= 35.0:
                    minute_types_61.append("convective_rain")
                elif temp_c is not None and temp_c <= 0.5:
                    minute_types_61.append("snow")
                else:
                    minute_types_61.append("rain")

        minute_rates_13 = [smoothed_61[t] for t in range(0, 61, 5)]
        avg_trend_10m = round(sum(trend_samples) / len(trend_samples), 2) if trend_samples else 0.0

        return RadarLocalTelemetry(
            inConusGrid=True,
            currentDbz=current_dbz,
            maxDbzNearby=max_dbz_nearby,
            precipRateMmHr=current_mmhr,
            intensityCategory=_classify_dbz(
                current_dbz if current_mmhr >= (0.02 if is_snow_v3 else 0.08) else 0.0,
                precip_type=resolved_phase,
            ),
            echoCoveragePercent=coverage_pct,
            nearestEchoKm=nearest_km,
            nearestEchoCompass=nearest_compass,
            stormMotionKmh=speed_kmh,
            stormMotionDegrees=motion_deg,
            stormMotionCompass=motion_compass,
            echoTrendDbzPer10m=avg_trend_10m,
            virgaFactor=virga_factor,
            minuteRates60m=minute_rates_13,
            minuteByMinuteRates=smoothed_61,
            minuteProbabilities60m=minute_probs_61,
            minuteIntensityErrors60m=minute_errs_61,
            radarPrecipPhase=(resolved_phase if settings.zus_accuracy_v3 else None),
            minutePrecipTypes60m=minute_types_61,
        )

    async def _prewarm_viewport_tiles(self, lat: float, lon: float, z: int = 8) -> None:
        """Pre-slices and caches the 3x3 viewport tile neighborhood across all timeline frames in RAM."""
        if not (self.LAT_MIN <= lat <= self.LAT_MAX and self.LON_MIN <= lon <= self.LON_MAX):
            return
        try:
            n = 2.0 ** z
            cx = int(math.floor(((lon + 180.0) / 360.0) * n))
            lat_rad = math.radians(max(-85.0, min(85.0, lat)))
            cy = int(math.floor(((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0) * n))
            frame_ids = list(self._frames.keys())
            for fid in frame_ids:
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        tx, ty = cx + dx, cy + dy
                        if 0 <= tx < int(n) and 0 <= ty < int(n):
                            ck = f"{fid}:{z}:{tx}:{ty}"
                            if ck not in self._tile_cache:
                                await self.get_tile_png(fid, z, tx, ty)
        except Exception:
            pass

    def _build_regional_pack_sync(
        self, snap_lat: float, snap_lon: float, size_px: int = 768
    ) -> Dict[str, Any]:
        """
        Slices all 14 timeline frames (-45m to +2h) in a single vectorized pass into continuous
        768x768 WebMercator regional PNG images (~800km x 800km span, ~1km/px) with sub-pixel
        bilinear contour anti-aliasing and zero tile seams.
        """
        u_c = (snap_lon + 180.0) / 360.0
        lat_rad = math.radians(max(-80.0, min(80.0, snap_lat)))
        v_c = (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0

        half_span = 0.0135  # ~9.7 deg lon x ~7.2 deg lat (~800km x 800km regional box)
        u_min, u_max = u_c - half_span, u_c + half_span
        v_min, v_max = v_c - half_span, v_c + half_span

        lon_west = u_min * 360.0 - 180.0
        lon_east = u_max * 360.0 - 180.0
        lat_north = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * v_min))))
        lat_south = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * v_max))))

        t = (np.arange(size_px, dtype=np.float64) + 0.5) / float(size_px)
        u_arr = u_min + t * (u_max - u_min)
        v_arr = v_min + t * (v_max - v_min)

        lons = u_arr * 360.0 - 180.0
        merc_y = math.pi * (1.0 - 2.0 * v_arr)
        lats = np.degrees(np.arctan(np.sinh(merc_y)))

        base_cols = (lons - self.LON_MIN) / self.STEP_DEG - 0.5
        base_rows = (self.LAT_MAX - lats) / self.STEP_DEG - 0.5

        # Precompute trajectory grid bilinear weights once for all frames
        sample_grid = next(iter(self._cum_drow_fields.values()), None)
        if sample_grid is not None:
            th, tw = sample_grid.shape
        else:
            th, tw = 110, 245

        fy = np.clip((base_rows / (self.GRID_H - 1)) * (th - 1), 0.0, th - 1.001)
        fx = np.clip((base_cols / (self.GRID_W - 1)) * (tw - 1), 0.0, tw - 1.001)
        iy = fy.astype(np.int32)
        ix = fx.astype(np.int32)
        dy = (fy - iy)[:, None]
        dx = (fx - ix)[None, :]
        iy0 = iy[:, None]
        iy1 = (iy + 1)[:, None]
        ix0 = ix[None, :]
        ix1 = (ix + 1)[None, :]

        frames_b64: Dict[str, str] = {}
        frames_meta: List[Dict[str, Any]] = []
        encode_jobs: List[Tuple[str, np.ndarray, Optional[np.ndarray]]] = []
        use_phase = bool(settings.radar_precip_phase_colors)

        for f in self._frames.values():
            fut_mult = (
                0.0
                if f.is_prebaked
                else ((f.offset_minutes / 15.0) if (f.is_future and f.offset_minutes > 0) else 0.0)
            )
            step_idx = max(1, min(8, int(round(fut_mult)))) if (0.0 < fut_mult <= (8.5 if settings.zus_accuracy_v2 else 1e9)) else 0
            ph_rows: Optional[np.ndarray] = None
            ph_cols: Optional[np.ndarray] = None

            if (
                step_idx > 0
                and step_idx in self._cum_drow_fields
                and step_idx in self._cum_dcol_fields
            ):
                cum_dr_grid = self._cum_drow_fields[step_idx]
                cum_dc_grid = self._cum_dcol_fields[step_idx]
                drow_2d = (
                    cum_dr_grid[iy0, ix0] * (1.0 - dy) * (1.0 - dx)
                    + cum_dr_grid[iy0, ix1] * (1.0 - dy) * dx
                    + cum_dr_grid[iy1, ix0] * dy * (1.0 - dx)
                    + cum_dr_grid[iy1, ix1] * dy * dx
                )
                dcol_2d = (
                    cum_dc_grid[iy0, ix0] * (1.0 - dy) * (1.0 - dx)
                    + cum_dc_grid[iy0, ix1] * (1.0 - dy) * dx
                    + cum_dc_grid[iy1, ix0] * dy * (1.0 - dx)
                    + cum_dc_grid[iy1, ix1] * dy * dx
                )
                rows_2d = base_rows[:, None] - drow_2d
                cols_2d = base_cols[None, :] - dcol_2d
                ph_rows, ph_cols = rows_2d, cols_2d
                valid_mask = (
                    (rows_2d >= 0.0)
                    & (rows_2d <= self.GRID_H - 1)
                    & (cols_2d >= 0.0)
                    & (cols_2d <= self.GRID_W - 1)
                )
                if not np.any(valid_mask):
                    frames_b64[f.frame_id] = ""
                    frames_meta.append(
                        {
                            "frameId": f.frame_id,
                            "timestamp": f.timestamp,
                            "label": f.label,
                            "offsetMinutes": f.offset_minutes,
                            "isFuture": f.is_future,
                        }
                    )
                    continue

                sub = self._sample_bilinear_smooth(
                    f.grid, rows_2d, cols_2d, valid_mask, smooth_contours=True
                )
                if sub is not None and step_idx in self._hrrr_trend_fields:
                    tr_grid = self._hrrr_trend_fields[step_idx]
                    trend_2d = (
                        tr_grid[iy0, ix0] * (1.0 - dy) * (1.0 - dx)
                        + tr_grid[iy0, ix1] * (1.0 - dy) * dx
                        + tr_grid[iy1, ix0] * dy * (1.0 - dx)
                        + tr_grid[iy1, ix1] * dy * dx
                    )
                    active_echo = sub >= 86
                    if np.any(active_echo):
                        mod = np.clip(sub.astype(np.float32) + trend_2d, 84.0, 195.0).astype(np.uint8)
                        sub = np.where(active_echo, mod, sub)
            else:
                f_rows = base_rows - float(f.advect_drow)
                f_cols = base_cols - float(f.advect_dcol)
                ph_rows, ph_cols = f_rows, f_cols
                valid_r = (f_rows >= 0.0) & (f_rows <= self.GRID_H - 1)
                valid_c = (f_cols >= 0.0) & (f_cols <= self.GRID_W - 1)
                if not np.any(valid_r) or not np.any(valid_c):
                    frames_b64[f.frame_id] = ""
                    frames_meta.append(
                        {
                            "frameId": f.frame_id,
                            "timestamp": f.timestamp,
                            "label": f.label,
                            "offsetMinutes": f.offset_minutes,
                            "isFuture": f.is_future,
                        }
                    )
                    continue

                valid_mask = valid_r[:, None] & valid_c[None, :]
                sub = self._sample_bilinear_smooth(
                    f.grid, f_rows, f_cols, valid_mask, smooth_contours=True
                )

            if sub is not None and f.decay_indices > 0:
                core_mask = sub > 130
                if np.any(core_mask):
                    sub[core_mask] = np.maximum(
                        126, sub[core_mask].astype(np.int16) - f.decay_indices * 2
                    ).astype(np.uint8)

            if sub is None or int(sub.max()) < 86:
                frames_b64[f.frame_id] = ""
            else:
                ph_sub = (
                    self._sample_phase_4km(f.phase_grid, ph_rows, ph_cols)
                    if (use_phase and f.phase_grid is not None and ph_rows is not None and ph_cols is not None)
                    else None
                )
                encode_jobs.append((f.frame_id, sub, ph_sub))

            frames_meta.append(
                {
                    "frameId": f.frame_id,
                    "timestamp": f.timestamp,
                    "label": f.label,
                    "offsetMinutes": f.offset_minutes,
                    "isFuture": f.is_future,
                }
            )

        if encode_jobs:
            def _encode_pack_item(item: Tuple[str, np.ndarray, Optional[np.ndarray]]) -> Tuple[str, str]:
                fid, arr_sub, arr_ph = item
                raw_png = (
                    _encode_phase_palette_png_bytes(arr_sub, arr_ph, optimize=False)
                    if arr_ph is not None
                    else _encode_palette_png_bytes(arr_sub, optimize=False)
                )
                return (fid, base64.b64encode(raw_png).decode("ascii"))

            for fid, b64_str in self._pack_executor.map(_encode_pack_item, encode_jobs):
                frames_b64[fid] = b64_str

        return {
            "inConus": True,
            "precipPhasePalette": use_phase,
            "bounds": [
                [round(lat_south, 5), round(lon_west, 5)],
                [round(lat_north, 5), round(lon_east, 5)],
            ],
            "sizePx": size_px,
            "frames": frames_meta,
            "images": frames_b64,
        }

    async def get_regional_pack(self, lat: float, lon: float) -> Dict[str, Any]:
        if not self._frames:
            await self.refresh_dataset()

        if not (self.LAT_MIN <= lat <= self.LAT_MAX and self.LON_MIN <= lon <= self.LON_MAX):
            return {"inConus": False, "bounds": None, "frames": [], "images": {}}

        snap_lat = round(lat * 4.0) / 4.0
        snap_lon = round(lon * 4.0) / 4.0
        live_fid = next((f.frame_id for f in reversed(list(self._frames.values())) if not f.is_future), "latest")
        cache_key = (
            f"regpack_12h:p{int(settings.radar_precip_phase_colors)}:"
            f"g{int(settings.radar_hrrr_surface_gate)}:{live_fid}:{snap_lat:.2f}:{snap_lon:.2f}"
        )

        if not hasattr(self, "_regional_pack_cache"):
            self._regional_pack_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()

        if cache_key in self._regional_pack_cache:
            self._regional_pack_cache.move_to_end(cache_key)
            return self._regional_pack_cache[cache_key]

        pack = await asyncio.to_thread(self._build_regional_pack_sync, snap_lat, snap_lon, 768)
        self._regional_pack_cache[cache_key] = pack
        if len(self._regional_pack_cache) > 40:
            self._regional_pack_cache.popitem(last=False)
        return pack

    async def get_viewport_tile_pack(
        self, lat: float, lon: float, z_levels: Tuple[int, ...] = (7, 8), radius: int = 2
    ) -> Dict[str, Any]:
        """
        Returns a single-request atomic tile bundle containing all viewport WebMercator tiles
        across all timeline frames in RAM (encoded as base64 PNG strings, or "" for empty tiles).
        Eliminates sequential HTTP tile requests and guarantees 0-flicker instant playback.
        """
        if not self._frames:
            await self.refresh_dataset()

        tiles_out: Dict[str, str] = {}
        aliases: Dict[str, str] = {}
        if self._frames:
            for alias_id, off in [
                ("past_45m", -45),
                ("past_30m", -30),
                ("past_20m", -20),
                ("past_15m", -15),
                ("past_10m", -10),
                ("past_5m", -5),
                ("latest", 0),
                ("nowcast_p15m", 15),
                ("nowcast_p30m", 30),
                ("nowcast_p45m", 45),
                ("nowcast_p60m", 60),
                ("nowcast_p90m", 90),
                ("nowcast_p120m", 120),
                ("nowcast_p150m", 150),
                ("nowcast_p180m", 180),
                ("nowcast_p210m", 210),
                ("nowcast_p240m", 240),
                ("nowcast_p270m", 270),
                ("nowcast_p300m", 300),
                ("nowcast_p330m", 330),
                ("nowcast_p360m", 360),
                ("nowcast_p390m", 390),
                ("nowcast_p420m", 420),
                ("nowcast_p450m", 450),
                ("nowcast_p480m", 480),
                ("nowcast_p510m", 510),
                ("nowcast_p540m", 540),
                ("nowcast_p570m", 570),
                ("nowcast_p600m", 600),
            ]:
                best_f = min(self._frames.values(), key=lambda f: abs(f.offset_minutes - off))
                aliases[alias_id] = best_f.frame_id

        if not (self.LAT_MIN <= lat <= self.LAT_MAX and self.LON_MIN <= lon <= self.LON_MAX):
            return {"inConus": False, "aliases": aliases, "tiles": tiles_out}

        lat_rad = math.radians(max(-85.0, min(85.0, lat)))
        frame_ids = list(self._frames.keys())

        for z in z_levels:
            n = 2.0 ** z
            cx = int(math.floor(((lon + 180.0) / 360.0) * n))
            cy = int(
                math.floor(
                    ((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0) * n
                )
            )
            for fid in frame_ids:
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        tx, ty = cx + dx, cy + dy
                        if 0 <= tx < int(n) and 0 <= ty < int(n):
                            png_bytes = await self.get_tile_png(fid, z, tx, ty)
                            key = f"{fid}:{z}:{tx}:{ty}"
                            if png_bytes == EMPTY_TILE_PNG or len(png_bytes) <= 120:
                                tiles_out[key] = ""
                            else:
                                tiles_out[key] = base64.b64encode(png_bytes).decode("ascii")

        return {
            "inConus": True,
            "center": [round(lat, 4), round(lon, 4)],
            "zLevels": list(z_levels),
            "radius": radius,
            "frameIds": frame_ids,
            "aliases": aliases,
            "tiles": tiles_out,
        }

    async def get_manifest(
        self, lat: Optional[float] = None, lon: Optional[float] = None, base_url: str = ""
    ) -> RadarManifestResponse:
        if not self._frames:
            await self.refresh_dataset()

        prefix = base_url.rstrip("/") if base_url else ""
        frames_out: List[RadarFrameModel] = []
        for f in self._frames.values():
            frames_out.append(
                RadarFrameModel(
                    frameId=f.frame_id,
                    timestamp=f.timestamp,
                    isoTime=f.dt.isoformat(),
                    label=f.label,
                    offsetMinutes=f.offset_minutes,
                    isFuture=f.is_future,
                    tileUrlTemplate=f"{prefix}/api/v1/radar/tiles/{f.frame_id}/{{z}}/{{x}}/{{y}}.png?v=12",
                )
            )

        local_telemetry: Optional[RadarLocalTelemetry] = None
        if lat is not None and lon is not None:
            local_telemetry = await self.get_point_telemetry(lat, lon)
            asyncio.create_task(self._prewarm_viewport_tiles(lat, lon, z=8))

        unique_grids = {id(f.grid): f.grid for f in self._frames.values()}
        ram_mb = round(sum(g.nbytes for g in unique_grids.values()) / (1024 * 1024), 1)
        tile_ram_kb = round(sum(len(b) for b in self._tile_cache.values()) / 1024, 1)

        return RadarManifestResponse(
            datasetId="zus-conus-doppler-1km",
            gridResolutionKm=1.0,
            bounds=[self.LAT_MIN, self.LON_MIN, self.LAT_MAX, self.LON_MAX],
            frames=frames_out,
            localTelemetry=local_telemetry,
            precipPhasePalette=bool(settings.radar_precip_phase_colors),
            cacheStats={
                "framesInRam": len(self._frames),
                "masterGridRamMb": ram_mb,
                "cachedTilesCount": len(self._tile_cache),
                "tileCacheRamKb": tile_ram_kb,
                "flowEngine": self._active_flow_engine,
                "lastIngestedAt": self._last_ingested_at.isoformat() if self._last_ingested_at else None,
                "lastBackfillAt": self._last_backfill_at.isoformat() if self._last_backfill_at else None,
                "totalBackfilledSession": self._total_backfilled_frames,
            },
        )


doppler_service = DopplerRadarService()
