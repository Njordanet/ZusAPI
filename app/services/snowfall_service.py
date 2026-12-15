"""
Regional snowfall forecast service.

Every refresh pulls the latest hourly snowfall guidance (expected value plus 10th/90th
percentiles), keeps running totals on the native 2.5 km CONUS grid as float16 memmaps on
disk, and answers three kinds of questions cheaply:

  * total snow between any two forecast hours  -> cum[h1] - cum[h0]   (one subtraction)
  * WebMercator PNG tiles for that window       -> bilinear sample of the two slices
  * point / area statistics for a window        -> same sampling, masked by a polygon

Heavy work (download + GRIB2 decode) runs in a background loop and a worker thread, never
in the request path. Tiles for a given (run, window) are immutable and safe to cache.
"""
from __future__ import annotations

import asyncio
import io
import json
import math
import re
import shutil
import threading
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from app.config import settings
from app.services.http_client import http_pool
from app.services.mrms_dualpol_service import _trim_process_heap

try:  # GRIB2 decoder (present in the production image)
    import eccodes  # type: ignore
except Exception:  # pragma: no cover - optional locally
    eccodes = None  # type: ignore[assignment]

BUCKET_URL = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
M_TO_IN = 39.3701
VARIANTS: Dict[str, str] = {
    "det": "",
    "p10": "10% level",
    "p25": "25% level",
    "p50": "50% level",
    "p75": "75% level",
    "p90": "90% level",
}
PCT_LEVELS: Tuple[Tuple[str, float], ...] = (("p10", 0.10), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90))
PCT_VARIANTS: Tuple[str, ...] = tuple(k for k, _ in PCT_LEVELS)
CHANCE_THRESHOLDS_IN: Tuple[float, ...] = (0.5, 1, 2, 3, 4, 6, 8, 12, 18, 24)
CHANCE_THRESHOLDS_CM: Tuple[float, ...] = (1, 2, 5, 10, 15, 20, 30, 45, 60)
TILE_SIZE = 256
MAX_NATIVE_ZOOM = 9
SNOW_PALETTE_VERSION = 2

# Snowfall bands (inches) -> colour. Index 0 of the PNG palette is transparent.
# Blues (T–4") stay pure blue with zero purple cast; 4"+ steps cleanly into violet -> magenta -> coral -> cream.
SNOW_BANDS: List[Tuple[float, str, str]] = [
    (0.1, "#bae6fd", "T–1"),
    (1.0, "#60b6ff", "1–2"),
    (2.0, "#2582f6", "2–3"),
    (3.0, "#1d4ed8", "3–4"),
    (4.0, "#8b3cf7", "4–6"),
    (6.0, "#d946ef", "6–8"),
    (8.0, "#f43f8e", "8–12"),
    (12.0, "#ff6b6b", "12–18"),
    (18.0, "#ffa96b", "18–24"),
    (24.0, "#fef0c7", "24+"),
]

WINTER_EVENT_KEYWORDS = (
    "Winter Storm", "Winter Weather", "Blizzard", "Lake Effect Snow", "Ice Storm",
    "Snow Squall", "Heavy Snow",
)


def is_winter_event(event: str) -> bool:
    return any(k.lower() in (event or "").lower() for k in WINTER_EVENT_KEYWORDS)


def _build_palette() -> Tuple[bytes, np.ndarray]:
    pal = [0, 0, 0]
    for _, hexc, _ in SNOW_BANDS:
        pal += [int(hexc[i:i + 2], 16) for i in (1, 3, 5)]
    pal += [0, 0, 0] * (256 - len(pal) // 3)
    thresholds = np.array([b[0] for b in SNOW_BANDS], dtype=np.float32)
    return bytes(pal), thresholds


_PALETTE, _THRESHOLDS = _build_palette()


def encode_snow_png(total_in: np.ndarray, valid: Optional[np.ndarray] = None) -> bytes:
    """Paletted PNG: index 0 transparent, 1..N = snowfall bands."""
    idx = np.searchsorted(_THRESHOLDS, np.nan_to_num(total_in, nan=0.0), side="right").astype(np.uint8)
    if valid is not None:
        idx[~valid] = 0
    img = Image.fromarray(idx)  # uint8 2-D -> "L"
    img = img.convert("P")
    img.putpalette(_PALETTE)
    buf = io.BytesIO()
    img.save(buf, format="PNG", transparency=0, optimize=False)
    return buf.getvalue()


_EMPTY_TILE = encode_snow_png(np.zeros((TILE_SIZE, TILE_SIZE), np.float32))


# ---------------------------------------------------------------------------------------
# Grid projection: spherical Lambert conformal, parameters read from the GRIB2 message
# ---------------------------------------------------------------------------------------
class LambertGrid:
    def __init__(self, g: Dict[str, Any]):
        r = float(g["radius"])
        p1 = math.radians(float(g["Latin1InDegrees"]))
        p2 = math.radians(float(g["Latin2InDegrees"]))
        if abs(p1 - p2) < 1e-9:
            n = math.sin(p1)
        else:
            n = math.log(math.cos(p1) / math.cos(p2)) / math.log(
                math.tan(math.pi / 4 + p2 / 2) / math.tan(math.pi / 4 + p1 / 2)
            )
        self.n, self.r = n, r
        self.F = math.cos(p1) * math.tan(math.pi / 4 + p1 / 2) ** n / n
        self.lon0 = math.radians(((float(g["LoVInDegrees"]) + 180.0) % 360.0) - 180.0)
        self.rho0 = r * self.F / math.tan(math.pi / 4 + math.radians(float(g["LaDInDegrees"])) / 2) ** n
        self.dx, self.dy = float(g["DxInMetres"]), float(g["DyInMetres"])
        self.nx, self.ny = int(g["Nx"]), int(g["Ny"])
        lon1 = ((float(g["longitudeOfFirstGridPointInDegrees"]) + 180.0) % 360.0) - 180.0
        x1, y1 = self._xy(np.array([float(g["latitudeOfFirstGridPointInDegrees"])]), np.array([lon1]))
        self.x1, self.y1 = float(x1[0]), float(y1[0])

    def _xy(self, lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        la, lo = np.radians(lat), np.radians(lon)
        rho = self.r * self.F / np.tan(np.pi / 4 + la / 2) ** self.n
        th = self.n * (((lo - self.lon0) + np.pi) % (2 * np.pi) - np.pi)
        return rho * np.sin(th), self.rho0 - rho * np.cos(th)

    def fractional_index(self, lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(row, col) as floats for bilinear sampling, plus in-grid mask. Row 0 is the south edge."""
        x, y = self._xy(lat, lon)
        fi = (x - self.x1) / self.dx
        fj = (y - self.y1) / self.dy
        ok = (fi >= 0) & (fi <= self.nx - 1) & (fj >= 0) & (fj <= self.ny - 1)
        return np.clip(fj, 0, self.ny - 1.001), np.clip(fi, 0, self.nx - 1.001), ok


def sample_window(cum: np.ndarray, k0: int, k1: int, fj: np.ndarray, fi: np.ndarray) -> np.ndarray:
    """Bilinear sample of (cum[k1] - cum[k0]) at fractional grid positions."""
    j0 = np.floor(fj).astype(np.int64)
    i0 = np.floor(fi).astype(np.int64)
    dj = (fj - j0).astype(np.float32)
    di = (fi - i0).astype(np.float32)
    a, b = cum[k1], cum[k0]

    def at(jj: np.ndarray, ii: np.ndarray) -> np.ndarray:
        return a[jj, ii].astype(np.float32) - b[jj, ii].astype(np.float32)

    v = (at(j0, i0) * (1 - di) + at(j0, i0 + 1) * di) * (1 - dj) + (
        at(j0 + 1, i0) * (1 - di) + at(j0 + 1, i0 + 1) * di
    ) * dj
    return np.clip(v, 0.0, None)


def tile_latlon(z: int, x: int, y: int, size: int = TILE_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    n = 2.0 ** z
    px = (np.arange(size) + 0.5) / size
    lon = (x + px) / n * 360.0 - 180.0
    merc = math.pi * (1 - 2 * (y + px) / n)
    lat = np.degrees(np.arctan(np.sinh(merc)))
    return np.meshgrid(lat, lon, indexing="ij")


def decode_snow_message(buf: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode one snowfall GRIB2 message to inches on a (Ny, Nx) grid, south row first."""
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
                "Nx", "Ny", "Latin1InDegrees", "Latin2InDegrees", "LoVInDegrees", "LaDInDegrees",
                "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
                "DxInMetres", "DyInMetres", "jScansPositively", "radius",
            )
            if eccodes.codes_is_defined(gid, k)
        }
    finally:
        eccodes.codes_release(gid)
    grid = unflip_alternate_rows(vals.reshape(ny, nx), alt)
    return np.clip(grid, 0.0, None) * M_TO_IN, meta


def unflip_alternate_rows(grid: np.ndarray, alternative_row_scanning: bool) -> np.ndarray:
    """Boustrophedonic storage: every odd row is stored right-to-left."""
    if alternative_row_scanning:
        grid = grid.copy()
        grid[1::2] = grid[1::2, ::-1]
    return grid


# ---------------------------------------------------------------------------------------
# Index (.idx) parsing helpers
# ---------------------------------------------------------------------------------------
def parse_idx(text: str) -> List[Tuple[int, str]]:
    out: List[Tuple[int, str]] = []
    for line in (text or "").strip().splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[1].isdigit():
            out.append((int(parts[1]), parts[2]))
    return out


def find_snow_ranges(idx: List[Tuple[int, str]], a: int, b: int) -> Dict[str, Tuple[int, Optional[int]]]:
    """Byte ranges of the a-b hour snowfall accumulation, per variant."""
    pat = re.compile(rf"ASNOW:surface:{a}-{b} hour acc(?: fcst|@\(fcst,dt=\d+ hour\),missing=0):?(.*)$")
    found: Dict[str, Tuple[int, Optional[int]]] = {}
    for i, (off, desc) in enumerate(idx):
        if "prob" in desc:
            continue
        m = pat.search(desc)
        if not m:
            continue
        tail = m.group(1).strip(":").strip()
        for name, label in VARIANTS.items():
            if tail == label:
                end = idx[i + 1][0] - 1 if i + 1 < len(idx) else None
                found[name] = (off, end)
    return found


def chain_hourly(idxs: Dict[int, List[Tuple[int, str]]]) -> List[Tuple[int, int, Dict[str, Tuple[int, Optional[int]]]]]:
    """Contiguous accumulation chain from hour 0 using whatever windows the run publishes."""
    steps, last = [], 0
    for fh in sorted(idxs):
        if fh <= last:
            continue
        ranges = find_snow_ranges(idxs[fh], last, fh)
        if "det" in ranges:
            steps.append((last, fh, ranges))
            last = fh
    return steps


def chain_six_hour(idxs: Dict[int, List[Tuple[int, str]]]) -> List[Tuple[int, int, Dict[str, Tuple[int, Optional[int]]]]]:
    """Contiguous chain of 6-hour percentile windows (fewer pieces summed = saner range)."""
    out: List[Tuple[int, int, Dict[str, Tuple[int, Optional[int]]]]] = []
    for fh in sorted(idxs):
        if fh < 6:
            continue
        r = {k: v for k, v in find_snow_ranges(idxs[fh], fh - 6, fh).items() if k in PCT_VARIANTS}
        if "p10" in r and "p90" in r and (not out or out[-1][1] == fh - 6):
            out.append((fh - 6, fh, r))
    return out


# ---------------------------------------------------------------------------------------
# Uncertainty: percentiles -> likely range, chance of at least X, confidence
# ---------------------------------------------------------------------------------------
def monotonic_quantiles(q: Dict[str, float]) -> Dict[str, float]:
    """Percentiles summed over a window can cross slightly; force p10 <= p25 <= ... <= p90."""
    out: Dict[str, float] = {}
    last = 0.0
    for name in PCT_VARIANTS:
        if name in q:
            last = max(last, float(q[name]))
            out[name] = last
    return out


def exceedance_probability(x: float, q: Dict[str, float]) -> float:
    """P(total >= x) from window percentiles: piecewise-linear between them, exponential tail above p90."""
    if x <= 0.0:
        return 1.0
    knots = [(0.0, 1.0)] + [(float(q[k]), 1.0 - p) for k, p in PCT_LEVELS if k in q]
    for (x0, s0), (x1, s1) in zip(knots, knots[1:]):
        if x0 < x <= x1:
            return s0 + (s1 - s0) * (x - x0) / (x1 - x0)
    top_x, top_s = knots[-1]
    if len(knots) >= 3 and top_x > knots[-2][0]:
        prev_x, prev_s = knots[-2]
        scale = (top_x - prev_x) / math.log(prev_s / top_s)
    else:
        scale = max(0.25 * top_x, 0.1)
    return top_s * math.exp(-(x - top_x) / scale)


def _round_probability(p: float) -> int:
    pct = 100.0 * p
    if 10.0 <= pct <= 90.0:
        pct = 5.0 * round(pct / 5.0)
    return int(min(99, max(1, round(pct))))


def pick_chances(q: Dict[str, float], thresholds: Sequence[float], per_inch: float = 1.0, limit: int = 4) -> List[Dict[str, float]]:
    """Up to `limit` "chance of at least" thresholds that say the most (probabilities strictly between 5% and 95%).

    `per_inch` converts a threshold to inches (1 for inches, 1/2.54 for centimetres).
    """
    if not q or max(q.values()) <= 0.0:
        return []
    probs = [(t, exceedance_probability(t * per_inch, q)) for t in thresholds]
    idx = [i for i, (_, p) in enumerate(probs) if 0.05 < p < 0.95]
    if not idx:
        best = max(range(len(probs)), key=lambda i: probs[i][1])
        idx = [best] if probs[best][1] >= 0.01 else []
    elif len(idx) > limit:
        # Plenty to choose from: skip sub-inch steps (0.5", 1–2 cm) first
        while len(idx) > limit and probs[idx[0]][0] * per_inch < 0.99:
            idx = idx[1:]
    if len(idx) > limit:
        step = (len(idx) - 1) / (limit - 1)
        idx = sorted({idx[round(k * step)] for k in range(limit)})
    elif idx:
        lo, hi = idx[0] - 1, idx[-1] + 1
        while len(idx) < limit and (lo >= 0 or hi < len(probs)):
            if lo >= 0 and probs[lo][1] <= 0.99:
                idx.insert(0, lo)
            lo -= 1
            if len(idx) < limit and hi < len(probs) and probs[hi][1] >= 0.01:
                idx.append(hi)
            hi += 1
    return [{"threshold": probs[i][0], "probability": _round_probability(probs[i][1])} for i in sorted(set(idx))]


def snow_confidence(expected: float, q: Dict[str, float]) -> Optional[str]:
    """How tightly the outcomes cluster: the 25th–75th spread relative to the expected total."""
    if "p25" not in q or "p75" not in q:
        return None
    rel = (q["p75"] - q["p25"]) / max(expected, q.get("p50", 0.0), 1.0)
    if rel <= 0.5:
        return "high"
    if rel <= 1.0:
        return "medium"
    return "low"


def snow_character(ratio: Optional[float]) -> Optional[str]:
    """Snow-to-liquid ratio in plain words: wet & heavy, typical, or light & fluffy."""
    if ratio is None:
        return None
    if ratio < 9.0:
        return "wet"
    if ratio < 14.0:
        return "typical"
    return "powder"


# ---------------------------------------------------------------------------------------
# One loaded forecast run
# ---------------------------------------------------------------------------------------
class SnowfallRun:
    def __init__(
        self,
        run: datetime,
        hours: List[int],
        grid: LambertGrid,
        cums: Dict[str, np.ndarray],
        hours6: Optional[List[int]] = None,
        cum6: Optional[Dict[str, np.ndarray]] = None,
        path: Optional[Path] = None,
    ):
        self.run = run
        self.hours = hours
        self.grid = grid
        self.cums = cums
        self.hours6 = hours6 or []
        self.cum6 = cum6 or {}
        self.path = path
        self.hour_pos = {h: k for k, h in enumerate(hours)}

    @property
    def tag(self) -> str:
        return self.run.strftime("%Y%m%d%H")

    @property
    def last_hour(self) -> int:
        return self.hours[-1]

    @classmethod
    def load(cls, path: Path) -> "SnowfallRun":
        meta = json.loads((path / "meta.json").read_text())
        cums = {v: np.load(path / f"cum_{v}.npy", mmap_mode="r") for v in meta["variants"]}
        hours6 = meta.get("hours6") or []
        variants6 = meta.get("variants6") or ["p10", "p90"]
        cum6 = {v: np.load(path / f"cum6_{v}.npy", mmap_mode="r") for v in variants6} if hours6 else {}
        return cls(
            run=datetime.fromisoformat(meta["run"]),
            hours=list(meta["hours"]),
            grid=LambertGrid(meta["grid"]),
            cums=cums,
            hours6=list(hours6),
            cum6=cum6,
            path=path,
        )

    # ---- window selection -------------------------------------------------------------
    def window(self, start: datetime, end: datetime) -> Optional[Dict[str, Any]]:
        """Map a real-time window onto forecast-hour indices (start floors, end rounds)."""
        h_start = (start - self.run).total_seconds() / 3600.0
        h_end = (end - self.run).total_seconds() / 3600.0
        if h_end <= 0:
            return None
        hs = max(0.0, h_start)
        he = min(h_end, float(self.last_hour))
        k0 = max(k for k, h in enumerate(self.hours) if h <= hs)
        k1 = min(range(len(self.hours)), key=lambda k: abs(self.hours[k] - he))
        if k1 <= k0:
            k1 = min(k0 + 1, len(self.hours) - 1)
        if k1 <= k0:
            return None
        return {
            "k0": k0,
            "k1": k1,
            "h0": self.hours[k0],
            "h1": self.hours[k1],
            "start": self.run + timedelta(hours=self.hours[k0]),
            "end": self.run + timedelta(hours=self.hours[k1]),
            "truncated": h_end > self.last_hour + 0.5,
            "startedBeforeForecast": h_start < 0,
        }

    def indices_for_hours(self, h0: int, h1: int) -> Optional[Tuple[int, int]]:
        if h0 in self.hour_pos and h1 in self.hour_pos and h1 > h0:
            return self.hour_pos[h0], self.hour_pos[h1]
        return None

    # ---- sampling -----------------------------------------------------------------------
    def point(self, lat: float, lon: float, k0: int, k1: int) -> Optional[Dict[str, float]]:
        fj, fi, ok = self.grid.fractional_index(np.array([lat]), np.array([lon]))
        if not ok[0]:
            return None
        exp = float(sample_window(self.cums["det"], k0, k1, fj, fi)[0])
        quantiles: Dict[str, float] = {}
        for name in PCT_VARIANTS:
            if name in self.cums:
                quantiles[name] = max(0.0, self._range_at(name, k0, k1, fj, fi))
        quantiles = monotonic_quantiles(quantiles)
        lo = min(exp, quantiles.get("p10", exp))
        hi = max(exp, quantiles.get("p90", exp))
        return {"expected": exp, "low": lo, "high": hi, "quantiles": quantiles}

    def _range_at(self, variant: str, k0: int, k1: int, fj: np.ndarray, fi: np.ndarray) -> float:
        """6-hour percentile windows inside [h0, h1], hourly percentiles at the edges."""
        if variant not in self.cums:
            return float(sample_window(self.cums["det"], k0, k1, fj, fi)[0])
        h0, h1 = self.hours[k0], self.hours[k1]
        c = self.cums[variant]
        inner = [b for b in self.hours6 if h0 <= b <= h1 and b in self.hour_pos]
        if len(inner) < 2 or variant not in self.cum6:
            return float(sample_window(c, k0, k1, fj, fi)[0])
        b0, b1 = inner[0], inner[-1]
        mid = float(sample_window(self.cum6[variant], self.hours6.index(b0), self.hours6.index(b1), fj, fi)[0])
        edge = float(sample_window(c, k0, self.hour_pos[b0], fj, fi)[0]) + float(
            sample_window(c, self.hour_pos[b1], k1, fj, fi)[0]
        )
        return mid + edge

    def render_tile(self, k0: int, k1: int, z: int, x: int, y: int) -> bytes:
        lat, lon = tile_latlon(z, x, y)
        fj, fi, ok = self.grid.fractional_index(lat, lon)
        if not ok.any():
            return _EMPTY_TILE
        total = sample_window(self.cums["det"], k0, k1, fj, fi)
        return encode_snow_png(total, ok)

    def area_stats(self, rings: Sequence[Sequence[Sequence[float]]], k0: int, k1: int) -> Optional[Dict[str, Any]]:
        """Typical (25th–75th pct) and near-max (98th pct) snowfall inside polygon rings [[lon, lat], ...]."""
        if not rings:
            return None
        lons = np.concatenate([np.asarray(r, dtype=np.float64)[:, 0] for r in rings])
        lats = np.concatenate([np.asarray(r, dtype=np.float64)[:, 1] for r in rings])
        w, e, s, n = float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())
        step = max(0.02, max(e - w, n - s) / 300.0)
        cols = max(2, int(math.ceil((e - w) / step)) + 1)
        rows = max(2, int(math.ceil((n - s) / step)) + 1)
        glat = n - np.arange(rows) * step
        glon = w + np.arange(cols) * step
        la, lo = np.meshgrid(glat, glon, indexing="ij")
        mask_img = Image.new("L", (cols, rows), 0)
        draw = ImageDraw.Draw(mask_img)
        for ring in rings:
            draw.polygon([((p[0] - w) / step, (n - p[1]) / step) for p in ring], fill=255)
        mask = np.asarray(mask_img) > 0
        fj, fi, ok = self.grid.fractional_index(la, lo)
        mask &= ok
        if not mask.any():
            return None
        vals = sample_window(self.cums["det"], k0, k1, fj[mask], fi[mask])
        return {
            "typicalLowIn": round(float(np.percentile(vals, 25)), 1),
            "typicalHighIn": round(float(np.percentile(vals, 75)), 1),
            "maxIn": round(float(np.percentile(vals, 98)), 1),
            "bbox": [round(w, 4), round(s, 4), round(e, 4), round(n, 4)],
        }


# ---------------------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------------------
class SnowfallService:
    def __init__(self, root: Optional[Path] = None):
        self._root_override = root
        self._run: Optional[SnowfallRun] = None
        self._refresh_lock = asyncio.Lock()
        self._tile_cache: "OrderedDict[Tuple[str, int, int, int, int, int], bytes]" = OrderedDict()
        self._tile_lock = threading.Lock()
        self._last_check: Optional[datetime] = None
        self.last_error: Optional[str] = None

    # ---- state --------------------------------------------------------------------------
    @property
    def root(self) -> Path:
        return self._root_override or (Path(settings.data_dir) / "snowfall")

    @property
    def current(self) -> Optional[SnowfallRun]:
        return self._run

    def set_run(self, run: SnowfallRun) -> None:
        self._run = run
        with self._tile_lock:
            self._tile_cache.clear()

    def load_latest_from_disk(self) -> bool:
        if not self.root.exists():
            return False
        runs = self._stored_runs()
        for path in reversed(runs):
            try:
                self.set_run(SnowfallRun.load(path))
                break
            except Exception as e:  # pragma: no cover - corrupt leftovers
                print(f"⚠️ Snowfall: could not load {path.name}: {e}")
        # Clear anything a crash or an older version left behind
        self._prune_old_runs()
        return self._run is not None

    def run_for_tag(self, tag: str) -> Optional[SnowfallRun]:
        if self._run and self._run.tag == tag:
            return self._run
        path = self.root / tag
        if path.is_dir() and (path / "meta.json").exists():
            try:
                return SnowfallRun.load(path)
            except Exception:
                return None
        return None

    # ---- tiles --------------------------------------------------------------------------
    def tile(self, tag: str, h0: int, h1: int, z: int, x: int, y: int) -> Optional[bytes]:
        run = self.run_for_tag(tag)
        if run is None:
            return None
        ks = run.indices_for_hours(h0, h1)
        if ks is None:
            return None
        if z > MAX_NATIVE_ZOOM:
            return None
        key = (tag, h0, h1, z, x, y)
        with self._tile_lock:
            hit = self._tile_cache.get(key)
            if hit is not None:
                self._tile_cache.move_to_end(key)
                return hit
        png = run.render_tile(ks[0], ks[1], z, x, y)
        with self._tile_lock:
            self._tile_cache[key] = png
            while len(self._tile_cache) > 4096:
                self._tile_cache.popitem(last=False)
        return png

    # ---- ingest -------------------------------------------------------------------------
    @staticmethod
    def _url(run: datetime, fh: int, idx: bool = False) -> str:
        d, h = run.strftime("%Y%m%d"), run.strftime("%H")
        u = f"{BUCKET_URL}/blend.{d}/{h}/core/blend.t{h}z.core.f{fh:03d}.co.grib2"
        return u + ".idx" if idx else u

    async def _latest_complete_run(self, client) -> Optional[datetime]:
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        for back in range(0, 10):
            run = now - timedelta(hours=back)
            try:
                r = await client.head(self._url(run, 36, idx=True), timeout=10.0)
                if r.status_code == 200:
                    return run
            except Exception:
                continue
        return None

    async def refresh(self, force: bool = False) -> Dict[str, Any]:
        """Ingest the newest complete run if it is newer than what we have."""
        if eccodes is None:
            self.last_error = "eccodes unavailable"
            return {"status": "disabled", "reason": self.last_error}
        async with self._refresh_lock:
            if self._run is None:
                self.load_latest_from_disk()
            client = http_pool.get_client()
            self._last_check = datetime.now(timezone.utc)
            run = await self._latest_complete_run(client)
            if run is None:
                return {"status": "no_run"}
            if not force and self._run is not None and self._run.run >= run:
                return {"status": "current", "run": self._run.tag}
            if not await asyncio.to_thread(self._has_room):
                gb = self._free_bytes() / 1024**3
                self.last_error = f"low disk: {gb:.1f} GB free, keeping run {self._run.tag if self._run else 'none'}"
                print(f"⚠️ Snowfall: {self.last_error}")
                return {"status": "low_disk", "freeGb": round(gb, 1)}
            t0 = datetime.now(timezone.utc)
            sem = asyncio.Semaphore(12)

            async def fetch_idx(fh: int):
                async with sem:
                    try:
                        r = await client.get(self._url(run, fh, idx=True), timeout=20.0)
                        return fh, (parse_idx(r.text) if r.status_code == 200 else [])
                    except Exception:
                        return fh, []

            async def fetch_msgs(a: int, b: int, ranges):
                out: Dict[str, bytes] = {}
                async with sem:
                    for name, (s, e) in ranges.items():
                        for attempt in range(3):
                            try:
                                g = await client.get(
                                    self._url(run, b),
                                    headers={"Range": f"bytes={s}-{'' if e is None else e}"},
                                    timeout=60.0,
                                )
                                g.raise_for_status()
                                out[name] = g.content
                                break
                            except Exception:
                                if attempt == 2:
                                    raise
                                await asyncio.sleep(2)
                return a, b, out

            idxs = dict(await asyncio.gather(*(fetch_idx(fh) for fh in range(1, settings.snowfall_max_hours + 1))))
            steps = sorted(chain_hourly(idxs), key=lambda t: t[1])
            if not steps or steps[-1][1] < 24:
                return {"status": "incomplete", "run": run.strftime("%Y%m%d%H")}
            six = sorted(
                chain_six_hour({k: v for k, v in idxs.items() if k <= steps[-1][1] + 6}),
                key=lambda t: t[1],
            )

            # Stream GRIB2 fetches in small batches directly into float16 memmaps to avoid
            # holding ~500-900 MB of raw GRIB2 payloads in RAM simultaneously.
            tag = run.strftime("%Y%m%d%H")
            tmp = self.root / f".building_{tag}"
            final = self.root / tag
            hours = [0] + [b for _, b, _ in steps]
            hours6: List[int] = ([six[0][0]] + [b for _, b, _ in six]) if six else []
            variants6 = [v for v in PCT_VARIANTS if all(v in r for _, _, r in six)] if six else []
            meta_grid: Optional[Dict[str, Any]] = None
            cums: Dict[str, np.ndarray] = {}
            running: Dict[str, np.ndarray] = {}
            batch_size = 6

            def _prepare_tmp_sync() -> None:
                if tmp.exists():
                    shutil.rmtree(tmp)
                tmp.mkdir(parents=True)

            def _write_hourly_batch_sync(start_idx: int, batch_items) -> None:
                nonlocal meta_grid
                for offset, (_, b, msgs) in enumerate(batch_items):
                    if "det" not in msgs:
                        raise RuntimeError(f"missing expected snowfall at +{b}h")
                    slot = start_idx + offset + 1
                    for name in VARIANTS:
                        grid, m = decode_snow_message(msgs.get(name) or msgs["det"])
                        meta_grid = meta_grid or m
                        if name not in cums:
                            cums[name] = np.lib.format.open_memmap(
                                tmp / f"cum_{name}.npy", mode="w+", dtype=np.float16, shape=(len(hours), *grid.shape)
                            )
                            cums[name][0] = 0
                            running[name] = np.zeros(grid.shape, np.float32)
                        running[name] += grid
                        cums[name][slot] = running[name].astype(np.float16)

            def _flush_hourly_sync() -> Tuple[int, int]:
                for c in cums.values():
                    c.flush()
                shape = cums["det"].shape[1:]
                cums.clear()
                running.clear()
                return shape

            try:
                await asyncio.to_thread(_prepare_tmp_sync)
                for start_i in range(0, len(steps), batch_size):
                    batch_steps = steps[start_i : start_i + batch_size]
                    batch_msgs = await asyncio.gather(*(fetch_msgs(a, b, r) for a, b, r in batch_steps))
                    await asyncio.to_thread(_write_hourly_batch_sync, start_i, batch_msgs)
                    batch_msgs.clear()

                grid_shape = await asyncio.to_thread(_flush_hourly_sync)

                if six and variants6:
                    c6_maps: Dict[str, np.ndarray] = {}
                    acc6: Dict[str, np.ndarray] = {}

                    def _init_six_sync() -> None:
                        for name in variants6:
                            c6_maps[name] = np.lib.format.open_memmap(
                                tmp / f"cum6_{name}.npy", mode="w+", dtype=np.float16, shape=(len(hours6), *grid_shape)
                            )
                            c6_maps[name][0] = 0
                            acc6[name] = np.zeros(grid_shape, np.float32)

                    def _write_six_batch_sync(start_idx: int, batch_items) -> None:
                        for offset, (_, _, msgs) in enumerate(batch_items):
                            slot = start_idx + offset + 1
                            for name in variants6:
                                acc6[name] += decode_snow_message(msgs[name])[0]
                                c6_maps[name][slot] = acc6[name].astype(np.float16)

                    def _flush_six_sync() -> None:
                        for c6 in c6_maps.values():
                            c6.flush()
                        c6_maps.clear()
                        acc6.clear()

                    await asyncio.to_thread(_init_six_sync)
                    for start_i in range(0, len(six), batch_size):
                        batch_six = six[start_i : start_i + batch_size]
                        batch_msgs = await asyncio.gather(*(fetch_msgs(a, b, r) for a, b, r in batch_six))
                        await asyncio.to_thread(_write_six_batch_sync, start_i, batch_msgs)
                        batch_msgs.clear()
                    await asyncio.to_thread(_flush_six_sync)

                def _finalize_run_sync() -> Path:
                    (tmp / "meta.json").write_text(json.dumps({
                        "run": run.isoformat(),
                        "hours": hours,
                        "hours6": hours6,
                        "variants6": variants6,
                        "grid": meta_grid,
                        "variants": list(VARIANTS),
                        "units": "inches",
                    }))
                    if final.exists():
                        shutil.rmtree(final)
                    tmp.rename(final)
                    return final

                path = await asyncio.to_thread(_finalize_run_sync)
            except Exception:
                cums.clear()
                running.clear()
                if tmp.exists():
                    await asyncio.to_thread(shutil.rmtree, tmp, True)
                await asyncio.to_thread(_trim_process_heap)
                raise

            self.set_run(SnowfallRun.load(path))
            await asyncio.to_thread(self._prune_old_runs)
            await asyncio.to_thread(_trim_process_heap)
            secs = (datetime.now(timezone.utc) - t0).total_seconds()
            self.last_error = None
            print(f"❄️ Snowfall run {self._run.tag} ready (+{self._run.last_hour}h, {secs:.0f}s)")
            return {"status": "updated", "run": self._run.tag, "lastHour": self._run.last_hour, "seconds": round(secs, 1)}

    def _build_run_sync(self, run: datetime, hourly, six_msgs) -> Path:
        tag = run.strftime("%Y%m%d%H")
        tmp = self.root / f".building_{tag}"
        final = self.root / tag
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        hourly = sorted(hourly, key=lambda t: t[1])
        hours = [0] + [b for _, b, _ in hourly]
        meta_grid: Optional[Dict[str, Any]] = None
        cums: Dict[str, np.ndarray] = {}
        running: Dict[str, np.ndarray] = {}
        for i, (_, b, msgs) in enumerate(hourly):
            if "det" not in msgs:
                raise RuntimeError(f"missing expected snowfall at +{b}h")
            for name in VARIANTS:
                grid, m = decode_snow_message(msgs.get(name) or msgs["det"])
                meta_grid = meta_grid or m
                if name not in cums:
                    cums[name] = np.lib.format.open_memmap(
                        tmp / f"cum_{name}.npy", mode="w+", dtype=np.float16, shape=(len(hours), *grid.shape)
                    )
                    cums[name][0] = 0
                    running[name] = np.zeros(grid.shape, np.float32)
                running[name] += grid
                cums[name][i + 1] = running[name].astype(np.float16)
        for c in cums.values():
            c.flush()

        six_msgs = sorted(six_msgs, key=lambda t: t[1])
        hours6: List[int] = ([six_msgs[0][0]] + [b for _, b, _ in six_msgs]) if six_msgs else []
        # Only percentiles every 6-hour window carries can be chained
        variants6 = [v for v in PCT_VARIANTS if all(v in msgs for _, _, msgs in six_msgs)] if six_msgs else []
        if six_msgs:
            shape = cums["det"].shape[1:]
            for name in variants6:
                c6 = np.lib.format.open_memmap(
                    tmp / f"cum6_{name}.npy", mode="w+", dtype=np.float16, shape=(len(hours6), *shape)
                )
                c6[0] = 0
                acc = np.zeros(shape, np.float32)
                for k, (_, _, msgs) in enumerate(six_msgs):
                    acc += decode_snow_message(msgs[name])[0]
                    c6[k + 1] = acc.astype(np.float16)
                c6.flush()

        (tmp / "meta.json").write_text(json.dumps({
            "run": run.isoformat(),
            "hours": hours,
            "hours6": hours6,
            "variants6": variants6,
            "grid": meta_grid,
            "variants": list(VARIANTS),
            "units": "inches",
        }))
        if final.exists():
            shutil.rmtree(final)
        tmp.rename(final)
        return final

    # ---- storage housekeeping ---------------------------------------------------------
    def _stored_runs(self) -> List[Path]:
        if not self.root.exists():
            return []
        return sorted(p for p in self.root.iterdir() if p.is_dir() and re.fullmatch(r"\d{10}", p.name))

    @staticmethod
    def _dir_bytes(path: Path) -> int:
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())

    def disk_bytes(self) -> int:
        return sum(self._dir_bytes(p) for p in self._stored_runs())

    def _prune_old_runs(self, keep: Optional[int] = None) -> None:
        """Keep only the newest `keep` runs, never the live one, and stay under the disk cap."""
        if not self.root.exists():
            return
        keep = max(1, keep if keep is not None else settings.snowfall_keep_runs)
        live = self._run.tag if self._run else None
        runs = self._stored_runs()
        for p in runs[:-keep]:
            if p.name != live:
                shutil.rmtree(p, ignore_errors=True)
        for p in self.root.glob(".building_*"):
            if not self._refresh_lock.locked():
                shutil.rmtree(p, ignore_errors=True)
        cap = settings.snowfall_max_disk_gb * 1024**3
        runs = self._stored_runs()
        while len(runs) > 1 and self.disk_bytes() > cap:
            oldest = runs.pop(0)
            if oldest.name == live:
                break
            shutil.rmtree(oldest, ignore_errors=True)

    def _free_bytes(self) -> int:
        self.root.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(self.root).free

    def _has_room(self) -> bool:
        """Room for one more run on top of the free-space floor; drops to one stored run if needed."""
        floor = settings.snowfall_min_free_gb * 1024**3
        need = max((self._dir_bytes(p) for p in self._stored_runs()), default=3 * 1024**3)
        if self._free_bytes() - need >= floor:
            return True
        self._prune_old_runs(keep=1)
        return self._free_bytes() - need >= floor

    def status(self) -> Dict[str, Any]:
        r = self._run
        return {
            "ready": r is not None,
            "run": r.run.isoformat() if r else None,
            "lastForecastHour": r.last_hour if r else None,
            "lastCheck": self._last_check.isoformat() if self._last_check else None,
            "storedRuns": [p.name for p in self._stored_runs()],
            "diskGb": round(self.disk_bytes() / 1024**3, 2),
            "error": self.last_error,
        }


snowfall_service = SnowfallService()
