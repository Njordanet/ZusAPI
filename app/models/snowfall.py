from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class SnowfallLegendItem(BaseModel):
    minIn: float
    color: str
    label: str


class SnowfallWindow(BaseModel):
    start: str                      # alert start (onset, or effective when no onset)
    end: str                        # alert end (ends, or bulletin expiry when no ends)
    forecastStart: str              # forecast hour the totals start at
    forecastEnd: str                # forecast hour the totals run to (nearest hour to `end`)
    truncated: bool = False         # forecast stops before the alert ends
    startedBeforeForecast: bool = False  # alert began before this forecast run (earlier snow not included)


class SnowChance(BaseModel):
    threshold: float                # in the list's unit (inches or centimetres)
    probability: int                # percent chance the total reaches at least `threshold`


class SnowLiquidSplit(BaseModel):
    totalIn: float                  # all precipitation in the window, as liquid water
    asSnowIn: float                 # liquid that falls as snow that builds up
    asRainMixIn: float              # liquid that falls as rain, or a mix that melts on contact
    snowRatio: Optional[float] = None    # inches of snow per inch of liquid in the snow hours
    character: Optional[str] = None      # "wet" | "typical" | "powder"


class SnowfallPoint(BaseModel):
    source: str                     # "zuscast" (app forecast) or "regional" (fallback)
    expectedIn: float
    lowIn: float                    # low end: 9 in 10 chance of at least this much
    highIn: float                   # high end: 1 in 10 chance of this much or more
    likelyLowIn: Optional[float] = None   # likely range, 25th percentile
    likelyHighIn: Optional[float] = None  # likely range, 75th percentile
    confidence: Optional[str] = None      # "high" | "medium" | "low"
    uncertaintyNote: Optional[str] = None # why it's uncertain: "changeover" (rain→snow timing) | "spread"
    chancesIn: List[SnowChance] = []      # chance of at least N inches (up to 4 informative thresholds)
    chancesCm: List[SnowChance] = []      # same, in centimetres
    liquid: Optional[SnowLiquidSplit] = None
    fallenIn: float = 0.0
    remainingIn: float = 0.0
    regionalExpectedIn: Optional[float] = None
    inArea: bool = False


class SnowfallAreaStats(BaseModel):
    typicalLowIn: float
    typicalHighIn: float
    maxIn: float


class SnowfallAlert(BaseModel):
    alertId: str
    event: str
    severity: Optional[str] = None
    onset: Optional[str] = None
    ends: Optional[str] = None
    window: SnowfallWindow
    tileUrl: str                    # {z}/{x}/{y} WebMercator template, immutable per run+window
    bbox: List[float]               # [west, south, east, north] of the alert area
    outline: Optional[Dict[str, Any]] = None  # GeoJSON MultiPolygon of the alert area
    area: Optional[SnowfallAreaStats] = None
    point: Optional[SnowfallPoint] = None


class SnowfallAlertsResponse(BaseModel):
    ready: bool
    issuedAt: Optional[str] = None
    legend: List[SnowfallLegendItem]
    suggestedOpacity: float = 0.68
    maxNativeZoom: int = 9
    conusBbox: List[float]
    alerts: List[SnowfallAlert] = []


class SnowfallManifest(BaseModel):
    ready: bool
    issuedAt: Optional[str] = None
    forecastHours: List[int] = []
    lastForecastHour: Optional[int] = None
    legend: List[SnowfallLegendItem]
    tileUrlTemplate: Optional[str] = None    # .../{h0}-{h1}/{z}/{x}/{y}.png
    next24hTileUrl: Optional[str] = None
    next48hTileUrl: Optional[str] = None
    suggestedOpacity: float = 0.68
    maxNativeZoom: int = 9
    conusBbox: List[float]


class SnowfallPointResponse(BaseModel):
    ready: bool
    issuedAt: Optional[str] = None
    window: Optional[SnowfallWindow] = None
    expectedIn: Optional[float] = None
    lowIn: Optional[float] = None
    highIn: Optional[float] = None
