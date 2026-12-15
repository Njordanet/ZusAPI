# Changelog

All notable changes to this service will be documented in this file.

## [v1.18.1] - 2026-12-15

### Server Memory & Cache Efficiency
- **Radar Cache Pruning**: Pruned stale intra-hour forecast grid entries, dropped redundant unblended grids once blended frames are generated, evicted superseded regional packs on dataset refresh, and capped the background surface cache.
- **Batched Snowfall Ingest**: Streamed background snowfall dataset updates in small batches directly into memory-mapped storage and released freed heap memory afterward to eliminate refresh RAM spikes.
- **Weather & Alert Cache Hygiene**: Added periodic expiration sweeps for in-memory weather caches and bounded the winter alert zone geometry cache with an LRU limit.

## [v1.18.0] - 2026-12-14

### iOS Notification Reliability, Time-Sensitive Alerts & Background Location Updates
- **Direct iOS Push Delivery**: Added direct push alert delivery for iOS with tier-based priority, expiration, collapse grouping, and automatic cleanup of expired device tokens.
- **Time-Sensitive Severe Weather Alerts**: Delivered severe and extreme weather warnings with time-sensitive alert priority and delivery-confirmed deduplication across push transports.
- **Background Location Updates**: Added a lightweight location update path so weather alerts follow moving devices across spatial cells without full re-registration.
- **Ambient Weather Monitoring**: Enabled hourly cold-cell checks for freeze, air quality, and high wind advisories while respecting existing cache and rate-limit safeguards.

## [v1.17.1] - 2026-12-14

### Live Activity Reliability & Winter Nowcast Precision
- **Live Activity Chaining & Deduplication**: Made long-duration Live Activity handoffs idempotent across transient push delivery timeouts, automatically ended superseded activities per device, and prevented stale tokens from re-registering.
- **Winter Nowcast Dry-Radar Precision**: Calibrated light-snow station rates using prevailing visibility and gauge measurements, cross-checked nearby surface weather reports against live radar boundaries while preserving shallow sub-beam snow, and masked out coarse model precipitation bleeding into zero-probability dry minutes.

## [v1.17.0] - 2026-12-13

### 12-Hour Surface-Gated Radar, Rain/Mix/Snow Colors & Sharper Snowfall Maps
- **12-Hour Future Radar**: Extended the future radar timeline from 10 hours to 12 hours.
- **Ground-Level Precipitation Filtering**: Cross-checked future radar frames against modeled ground-level precipitation rates so dry upper-air echoes and melting-layer spikes do not appear as heavy storms when the surface stays dry.
- **Rain, Mix, and Snow Color Coding**: Added precipitation-type color coding across live and future radar maps with runtime kill-switches to switch back to classic intensity or raw reflectivity anytime.
- **Snowfall Map Contrast**: Refined winter snowfall map colors and opacity so adjacent accumulation bands stay clearly separated over dark basemaps.

## [v1.16.0] - 2026-12-13

### Live Activity Background Updates & Event-End Tracking
- **Continuous Background Updates**: Added server-driven Live Activity push updates so Lock Screen and Dynamic Island storm timelines stay current through the end of a weather event while the app is closed.
- **Long-Duration Event Continuation**: Added automatic handoff past 8-hour system limits so multi-hour winter storms and extended alerts continue seamlessly.
- **Automatic Cleanup**: Added automatic token cleanup and dismissal scheduling when weather alerts end, are cancelled, or are stopped by the user.
- **Live Update Payload Feed**: Added a unified live-update payload endpoint for background notification refreshes.

## [v1.15.0] - 2026-12-13

### Winter Alert Snowfall Maps, Forecast Ranges & Weather Event Log
- **Snowfall Map Tiles**: Added a continental US expected-snowfall layer, refreshed automatically, with map tiles that cover any winter alert's own start-to-end window.
- **Alert Snowfall Summaries**: Added per-alert snowfall summaries with the expected total for a location, a likely range, low and high ends, chance-of-at-least thresholds, a confidence level with its reason, and a rain-or-mix versus snow water split.
- **Mixed-Precipitation Accuracy**: Mixed-precipitation hours above freezing no longer count toward snow accumulation.
- **Automatic Storage Cleanup**: Kept only the newest forecast data, with a disk-usage cap and a free-space floor so forecast downloads never fill the drive.
- **Weather Event Log**: Added a permanent, compact log of US weather alerts (stitched across updates) and winter-alert snowfall forecasts to power a year-end recap. No user locations are stored.

## [v1.14.3] - 2026-12-13

### Alert End Times
- **Event End Time Preference**: Preferred an alert's event end time over its bulletin expiry.

## [v1.14.2] - 2026-12-12

### Live Radar Latency Compensation, Stale-Station Gating & Adaptive Precip Caching
- **Live Radar Latency Compensation & Faster Polling**: Advected live radar reflectivity and 60-minute precipitation projections forward to wall-clock time to offset scan ingest latency, and shortened background radar metadata polling to 60 seconds with zero-cost skipping when scans are unchanged.
- **Age-Aware Station Gating & Light-Rain Detection**: Tracked surface station observation age so stale dry airport reports (>15 min old) do not suppress incoming light radar precipitation on fresh or cached responses while keeping fresh dry-station clutter filtering intact.
- **Adaptive Edge Caching During Active Weather**: Shortened edge and HTTP cache lifetimes on weather and point-radar responses whenever precipitation or nearby radar echoes are active (`s-maxage=30`) while preserving longer caching under dry skies (`s-maxage=90`).

## [v1.14.1] - 2026-12-07

### Lifetime Entitlement Safeguards
- **Pre-Redemption Tier Preservation**: Preserved existing active Founder and Lifetime entitlements during invitation code redemption so existing holders are never downgraded or consume a code slot.
- **Webhook Downgrade Protection**: Extended App Store and Google Play subscription webhook guards to protect both Founder and Lifetime entitlements from expiration or revocation overrides.

## [v1.14.0] - 2026-12-07

### Account Deletion Token Revocation & Free-Trial Entitlement Tracking
- **Sign in with Apple Token Revocation**: Added server-side Sign in with Apple token revocation during account deletion so revoking an account cleanly disconnects Apple credentials alongside removing cloud sync state.
- **Strict Deletion Error Handling**: Hardened account deletion to propagate upstream deletion failures rather than silently reporting partial success.
- **Free-Trial Entitlement Status**: Added App Store introductory free-trial detection (`trialing`) for subscription verification and entitlement sync.

## [v1.13.1] - 2026-12-05

### Coastal Cumulus Sky-Cover Calibration
- Calibrated satellite sub-pixel cumulus weighting and partly-cloudy sky thresholds (`>= 18%`) while preventing distant (>20 km) airport clear-runway reports from overriding localized island/coastal cloud cover directly overhead.

## [v1.13.0] - 2026-12-05

### Real-Time Satellite Cloud Cover & Surface Sky Assimilation
- **Live 2 km Geostationary Satellite Cloud Mask**:
  - Added real-time 5-minute satellite cloud-mask ingestion covering North America day and night so narrow coastal and island cloud bands are captured even when forecast grids show clear skies.
- **Surface Station Sky-Cover Parsing & Blending**:
  - Added automated airport ceilometer sky-layer parsing (`CLR`, `FEW`, `SCT`, `BKN`, `OVC`) and distance-weighted blending with satellite sky dome observations, propagating adjustments smoothly across current and near-term dry hours without altering active precipitation or storm alerts.

## [v1.12.3] - 2026-12-05

### Stale Fallback Expiration & Coastal Hourly Recovery
- Prevented stale fallback forecasts older than 30 minutes from being recycled across multi-hour upstream outages while keeping full multi-source cached forecasts resilient.
- Extended coastal coordinate land-offset recovery to handle missing hourly gridpoint responses in addition to missing point lookups.
- Extended upstream rate-limit backoff handling to honor longer server `Retry-After` windows up to 1 hour.

## [v1.12.2] - 2026-12-05

### Dry-Radar Condition Reconciliation, Solar UV & Upstream Resilience
- **Live Radar Condition Alignment**:
  - Reconciled current weather conditions against dry live radar across fresh, cached, and fallback responses so dry skies without nearby station precipitation are never labeled as active rain.
  - Tightened hourly wet-icon thresholds so low-probability passing shower chances display sky conditions instead of rain icons.
- **Fallback Forecast Accuracy & Coastal Recovery**:
  - Improved tentative shower wording parsing, eliminated artificial low-chance precipitation inflation, replaced hardcoded daytime UV values with solar-elevation cloud-attenuated UV estimates, and added nearby land-offset recovery for coastal/water coordinates.
- **Upstream Efficiency & Rate-Limit Protection**:
  - Added shared rate-limit cooldown protection, widened forecast and air-quality cache windows, and reduced background cache-warming frequency to lower upstream request volume.

## [v1.12.1] - 2026-12-04

### Plain-English Precipitation Summaries (`app/services/weather_provider.py`)
- Updated minute-by-minute precipitation summaries to use concise, plain-English phrasing without technical radar codes or hardcoded metric units.

## [v1.12.0] - 2026-12-02

### Dual-Pol Precipitation Phase, Satellite Lightning & Physics-Calibrated Forecasting
- **Dual-Polarization Radar & Spectral Nowcasting**:
  - Added dual-polarization radar precipitation phase classification to distinguish snow, freezing rain, sleet, hail, convective rain, and stratiform rain across minute-by-minute nowcasts.
  - Upgraded radar advection with dense optical-flow motion tracking, semi-Lagrangian trajectory extrapolation, and scale-dependent spectral decay with calibrated uncertainty bounds.
- **High-Frequency Satellite Lightning Telemetry**:
  - Integrated real-time geostationary satellite lightning detection into weather and lightning endpoints, reporting nearest flash distance, hourly strike counts, and flash rate density.
- **Physics-Calibrated Surface & Snowfall Modeling**:
  - Added smooth outdoor apparent-temperature and variable snow-to-liquid ratio physics, multi-model probability calibration, and spatial weather-station elevation adjustments.
- **Batch City Cards, Verification & Compute Efficiency**:
  - Added a batch city card weather endpoint for multi-location summaries and automated forecast verification and accuracy reporting.
  - Applied container and spatial-processing compute optimizations to keep memory usage bounded and response latencies low.

## [v1.11.0] - 2026-11-29

### Proactive Widget Cache Warming, Single-Flight SWR & Full Telemetry Refresh
- **Proactive Widget Cache Warming & Single-Flight Coalescing**:
  - Added a background warmer loop that refreshes active widget cells every 6 minutes so widget timelines receive instant fresh responses without waiting on cold upstream fetches.
  - Added single-flight request coalescing per spatial cell and unit, bounded stale-while-revalidate serving (8m–20m), and `Cache-Control: no-store` headers on `GET /api/v1/notifications/widget-sync` to eliminate concurrent duplicate fetches and client timeout cancellations.
- **Full Extended Telemetry & 24-Hour Rolling Hourly Payloads**:
  - Updated background widget snapshot refreshes to recompute live UV index, peak UV hour, wind speed/gusts/direction, AQI/PM2.5, humidity, dew point, visibility/flight category, pressure/trend, and sunrise/sunset alongside 24-hour rolling hourly telemetry.

## [v1.10.0] - 2026-11-23

### Hyperlocal Radar Timing, Forecast Precision & Rollback Safety
- **Minute-by-Minute Radar & Precipitation Nowcasting**:
  - Corrected storm motion tracking across mid- and high-latitude regions, improved fast-moving storm detection, and eliminated isolated clear-sky motion artifacts for sharper precipitation arrival and departure timing.
  - Added precipitation-phase-calibrated radar intensity conversion (distinguishing cold snow, wet snow, wintry mix, convective downpours, and stratiform rain) alongside per-minute precipitation probability and intensity uncertainty estimates.
  - Kept extended radar fallback advection progressing smoothly beyond 2 hours, aligned rolling radar tile cache lifetimes, and prevented dry-radar hours from inflating rain totals or turning freezing rain into snow accumulation.
- **Multi-Source Forecast Consensus & Surface Conditions**:
  - Replaced redundant duplicate forecast inputs with independent regional and global guidance streams, decoupled precipitation and wind skill weighting from temperature weighting, and fixed missing-hour stream alignment.
  - Improved live feels-like temperature accuracy across freezing wind-chill and humid heat regimes, refined elevation-adjusted dewpoint and local surface blending, and eliminated edge-case `0.0°F` unit-conversion and UTC-hour lookup glitches.
  - Hardened precipitation alert onset filtering against brief single-minute radar noise while allowing approaching storms that intensify into moderate or heavy rain to notify higher-threshold subscribers.
- **Verification Hygiene & Zero-Downtime Rollback Tooling**:
  - Hardened forecast verification against self-grading bias and small-sample station outlier masking, rejected stale surface observations older than 65 minutes, and extended forecast accuracy tracking out to 7 days.
  - Added automated pre-deployment database, image, and configuration snapshots alongside instant runtime kill-switch (`ZUS_ACCURACY_V2=false`) and one-command rollback recovery scripts.

## [v1.9.1] - 2026-11-22

### Daily Briefing & Local Temperature Consistency
- **Consistent Neighborhood High & Low Temperatures**:
  - Stabilized hourly temperature calibration across adjacent neighborhood cells and prevented repeated intra-hour morning updates from skewing afternoon high temperatures.
  - Preserved verified local morning lows and daytime highs across the full local calendar day, including late-evening hours after UTC midnight.
- **Scheduled Briefing Accuracy & Subscription Hygiene**:
  - Updated scheduled Morning Briefings to query subscriber coordinates directly and reconcile same-day highs and lows with live conditions.
  - Gated scheduled briefing evaluation and delivery ledgers on active push tokens so unprovisioned devices never record phantom dispatches.

## [v1.9.0] - 2026-11-21

### Detailed Weather Statements, Official Links & Advisory Notifications
- **Expanded Weather Alert Metadata**:
  - Added `instruction`, `senderName`, `areaDesc`, `effective`, and official `url` fields to weather alert responses so clients can display complete National Weather Service bulletins, preparedness actions, and direct links to official alert pages.
- **Informative Advisory Push Notifications**:
  - Updated severe weather and advisory push notification bodies to summarize the actual hazard description and instructions instead of repeating generic alert headlines.

## [v1.8.3] - 2026-11-19

### Widget Freshness, Forecast Continuity & Upstream Efficiency
- **Widget Snapshot Freshness Enforcement**:
  - Enforced a strict 30-minute maximum stale window on cached widget sync responses (`503 Service Unavailable` when expired and upstream refresh fails) so home and lock screen widgets never display multi-hour-old weather as fresh.
  - Filtered refreshed widget hourly strips to the current hour onward so upcoming hour columns stay synchronized with wall-clock time.
- **Regional Forecast Continuity & Station Assimilation**:
  - Added automatic fallback to cached short-term forecasts (`<= 3h`) and official regional public forecast guidance paired with live local weather station and radar telemetry whenever primary global guidance feeds experience rate limits or outages.
- **Upstream Request & Verification Optimization**:
  - Separated single-stream fields from multi-model queries, omitted redundant 24-hour lookbacks when unneeded, increased shared response cache TTL (`10 min`), and streamlined background verification (`2h` interval across the top `6` recently active cells with rate-limit short-circuiting).

## [v1.8.2] - 2026-11-17

### 10-Day Temperature Calibration, Snow Physics & Daily Icon Accuracy
- **Extended-Range Temperature & Precipitation Calibration**:
  - Added horizon-aware temperature bias tapering beyond 36 hours so short-range morning microclimate precision stays intact while late-week pattern shifts track warmer or cooler airmass changes accurately.
  - Expanded contiguous US multi-guidance blending and balanced extended-range weighting alongside whole-day frontal rain agreement calibration.
- **Per-Stream Winter Precipitation Physics & Daily Icon Consistency**:
  - Computed winter precipitation phase and snow accumulation per individual guidance stream prior to blending, eliminating artificial cross-stream snow totals on split rain/cold patterns.
  - Gated low-probability extended-range snow amounts, prioritized daylight cloud cover for dry daily sky icons, and aligned mixed rain/snow icons to avoid conflicting precipitation badges.

## [v1.8.1] - 2026-11-15

### Non-Mainland Precipitation Consistency & Light-Rain Threshold Alignment
- **Global & Regional Next-Hour Precipitation Alignment**:
  - Improved minute-by-minute precipitation nowcasting for non-mainland regions and island territories, ensuring high-resolution next-hour curves are consistently populated from regional observation networks.
- **Light Rain & Drizzle Threshold Calibration**:
  - Calibrated current condition thresholds for light drizzle and light rain to ensure condition indicators match ground-level precipitation rates and eliminate conflicting dry and wet reports.

## [v1.8.0] - 2026-11-14

### Privacy-First Accounts, Direct Store Entitlements & Encrypted Nightly Backups
- **Privacy-First Account Synchronization & Entitlement Lifecycle**:
  - Added optional, anonymous cloud account synchronization and subscription tier management (`endpoints/accounts.py`, `services/account_service.py`) collecting zero personal identifying information (no email addresses, names, phone numbers, IP addresses, or GPS coordinates are stored).
  - Integrated direct App Store and Google Play purchase receipt and purchase-token cryptographic verification with automatic subscription renewal, expiration, and refund webhook synchronization without third-party billing intermediaries.
  - Implemented single-use and multi-use Founder invitation code generation with rate-limited atomic redemption, automatic early-adopter grandfathering, and instant account deletion support.
- **Encrypted Nightly Database & State Backups**:
  - Automated AES-256-CBC encrypted nightly database and notification-state backup pipeline (`scripts/backup_databases.sh`) with SHA-256 checksum verification and 30-day rolling retention.

## [v1.7.0] - 2026-11-14

### Current-Location Widget Isolation & Travel-Aware Push Cell Synchronization
- **Travel-Aware Push Subscription Cell Updates**:
  - Added in-place spatial-cell coordinate and city updates when live background widget location refreshes detect subscriber movement into a new `0.05°` (~5 km) cell, keeping precipitation alerts, severe weather warnings, and scheduled daily briefings aligned with the user's physical location while traveling without requiring an app launch.
  - Preserved strict opt-in semantics so background widget refreshes never recreate subscriptions for paused or unsubscribed devices.
- **Strict Device-Scoped Widget Snapshot Isolation & Location-Required State**:
  - Removed cross-device fallback snapshot lookups so background widget refreshes remain strictly isolated per device installation.
  - Added explicit `locationRequired` state handling so devices with Location Services turned off preserve their prompt state cleanly without falling back to stale or default coordinates.

## [v1.6.0] - 2026-11-14

### Live Scheduled Daily Briefings, Unit-Aware Push Formatting & Legacy Payload Normalization
- **Timezone-Aware Spatial-Cell Morning Briefings & Evening Outlooks**:
  - Added scheduled Morning Briefing and Evening Outlook push evaluation grouped by `0.05°` (~5 km) spatial cells so forecast lookups run at most once per active cell when subscribers enter their local briefing window.
  - Formatted briefing highs and lows in each subscriber's preferred temperature unit (`°F` or `°C`) with delivery-accurate labels (`Today:` for morning briefings and `Tomorrow's Outlook:` for evening outlooks), quiet-hours suppression, and per-day SQLite deduplication (`dispatched_briefings`) with 10-day retention pruning.
- **Extended Subscription Schema & Backward-Compatible Registration**:
  - Added subscriber `city`, `temp_unit`, `wind_unit`, daily briefing schedules, and ambient alert preferences with automatic SQLite `ALTER TABLE` column migration and `server_briefings_supported` capability signaling.
  - Added request normalization for legacy nested registration payloads and push-token validation while keeping legacy clients opted out of server-dispatched briefings to prevent duplicate notifications.

## [v1.5.2] - 2026-11-11

### Widget Background Refresh Parity & Overcast Clutter Suppression
- **Overcast Ground-Truth Alignment for Background Widget Refreshes**:
  - Applied surface ground-truth precipitation filtering during background widget snapshot refreshes so weak overcast cloud echoes and uncorroborated drizzle signals never misclassify dry overcast conditions as rain.
  - Replaced legacy wet fallback strings on dry curves with explicit dry-hour labels and expanded refreshed widget payloads to include the full 7-day forecast and hourly condition labels.
- **Device & Location-Scoped Widget Snapshot Caching**:
  - Scoped synced widget snapshots by device identifier and coordinate cell so Wi-Fi-to-cellular network handoffs always preserve each user's active location and unit preferences.

## [v1.5.1] - 2026-11-11

### Local Calendar-Day High/Low & Precipitation Alignment
- **Location-Local Midnight-to-Midnight Daily Aggregation**:
  - Updated 10-day daily temperature highs, lows, precipitation probabilities, and totals to aggregate strictly within each location's local calendar day (`00:00–23:59` local time), preventing evening UTC midnight rollovers from shifting daily forecasts by a day.
  - Anchored daily forecast timestamps to noon on each local calendar date and reconciled daily highs, lows, and precipitation chances against that calendar day's hourly forecast curve and current conditions.

## [v1.5.0] - 2026-11-11

### Surface-Calibrated 2-Minute HD Radar & 10-Hour Forecast Horizon
- **Surface-Verified 2-Minute Precipitation Radar**:
  - Upgraded radar ingestion to a 2-minute refresh cadence with surface-level precipitation verification, eliminating high-altitude evaporating virga and false echoes over dry ground.
  - Added sub-pixel contour anti-aliasing across regional radar packs for smooth, organic precipitation boundaries.
- **Extended 10-Hour Future Radar Timeline**:
  - Expanded the radar timeline to 28 frames (`-45m` to `+10h`), seamlessly blending short-range storm motion into extended-range high-resolution simulated precipitation out to 10 hours.

## [v1.4.2] - 2026-11-11

### Clear-Air Radar Static & Urban Clutter Suppression
- **Radar Reflectivity & Spatial Continuity Filtering**:
  - Raised the minimum precipitation reflectivity floor and added a 5×5 km spatial continuity filter to reject non-precipitating high-cloud echoes and isolated urban building, bridge, and wind-turbine reflections during morning temperature inversions.
- **Surface Station & Cloud Ceiling Cross-Checking**:
  - Cross-checks weak radar returns against nearby airport surface observations, low-level cloud cover, and forecast models so dry overcast skies are never misclassified as light rain.

## [v1.4.1] - 2026-11-09

### Location-Local Sunrise/Sunset Ephemeris & Extended Atmospheric Telemetry (`app/models/weather.py` & `app/services/weather_provider.py`)
- **Location-Local Sunrise/Sunset Conversion & NOAA Ephemeris Fallback (`app/services/weather_provider.py`)**:
  - Fixed UTC dislocation in daily `sunrise`/`sunset` strings by shifting upstream model UTC timestamps by `utc_offset_seconds` (`dt_utc + timedelta(seconds=utc_offset_sec)`), indexing by local calendar date, and validating/backfilling with `calc_local_sunrise_sunset_iso` (NOAA solar ephemeris equations).
- **Extended Current & Hourly Telemetry (`app/models/weather.py` & `app/services/weather_provider.py`)**:
  - Added `isDay`, `shortwaveRadiation`, `vpdKpa`, `cloudCoverLow`, `cloudCoverMid`, `cloudCoverHigh`, `freezingLevelMeters`, `treePollen`, `grassPollen`, and `weedPollen` (CAMS `alder_pollen`, `birch_pollen`, `olive_pollen`, `grass_pollen`, `mugwort_pollen`, `ragweed_pollen`).

## [v1.4.0] - 2026-11-09

### Full End-to-End Recursive Alignment Engine & Per-Model Bias-Corrected Telemetry
- **Per-Model Current Telemetry in `ModelWeightDetail` (`app/models/weather.py` & `app/services/weather_provider.py`)**:
  - Added `currentTempCelsius`, `currentPrecipProb`, and `currentWindKmh` (diurnal-bias-corrected per model) to `ModelWeightDetail` so web and mobile clients render model convergence directly from the ensemble RLS ledger.
- **Full Hourly & Daily RLS Alignment (`app/services/weather_provider.py`)**:
  - Added vector `sin`/`cos` RLS-weighted wind direction averaging, thermodynamically reconciled relative humidity, and RLS-weighted CAPE across hourly forecast horizons.
  - Reconciled dry hourly and daily WMO sky codes (`0` Clear, `2` Partly Cloudy, `3` Overcast) with RLS-blended cloud cover percentages (`0%–35%` Clear, `36%–84%` Partly Cloudy, `85%+` Overcast).
- **Eliminated Raw `current_raw` Leaks & Anchored `hourly[0]` ("NOW")**:
  - Removed raw `current_raw["weather_code"]`, `current_raw["apparent_temperature"]`, and `current_raw["cloud_cover"]` overrides so `current` always reflects calibrated surface station ground-truth + the RLS-blended `hourly[0]` consensus.
  - Anchored `hourly[0]` ("NOW") 100% to the station-assimilated `current` state and smoothly decayed station temperature deltas (`0.55` at `+1h`, `0.25` at `+2h`) into the forward hourly trajectory.

## [v1.3.1] - 2026-11-09

### iOS WidgetKit Telemetry Sync Relay (`/notifications/widget-sync`)
- Added ultra-low-latency in-memory widget telemetry relay endpoints (`POST /notifications/widget-sync` & `GET /notifications/widget-sync`) to synchronize active location, temperature unit, and multi-model forecast snapshots between the mobile app and the iOS WidgetKit extension.

## [v1.3.0] - 2026-11-08

### Spatial Cell (0.05°) Push Notification Engine & DND Hysteresis Worker
- **Privacy-Preserving Spatial Cell Registration (`POST /notifications/register`)**:
  - Quantizes device locations into anonymous `0.05°` (~5 km) spatial grid cells (`SpatialPushWorker`), avoiding exact coordinate storage.
  - Supports client notification preference configurations (precipitation, severe weather, environmental thresholds, quiet hours, and breakthrough preferences) with token in-place updating and automatic cell migration.
- **5-Minute O(1) Push Evaluation Cycle (`push_worker.py`)**:
  - Evaluates active spatial cells in parallel against live MRMS/NEXRAD Doppler radar and NWS warning polygons.
  - Implements a 90-minute per-cell storm hysteresis window (`last_notified`) to completely eliminate repetitive duplicate push alerts during ongoing weather events.
- **Exact-Minute Local Timezone DND & Severe Breakthrough**:
  - Resolves device IANA timezone and evaluates exact-minute quiet hours windows (`start_time` / `end_time`).
  - Supports severe weather breakthrough, allowing critical life-safety warnings (Tornado, Severe Thunderstorm, Flash Flood) to bypass active quiet hours.

## [v1.2.0] - 2026-11-08

### Single-Request Radar Regional Pack & Viewport Pack Endpoints
- Added `GET /radar/regional_pack` (`doppler_service.get_regional_pack`) to slice all 14 timeline frames (`-45m` through `+2h`) in a single vectorized NumPy pass into continuous `560x560` WebMercator PNG images (`~800 km x 800 km` span) with LRU caching (`_regional_pack_cache`), eliminating multi-tile checkerboard loading flicker.
- Added `GET /radar/viewport_pack` (`doppler_service.get_viewport_tile_pack`) for batched 3x3 tile neighborhood preloading.
- Added semantic `frame_id` resolution (`past_45m`, `past_30m`, `past_15m`, `latest`, `nowcast_p15m`..`nowcast_p120m`) in `get_tile_png`.

## [v1.1.0] - 2026-11-08
- High-precision curved point nowcasting, wet-bulb/sleet precipitation-type physics, and snow-liquid-ratio modeling.

## [v1.0.0] - 2026-11-07
- Initialized standalone repository with semantic versioning.
